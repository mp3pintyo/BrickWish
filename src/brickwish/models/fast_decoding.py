"""
Fast, architecture-agnostic constrained decoding for brick structures.

Compared to the original decoder (one ``model.generate`` call per token, a deep copy of the KV cache before every
brick, and rejection sampling to discard colliding / out-of-bounds bricks), this decoder:

* runs a plain incremental forward loop with the model's own cache, so no cache copying or cropping is needed
  (this also makes it work with hybrid / recurrent architectures whose state cannot be cropped);
* enforces the brick grammar ``{h}x{w} ({x},{y},{z})\\n`` with a token trie, so it works with any tokenizer,
  including ones that split numbers into single digits;
* masks every choice (h, w, x, y, z) to values that still have at least one collision-free, in-bounds completion.
  Every generated brick is therefore valid by construction: no rejection sampling and no dead ends;
* feeds tokens that are fully determined by the grammar without sampling (and batches them into the next forward).
"""
import logging
from dataclasses import dataclass, field

import numpy as np
import torch

from brickwish.data import Brick, BrickStructure, brick_library

logger = logging.getLogger(__name__)


def library_dimensions() -> list[tuple[int, int]]:
    dims = set()
    for props in brick_library.values():
        dims.add((props['height'], props['width']))
        dims.add((props['width'], props['height']))
    return sorted(dims)


class _Trie:
    """Maps token-id sequences to values. Each node: dict token_id -> child; a leaf stores the value."""

    def __init__(self):
        self.root = {}

    def insert(self, tokens: tuple[int, ...], value):
        node = self.root
        for t in tokens[:-1]:
            node = node.setdefault(t, {})
            if not isinstance(node, dict):
                raise ValueError('Token sequence is a prefix of another value')
        if tokens[-1] in node:
            raise ValueError('Ambiguous token sequence')
        node[tokens[-1]] = _Leaf(value)

    @staticmethod
    def values_below(node) -> set:
        if isinstance(node, _Leaf):
            return {node.value}
        out = set()
        for child in node.values():
            out |= _Trie.values_below(child)
        return out


@dataclass(frozen=True)
class _Leaf:
    value: object


class BrickGrammar:
    """
    Token-level grammar for brick lines, built from (and verified against) a specific tokenizer.
    A line is split into 5 units: "{h}x", "{w} (", "{x},", "{y},", "{z})\\n".
    """
    UNIT_FORMATS = ('{}x', '{} (', '{},', '{},', '{})\n')

    def __init__(self, tokenizer, world_dim: int = 20):
        self.tokenizer = tokenizer
        self.world_dim = world_dim
        self.dims = library_dimensions()
        dim_values = sorted({d for hw in self.dims for d in hw})
        pos_values = list(range(world_dim))
        unit_values = [dim_values, dim_values, pos_values, pos_values, pos_values]

        def tok(s: str) -> tuple[int, ...]:
            return tuple(tokenizer.encode(s, add_special_tokens=False))

        self.unit_tokens = []  # per unit: value -> token ids
        self.tries = []
        self.node_values = {}  # id(trie node or leaf) -> set of values below it
        for fmt, values in zip(self.UNIT_FORMATS, unit_values):
            mapping = {v: tok(fmt.format(v)) for v in values}
            trie = _Trie()
            for v, ids in mapping.items():
                trie.insert(ids, v)
            self.unit_tokens.append(mapping)
            self.tries.append(trie)
            self._annotate(trie.root)
        self._verify()

    def _annotate(self, node) -> set:
        if isinstance(node, _Leaf):
            vals = {node.value}
        else:
            vals = set()
            for child in node.values():
                vals |= self._annotate(child)
        self.node_values[id(node)] = vals
        return vals

    def line_tokens(self, brick: Brick) -> list[int]:
        out = []
        for unit, v in zip(self.unit_tokens, (brick.h, brick.w, brick.x, brick.y, brick.z)):
            out.extend(unit[v])
        return out

    def structure_tokens(self, bricks: BrickStructure) -> list[int]:
        out = []
        for b in bricks.bricks:
            out.extend(self.line_tokens(b))
        return out

    def _verify(self):
        """Checks that tokenizing a whole structure equals concatenating the per-unit tokens."""
        rng = np.random.default_rng(0)
        for _ in range(64):
            bricks = []
            for _ in range(rng.integers(1, 6)):
                h, w = self.dims[rng.integers(len(self.dims))]
                bricks.append(Brick(h=h, w=w, x=int(rng.integers(self.world_dim)), y=int(rng.integers(self.world_dim)),
                                    z=int(rng.integers(self.world_dim))))
            text = ''.join(b.to_txt() for b in bricks)
            expected = [t for b in bricks for t in self.line_tokens(b)]
            actual = self.tokenizer.encode(text, add_special_tokens=False)
            if actual != expected:
                raise ValueError(f'Tokenizer is not compatible with unit-wise brick tokenization: {text!r} -> '
                                 f'{actual} != {expected}')


def valid_placements(occupancy: np.ndarray, dims: list[tuple[int, int]]) -> dict[tuple[int, int], np.ndarray]:
    """
    For every brick footprint (h, w), returns a boolean array valid[x, y, z]: True if a brick of that footprint can
    be placed with its corner at (x, y, z) without leaving the world or colliding with an occupied voxel.
    """
    D = occupancy.shape[0]
    occ = (occupancy > 0).astype(np.int32)
    # Summed-area table over (x, y) for every layer z, padded with a leading zero row/column.
    sat = np.zeros((D + 1, D + 1, D), dtype=np.int32)
    sat[1:, 1:, :] = occ.cumsum(0).cumsum(1)
    out = {}
    for h, w in dims:
        valid = np.zeros((D, D, D), dtype=bool)
        if h <= D and w <= D:
            nx, ny = D - h + 1, D - w + 1
            area = (sat[h:h + nx, w:w + ny] - sat[0:nx, w:w + ny] - sat[h:h + nx, 0:ny] + sat[0:nx, 0:ny])
            valid[:nx, :ny, :] = area == 0
        out[(h, w)] = valid
    return out


@dataclass
class DecodeStats:
    n_forward: int = 0
    n_tokens: int = 0
    n_sampled: int = 0
    n_rejected: int = 0  # bricks rejected because they were out of bounds, colliding or banned
    extra: dict = field(default_factory=dict)


class _GraphRunner:
    """
    Runs the model with static KV caches and CUDA graphs for small decode steps (1..max_graph_tokens tokens).

    Batch-1 decoding of a ~1B model in eager mode is CPU-bound (kernel launches); replaying a captured CUDA graph
    removes that overhead. A static cache attends over its whole length, so caches come in length buckets and the
    smallest bucket that fits is used (the KV contents are copied over when switching buckets). Rolling back is free:
    the attention mask hides cache entries beyond the current position.
    """
    BUCKETS = (512, 1024, 1536, 2048, 3072, 4096, 6144, 8192)

    def __init__(self, model, max_len: int, max_graph_tokens: int = 4):
        self.model = model
        self.max_len = max_len
        self.device = next(model.parameters()).device
        self.max_graph_tokens = max_graph_tokens
        self.buckets = [b for b in self.BUCKETS if b < max_len] + [max_len]
        self.states = {}  # bucket length -> dict(cache, graphs, ids, pos, out)
        self.current = None
        self._get_bucket(self.buckets[0])  # fail early if the architecture cannot be captured

    @torch.inference_mode()
    def _run(self, cache, ids: torch.Tensor, pos: torch.Tensor):
        for layer in cache.layers:  # the cache writes behind its own counter: move it to the first position
            if layer.is_initialized:
                layer.cumulative_length.copy_(pos[0])
        out = _decoder(self.model)(input_ids=ids, position_ids=pos[None], past_key_values=cache, use_cache=True)
        return out.last_hidden_state[0, -1]

    def _get_bucket(self, length: int) -> dict:
        if length in self.states:
            return self.states[length]
        from transformers import StaticCache
        cache = StaticCache(config=self.model.config, max_cache_len=length)
        st = dict(cache=cache, graphs={}, ids={}, pos={}, out={})
        stream = torch.cuda.Stream(self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for n in range(1, self.max_graph_tokens + 1):
                ids = torch.zeros((1, n), dtype=torch.long, device=self.device)
                pos = torch.arange(n, device=self.device)
                for _ in range(2):  # warm-up
                    self._run(cache, ids, pos)
                st['ids'][n], st['pos'][n] = ids, pos
        torch.cuda.current_stream(self.device).wait_stream(stream)
        for n in range(1, self.max_graph_tokens + 1):
            g = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(g):
                st['out'][n] = self._run(cache, st['ids'][n], st['pos'][n])
            st['graphs'][n] = g
        self.states[length] = st
        return st

    @staticmethod
    def _kv_tensors(cache):
        return [t for layer in cache.layers for t in (layer.keys, layer.values)]

    def _switch(self, length: int, keep: int):
        """Makes the bucket of the given length current, carrying over the first ``keep`` cached positions."""
        st = self._get_bucket(length)
        if self.current is not None and self.current != length and keep > 0:
            src = self._kv_tensors(self.states[self.current]['cache'])
            dst = self._kv_tensors(st['cache'])
            with torch.inference_mode():
                for s_, d_ in zip(src, dst):
                    d_[:, :, :keep].copy_(s_[:, :, :keep])
        self.current = length
        return st

    def forward(self, tokens: list[int], start: int) -> torch.Tensor:
        n = len(tokens)
        end = start + n
        if end > self.max_len:
            # Large structures in the ~10 tokens/brick format can outgrow the initial cache: add a longer bucket,
            # up to the model's own context length.
            limit = getattr(self.model.config, 'max_position_embeddings', None) or self.max_len
            if end > limit:
                raise RuntimeError('Static cache is full')
            self.max_len = min(limit, max(self.max_len * 2, -(-end // 1024) * 1024))
            self.buckets.append(self.max_len)
        need = next(b for b in self.buckets if b >= end)
        if self.current is None or need > self.current or (start == 0 and need != self.current):
            st = self._switch(need, start)
        else:
            st = self.states[self.current]
        if n <= self.max_graph_tokens:
            st['ids'][n].copy_(torch.tensor([tokens], device=self.device), non_blocking=True)
            st['pos'][n].copy_(torch.arange(start, end, device=self.device), non_blocking=True)
            st['graphs'][n].replay()
            return st['out'][n].clone()
        ids = torch.tensor([tokens], device=self.device)
        pos = torch.arange(start, end, device=self.device)
        return self._run(st['cache'], ids, pos)


class FastBrickDecoder:
    def __init__(self, model, tokenizer, world_dim: int = 20, device: str = 'cuda', use_cuda_graphs: bool = True,
                 max_len: int = 8192):
        self.model = model
        self.runner = None
        if use_cuda_graphs and str(device).startswith('cuda'):
            try:
                self.runner = _GraphRunner(model, max_len)
            except Exception as e:  # e.g. an architecture without static cache support
                logger.warning(f'CUDA graphs unavailable ({type(e).__name__}: {e}); using eager decoding.')
                self.runner = None
        self.tokenizer = tokenizer
        self.world_dim = world_dim
        self.device = device
        self.grammar = BrickGrammar(tokenizer, world_dim)
        head = model.get_output_embeddings()
        self.lm_head_weight = head.weight
        self.lm_head_bias = getattr(head, 'bias', None)
        self.logit_softcap = getattr(model.config, 'final_logit_softcapping', None)
        self.eos_ids = self._end_of_turn_ids()
        self.dims = self.grammar.dims

    def _end_of_turn_ids(self) -> tuple[int, ...]:
        """The token(s) the chat template puts right after the assistant's content."""
        msgs = [{'role': 'user', 'content': 'a'}]
        prefix = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        full = self.tokenizer.apply_chat_template(msgs + [{'role': 'assistant', 'content': '1x1 (0,0,0)\n'}],
                                                  tokenize=True)
        if not isinstance(prefix, list):  # BatchEncoding in newer transformers
            prefix, full = prefix['input_ids'], full['input_ids']
        body = self.grammar.line_tokens(Brick(h=1, w=1, x=0, y=0, z=0))
        rest = full[len(prefix):]
        if rest[:len(body)] != body:
            raise ValueError('Chat template does not tokenize the assistant content as expected')
        eot = rest[len(body):len(body) + 1]
        if not eot:
            eot = [self.tokenizer.eos_token_id]
        return tuple(eot)

    @torch.inference_mode()
    def _forward(self, tokens: list[int], cache):
        """Eager forward; returns the last hidden state (logits are computed only for allowed tokens)."""
        ids = torch.tensor([tokens], device=self.device)
        out = _decoder(self.model)(input_ids=ids, past_key_values=cache, use_cache=True)
        return out.last_hidden_state[0, -1], out.past_key_values

    @torch.inference_mode()
    def _subset_logits(self, hidden: torch.Tensor, token_ids: list[int]) -> torch.Tensor:
        """Logits for a few token ids only: avoids multiplying by the whole (e.g. 128k x 2048) output matrix."""
        ids = torch.tensor(token_ids, device=hidden.device)
        logits = (self.lm_head_weight[ids] @ hidden).float()
        if self.lm_head_bias is not None:
            logits = logits + self.lm_head_bias[ids].float()
        if self.logit_softcap:
            logits = torch.tanh(logits / self.logit_softcap) * self.logit_softcap
        return logits

    def generate(
            self,
            prompt_ids: list[int],
            starting_bricks: BrickStructure,
            max_bricks: int = 2000,
            temperature: float = 0.6,
            banned_first_bricks: set[Brick] | None = None,
            max_brick_rejections: int = 500,
            temperature_increase: float = 0.01,
            max_temperature: float = 2.0,
            generator: torch.Generator | None = None,
            on_brick=None,
    ) -> tuple[BrickStructure, DecodeStats]:
        """
        Continues the structure ``starting_bricks`` (already contained in ``prompt_ids``) until end of turn.

        Each brick is sampled from the model's distribution restricted to the brick grammar. As soon as a sampled
        token leads to a value without any valid (in-bounds, collision-free, not banned) completion, the whole brick
        is rejected and resampled from its start (the cache is cropped back). This is exact rejection sampling from
        p(brick | brick is valid), with invalid bricks detected as early as possible. After ``max_brick_rejections``
        rejections, the brick is sampled with every step masked to feasible values, which always succeeds.

        :param banned_first_bricks: bricks that must not be generated as the first new brick (used after a
            physics-based rollback, so the same unstable brick is not generated again).
        """
        import copy
        bricks = copy.deepcopy(starting_bricks)
        stats = DecodeStats()
        state = dict(cache=None, pending=list(prompt_ids), logits=None, length=0)
        grammar = self.grammar
        EOS = object()
        REJECT = object()
        eos_token = self.eos_ids[0]

        runner = self.runner

        def flush():
            if state['pending']:
                if runner is not None:
                    state['logits'] = runner.forward(state['pending'], state['length'])
                else:
                    state['logits'], state['cache'] = self._forward(state['pending'], state['cache'])
                stats.n_forward += 1
                stats.n_tokens += len(state['pending'])
                state['length'] += len(state['pending'])
                state['pending'] = []
            return state['logits']

        def sample_unit(unit: int, feasible: set, temp: float, force: bool, allow_eos: bool = False):
            """Samples one unit (value + delimiter). Returns the value, EOS, or REJECT."""
            node = grammar.tries[unit].root
            vals = grammar.node_values
            first = True
            while True:
                options = list(node.keys())
                if first and allow_eos:
                    options.append(eos_token)
                if force:
                    options = [t for t in options if t == eos_token and first and allow_eos
                               or (t in node and vals[id(node[t])] & feasible)]
                if len(options) == 1:
                    t = options[0]
                else:
                    hidden = flush()
                    p = torch.softmax(self._subset_logits(hidden, options) / max(temp, 1e-5), dim=-1)
                    if temp <= 0:
                        t = options[int(torch.argmax(p))]
                    else:
                        t = options[int(torch.multinomial(p, 1, generator=generator))]
                    stats.n_sampled += 1
                first = False
                state['pending'].append(t)
                if t == eos_token and t not in node:
                    return EOS
                child = node[t]
                if not (vals[id(child)] & feasible):
                    return REJECT
                if isinstance(child, _Leaf):
                    return child.value
                node = child

        def sample_brick(valid, type_ok, temp, force):
            h = sample_unit(0, {h for h, _ in type_ok}, temp, force, allow_eos=True)
            if h is EOS or h is REJECT:
                return h
            w = sample_unit(1, {w for hh, w in type_ok if hh == h}, temp, force)
            if w is REJECT:
                return w
            v = valid[(h, w)]
            x = sample_unit(2, set(np.nonzero(v.any(axis=(1, 2)))[0].tolist()), temp, force)
            if x is REJECT:
                return x
            y = sample_unit(3, set(np.nonzero(v[x].any(axis=1))[0].tolist()), temp, force)
            if y is REJECT:
                return y
            z = sample_unit(4, set(np.nonzero(v[x, y])[0].tolist()), temp, force)
            if z is REJECT:
                return z
            return Brick(h=h, w=w, x=x, y=y, z=z)

        banned = set(banned_first_bricks or ())
        for brick_num in range(max_bricks):
            valid = valid_placements(bricks.voxel_occupancy, self.dims)
            if brick_num == 0 and banned:
                for b in banned:
                    if (b.h, b.w) in valid and max(b.x, b.y, b.z) < self.world_dim:
                        valid[(b.h, b.w)][b.x, b.y, b.z] = False
            type_ok = {hw for hw, v in valid.items() if v.any()}
            if not type_ok:
                break  # world is full

            # Snapshot at the start of the brick, so a rejected brick can be undone
            flush()
            snap_len, snap_logits = state['length'], state['logits']
            snap_cache = None if runner is not None or _croppable(state['cache']) else copy.deepcopy(state['cache'])
            temp = temperature
            result = None
            for attempt in range(max_brick_rejections + 1):
                result = sample_brick(valid, type_ok, temp, force=attempt == max_brick_rejections)
                if result is not REJECT:
                    break
                stats.n_rejected += 1
                # Undo the rejected brick
                if runner is not None:
                    pass  # static cache: entries beyond snap_len are masked out and overwritten
                elif snap_cache is None:
                    state['cache'].crop(snap_len - state['cache'].get_seq_length())
                else:
                    state['cache'] = copy.deepcopy(snap_cache)
                state['length'], state['logits'], state['pending'] = snap_len, snap_logits, []
                temp = min(max_temperature, temp + temperature_increase)
            if result is EOS:
                break
            bricks.add_brick(result)
            if on_brick is not None:
                on_brick(result)
        return bricks, stats


def _croppable(cache) -> bool:
    """True if the cache supports cheap cropping (standard attention KV caches)."""
    if cache is None or not hasattr(cache, 'crop'):
        return False
    try:
        from transformers.cache_utils import DynamicCache
        return type(cache) is DynamicCache
    except ImportError:
        return False


def _decoder(model):
    """The base transformer (without LM head) of a causal LM."""
    if hasattr(model, 'get_decoder'):
        dec = model.get_decoder()
        if dec is not None:
            return dec
    return model.model


class CompactBrickDecoder:
    """
    Decoder for models trained on the compact brick language (one token per brick, see compact.py).
    Every step is a single forward pass followed by exact sampling from the model's distribution restricted to the
    valid bricks of the current layer, <up> and end-of-turn. No rejection sampling is needed.
    """

    def __init__(self, model, tokenizer, world_dim: int = 20, device: str = 'cuda', use_cuda_graphs: bool = True,
                 max_len: int = 4096):
        from .compact import CompactVocab, end_of_turn_id
        self.model = model
        self.tokenizer = tokenizer
        self.world_dim = world_dim
        self.device = device
        self.vocab = CompactVocab(world_dim).bind(tokenizer)
        self.dims = self.vocab.dims
        self.eot_id = end_of_turn_id(tokenizer)
        self.option_ids = np.concatenate([self.vocab.brick_ids, [self.vocab.up_id, self.eot_id]])
        head = model.get_output_embeddings()
        idx = torch.tensor(self.option_ids, device=head.weight.device)
        self.w_options = head.weight[idx].detach().contiguous()
        bias = getattr(head, 'bias', None)
        self.b_options = bias[idx].detach().float() if bias is not None else None
        self.logit_softcap = getattr(model.config, 'final_logit_softcapping', None)
        # Colour models: a colour token follows every brick. `colors` maps the bricks generated so far to their
        # colour keys (kept across physics rollbacks); with `require_color`, <c_none> is never sampled.
        self.colors = {}
        self.require_color = False
        if self.vocab.colors:
            cidx = torch.tensor(self.vocab.color_ids, device=head.weight.device)
            self.w_colors = head.weight[cidx].detach().contiguous()
            self.b_colors = bias[cidx].detach().float() if bias is not None else None
            from brickwish.data.colors import NONE
            self.none_color_pos = list(self.vocab.color_id_to_key.values()).index(NONE)
        # Classifier-free guidance: with guidance g > 0 every choice uses l_cond + g * (l_cond - l_uncond), where
        # l_uncond comes from the same bricks after an empty caption. This pushes the structure towards what is
        # specific to the caption (a long low car) and away from what the model builds for any prompt (a tall block).
        self.guidance = 0.0
        # Runaway protection: the model sometimes never ends a structure and fills a solid block up to max_bricks
        # (then every physics check takes tens of seconds). Beyond end_bias_start bricks, the end-of-turn logit grows
        # by end_bias_rate per extra brick, so the structure closes soon. 99% of the training structures are < 1000.
        self.end_bias_start = 600
        self.end_bias_rate = 0.05
        self.max_len = max_len
        self.runner = None
        self._runner_uncond = None
        if use_cuda_graphs and str(device).startswith('cuda'):
            try:
                self.runner = _GraphRunner(model, max_len, max_graph_tokens=2)
            except Exception as e:
                logger.warning(f'CUDA graphs unavailable ({type(e).__name__}: {e}); using eager decoding.')

    def uncond_runner(self):
        """A second CUDA-graph runner (own static caches) for the unconditional stream of guided decoding."""
        if self.runner is not None and self._runner_uncond is None:
            self._runner_uncond = _GraphRunner(self.model, self.max_len, max_graph_tokens=2)
        return self._runner_uncond

    def prompt_ids(self, caption: str, starting_bricks: BrickStructure) -> list[int]:
        from .compact import build_prompt_ids
        from brickwish.data.colors import NONE
        colors = [self.colors.get(b, NONE) for b in starting_bricks.bricks] if self.vocab.colors else None
        return build_prompt_ids(self.tokenizer, caption) + self.vocab.encode(starting_bricks, colors)

    def _logits(self, w, b, hidden):
        logits = (w @ hidden).float()
        if b is not None:
            logits = logits + b
        if self.logit_softcap:
            logits = torch.tanh(logits / self.logit_softcap) * self.logit_softcap
        return logits

    def _sample(self, logits, temperature, generator) -> int:
        if temperature <= 0:
            return int(torch.argmax(logits))
        return int(torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1, generator=generator))

    @torch.inference_mode()
    def generate(
            self,
            prompt_ids: list[int],
            starting_bricks: BrickStructure,
            max_bricks: int = 2000,
            temperature: float = 0.6,
            banned_first_bricks: set[Brick] | None = None,
            generator: torch.Generator | None = None,
            on_brick=None,
            uncond_prompt_ids: list[int] | None = None,
            **_,
    ) -> tuple[BrickStructure, DecodeStats]:
        import copy
        bricks = copy.deepcopy(starting_bricks)
        stats = DecodeStats()
        D = self.world_dim
        z = max((b.z for b in bricks.bricks), default=0)
        n_bricks_opt = len(self.vocab.brick_ids)
        banned = set(banned_first_bricks or ())
        decoder = _decoder(self.model)
        g = float(self.guidance) if uncond_prompt_ids is not None else 0.0

        def stream(runner, ids):
            """A decoding stream: forward() runs the pending tokens and returns the last hidden state."""
            st = dict(pending=list(ids), length=0, cache=None)

            def forward():
                if runner is not None:
                    hidden = runner.forward(st['pending'], st['length'])
                else:
                    out = decoder(input_ids=torch.tensor([st['pending']], device=self.device),
                                  past_key_values=st['cache'], use_cache=True)
                    hidden, st['cache'] = out.last_hidden_state[0, -1], out.past_key_values
                stats.n_forward += 1
                stats.n_tokens += len(st['pending'])
                st['length'] += len(st['pending'])
                st['pending'].clear()  # in place: push() appends to this same list
                return hidden
            return forward, st['pending']

        forward_c, pending_c = stream(self.runner, prompt_ids)
        forward_u, pending_u = stream(self.uncond_runner(), uncond_prompt_ids) if g > 0 else (None, None)

        def logits_of(w, b):
            lc = self._logits(w, b, forward_c())
            if g > 0:
                lc = lc + g * (lc - self._logits(w, b, forward_u()))
            return lc

        def push(tok):
            pending_c.append(tok)
            if g > 0:
                pending_u.append(tok)

        for _step in range(max_bricks + D + 1):
            if len(bricks) - len(starting_bricks) >= max_bricks:
                break
            valid = valid_placements(bricks.voxel_occupancy, self.dims)
            for b in banned:
                if b.z == z and (b.h, b.w) in valid:
                    valid[(b.h, b.w)][b.x, b.y, b.z] = False
            mask = np.zeros(len(self.option_ids), dtype=bool)
            mask[:n_bricks_opt] = self.vocab.valid_token_mask(valid, z)
            mask[n_bricks_opt] = z < D - 1  # <up>
            mask[n_bricks_opt + 1] = True  # end of turn

            logits = logits_of(self.w_options, self.b_options)
            extra = len(bricks) - self.end_bias_start
            if extra > 0:
                logits[n_bricks_opt + 1] = logits[n_bricks_opt + 1] + extra * self.end_bias_rate
            logits[torch.from_numpy(~mask).to(logits.device)] = float('-inf')
            k = self._sample(logits, temperature, generator)
            stats.n_sampled += 1
            tok = int(self.option_ids[k])
            if k == n_bricks_opt + 1:  # end of turn
                break
            push(tok)
            if k == n_bricks_opt:
                z += 1
                continue
            h, w, x, y = self.vocab.id_to_brick[tok]
            new_brick = Brick(h=h, w=w, x=x, y=y, z=z)
            bricks.add_brick(new_brick)
            if self.vocab.colors:  # the brick's colour token
                logits = logits_of(self.w_colors, self.b_colors)
                if self.require_color:
                    logits[self.none_color_pos] = float('-inf')
                c = self._sample(logits, temperature, generator)
                ctok = int(self.vocab.color_ids[c])
                self.colors[new_brick] = self.vocab.color_id_to_key[ctok]
                push(ctok)
            if on_brick is not None:
                on_brick(new_brick)
            banned = set()  # bans only apply to the first new brick
        return bricks, stats
