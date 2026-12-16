import copy
import functools
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import torch
from transformers.generation.logits_process import PrefixConstrainedLogitsProcessor, LogitsProcessorList

from brickwish.data import max_brick_dimension, BrickStructure, Brick
from .llm import LLM, get_default_device
from .fast_decoding import FastBrickDecoder, CompactBrickDecoder
from .compact import is_compact_model

logger = logging.getLogger(__name__)


@dataclass
class BrickLMConfig:
    model_name_or_path: str = field(
        default='AvaLovelace/BrickGPT',
        metadata={'help': 'Model checkpoint for weights initialization.'},
    )
    world_dim: int = field(
        default=20,
        kw_only=True,
        metadata={'help': 'The dimension of the box in which the generated brick structure should fit. '
                          'Bricks outside this box are considered out of bounds.'},
    )
    max_bricks: int = field(
        default=2000,
        kw_only=True,
        metadata={'help': 'The maximum number of bricks per generated brick structure.'},
    )
    max_brick_rejections: int = field(
        default=500,
        kw_only=True,
        metadata={'help': 'The maximum number of rejections per generated brick during rejection sampling. '
                          'Set to 0 if you want to disable rejection sampling.'},
    )
    use_logit_masking: bool = field(
        default=True,
        kw_only=True,
        metadata={'help': 'Whether to use logit masking during inference '
                          'to enforce compliance with the brick syntax. '
                          'If False, the brick will be checked for validity after generation.'},
    )
    max_regenerations: int = field(
        default=100,
        kw_only=True,
        metadata={'help': 'The maximum number of times to roll back and regenerate the brick structure '
                          'if it is physically unstable. '
                          'Set to 0 if you want to disable physics-informed rollback.'},
    )
    guidance: float | None = field(
        default=None,
        kw_only=True,
        metadata={'help': 'Compact models only: classifier-free guidance strength. Each choice uses '
                          'l_cond + guidance * (l_cond - l_empty_caption), which favours shapes specific to the '
                          'caption over generic ones (without it, short prompts such as "cat" often give a tall '
                          'block). 0 = off; costs one extra forward pass per token and, because the shapes are '
                          'slimmer, more physics rollbacks. Default (none): automatic, 1.5 for captions of up to '
                          'three words and 0 for longer ones, which describe the shape themselves.'},
    )
    guidance_decay: float = field(
        default=0.5,
        kw_only=True,
        metadata={'help': 'Guidance is multiplied by this after every physics rollback (1 = constant).'},
    )
    num_candidates: int = field(
        default=1,
        kw_only=True,
        metadata={'help': 'Compact models only: build this many structures and keep the one most specific to the '
                          'caption (see BrickLM.specificity). Weak prompts such as a single word often give a '
                          'generic tall block; ranking the candidates by specificity filters those out.'},
    )
    stability_check: Literal['physics', 'connectivity'] = field(
        default='physics',
        kw_only=True,
        metadata={'help': 'How to check if structures are stable during physics-informed rollback: '
                          '"physics" (force/torque equilibrium, see physics_solver) or '
                          '"connectivity" (simpler and less accurate: every brick must be connected to the ground).'},
    )
    physics_solver: Literal['highs', 'gurobi'] = field(
        default='highs',
        kw_only=True,
        metadata={'help': 'LP solver for physics-based stability analysis. "highs" is open source and needs no licence; '
                          '"gurobi" is the original solver and needs a Gurobi licence. Both give the same result.'},
    )
    use_gurobi: bool | None = field(
        default=None,
        kw_only=True,
        metadata={'help': 'Deprecated. True = physics check with Gurobi, False = connectivity check. '
                          'Use stability_check and physics_solver instead.'},
    )
    temperature: float = field(
        default=0.6,
        kw_only=True,
        metadata={'help': 'The temperature to use when sampling from the LLM.'},
    )
    temperature_increase: float = field(
        default=0.01,
        kw_only=True,
        metadata={'help': 'The amount by which to increase the temperature '
                          'after each "already_rejected" brick during rejection sampling.'},
    )
    max_temperature: float = field(
        default=2.0,
        kw_only=True,
        metadata={'help': 'The maximum temperature to increase to during rejection sampling.'},
    )
    top_k: int = field(
        default=20,
        kw_only=True,
        metadata={'help': 'The number of top tokens to sample from the LLM. '
                          'Has no effect if use_logit_masking=True.'},
    )
    top_p: float = field(
        default=1.0,
        kw_only=True,
        metadata={'help': 'The cumulative probability threshold for nucleus sampling. '
                          'Has no effect if use_logit_masking=True.'},
    )
    instruction_format: Literal['brickgpt', 'few_shot', 'zero_shot'] = field(
        default='brickgpt',
        kw_only=True,
        metadata={'help': 'The format of the brick-structure-generating instruction to give to the LLM.'},
    )
    decoder: Literal['fast', 'legacy'] = field(
        default='fast',
        kw_only=True,
        metadata={'help': 'Decoding algorithm. "fast": incremental decoding with collision/bounds-aware masking '
                          '(every brick is valid by construction, no rejection sampling, works with any tokenizer '
                          'and model architecture). "legacy": the original token-by-token rejection sampling.'},
    )
    dtype: Literal['auto', 'bfloat16', 'float16', 'float32'] = field(
        default='auto',
        kw_only=True,
        metadata={'help': 'Model weight precision. "auto" = bfloat16 on CUDA GPUs that support it, else float32.'},
    )
    device: Literal['auto', 'cuda', 'mps', 'xpu', 'cpu'] = field(
        default='auto',
        kw_only=True,
        metadata={'help': 'The device to use for inference. '
                          'If "auto", will be set to "cuda" if available, otherwise "mps" if available, '
                          'otherwise "xpu" (Intel GPU) if available, otherwise "cpu".'},
    )


def get_device() -> str:
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return 'mps'  # Apple Silicon
    else:
        return get_default_device()


class BrickLM:
    def __init__(self, cfg: BrickLMConfig):
        self.world_dim = cfg.world_dim
        self.max_bricks = cfg.max_bricks
        self.max_brick_rejections = cfg.max_brick_rejections
        self.use_logit_masking = cfg.use_logit_masking
        self.max_regenerations = cfg.max_regenerations
        self.num_candidates = cfg.num_candidates
        self.guidance = cfg.guidance  # None = automatic, see effective_guidance()
        self.guidance_decay = cfg.guidance_decay
        self.stability_check = cfg.stability_check
        self.physics_solver = cfg.physics_solver
        if cfg.use_gurobi is not None:  # Backwards compatibility
            self.stability_check = 'physics' if cfg.use_gurobi else 'connectivity'
            self.physics_solver = 'gurobi' if cfg.use_gurobi else self.physics_solver
        self.temperature = cfg.temperature
        self.temperature_increase = cfg.temperature_increase
        self.max_temperature = cfg.max_temperature
        self.top_k = cfg.top_k
        self.top_p = cfg.top_p
        self.device = get_device() if cfg.device == 'auto' else cfg.device

        instruction_fns = {
            'brickgpt': create_instruction,
            'few_shot': create_instruction_few_shot,
            'zero_shot': create_instruction_zero_shot,
        }
        self.instruction_fn = instruction_fns[cfg.instruction_format]

        self.decoder = cfg.decoder
        self.llm = LLM(cfg.model_name_or_path, self.device, cfg.dtype)
        self.fast_decoder = None
        self.compact = is_compact_model(cfg.model_name_or_path)
        if self.compact:  # one-token-per-brick model: always uses its own exact decoder
            self.fast_decoder = CompactBrickDecoder(self.llm.model, self.llm.tokenizer, self.world_dim, self.device)
        elif self.decoder == 'fast':
            self.fast_decoder = FastBrickDecoder(self.llm.model, self.llm.tokenizer, self.world_dim, self.device)
        self.color_model = bool(self.compact and self.fast_decoder.vocab.colors)
        self.last_decode_stats = []

    def __call__(self, caption: str, callback=None) -> dict:
        """
        Generates a brick structure for the caption.
        :param callback: optional ``callback(event, data)`` for live progress: ('brick', Brick) whenever a brick is
            added, ('rollback', n_kept_bricks) after a physics-based rollback, ('candidate', (k, n)) before the
            k-th of n candidates (only when num_candidates > 1), ('done', None) at the end.
        """
        self._callback = callback
        n = max(1, int(self.num_candidates)) if self.compact else 1
        best = None
        for k in range(n):
            if n > 1:
                self._emit('candidate', (k, n))
            out = self._generate_once(caption)
            if n > 1:  # a stable candidate beats an unstable one, then the more specific one wins
                out['specificity'] = self.specificity(caption, out['bricks'], out.get('colors'))
                out['rank'] = (bool(self.max_regenerations == 0 or self._is_stable(out['bricks'])), out['specificity'])
                if best is None or out['rank'] > best['rank']:
                    best = out
            else:
                best = out
        best['n_candidates'] = n
        self._emit('done', None)
        return best

    AUTO_GUIDANCE = 1.5
    AUTO_GUIDANCE_WORDS = 3

    def effective_guidance(self, caption: str) -> float:
        """The guidance strength for this caption (resolves the automatic setting)."""
        if not self.compact:
            return 0.0
        if self.guidance is not None:
            return float(self.guidance)
        words = [w for w in caption.split() if any(c.isalnum() for c in w)]
        return self.AUTO_GUIDANCE if len(words) <= self.AUTO_GUIDANCE_WORDS else 0.0

    @torch.no_grad()
    def specificity(self, caption: str, bricks: BrickStructure, colors: list[str] | None = None) -> float:
        """
        How much more likely the structure is with this caption than with an empty one, per token (pointwise mutual
        information, in nats). A generic shape that the model would build for any prompt scores near 0; a shape that
        only fits this caption scores high. Compact models only.
        """
        from .compact import build_prompt_ids
        dec, model = self.fast_decoder, self.llm.model
        seq = dec.vocab.encode(bricks, colors) + [dec.eot_id]
        target = torch.tensor(seq, device=model.device)
        head, body = model.get_output_embeddings(), model.get_decoder()

        def mean_logp(prompt_ids):
            ids = torch.tensor([prompt_ids + seq], device=model.device)
            hidden = body(input_ids=ids).last_hidden_state[0, len(prompt_ids) - 1:-1]
            total = 0.0
            for i in range(0, len(seq), 512):  # chunks: full-vocabulary logits for thousands of tokens are large
                lp = torch.log_softmax(head(hidden[i:i + 512]).float(), -1)
                total += lp.gather(1, target[i:i + 512, None]).sum().item()
            return total / len(seq)

        tok = self.llm.tokenizer
        return mean_logp(build_prompt_ids(tok, caption)) - mean_logp(build_prompt_ids(tok, ''))

    def _generate_once(self, caption: str) -> dict:
        """One structure for the caption, with physics-informed rollback."""
        bricks = None
        if self.color_model:
            from brickwish.data.colors import prompt_colors
            self.fast_decoder.colors = {}
            # A prompt that names colours gets real colours only; otherwise <c_none> (plain bricks) is allowed.
            self.fast_decoder.require_color = bool(prompt_colors(caption))
        starting_bricks = BrickStructure([], world_dim=self.world_dim)
        rejection_reasons = Counter()
        regeneration_num = None
        self.last_decode_stats = []
        banned = {}  # prefix length -> bricks that were unstable right after that prefix

        # Generate brick structure. If it is unstable, remove all bricks after the first unstable brick and regenerate.
        for regeneration_num in range(self.max_regenerations + 1):
            # The first pass sets the shape; after a rollback only the unstable top is rebuilt, so guidance (which
            # favours thin, characteristic parts) is halved each time to let the structure settle quickly.
            self._guidance_now = self.effective_guidance(caption) * self.guidance_decay ** regeneration_num
            bricks, this_rejection_reasons = self._generate_structure(
                caption, starting_bricks=starting_bricks, banned_first_bricks=banned.get(len(starting_bricks)))
            rejection_reasons.update(this_rejection_reasons)
            if self.max_regenerations == 0 or self._is_stable(bricks):
                break
            if regeneration_num == self.max_regenerations:
                logger.warning(f'Failed to generate a stable structure after {regeneration_num + 1} attempts.\n')
                break
            starting_bricks = self._remove_all_bricks_after_first_unstable_brick(bricks)
            self._emit('rollback', len(starting_bricks))
            if len(starting_bricks) < len(bricks):
                banned.setdefault(len(starting_bricks), set()).add(bricks.bricks[len(starting_bricks)])

        out = {
            'bricks': bricks,
            'rejection_reasons': rejection_reasons,
            'n_regenerations': regeneration_num,
        }
        if self.color_model:
            from brickwish.data.colors import NONE
            out['colors'] = [self.fast_decoder.colors.get(b, NONE) for b in bricks.bricks]
        return out

    def brick_color(self, brick) -> str | None:
        """Colour key of a brick generated in the current/last call (colour models only)."""
        return self.fast_decoder.colors.get(brick) if self.color_model else None

    def _emit(self, event: str, data) -> None:
        cb = getattr(self, '_callback', None)
        if cb is not None:
            cb(event, data)

    def _generate_structure(
            self,
            caption: str,
            starting_bricks: BrickStructure = BrickStructure([]),
            banned_first_bricks: set | None = None,
    ) -> (BrickStructure, Counter):
        """
        Generates a brick structure based on the given caption, starting with a partial brick structure.
        :param caption: A caption for the brick structure to be generated.
        :param starting_bricks: A partial brick structure to which the generated bricks will be added.
        :return: A tuple containing the generated brick structure and a brick rejection reasons.
        """
        if self.fast_decoder is not None:
            return self._generate_structure_fast(caption, starting_bricks, banned_first_bricks)
        starting_bricks = copy.deepcopy(starting_bricks)

        # Construct prompt
        starting_bricks_txt = starting_bricks.to_txt()
        messages = [
            {'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': self.instruction_fn(caption)},
        ]
        if starting_bricks_txt:  # Continue generation from a partial structure
            messages.append({'role': 'assistant', 'content': starting_bricks_txt})
            prompt = self.llm.tokenizer.apply_chat_template(messages, continue_final_message=True, return_tensors='pt',
                                                             return_dict=False)
        else:
            prompt = self.llm.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors='pt',
                                                             return_dict=False)

        # Generate bricks with rejection sampling
        rejection_reasons = Counter()
        for brick_num in range(self.max_bricks):
            brick, rejection_reasons_brick = self.generate_brick_with_rejection_sampling(
                prompt if brick_num == 0 else None, bricks=starting_bricks
            )
            if not brick:  # EOS token was generated
                break
            rejection_reasons.update(rejection_reasons_brick)
            starting_bricks.add_brick(Brick.from_txt(brick))
            self._emit('brick', starting_bricks.bricks[-1])

        return starting_bricks, rejection_reasons

    def build_prompt_ids(self, caption: str, starting_bricks: BrickStructure) -> list[int]:
        messages = [
            {'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': self.instruction_fn(caption)},
        ]
        ids = self.llm.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        if not isinstance(ids, list):
            ids = ids['input_ids']
        return list(ids) + self.fast_decoder.grammar.structure_tokens(starting_bricks)

    def _generate_structure_fast(self, caption, starting_bricks, banned_first_bricks=None):
        uncond_ids = None
        if self.compact:
            prompt_ids = self.fast_decoder.prompt_ids(caption, starting_bricks)
            g = getattr(self, '_guidance_now', None)
            if g is None:
                g = self.effective_guidance(caption)
            if g > 0.05:
                self.fast_decoder.guidance = g
                uncond_ids = self.fast_decoder.prompt_ids('', starting_bricks)
        else:
            prompt_ids = self.build_prompt_ids(caption, starting_bricks)
        bricks, stats = self.fast_decoder.generate(
            prompt_ids, starting_bricks, max_bricks=self.max_bricks - len(starting_bricks),
            temperature=self.temperature, banned_first_bricks=banned_first_bricks,
            max_brick_rejections=self.max_brick_rejections, temperature_increase=self.temperature_increase,
            max_temperature=self.max_temperature, on_brick=lambda b: self._emit('brick', b),
            **({'uncond_prompt_ids': uncond_ids} if uncond_ids is not None else {}))
        self.last_decode_stats.append(stats)
        return bricks, Counter({'rejected': stats.n_rejected} if stats.n_rejected else {})

    def generate_brick_with_rejection_sampling(
            self,
            prompt: str | None = None,
            bricks: BrickStructure = BrickStructure([]),
    ) -> (str, Counter):
        """
        Generates a brick to add to the brick structure, using rejection sampling to ensure the brick is valid.
        """
        rejection_reasons = Counter()
        rejected_bricks = set()

        brick = ''
        temperature = self.temperature
        for generation_num in range(self.max_brick_rejections + 1):
            self.llm.save_state()
            brick = self.generate_brick(prompt, temperature=temperature)
            if not brick:  # EOS token was generated
                break
            if self.max_brick_rejections == 0:
                break

            # Check if the generated brick is valid
            add_brick_result = self._try_adding_brick(brick, bricks, rejected_bricks)
            if add_brick_result == 'success':
                break
            if generation_num == self.max_brick_rejections:
                logger.warning(f'Failed to generate a valid brick after {generation_num + 1} attempts.\n'
                               f'Last generated brick: {brick}\n'
                               f'Reasons for rejection: {rejection_reasons}\n'
                               f'Brick structure: {bricks.to_txt()}\n')
                break

            # Reset if brick is invalid
            self.llm.rollback_to_saved_state()
            rejection_reasons.update([add_brick_result])
            rejected_bricks.add(brick)

            if add_brick_result == 'already_rejected':  # Increase temperature if brick has already been generated and rejected
                temperature = min(self.max_temperature, temperature + self.temperature_increase)

        return brick, rejection_reasons

    @staticmethod
    def _try_adding_brick(brick_str: str, bricks: BrickStructure, rejected_bricks: set[str]) -> str:
        """
        Tries to add the brick, represented by a string, to the given brick structure.
        Returns the result: 'success' if the add was successful, and the failure reason otherwise.
        """
        if brick_str in rejected_bricks:
            return 'already_rejected'

        try:
            brick = Brick.from_txt(brick_str)
        except ValueError:  # Brick is badly formatted
            return 'ill_formatted'
        try:
            _ = brick.brick_id
        except ValueError:  # Brick ID is not in library
            return 'not_in_library'

        if not bricks.brick_in_bounds(brick):
            return 'out_of_bounds'
        if bricks.brick_collides(brick):
            return 'collision'
        return 'success'

    def generate_brick(self, prompt: str | None = None, temperature: float | None = None) -> str:
        if temperature is None:
            temperature = self.temperature
        if self.use_logit_masking:
            return self._generate_brick_with_logit_masking(prompt, temperature)
        else:
            return self._generate_brick_no_logit_masking(prompt, temperature)

    def _generate_brick_no_logit_masking(
            self,
            prompt: str | None = None,
            temperature: float | None = None,
    ) -> str:
        """
        Generates a brick in txt format without logit masking.
        :param prompt: The prompt to be given to the LLM preceding brick generation.
        :return: A brick in txt format, or the empty string if generation is finished.
        """
        if temperature is None:
            temperature = self.temperature

        result_ids = self.llm(
            prompt,
            return_as_ids=True,
            max_new_tokens=10,
            temperature=temperature,
            top_k=self.top_k,
            top_p=self.top_p,
        )
        return self.llm.tokenizer.decode(result_ids, skip_special_tokens=True)

    def _generate_brick_with_logit_masking(
            self,
            prompt: str | None = None,
            temperature: float | None = None,
    ) -> str:
        """
        Generates a brick in txt format, using logit masking to enforce compliance with the brick syntax.
        WARNING: Assumes each number in the brick dimensions and positions is represented by 1 token.
        :param prompt: The prompt to be given to the LLM preceding brick generation.
        :return: A brick in txt format, or the empty string if generation is finished.
        """
        if temperature is None:
            temperature = self.temperature

        allowed_dims = tuple(str(i) for i in range(1, max_brick_dimension + 1))
        allowed_posns = tuple(str(i) for i in range(self.world_dim))

        # Generate tokens one by one to fit the format "hxw (x,y,z)\n"
        result_ids = []
        for allowed_strs in [
            allowed_dims + (self.llm.tokenizer.eos_token,), ('x',), allowed_dims,
            (' (',), allowed_posns, (',',), allowed_posns, (',',), allowed_posns, (')\n',),
        ]:
            next_token_id = self.llm(
                prompt,
                return_as_ids=True,
                max_new_tokens=1,
                temperature=temperature,
                top_k=None,
                top_p=None,
                logits_processor=self._build_allow_tokens_logits_processor(allowed_strs)
            )[0]
            result_ids.append(next_token_id)

            if next_token_id == self.llm.tokenizer.eos_token_id:  # Generation is finished
                break
            if prompt is not None:
                prompt = None  # Only use prompt on first iteration; continue generation thereafter

        return self.llm.tokenizer.decode(result_ids, skip_special_tokens=True)

    @functools.cache
    def _build_allow_tokens_logits_processor(self, allowed_strs: tuple[str]) -> LogitsProcessorList:
        """
        Builds a logits processor that constrains the next token to be one of the allowed strings.
        """
        return LogitsProcessorList(
            [PrefixConstrainedLogitsProcessor(self._build_allowed_token_ids_fn(allowed_strs), num_beams=1)]
        )

    @functools.cache
    def _build_allowed_token_ids_fn(self, allowed_strs: tuple[str]) -> Callable[[int, torch.Tensor], list[int]]:
        """
        Builds a function that returns a set of allowed token IDs, to be used by PrefixConstrainedLogitsProcessor.
        """
        allowed_tokens = [self.llm.tokenizer.tokenize(s) for s in allowed_strs]
        if not all(len(tokens) == 1 for tokens in allowed_tokens):
            raise ValueError('Each allowed string must tokenize to exactly 1 token')
        allowed_ids = self.llm.tokenizer.convert_tokens_to_ids(tokens[0] for tokens in allowed_tokens)

        def allowed_token_ids_fn(_: int, __: torch.Tensor) -> list[int]:
            return allowed_ids

        return allowed_token_ids_fn

    def _is_stable(self, bricks: BrickStructure) -> bool:
        if self.stability_check == 'physics':
            return bricks.is_stable(self.physics_solver)
        return bricks.is_connected()

    def _stability_scores(self, bricks: BrickStructure) -> np.ndarray:
        if self.stability_check == 'physics':
            return bricks.stability_scores(self.physics_solver)
        return bricks.connectivity_scores()

    def _remove_all_bricks_after_first_unstable_brick(self, bricks: BrickStructure) -> BrickStructure:
        """
        Removes all bricks starting from the first unstable brick. Repeats this process until the strucure is stable.
        """
        while True:
            if self._is_stable(bricks):
                return bricks
            scores = self._stability_scores(bricks)
            first_unstable_brick_idx = next((i for i, brick in enumerate(bricks.bricks)
                                             if np.any(scores[brick.slice] >= 1)), -1)
            bricks = BrickStructure(bricks.bricks[:first_unstable_brick_idx])


def create_instruction(caption: str) -> str:
    instruction = ('Create a LEGO model of the input. Format your response as a list of bricks: '
                   '<brick dimensions> <brick position>, where the brick position is (x,y,z).\n'
                   'Allowed brick dimensions are 2x4, 4x2, 2x6, 6x2, 1x2, 2x1, 1x4, 4x1, 1x6, 6x1, 1x8, 8x1, 1x1, 2x2.\n'
                   'All bricks are 1 unit tall.\n\n'
                   '### Input:\n'
                   f'{caption}')
    return instruction


def create_instruction_zero_shot(caption: str) -> str:
    zero_shot_instructions = (
        'Each line of your output should be a LEGO brick in the format `<brick dimensions> <brick position>`. For example:\n'
        '2x4 (2,1,0)\n'
        'DO NOT output any other text. Only output LEGO bricks. The first brick should have a z-coordinate of 0.'
    )
    return '\n\n'.join([create_instruction(caption), zero_shot_instructions])


_few_shot_examples_filename = Path(__file__).parent / 'few_shot_examples.json'
with open(_few_shot_examples_filename) as f:
    _few_shot_examples = json.load(f)


def create_instruction_few_shot(caption: str) -> str:
    example_prompt = 'Here are some example LEGO models:'
    example_instructions = '\n\n'.join(_create_example_instruction(x) for x in _few_shot_examples)
    few_shot_instructions = (
        'Do NOT copy the examples, but create your own LEGO model for the following input.\n\n'
        '### Input:\n'
        f'{caption}\n\n'
        '### Output:\n'
    )
    return '\n\n'.join([create_instruction_zero_shot(caption), example_prompt,
                        example_instructions, few_shot_instructions])


def _create_example_instruction(x: dict) -> str:
    return f'### Input:\n{x["caption"]}\n\n### Output:\n{x["bricks"]}'
