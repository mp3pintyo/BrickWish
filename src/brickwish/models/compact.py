"""
Compact brick language: one token per brick.

A structure is written layer by layer (bottom-up), exactly like the StableText2Brick data:
    <b{h}x{w}_{x}_{y}> ... <up> <b..> ... <up> ... <end of turn>
* ``<b{h}x{w}_{x}_{y}>``: a brick of footprint h x w (h along x, w along y) with its corner at (x, y) in the current
  layer. Only in-bounds combinations exist as tokens.
* ``<up>``: move to the next layer (z + 1). Generation starts at z = 0.
* Colour models only: every brick token is followed by a colour token ``<c_{colour}>`` (the LEGO palette in
  brickwish/data/colors.py, or ``<c_none>`` for bricks of unknown colour, as in the original data).

Compared to the text format ``hxw (x,y,z)\\n`` (10 tokens per brick with the Llama tokenizer, 13 with Qwen), this
uses ~1 token per brick, so training and inference are several times cheaper. More importantly, every brick is a
single sampling step: sampling from the model's distribution renormalised over the valid (in-bounds,
collision-free) bricks of the current layer is *exactly* p(brick | brick is valid), with no rejection sampling.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from brickwish.data import Brick, BrickStructure
from brickwish.data.colors import MODEL_KEYS, NAME_EN, NONE, model_key

FORMAT_FILE = 'brick_format.json'
FORMAT_NAME = 'compact-v1'
UP_TOKEN = '<up>'
COLOR_KEYS = MODEL_KEYS + [NONE]


def color_token(key: str) -> str:
    return f'<c_{key}>'


def library_dimensions() -> list[tuple[int, int]]:
    from brickwish.data import brick_library
    dims = set()
    for props in brick_library.values():
        dims.add((props['height'], props['width']))
        dims.add((props['width'], props['height']))
    return sorted(dims)


def brick_token(h: int, w: int, x: int, y: int) -> str:
    return f'<b{h}x{w}_{x}_{y}>'


@dataclass
class CompactVocab:
    world_dim: int = 20
    colors: bool = False

    def __post_init__(self):
        self.dims = library_dimensions()
        self.tokens = []  # brick tokens, in a fixed order
        self.token_to_brick = {}  # token string -> (h, w, x, y)
        D = self.world_dim
        for h, w in self.dims:
            for x in range(D - h + 1):
                for y in range(D - w + 1):
                    t = brick_token(h, w, x, y)
                    self.tokens.append(t)
                    self.token_to_brick[t] = (h, w, x, y)
        self._set_tokens()

    def _set_tokens(self):
        self.color_tokens = [color_token(k) for k in COLOR_KEYS] if self.colors else []
        self.all_tokens = self.tokens + [UP_TOKEN] + self.color_tokens

    # ---- id mapping (needs a tokenizer that contains the tokens) ----
    def bind(self, tokenizer):
        if not self.colors and _has_token(tokenizer, color_token(NONE)):
            self.colors = True  # a colour model
            self._set_tokens()
        ids = tokenizer.convert_tokens_to_ids(self.all_tokens)
        if any(i is None or i == tokenizer.unk_token_id for i in ids):
            raise ValueError('Tokenizer does not contain the compact brick tokens')
        nb = len(self.tokens)
        self.brick_ids = np.asarray(ids[:nb], dtype=np.int64)
        self.up_id = int(ids[nb])
        self.color_ids = np.asarray(ids[nb + 1:], dtype=np.int64)
        self.color_id_to_key = {int(i): k for i, k in zip(self.color_ids, COLOR_KEYS)} if self.colors else {}
        self.color_key_to_id = {k: i for i, k in self.color_id_to_key.items()}
        self.id_to_brick = {int(i): self.token_to_brick[t] for i, t in zip(ids[:nb], self.tokens)}
        # For masking: for each footprint, an index array [x, y] -> position in self.brick_ids (or -1)
        D = self.world_dim
        self.index = {hw: -np.ones((D, D), dtype=np.int64) for hw in self.dims}
        for k, t in enumerate(self.tokens):
            h, w, x, y = self.token_to_brick[t]
            self.index[(h, w)][x, y] = k
        return self

    def encode(self, bricks: BrickStructure, colors=None) -> list[int]:
        """Token ids for a (z-sorted) structure, without end-of-turn. `colors`: colour keys aligned with
        bricks.bricks (colour models only; missing -> none)."""
        out, z = [], 0
        for i, b in enumerate(bricks.bricks):
            if b.z < z:
                raise ValueError('Compact format requires bricks sorted by z (bottom-up)')
            while z < b.z:
                out.append(self.up_id)
                z += 1
            out.append(int(self.brick_ids[self.index[(b.h, b.w)][b.x, b.y]]))
            if self.colors:
                c = model_key(colors[i]) if colors is not None and i < len(colors) else NONE
                out.append(self.color_key_to_id.get(c, self.color_key_to_id[NONE]))
        return out

    def valid_token_mask(self, valid: dict[tuple[int, int], np.ndarray], z: int) -> np.ndarray:
        """Boolean mask over self.brick_ids: brick tokens that are valid in layer z."""
        mask = np.zeros(len(self.tokens), dtype=bool)
        for hw, v in valid.items():
            idx = self.index[hw]
            sel = (idx >= 0) & v[:, :, z]
            mask[idx[sel]] = True
        return mask


def _has_token(tokenizer, tok: str) -> bool:
    try:
        i = tokenizer.convert_tokens_to_ids([tok])[0]
    except (KeyError, IndexError):
        return False
    return i is not None and i != tokenizer.unk_token_id


def add_compact_tokens(tokenizer, model, vocab: CompactVocab | None = None) -> CompactVocab:
    """
    Adds the compact brick tokens (those the tokenizer does not have yet, e.g. only the colour tokens when
    continuing from a brick model) to a tokenizer and model. New embeddings are initialised compositionally: the mean
    of the base model's embeddings of the token's text form ("2x4 (15,17" for <b2x4_15_17>, "\\n" for <up>,
    " brown" for <c_brown>), so training starts from a meaningful point.
    """
    vocab = vocab or CompactVocab()
    text_of = {t: f'{h}x{w} ({x},{y}' for t, (h, w, x, y) in vocab.token_to_brick.items()}
    text_of[UP_TOKEN] = '\n'
    for k in COLOR_KEYS:
        text_of[color_token(k)] = ' ' + (NAME_EN.get(k) or 'plain')
    missing = [t for t in vocab.all_tokens if not _has_token(tokenizer, t)]
    text_ids = [tokenizer.encode(text_of[t], add_special_tokens=False) for t in missing]
    tokenizer.add_tokens(missing, special_tokens=True)
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    with torch.no_grad():
        emb_in = model.get_input_embeddings().weight
        new_ids = tokenizer.convert_tokens_to_ids(missing)
        for nid, tids in zip(new_ids, text_ids):
            emb_in[nid] = emb_in[torch.tensor(tids)].mean(0)
        out = model.get_output_embeddings()
        if out is not None and out.weight.data_ptr() != emb_in.data_ptr():
            for nid, tids in zip(new_ids, text_ids):
                out.weight[nid] = out.weight[torch.tensor(tids)].mean(0)
    return vocab.bind(tokenizer)


def build_prompt_ids(tokenizer, caption: str) -> list[int]:
    """The prompt: the caption as the user's message, then the start of the assistant's turn."""
    msgs = [{'role': 'user', 'content': caption}]
    kwargs = {}
    if 'enable_thinking' in (tokenizer.chat_template or ''):
        kwargs['enable_thinking'] = False
    ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kwargs)
    if not isinstance(ids, list):
        ids = ids['input_ids']
    return list(ids)


def end_of_turn_id(tokenizer) -> int:
    """The token the chat template puts right after the assistant's content."""
    msgs = [{'role': 'user', 'content': 'a'}]
    kwargs = {}
    if 'enable_thinking' in (tokenizer.chat_template or ''):
        kwargs['enable_thinking'] = False
    prefix = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kwargs)
    full = tokenizer.apply_chat_template(msgs + [{'role': 'assistant', 'content': 'b'}], tokenize=True, **kwargs)
    if not isinstance(prefix, list):
        prefix, full = prefix['input_ids'], full['input_ids']
    # Find content 'b' after the common prefix, return the following token
    b_ids = tokenizer.encode('b', add_special_tokens=False)
    for i in range(len(full) - len(b_ids)):
        if full[i:i + len(b_ids)] == b_ids and i >= len(prefix) - 8:
            return int(full[i + len(b_ids)])
    return int(tokenizer.eos_token_id)


def is_compact_model(path: str) -> bool:
    try:
        p = Path(path) / FORMAT_FILE
        if p.exists():
            return json.loads(p.read_text())['format'] == FORMAT_NAME
        from huggingface_hub import hf_hub_download
        f = hf_hub_download(path, FORMAT_FILE)
        return json.loads(Path(f).read_text())['format'] == FORMAT_NAME
    except Exception:
        return False


def save_format_file(path: str, vocab: CompactVocab, eot_id: int, languages: list[str] = ('en',)):
    Path(path, FORMAT_FILE).write_text(json.dumps({'format': FORMAT_NAME, 'world_dim': vocab.world_dim,
                                                   'up_token': UP_TOKEN, 'end_of_turn_id': eot_id,
                                                   'languages': list(languages),
                                                   'colors': COLOR_KEYS if vocab.colors else []}, indent=1))


def model_languages(path: str) -> list[str]:
    """Caption languages a model was trained on (from its brick_format.json; ['en'] if unknown)."""
    try:
        p = Path(path) / FORMAT_FILE
        if p.exists():
            return json.loads(p.read_text()).get('languages', ['en'])
    except Exception:
        pass
    return ['en']
