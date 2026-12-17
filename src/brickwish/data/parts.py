"""
The official parts a model may consist of (parts.json, made by tools/make_part_catalog.py) and what is special about their
shapes. Nothing else may be used: every part exists, and exists in the colour it is used in.

A brick has a height `t` in plates (brick 3, plate 1) and a shape, None for an ordinary brick or plate, or:

- 'round': round brick 1x1
- 'slope+x': 45 degree slope, 2 studs deep, going down towards +x; 'slope33+x' is 3 studs deep, 'slope65+x' two bricks high
- 'inv+x': inverted slope, cut away at the bottom on the side of +x
- 'ridge+x': roof ridge going down towards both +x and -x
- 'corner+x': outer corner of a roof going down towards +x and +y; '+y': +y and -x; '-x': -x and -y; '-y': -y and +x
- 'pin+x': 2x2 brick that carries a wheel, see brickwish.wheels
- 'window+x': window frame with its glass; the outside is at +x
"""
import functools
import json
from pathlib import Path

import numpy as np

from .colors import KEYS, NONE, color_distance

PARTS = json.loads((Path(__file__).parent / 'parts.json').read_text(encoding='utf-8'))
DIRECTIONS = {'+x': (1, 0), '+y': (0, 1), '-x': (-1, 0), '-y': (0, -1)}  # in the order of a quarter turn each
PLATE, BRICK = 1, 3  # heights in plates
GLASS_COLOR = 'trans_light_blue'

_by_size = {}
for _p in PARTS:
    _by_size.setdefault((_p['kind'], _p['h'], _p['w'], _p['t']), []).append(_p)


def kind_of(shape: str | None, t: int = BRICK) -> str:
    """The part's `kind` in the catalogue."""
    if shape is None:
        return 'plate' if t == PLATE else 'brick'
    return shape if shape == 'round' else shape[:-2]


def find_part(kind: str, h: int, w: int, t: int, color: str | None = None) -> dict | None:
    """The part of this kind and size that exists in the colour. h is measured along the direction of the shape; for a brick
    or plate the order does not matter. None: there is no such part. Without a colour: the usual one of that size."""
    if kind in ('brick', 'plate'):
        h, w = min(h, w), max(h, w)
    return next((p for p in _by_size.get((kind, h, w, t), ())
                 if color is None or color == NONE or color in p['colors']), None)


def part_of(brick, color: str | None = None) -> dict | None:
    """The catalogue entry of a Brick of a structure in plates."""
    h, w = brick.h, brick.w
    if brick.shape and brick.shape[-1] == 'y':
        h, w = w, h
    return find_part(kind_of(brick.shape, brick.t), h, w, brick.t, color)


@functools.cache
def existing_color(color: str, kind: str, h: int, w: int, t: int) -> str:
    """The colour itself if the part was made in it, else the most similar one in which it was."""
    if color not in KEYS or find_part(kind, h, w, t, color):
        return color
    distance = color_distance(KEYS.index(color))
    return min((k for k in KEYS if find_part(kind, h, w, t, k)), key=lambda k: distance[KEYS.index(k)])


@functools.cache
def sizes(kind: str, color: str | None = None) -> list[tuple[int, int, int]]:
    """(h, w, t) of the parts of a kind that exist in a colour, largest first."""
    found = {(p['h'], p['w'], p['t']) for p in PARTS if p['kind'] == kind and (color in (None, NONE) or color in p['colors'])}
    return sorted(found, key=lambda s: (-s[0] * s[1] * s[2], s))


@functools.cache
def footprints(kind: str, color: str | None = None) -> list[tuple[int, int]]:
    """Like `sizes`, for bricks or plates, in both orientations: (h, w)."""
    return sorted({s for h, w, _ in sizes(kind, color) for s in ((h, w), (w, h))}, key=lambda s: (-s[0] * s[1], s))


@functools.cache
def masks(h: int, w: int, shape: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Which cells of the h x w footprint have a stud on top, and which can be pushed onto a stud below."""
    studs, tubes = np.ones((h, w), bool), np.ones((h, w), bool)
    kind = kind_of(shape)
    if kind in ('slope', 'slope33', 'slope65', 'inv'):
        dx, dy = DIRECTIONS[shape[-2:]]
        along = np.arange(h)[:, None] * dx + np.arange(w)[None] * dy
        (tubes if kind == 'inv' else studs)[:] = np.broadcast_to(along == along.min(), (h, w))
    elif kind == 'ridge':
        studs[:] = False
    elif kind == 'corner':
        quarter = list(DIRECTIONS).index(shape[-2:])
        studs[:] = np.rot90(np.array([[True, False], [False, False]]), quarter)
    return studs, tubes


def center_of_mass(h: int, w: int, shape: str | None) -> tuple[float, float]:
    """Offset from the middle of the footprint, in studs."""
    kind = kind_of(shape)
    if kind not in ('slope', 'slope33', 'slope65', 'inv'):
        return 0.0, 0.0
    dx, dy = DIRECTIONS[shape[-2:]]
    back = 0.35 if kind == 'slope33' else 0.2
    return -dx * back, -dy * back
