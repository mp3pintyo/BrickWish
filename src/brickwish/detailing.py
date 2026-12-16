"""
Detailing pass: shows a finished, stable brick structure with slopes and round bricks where they fit.

The model generates rectangular bricks only. This pass replaces some of them with LEGO parts of the same footprint
and height, so the structure the physics check accepted stays exactly as stable:

- **Round brick 1x1** (3062b): a 1x1 brick in a free-standing column of 1x1 bricks (legs, trunks, posts). It
  connects exactly like a 1x1 brick (one stud on top, one below).
- **Slope 45** (3040b 2x1, 3039 2x2, 3037 2x4): a brick on a staircase edge. Its lower row has nothing on top and
  nothing in front of it, and at least one cell of the upper row carries a brick. The slope keeps the studs of the upper
  row only, and no brick sits on the lower row, so no connection is lost.
- **Inverted slope 45** (3665 2x1, 3660 2x2): the same from below. The cut-away row has nothing under it and nothing in
  front of it, and the full row rests on a brick. The underside of the cut-away row is free, so again no connection
  is lost.

Shapes are given per brick as strings: None (plain brick), 'round', 'slope+x', 'slope-x', 'slope+y', 'slope-y',
'inv+x', ... The direction is where the slope goes down (from the full row to the cut-away row), in brick
coordinates (x along h, y along w). The 2x2 bricks that carry the wheels of a vehicle are 'pin+x', 'pin-x', ...: the pin
points that way. They are not chosen here but by brickwish.wheels.
"""
import numpy as np

from brickwish.data import Brick, BrickStructure

SLOPE_PART = {1: '3040b.dat', 2: '3039.dat', 4: '3037.dat'}
INV_PART = {1: '3665.dat', 2: '3660.dat'}
ROUND_PART = '3062b.dat'
PIN_PART = '6232.dat'

# LDraw rotation for a slope part going down towards each direction. The parts are modelled with the 2-long axis
# along LDraw Z, the full row centred on the origin and the cut-away row at -Z; our x is LDraw X, our y is LDraw Z.
_ROT = {'-y': '1 0 0 0 1 0 0 0 1', '+y': '-1 0 0 0 1 0 0 0 -1',
        '-x': '0 0 1 0 1 0 -1 0 0', '+x': '0 0 -1 0 1 0 1 0 0'}
# the brick with pin has its origin in the middle and the pin along +X
_ROT_PIN = {'+x': '1 0 0 0 1 0 0 0 1', '-x': '-1 0 0 0 1 0 0 0 -1',
            '+y': '0 0 -1 0 1 0 1 0 0', '-y': '0 0 1 0 1 0 -1 0 0'}

NAME_HU = {'round': 'henger', 'slope': 'ferde', 'inv': 'fordított ferde'}


def _owner(structure: BrickStructure) -> np.ndarray:
    d = structure.world_dim
    own = -np.ones((d, d, d), dtype=np.int64)
    for i, b in enumerate(structure.bricks):
        own[b.x:b.x + b.h, b.y:b.y + b.w, b.z] = i
    return own


def _rows(b: Brick, axis: str, sign: int) -> tuple[list, list, tuple]:
    """Cells of the cut-away ('low') row and the full ('high') row for a slope going down towards axis/sign."""
    xs, ys = range(b.x, b.x + b.h), range(b.y, b.y + b.w)
    if axis == 'x':
        lo_x = b.x + 1 if sign > 0 else b.x
        hi_x = b.x if sign > 0 else b.x + 1
        return [(lo_x, y) for y in ys], [(hi_x, y) for y in ys], (sign, 0)
    lo_y = b.y + 1 if sign > 0 else b.y
    hi_y = b.y if sign > 0 else b.y + 1
    return [(x, lo_y) for x in xs], [(x, hi_y) for x in xs], (0, sign)


def detail(structure: BrickStructure) -> list[str | None]:
    """One shape per brick (see the module docstring); None keeps the plain brick."""
    own = _owner(structure)
    d = structure.world_dim

    def occ(x, y, z) -> bool:
        if not (0 <= x < d and 0 <= y < d and 0 <= z < d):
            return False
        return own[x, y, z] >= 0

    def brick_at(x, y, z):
        return structure.bricks[own[x, y, z]] if occ(x, y, z) else None

    shapes: list[str | None] = []
    for b in structure.bricks:
        shape = None
        if b.h == 1 and b.w == 1:
            free = not any(occ(b.x + dx, b.y + dy, b.z) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))
            col = [brick_at(b.x, b.y, b.z + dz) for dz in (1, -1)]
            if free and any(c is not None and c.h == 1 and c.w == 1 and (c.x, c.y) == (b.x, b.y) for c in col):
                shape = 'round'
        else:
            best = None  # (score, kind, dir)
            for axis in ('x', 'y'):
                along, across = (b.h, b.w) if axis == 'x' else (b.w, b.h)
                if along != 2:
                    continue
                for sign in (1, -1):
                    lo, hi, (fx, fy) = _rows(b, axis, sign)
                    front_free = all(not occ(x + fx, y + fy, b.z) for x, y in lo)
                    if not front_free:
                        continue
                    direction = ('+' if sign > 0 else '-') + axis
                    if across in SLOPE_PART and all(not occ(x, y, b.z + 1) for x, y in lo):
                        score = sum(occ(x, y, b.z + 1) for x, y in hi)
                        if score and (best is None or (score, 1) > best[:2]):
                            best = (score, 1, 'slope' + direction)
                    if across in INV_PART and b.z > 0 and all(not occ(x, y, b.z - 1) for x, y in lo):
                        score = sum(occ(x, y, b.z - 1) for x, y in hi)
                        if score and (best is None or (score, 0) > best[:2]):
                            best = (score, 0, 'inv' + direction)
            if best:
                shape = best[2]
        shapes.append(shape)
    return shapes


def shape_kind(shape: str | None) -> str | None:
    if not shape:
        return None
    return 'round' if shape == 'round' else shape[:-2]


def part_id(brick: Brick, shape: str | None) -> str:
    kind = shape_kind(shape)
    if kind == 'round':
        return ROUND_PART
    if kind == 'pin':
        return PIN_PART
    if kind in ('slope', 'inv'):
        across = brick.w if shape[-1] == 'x' else brick.h
        return (SLOPE_PART if kind == 'slope' else INV_PART)[across]
    return brick.part_id


def ldr_line(brick: Brick, shape: str | None, code: int) -> str:
    """LDraw line (without STEP) for a brick drawn as the given shape, in LDraw colour `code`."""
    kind = shape_kind(shape)
    if kind == 'pin':
        return (f'1 {code} {(brick.x + 1) * 20} {brick.z * -24} {(brick.y + 1) * 20} {_ROT_PIN[shape[-2:]]} '
                f'{PIN_PART}\n')
    if kind not in ('slope', 'inv'):
        line = brick.to_ldr().replace('0 STEP\n', '')
        rest = line.split(' ', 2)[2]
        if kind == 'round':
            rest = rest.rsplit(' ', 1)[0] + ' ' + ROUND_PART + '\n'
        return f'1 {code} {rest}'
    axis, sign = shape[-1], 1 if shape[-2] == '+' else -1
    _, hi, _ = _rows(brick, axis, sign)
    hx = sum(x for x, _ in hi) / len(hi) + 0.5
    hy = sum(y for _, y in hi) / len(hi) + 0.5
    return f'1 {code} {hx * 20:g} {brick.z * -24} {hy * 20:g} {_ROT[shape[-2:]]} {part_id(brick, shape)}\n'
