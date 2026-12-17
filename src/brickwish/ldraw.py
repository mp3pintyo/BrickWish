"""
LDraw files (.ldr) for Stud.io, LPub3D or LeoCAD. Our x and y are LDraw's X and Z; its Y points down, 8 units per plate. The places
and turns below follow from the official part files and were checked with them, part by part and in every direction: studs and outline
land on the cells the part takes up here.
"""
import numpy as np

from brickwish.data import Brick
from brickwish.data.colors import DEFAULT_LDRAW_CODE, LDRAW_CODE
from brickwish.data.parts import GLASS_COLOR, find_part, kind_of, masks, part_of

STUD, PLATE = 20, 8
# turns a part whose low side, or whose front, is at -Z in its file
_TURN = {'-y': '1 0 0 0 1 0 0 0 1', '+y': '-1 0 0 0 1 0 0 0 -1', '-x': '0 0 1 0 1 0 -1 0 0', '+x': '0 0 -1 0 1 0 1 0 0'}
# the brick with the pin has it at +X
_TURN_PIN = {'+x': _TURN['-y'], '-x': _TURN['+y'], '+y': _TURN['+x'], '-y': _TURN['-x']}
_GLASS_AT = {4: (6, 3.5)}  # the pane of the window 1x4 hangs lower and further back (down, towards the inside); the others do not


def ldr_line(brick: Brick, color: str | None = None) -> str:
    """The line of a brick of a PlateStructure, two for a window. `color`: key of brickwish.data.colors, None: yellow."""
    part, kind = part_of(brick, color) or part_of(brick), kind_of(brick.shape, brick.t)
    studs, tubes = masks(brick.h, brick.w, brick.shape)
    # slopes have their origin in the row that is not cut away
    cells = tubes if kind == 'inv' else studs if kind.startswith('slope') or kind == 'corner' else np.ones_like(studs)
    x, z = (np.array([brick.x, brick.y]) + np.argwhere(cells).mean(0) + 0.5) * STUD
    y = 3 * PLATE - (brick.z + brick.t) * PLATE
    direction = brick.shape[-2:] if brick.shape and kind != 'round' else '-x' if brick.h <= brick.w else '+y'
    turn = (_TURN_PIN if kind == 'pin' else _TURN)[direction]
    out = f'1 {LDRAW_CODE.get(color, DEFAULT_LDRAW_CODE)} {x:g} {y:g} {z:g} {turn} {part["ldraw"]}\n'
    if kind == 'window':
        glass = find_part('glass', part['h'], part['w'], part['t'])
        down, back = _GLASS_AT.get(part['w'], (0, 0))
        m = list(map(int, turn.split()))
        out += f'1 {LDRAW_CODE[GLASS_COLOR]} {x + m[2] * back:g} {y + down:g} {z + m[8] * back:g} {turn} {glass["ldraw"]}\n'
    return out
