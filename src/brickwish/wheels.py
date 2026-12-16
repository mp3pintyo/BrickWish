"""
Real LEGO wheels for vehicles, in place of the black blocks the picture's wheels would become.

Only ordinary parts are used, the ones LEGO itself puts together in its basic brick boxes: a wheel is pushed onto the pin of
a 2x2 brick and turns on it.

- brick 2x2 with pin (6232): as high as any brick, so it is laid out, and held by the bricks around it, like a plain 2x2,
- wheel 18x14 with pin hole (55981), 16 mm = 2 studs deep,
- one of three tyres for that wheel: 24, 30.4 or 37 mm in diameter, 14 mm wide. Between tyre and brick 1 mm stays free.

`fit_wheels` looks for the wheels in the voxels: dark round patches at the bottom, on two opposite sides, in pairs. If it
does not find at least two clear pairs, the vehicle stays what it was, with wheels of bricks. The body then stands on the
pins, at the height the tyres give it; its lowest layer is the one with the pins (z = 0). A wheel pushes its brick up from
outside, so every pin brick is gripped by a long brick laid across the vehicle on top of it.

A wheel is a dict: `x`, `y` (the point, in studs, where the pin leaves the brick), `z` (layer of that brick), `dir` (where
the pin points: '+x', '-x', '+y', '-y') and `tyre` (a key of TYRES).
"""
import numpy as np
from scipy import ndimage

from brickwish.data.colors import KEYS, NONE, color_distance

STUD, BRICK = 8.0, 9.6      # mm
PIN_HEIGHT = 5.6            # mm from the bottom of the brick to the middle of the pin (LDraw 6232.dat)
WHEEL_DEPTH = 2             # studs from the brick to the outer end of the wheel
ARCH = 1.0                  # mm kept free around a tyre

TYRES = {'24x14': dict(diameter=24.0, part='89201.dat'),
         '30.4x14': dict(diameter=30.4, part='92402.dat'),
         '37x14': dict(diameter=37.0, part='35578.dat')}
RIM_PART = '55981.dat'
RIM_COLOR = 'light_gray'
# colours of our palette in which the brick with the pin was made (BrickLink); any other body gets the most similar one
PIN_BRICK_COLORS = ('black', 'blue', 'dark_gray', 'green', 'light_gray', 'lime', 'medium_nougat', 'red', 'brown', 'tan',
                    'white', 'yellow')
DARK = [KEYS.index(k) for k in ('black', 'dark_gray')]
GREY = DARK + [KEYS.index('light_gray')]

_STEP = {'+x': (1, 0), '-x': (-1, 0), '+y': (0, 1), '-y': (0, -1)}
_ROT_WHEEL = {'x': '0 0 1 0 1 0 -1 0 0', 'y': '1 0 0 0 1 0 0 0 1'}


# ---------------------------------------------------------------- finding them
def _discs(dark: np.ndarray) -> list[dict] | None:
    """Wheels on the low-y side: dark patches of a round shape that stand on the ground. None: fewer than two, or no clear
    ones. The patch is looked at through 1, 2... cells of depth, since wheels may stand out from the body or be flush."""
    on_ground = np.flatnonzero(dark[:, :, :2].any((0, 2)))
    if len(on_ground) == 0:
        return None
    outer = int(on_ground[0])
    best = None
    for depth in (1, 2, 3):
        side = dark[:, outer:outer + depth].any(1)
        lab, n = ndimage.label(side)
        discs = []
        for k in range(1, n + 1):
            xs, zs = np.nonzero(lab == k)
            if zs.min() > 0 or len(xs) < 3:
                continue
            # in mm; half a cell less, because a voxel counts as soon as it is touched
            wide, high = (np.ptp(xs) + 0.5) * STUD, (np.ptp(zs) + 0.5) * BRICK
            full = len(xs) / ((np.ptp(xs) + 1) * (np.ptp(zs) + 1))
            if not (12 <= wide <= 80 and 0.5 <= high / wide <= 1.9 and full >= 0.6):
                discs = None  # a bumper or a dark body is part of it
                break
            discs.append(dict(x=(xs.min() + xs.max() + 1) / 2, diameter=(wide + high) / 2, outer=outer,
                              cells=(xs.min(), xs.max() + 1, zs.max() + 1)))
        if discs and len(discs) >= 2 and (best is None or len(discs) > len(best)):
            best = discs
    return best and sorted(best, key=lambda d: d['x'])


def find_wheels(occ: np.ndarray, color: np.ndarray) -> list[tuple[dict, dict]] | None:
    """Pairs of wheels (low-y side, high-y side) of a vehicle that is long along x."""
    dark = occ & np.isin(color, DARK)
    near, far = _discs(dark), _discs(dark[:, ::-1])
    sides = np.flatnonzero(occ.any((0, 2)))
    # not deeper inside than a mudguard; further in it would be the wheels of the other side
    if not near or not far or near[0]['outer'] > sides[0] + 3 or far[0]['outer'] > occ.shape[1] - 1 - sides[-1] + 3:
        return None
    pairs = []
    for a in near:
        b = min(far, key=lambda d: abs(d['x'] - a['x']))
        if abs(a['x'] - b['x']) <= 1.5 and not any(b is q for _, q in pairs):
            pairs.append((a, b))
    if len(pairs) < 2 or pairs[-1][0]['x'] - pairs[0][0]['x'] < 0.3 * np.ptp(np.nonzero(occ)[0]):
        return None
    return pairs


# ---------------------------------------------------------------- fitting them
def _beams(width: int) -> list[tuple[int, int, int, int]]:
    """Bricks above an axle that grip both pin bricks of a vehicle `width` studs wide between its wheels: (studs along the
    vehicle, length across it, offset along, offset across)."""
    if width in (4, 6):
        return [(2, width, 0, 0)]
    if width < 8:  # no brick is that long: two narrow ones, from one side each
        return [(1, width - 1, 0, 0), (1, width - 1, 1, 1)]
    length = 6 if width >= 12 else 4
    return [(2, length, 0, 0), (2, length, 0, width - length)]


def _pin_brick_color(color: int) -> int:
    if color >= len(KEYS) or KEYS[color] in PIN_BRICK_COLORS:
        return color
    distance = color_distance(color)
    return min((KEYS.index(k) for k in PIN_BRICK_COLORS), key=lambda i: distance[i])


def _fit(occ: np.ndarray, color: np.ndarray):
    """`fit_wheels` for a vehicle that is long along x: the pins point to -y and +y."""
    pairs = find_wheels(occ, color)
    if pairs is None:
        return None
    size = occ.shape[1]
    body, left = occ.copy(), np.zeros(occ.shape, bool)
    for a, b in pairs:
        for disc, flip in ((a, False), (b, True)):
            x0, x1, z1 = disc['cells']
            side = slice(None, None, -1 if flip else 1)
            block = (slice(x0, x1), slice(disc['outer'], disc['outer'] + 4), slice(0, z1))
            body[:, side][block] &= ~np.isin(color[:, side][block], DARK)
            around = (slice(max(0, x0 - 1), x1 + 1), slice(disc['outer'], disc['outer'] + 5), slice(0, z1 + 1))
            left[:, side][around] = True
    area = body.sum((0, 1))
    if not area.any():
        return None
    # the lowest layer of the body itself; below it only wheels, exhaust pipes and the like
    bottom = max(1, int(np.flatnonzero(area >= 0.25 * area.max())[0]))
    # the body's own colour where wheels were taken away (rims and shadows are left of them), also for the cells added below
    known = body & (color >= 0) & ~(left & np.isin(color, GREY))
    if not known.any():
        return None
    _, near = ndimage.distance_transform_edt(~known, return_indices=True)
    color = color[tuple(near)]
    body, color = body[:, :, bottom:], color[:, :, bottom:]
    pad = np.zeros((*body.shape[:2], bottom), bool)
    body, color = np.concatenate([body, pad], 2), np.concatenate([color, np.zeros(pad.shape, int)], 2)

    # sides of the body between the wheels: the outer ends of the wheels stay where they were in the picture
    low = min(a['outer'] for a, _ in pairs) + WHEEL_DEPTH
    high = size - min(b['outer'] for _, b in pairs) - WHEEL_DEPTH
    while high - low < 4:  # the pin bricks of both sides next to each other
        low, high = low - 1, high + (high - low + 1 < 4)
    if low < 0 or high > size:
        return None
    centers = [int(round((a['x'] + b['x']) / 2)) for a, b in pairs]
    if min(centers) < 1 or max(centers) > size - 1:
        return None
    wanted = np.mean([d['diameter'] for pair in pairs for d in pair])
    gap = min(np.diff(centers)) * STUD
    tyre = min((k for k, t in TYRES.items() if t['diameter'] + ARCH <= gap), default=None,
               key=lambda k: abs(TYRES[k]['diameter'] - wanted))
    if tyre is None:
        return None

    reach = TYRES[tyre]['diameter'] / 2 + ARCH
    ix, iz = np.arange(size), np.arange(occ.shape[2])
    fixed, wheels = [], []
    for c in centers:
        dx = np.maximum(0, np.maximum(ix * STUD - c * STUD, c * STUD - (ix + 1) * STUD))
        dz = np.maximum(0, np.maximum(iz * BRICK - PIN_HEIGHT, PIN_HEIGHT - (iz + 1) * BRICK))
        arch = np.hypot(dx[:, None], dz[None, :]) < reach
        for ys in (slice(0, low), slice(high, size)):
            body[:, ys] &= ~arch[:, None, :]
        for h, w, dx, dy in _beams(high - low):
            x, y = c - 1 + dx, low + dy
            body[x:x + h, y:y + w, 1] = True
            ends = color[x:x + h, [y, y + w - 1], 1]  # what is seen of it
            fixed.append((h, w, x, y, 1, int(np.bincount(ends.ravel()).argmax())))
        for y, edge, direction in ((low, low, '-y'), (high - 2, high, '+y')):
            cells = (slice(c - 1, c + 1), slice(y, y + 2), 0)
            body[cells] = True
            fixed.append((2, 2, c - 1, y, 0, _pin_brick_color(int(np.bincount(color[cells].ravel()).argmax()))))
            wheels.append(dict(x=c, y=edge, z=0, dir=direction, tyre=tyre))
    return body, np.where(body, color, -1), fixed, wheels


def fit_wheels(occ: np.ndarray, color: np.ndarray):
    """(occ, color) of a vehicle -> the same for the body alone, the bricks that carry the wheels [(h, w, x, y, z, color
    index)], those with the pins at z = 0, and the wheels. None: no clear wheels."""
    long, wide = np.ptp(np.nonzero(occ)[0]), np.ptp(np.nonzero(occ)[1])
    long_x = long >= wide
    # from the front, the tyres look like wheels too; only a vehicle about as wide as it is long is tried both ways
    for along_x in (long_x, not long_x) if min(long, wide) >= 0.8 * max(long, wide) else (long_x,):
        r = _fit(occ, color) if along_x else _fit(occ.transpose(1, 0, 2), color.transpose(1, 0, 2))
        if r is None:
            continue
        if along_x:
            return r
        body, color, fixed, wheels = r
        return (body.transpose(1, 0, 2), color.transpose(1, 0, 2), [(w, h, y, x, z, c) for h, w, x, y, z, c in fixed],
                [dict(w, x=w['y'], y=w['x'], dir=w['dir'][0] + 'x') for w in wheels])
    return None


# ---------------------------------------------------------------- using them
def _corner(wheel: dict) -> tuple[int, int]:
    """Lowest x and y of the 2x2 brick with the pin."""
    dx, dy = _STEP[wheel['dir']]
    return wheel['x'] - 1 - dx, wheel['y'] - 1 - dy


def pin_bricks(structure, wheels: list[dict] | None) -> dict[int, dict]:
    """Index of the brick that carries each wheel. Raises ValueError if a wheel has no 2x2 brick in its place."""
    where = {(b.x, b.y, b.z): i for i, b in enumerate(structure.bricks) if b.h == b.w == 2}
    try:
        return {where[(*_corner(w), w['z'])]: w for w in wheels or []}
    except KeyError:
        raise ValueError('a wheel without its brick') from None


def supports(structure, wheels: list[dict]) -> dict[int, list[tuple[float, float]]]:
    """Where the ground carries a structure that stands on its wheels, for `BrickStructure.stability_scores`: under the
    middle of every tyre, one stud away from the brick."""
    return {i: [(w['x'] + _STEP[w['dir']][0], w['y'] + _STEP[w['dir']][1])] for i, w in pin_bricks(structure, wheels).items()}


def pin_shapes(structure, wheels: list[dict] | None) -> list[str | None]:
    """'pin+x', ... for the bricks with a wheel, None for the others (see brickwish.detailing)."""
    carrier = pin_bricks(structure, wheels)
    return ['pin' + carrier[i]['dir'] if i in carrier else None for i in range(len(structure.bricks))]


def ldr_wheel(wheel: dict) -> str:
    """LDraw lines of the wheel and its tyre."""
    from brickwish.data.colors import LDRAW_CODE
    dx, dy = _STEP[wheel['dir']]
    place = f"{(wheel['x'] + dx) * 20} {wheel['z'] * -24 + 10} {(wheel['y'] + dy) * 20} {_ROT_WHEEL[wheel['dir'][1]]}"
    return f"1 {LDRAW_CODE[RIM_COLOR]} {place} {RIM_PART}\n1 0 {place} {TYRES[wheel['tyre']]['part']}\n"
