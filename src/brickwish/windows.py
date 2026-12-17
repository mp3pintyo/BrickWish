"""
Glass: windows in walls, windscreens and lamps, from official transparent parts.

The pictures show windows in light blue, houses drawn before also in blue. In a wall, a window of at least 2 studs by 2 bricks becomes
a real window frame with its pane (60592, 60593, 60594); smaller ones, and those of vehicles, become transparent bricks. Behind glass
the model is hollow where it can be, or light grey.
"""
import numpy as np
from scipy import ndimage

from brickwish.data.colors import KEYS, TRANS_KEYS
from brickwish.data.parts import BRICK, GLASS_COLOR, sizes
from brickwish.data.plate_structure import HEIGHT, WIDTH

PANE = len(KEYS) + 1 + TRANS_KEYS.index(GLASS_COLOR)  # index in layout.COLOR_KEYS
BEHIND = KEYS.index('light_gray')
LAMPS = {'yellow': 'trans_yellow', 'orange': 'trans_orange', 'red': 'trans_red'}
_OUT = {'+x': (0, 1), '-x': (0, -1), '+y': (1, 1), '-y': (1, -1)}


def find_glass(occ: np.ndarray, color: np.ndarray, kind: str) -> np.ndarray:
    """Cells that show glass. A thing that is mostly light blue has no windows we could tell from it."""
    none = np.zeros_like(occ)
    if kind not in ('building', 'vehicle', 'aircraft', 'helicopter', 'boat'):
        return none
    share = np.bincount(color[occ & (color >= 0)], minlength=len(KEYS) + 1) / max(1, occ.sum())
    for names in (('medium_blue',), ('blue', 'dark_blue')) if kind == 'building' else (('medium_blue',),):
        colors = [KEYS.index(n) for n in names]
        if 0 < share[colors].sum() < 0.3:
            return occ & np.isin(color, colors)
    return none


def open_sides(occ: np.ndarray) -> dict[str, np.ndarray]:
    """For every direction, the cells with nothing next to them on that side."""
    out = {}
    for side, (axis, sign) in _OUT.items():
        next_to = np.roll(occ, -sign, axis)
        edge = [slice(None)] * 3
        edge[axis] = -1 if sign > 0 else 0
        next_to[tuple(edge)] = False
        out[side] = occ & ~next_to
    return out


def _trim(cells: np.ndarray) -> tuple[int, int, int, int] | None:
    """The largest part of the bounding box in which every row and column is mostly filled."""
    a0, b0 = np.argwhere(cells).min(0)
    a1, b1 = np.argwhere(cells).max(0) + 1
    while a1 > a0 and b1 > b0:
        part = cells[a0:a1, b0:b1]
        ends = dict(a0=part[0].mean(), a1=part[-1].mean(), b0=part[:, 0].mean(), b1=part[:, -1].mean())
        worst = min(ends, key=ends.get)
        if ends[worst] >= 0.6:
            return int(a0), int(a1), int(b0), int(b1)
        a0, a1, b0, b1 = a0 + (worst == 'a0'), a1 - (worst == 'a1'), b0 + (worst == 'b0'), b1 - (worst == 'b1')
    return None


def _split(n: int, sizes_: list[int]) -> list[int] | None:
    """n as a sum of the sizes, the largest ones first."""
    if n == 0:
        return []
    for s in sorted(sizes_, reverse=True):
        if s <= n and (rest := _split(n - s, sizes_)) is not None:
            return [s, *rest]
    return None


def _frames(width: int, height: int, color: str) -> list[tuple[int, int, int, int]]:
    """Windows that fill width x height (studs, bricks): (from the side, from below, width, height)."""
    there = {(w, t // BRICK) for _, w, t in sizes('window', color)} & {(w, t // BRICK) for _, w, t in sizes('glass', GLASS_COLOR)}
    out, z = [], 0
    for h in _split(height, sorted({t for _, t in there})) or []:
        widths = _split(width, [w for w, t in there if t == h])
        if widths is None:
            return []
        x = 0
        for w in widths:
            out.append((x, z, w, h))
            x += w
        z += h
    return out


def fit_windows(occ: np.ndarray, color: np.ndarray, glass: np.ndarray, kind: str, taken: np.ndarray):
    """(occ, color, parts, shown): the shape with its glass, the window frames, and the cells that are seen through it."""
    occ, color, parts, shown = occ.copy(), color.copy(), [], np.zeros_like(occ)
    glass = glass & occ & ~taken
    if glass.any():
        walls = color[occ & ~glass & (color >= 0) & (color < len(KEYS))]
        wall = int(np.bincount(walls).argmax()) if len(walls) else BEHIND
        faces = open_sides(occ)
        if kind == 'building':
            for side, (axis, sign) in _OUT.items():
                for depth in range(WIDTH):
                    at = (depth,) if axis == 0 else (slice(None), depth)
                    lab, n = ndimage.label((glass & faces[side])[at])
                    for k in range(1, n + 1):
                        box = _trim(lab == k)
                        if box is None:
                            continue
                        a0, a1, z0, z1 = box
                        z0, z1 = round(z0 / BRICK), round(z1 / BRICK)
                        if (a1 - a0) % 2 and a1 - a0 > 2:
                            a1 -= 1
                        around = color[at][max(0, a0 - 1):a1 + 1, max(0, z0 * BRICK - 1):z1 * BRICK + 1]
                        around = around[(around >= 0) & (around < len(KEYS)) & ~np.isin(around, np.unique(color[glass]))]
                        frame = int(np.bincount(around).argmax()) if len(around) else wall
                        names = [KEYS[frame], 'white', 'black']
                        for name in names:
                            fitted = _frames(a1 - a0, z1 - z0, name)
                            if fitted:
                                break
                        else:
                            continue
                        new = []
                        for x, z, w, t in fitted:
                            size, place = ((1, w), (depth, a0 + x)) if axis == 0 else ((w, 1), (a0 + x, depth))
                            new.append((*size, *place, (z0 + z) * BRICK, t * BRICK, 'window' + side, KEYS.index(name)))
                        boxes = [(slice(p[2], p[2] + p[0]), slice(p[3], p[3] + p[1]), slice(p[4], p[4] + p[5])) for p in new]
                        if any(taken[b].any() or b[2].stop > HEIGHT for b in boxes):
                            continue
                        parts += new
                        for b in boxes:
                            taken[b], occ[b], color[b], glass[b] = True, True, KEYS.index(name), False
                        for d in (1, 2):  # a room behind it
                            back = depth - sign * d
                            if not 0 <= back < WIDTH:
                                break
                            room = (back, slice(a0, a1), slice(z0 * BRICK, z1 * BRICK))
                            room = room if axis == 0 else (room[1], back, room[2])
                            if d == 1:
                                free = ~taken[room]
                                occ[room] &= ~free
                                glass[room] &= ~free
                            else:
                                shown[room] = True
        # what is left: transparent bricks on the outside, and something light behind them
        outside = glass & (np.any(list(open_sides(occ).values()), axis=0) | ~np.roll(occ, -1, 2))
        color[glass] = BEHIND if kind != 'building' else wall
        color[outside] = PANE
        behind = ndimage.binary_dilation(outside, np.ones((3, 3, 1))) & occ & ~outside & ~taken
        hidden = behind & ~np.any(list(open_sides(occ).values()), axis=0)
        color[hidden] = BEHIND
        shown |= hidden
    if kind == 'vehicle':
        _light_lamps(occ, color, taken)
    return occ, color, parts, shown


def _light_lamps(occ, color, taken):
    """Small yellow, orange or red spots at both ends of a vehicle."""
    long = int(np.ptp(np.nonzero(occ)[1]) > np.ptp(np.nonzero(occ)[0]))
    along = np.nonzero(occ)[long]
    ends = np.zeros_like(occ)
    for part in (slice(along.min(), along.min() + 4), slice(along.max() - 3, along.max() + 1)):
        ends[(part, slice(None)) if long == 0 else (slice(None), part)] = True
    for name, lamp in LAMPS.items():
        spots = occ & ~taken & (color == KEYS.index(name))
        if not 0 < spots.sum() < 0.05 * occ.sum():
            continue
        lab, n = ndimage.label(spots)
        for k in range(1, n + 1):
            if (lab == k).sum() <= 5 * BRICK and ends[lab == k].all():
                color[lab == k] = len(KEYS) + 1 + TRANS_KEYS.index(lamp)
