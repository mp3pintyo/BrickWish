"""
Coloured shape in plates -> official parts (brickwish.data.parts).

The inside is laid in bricks, since they hold best and are fewest; what is left between them and the surface, one or two
plates high, becomes plates. Roofs, windows and the bricks with the wheels are placed first, as `fixed` parts
(brickwish.roofs, brickwish.windows, brickwish.wheels), and the rest is laid around them.

A part is a tuple (h, w, x, y, z, t, shape, color): z and t in plates, color an index into COLOR_KEYS.
"""
import random

import numpy as np
from scipy import ndimage

from brickwish.data import Brick
from brickwish.data.colors import KEYS, NONE, TRANS_KEYS
from brickwish.data.parts import BRICK, PLATE, footprints
from brickwish.data.plate_structure import HEIGHT, WIDTH, PlateStructure

COLOR_KEYS = KEYS + [NONE] + TRANS_KEYS


def tidy(occ: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """Fills narrow cavities, such as that of a hollow tree trunk, and takes away single plates that only lie on the surface (or
    hang under it): they are noise of the 3D model, and no one wants to build with them. `keep`: cells that must stay."""
    occ = occ.copy()
    for z in range(HEIGHT):
        lab, n = ndimage.label(ndimage.binary_fill_holes(occ[:, :, z]) & ~occ[:, :, z])
        for k in range(1, n + 1):
            if (lab == k).sum() <= 6:
                occ[:, :, z] |= lab == k
    full = np.repeat(occ.reshape(WIDTH, WIDTH, -1, BRICK).all(3), BRICK, 2)
    for z in range(HEIGHT):
        lab, n = ndimage.label(occ[:, :, z] & ~full[:, :, z])
        for k in range(1, n + 1):
            cells = lab == k
            if cells.sum() > 2 or (keep is not None and (cells & keep[:, :, z]).any()):
                continue
            over = z + 1 < HEIGHT and (occ[:, :, z + 1] & cells).any()
            under = z > 0 and (occ[:, :, z - 1] & cells).any()
            if over != under:
                occ[:, :, z] &= ~cells
    return occ


def even_undersides(occ: np.ndarray, color: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(occ, color) with every underside at a whole number of bricks, whichever is nearest, and what hangs less than a brick above the
    table standing on it. Plates under an overhang would have to be clicked on from below, one by one, and hardly anyone looks there."""
    occ, color = occ.copy(), color.copy()
    for z in range(1, HEIGHT):
        starts = occ[:, :, z] & ~occ[:, :, z - 1]
        if z % BRICK == 0 or not starts.any():
            continue
        down = starts & (np.ones_like(starts) if z < BRICK or z % BRICK == 1 else ~occ[:, :, min(z + 1, HEIGHT - 1)])
        occ[:, :, z] &= ~(starts & ~down)
        floor = z - z % BRICK
        occ[:, :, floor:z] |= down[:, :, None]
        color[:, :, floor:z] = np.where(down[:, :, None], color[:, :, z:z + 1], color[:, :, floor:z])
    return occ, color


def fill_inside(occ: np.ndarray) -> np.ndarray:
    """With every cell filled that has something of the shape in all six directions: a hollow tree crown with a hole in it."""
    count = np.zeros(occ.shape, int)
    for axis in range(3):
        count += np.maximum.accumulate(occ, axis)
        count += np.flip(np.maximum.accumulate(np.flip(occ, axis), axis), axis)
    return occ | (count == 6)


def hidden_cells(occ: np.ndarray) -> np.ndarray:
    """Cells with something on every side. No one sees their colour, so it can be any."""
    solid = np.pad(occ, 1)
    solid[:, :, 0] = True  # the table
    return occ & ndimage.binary_erosion(solid, ndimage.generate_binary_structure(3, 1))[1:-1, 1:-1, 1:-1]


def _box_sums(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """Sum of a over every h x w window: result[x, y] for windows starting at (x, y)."""
    c = np.pad(a.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]


def _lay_layer(wanted: np.ndarray, hidden: np.ndarray, t: int, turned: bool, rng: random.Random, near: list[np.ndarray]):
    """wanted: colour index per cell, -1: nothing. Largest parts first, one colour per part, only sizes that were made in that
    colour; the cells in `hidden` go with any. near: number of the part in the cells right below and above; parts that join
    several of them are preferred."""
    kind = 'plate' if t == PLATE else 'brick'
    free = wanted >= 0
    seen = free & ~hidden
    colors = [int(c) for c in (np.unique(wanted[seen]) if seen.any() else np.unique(wanted[free])[:1])]
    sizes = {c: footprints(kind, COLOR_KEYS[c]) for c in colors}
    dims = sorted({d for c in colors for d in sizes[c]}, key=lambda d: (-(d[0] * d[1]), (d[0] < d[1]) == turned, rng.random()))
    out = []
    for h, w in dims:
        for c in colors:
            if (h, w) not in sizes[c]:
                continue
            while True:
                fits = _box_sums(free & ((wanted == c) | hidden), h, w) == h * w
                if seen.any():  # a part no one sees can wait for a larger gap
                    fits &= _box_sums(free & seen & (wanted == c), h, w) > 0
                cand = np.argwhere(fits)
                if len(cand) == 0:
                    break
                scores = [sum(len(np.unique(g[x:x + h, y:y + w])) for g in near) + rng.random() * 0.5 for x, y in cand[:256]]
                x, y = map(int, cand[int(np.argmax(scores))])
                free[x:x + h, y:y + w] = False
                out.append((h, w, x, y, c))
    if free.any():  # only hidden cells are left
        out += _lay_layer(np.where(free, wanted, -1), free.copy(), t, turned, rng, near)
    return out


def lay(occ: np.ndarray, color: np.ndarray, seed: int, fixed=(), shown: np.ndarray | None = None) -> list[tuple]:
    """Parts that fill the shape. The cells of the `fixed` parts count as filled, whatever `occ` says. `shown`: cells that are seen
    although they are inside, behind a window."""
    rng = random.Random(seed)
    parts = list(fixed)
    ids = np.full((WIDTH, WIDTH, HEIGHT), -1)
    for i, (h, w, x, y, z, t, *_) in enumerate(parts):
        ids[x:x + h, y:y + w, z:z + t] = i
    hidden = hidden_cells(occ | (ids >= 0))
    if shown is not None:
        hidden &= ~shown
    todo = occ & (ids < 0)
    bricks = np.zeros_like(todo)  # the lowest cell of every brick's height that fits
    for z in range(0, HEIGHT, BRICK):
        bricks[:, :, z] = todo[:, :, z:z + BRICK].all(2)
    plates = todo.copy()
    for d in range(BRICK):
        plates[:, :, d:] &= ~bricks[:, :, :HEIGHT - d]
    nothing = np.full((WIDTH, WIDTH), -1)
    for z in range(HEIGHT):
        for t, here in ((BRICK, bricks[:, :, z]), (PLATE, plates[:, :, z])):
            if not here.any():
                continue
            near = [ids[:, :, z - 1] if z else nothing, ids[:, :, z + t] if z + t < HEIGHT else nothing]
            wanted = np.where(here, color[:, :, z + t // 2], -1)
            for h, w, x, y, c in _lay_layer(wanted, here & hidden[:, :, z:z + t].all(2), t, z // BRICK % 2 == 0, rng, near):
                ids[x:x + h, y:y + w, z:z + t] = len(parts)
                parts.append((h, w, x, y, z, t, None, c))
    return parts


def to_structure(parts) -> PlateStructure:
    """`parts` as in this module, or with the key of the colour in place of its index."""
    return PlateStructure([Brick(h=p[0], w=p[1], x=p[2], y=p[3], z=p[4], t=p[5], shape=p[6]) for p in parts])


def build(occ: np.ndarray, color: np.ndarray, tries: int, max_drop: float, seed: int, fixed=(), wheels=(),
          shown: np.ndarray | None = None) -> dict | None:
    """The first stable layout of `tries`, else the first one that loses at most `max_drop` of the shape, else None.
    With `wheels` it has to be stable both on the table, while it is built, and on its wheels."""
    from brickwish.wheels import pin_bricks, supports
    volume = int(occ.sum())
    best = None
    for k in range(tries):
        parts = lay(occ, color, seed * 100 + k, fixed, shown)
        structure = to_structure(parts)
        kept = structure.grounded(pin_bricks(structure, wheels) if wheels else ())
        parts = sorted((parts[i] for i in kept), key=lambda p: (p[4], -p[2], -p[3]))  # by layer
        lost = volume - sum(p[0] * p[1] * p[5] for p in parts)
        if not parts or lost > max_drop * volume:
            continue
        structure = to_structure(parts)
        stable = structure.is_stable() and (not wheels or structure.is_stable(supports(structure, wheels)))
        result = dict(bricks=[(*p[:7], COLOR_KEYS[p[7]]) for p in parts], stable=bool(stable), n_dropped=max(0, lost), voxels=volume,
                      wheels=list(wheels))
        if stable:
            return result
        best = best or result
    return best


def check_parts(bricks) -> list[str]:
    """What is wrong with the parts of a finished model: every one must exist in its colour. (Empty: nothing.)"""
    from brickwish.data.parts import part_of
    structure = to_structure(bricks)
    return [f'{b} {p[7]}' for b, p in zip(structure.bricks, bricks) if part_of(b, p[7]) is None]
