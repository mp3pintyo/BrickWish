"""
Roofs out of slopes. A roof is recognised as a whole, as planes in the shape that go down evenly, and then built as a whole: every
row of it is a row of slopes, from the eaves to the ridge. Nothing is sloped that is not part of such a plane, so there are no
single slopes scattered over a model.

Three pitches exist as ordinary parts. One step up, a brick high, is 1 stud deep at 45 degrees and 2 studs at 33; at 65 degrees a
step is two bricks high and 1 stud deep. The roof gets the one nearest to its own.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from brickwish.data.colors import KEYS, TRANS_KEYS, color_distance
from brickwish.data.parts import BRICK, GLASS_COLOR, PLATE, sizes
from brickwish.data.plate_structure import HEIGHT, WIDTH

# kind of slope -> (studs it goes down over, its height in plates). Behind that it has one more row, with studs.
PITCHES = {'slope33': (2, 3), 'slope': (1, 3), 'slope65': (1, 6)}
PANE = len(KEYS) + 1 + TRANS_KEYS.index(GLASS_COLOR)  # its index in layout.COLOR_KEYS
_SIDES = {'-x': (0, -1), '+x': (0, 1), '-y': (1, -1), '+y': (1, 1)}


@dataclass
class Plane:
    side: str            # it goes down towards this side
    steep: float         # plates per stud
    at: float            # height, in plates, of the plane where the coordinate along the side is 0
    cells: np.ndarray    # bool[W, W]

    def height(self, along):
        return self.at - _SIDES[self.side][1] * self.steep * along


def top_of(occ: np.ndarray) -> np.ndarray:
    """Height of every column in plates, 0 where there is nothing."""
    return np.where(occ.any(2), HEIGHT - np.argmax(occ[:, :, ::-1], 2), 0)


def find_planes(top: np.ndarray) -> list[Plane]:
    """Even slopes of at least 3 by 3 studs, straight along x or y."""
    there = np.pad(top > 0, 1)
    high = np.pad(top, 1).astype(float)

    def step(axis):  # change of the height per stud; next to an edge from the one neighbour there is
        after, before = np.roll(high, -1, axis), np.roll(high, 1, axis)
        a, b = np.roll(there, -1, axis) & there, np.roll(there, 1, axis) & there
        up, down = np.where(a, after - high, 0), np.where(b, high - before, 0)
        return ((up + down) / np.maximum(1, a.astype(int) + b))[1:-1, 1:-1]

    steps = step(0), step(1)
    planes = []
    for side, (axis, sign) in _SIDES.items():
        down = -sign * steps[axis]
        lab, n = ndimage.label((top > 0) & (down > 1) & (down < 9) & (np.abs(steps[1 - axis]) <= np.maximum(0.8, 0.35 * down)))
        for k in range(1, n + 1):
            cells = lab == k
            along, across = np.nonzero(cells) if axis == 0 else np.nonzero(cells)[::-1]
            if np.ptp(along) < 2 or np.ptp(across) < 2 or len(along) < 9:
                continue
            rows = np.unique(along)
            middle = np.array([np.median(top[cells & (np.indices(top.shape)[axis] == r)]) for r in rows])
            if len(rows) > 3:  # the outermost row may be the edge of something else
                rows, middle = (rows[1:], middle[1:]) if sign < 0 else (rows[:-1], middle[:-1])
            slope, at = np.polyfit(rows, middle, 1)
            if np.abs(middle - (slope * rows + at)).max() > 1.6 or np.abs(top[cells] - (slope * along + at)).mean() > 1.5:
                continue  # round, or rough
            planes.append(Plane(side, -sign * slope, at, cells))
    return planes


def _span(cells: np.ndarray, axis: int, share: float = 0.5) -> tuple[int, int]:
    """Range of the rows along `axis` that are filled to at least `share` of the fullest one."""
    n = cells.sum(1 - axis)
    rows = np.flatnonzero(n >= share * n.max())
    return int(rows[0]), int(rows[-1]) + 1


@dataclass
class Roof:
    x: tuple[int, int]
    y: tuple[int, int]
    planes: dict  # side -> Plane

    def surface(self) -> np.ndarray:
        """Height of the planes over every column."""
        ix, iy = np.indices((WIDTH, WIDTH))
        return np.min([p.height(ix if _SIDES[s][0] == 0 else iy) for s, p in self.planes.items()], axis=0)

    def with_verges(self, top: np.ndarray) -> 'Roof':
        """A gable roof up to its ends, where a raised or lowered edge often runs along the gable: it follows the planes at
        another height, and becomes a part of them. One of the planes is often a stud longer than the other: both get its length."""
        if len(self.planes) != 2:
            return self
        axis = _SIDES[next(iter(self.planes))][0]
        (a, b), ends = (self.x, self.y)[axis], list((self.x, self.y)[1 - axis])
        surface = self.surface()
        for end, way in ((0, -1), (1, 1)):
            for _ in range(3):
                row = ends[end] - 1 if way < 0 else ends[end]
                if not 0 <= row < WIDTH:
                    break
                line = (slice(a, b), row) if axis == 0 else (row, slice(a, b))
                off = (top - surface)[line]
                near = np.abs(off) <= 6
                if near.mean() < 0.45 or np.abs(off[near] - np.median(off[near])).mean() > 2:
                    break
                ends[end] += way
        return Roof(*(((a, b), tuple(ends)) if axis == 0 else (tuple(ends), (a, b))), self.planes)


def find_roofs(occ: np.ndarray, single: bool) -> list[Roof]:
    """Gables (two planes back to back), hipped roofs (four) and, if `single`, also planes on their own."""
    top = top_of(occ)
    planes = sorted(find_planes(top), key=lambda p: -p.cells.sum())
    used, roofs = set(), []

    def overlap(a, b):
        return max(0, min(a[1], b[1]) - max(a[0], b[0])) / max(1, max(a[1], b[1]) - min(a[0], b[0]))

    for i, p in enumerate(planes):
        axis, sign = _SIDES[p.side]
        for j, q in enumerate(planes):
            if i in used or j in used or _SIDES[q.side] != (axis, -sign):
                continue
            low, high = (p, q) if sign < 0 else (q, p)  # `low` goes down towards the lower coordinates
            a, b = _span(low.cells, axis, 0.2), _span(high.cells, axis, 0.2)
            if not (-1 <= b[0] - a[1] <= 6 and overlap(_span(p.cells, 1 - axis), _span(q.cells, 1 - axis)) >= 0.6
                    and max(p.steep, q.steep) < 1.8 * min(p.steep, q.steep)):
                continue
            along, across = (a[0], b[1]), _span(low.cells | high.cells, 1 - axis)
            found = {low.side: low, high.side: high}
            # a hipped roof: the same again on the two other sides
            ends = [k for k, e in enumerate(planes) if k not in used and _SIDES[e.side][0] != axis and 0.55 < e.steep / p.steep < 1.8
                    and overlap(_span(e.cells, axis, 0.2), along) > 0.5]
            if len({planes[k].side for k in ends}) == 2:
                found |= {planes[k].side: planes[k] for k in reversed(ends)}
                across = _span(sum(f.cells for f in found.values()), 1 - axis, 0.3)
                used.update(ends)
            used |= {i, j}
            roofs.append(Roof(*((along, across) if axis == 0 else (across, along)), found).with_verges(top))
    for i, p in enumerate(planes):
        if single and i not in used and p.cells.sum() >= 16:
            axis = _SIDES[p.side][0]
            along, across = _span(p.cells, axis, 0.2), _span(p.cells, 1 - axis)
            roofs.append(Roof(*((along, across) if axis == 0 else (across, along)), {p.side: p}))
    return roofs


def _tiles(n: int, widths: list[int], shift: bool) -> list[int]:
    """Widths that add up to n. `shift`: the joints are not where those of the row below are."""
    out = []
    if shift and n > max(widths):
        out.append(next((w for w in sorted(widths) if w >= max(widths) / 2 and w < max(widths)), widths[-1]))
    while sum(out) < n:
        out.append(max(w for w in widths if w <= n - sum(out)))
    return out


def _runs(free: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, free.astype(int), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _roof_color(color: np.ndarray, top: np.ndarray, roof: Roof, kinds: list[str]) -> int:
    """The main colour of the planes; if the parts do not exist in it, the most similar one in which they do."""
    cells = sum(p.cells for p in roof.planes.values()) > 0
    found = color[(*np.nonzero(cells), top[cells] - 1)]
    found = found[(found >= 0) & (found < len(KEYS))]
    main = int(np.bincount(found).argmax()) if len(found) else KEYS.index('red')
    distance = color_distance(main)
    possible = [i for i, k in enumerate(KEYS) if all(min((w for _, w, _ in sizes(kind, k)), default=9) <= (2 if kind == 'corner' else 1)
                                                     for kind in kinds)]
    return min(possible, key=lambda i: distance[i])


def _build(occ: np.ndarray, color: np.ndarray, roof: Roof, taken: np.ndarray, glass: np.ndarray | None, eaves: bool):
    """(occ, color, parts) with this roof, or None if it does not work out."""
    steep = float(np.mean([p.steep for p in roof.planes.values()]))
    kind = min(PITCHES, key=lambda k: abs(np.log(steep * PITCHES[k][0] / PITCHES[k][1])))
    hipped = len(roof.planes) == 4
    if hipped and kind != 'slope':
        if not 1.8 < steep < 4.5:
            return None
        kind = 'slope'  # the only pitch with corners that are easy to get
    run, high = PITCHES[kind]
    deep = run + 1
    top = top_of(occ)
    box = [list(roof.x), list(roof.y)]
    paired = [axis for axis in (0, 1) if sum(_SIDES[s][0] == axis for s in roof.planes) == 2]
    for axis in paired:  # both halves need the same number of studs
        if (box[axis][1] - box[axis][0]) % 2:
            if box[axis][1] < WIDTH:
                box[axis][1] += 1
            elif box[axis][0] > 0:
                box[axis][0] -= 1
            else:
                box[axis][1] -= 1
    (x0, x1), (y0, y1) = box
    if min(x1 - x0, y1 - y0) < 3:
        return None
    main = _roof_color(color, top, roof, [kind, 'corner'] if hipped else [kind])
    widths = {main: sorted({w for _, w, _ in sizes(kind, KEYS[main])}), PANE: sorted({w for _, w, _ in sizes(kind, GLASS_COLOR)})}
    pane = np.zeros((WIDTH, WIDTH), bool)  # where the surface is glass
    if glass is not None and widths[PANE]:
        pane[top > 0] = glass[(*np.nonzero(top), top[top > 0] - 1)]

    # the lowest row: its surface is on average half its height above its bottom, where the plane meets the eaves
    starts = []
    for side, p in roof.planes.items():
        axis, sign = _SIDES[side]
        edge = box[axis][1] - run / 2 - 0.5 if sign > 0 else box[axis][0] + run / 2 - 0.5
        starts.append(p.height(edge) - 0.5 - (high + 0.5) / 2)
    z0 = int(round(np.mean(starts) / BRICK)) * BRICK
    # chimneys and the like stick out of the planes
    surface = roof.surface()
    inside = np.zeros((WIDTH, WIDTH), bool)
    inside[x0:x1, y0:y1] = True
    highest = int(np.median(top[inside & (top > 0)].astype(float).clip(0, None)[np.argsort(-top[inside & (top > 0)])[:8]]))
    verge = inside.copy()  # the ends that are no part of the planes
    rows = np.any([p.cells for p in roof.planes.values()], axis=0)
    if len(paired) == 1 and len(roof.planes) == 2:
        rows = rows.sum(paired[0]) >= 3
        verge &= ~(rows[None, :] if paired[0] == 0 else rows[:, None])
    else:
        verge[:] = False
    chimney = ndimage.binary_opening(inside & ~verge & (top > np.minimum(surface, highest) + 4), np.ones((2, 2)))
    if not chimney.any():
        highest = max(highest, 0)
    if z0 < 0 or z0 + high > HEIGHT:
        return None

    occ, color, parts = occ.copy(), color.copy(), []
    old = occ.copy()
    occ[:, :, z0:] &= ~inside[:, :, None] | chimney[:, :, None]
    for x, y in np.argwhere(chimney):  # it stands on the rest of the house
        occ[x, y, z0:top[x, y]] = True
        color[x, y, z0:top[x, y]] = np.where(color[x, y, z0:top[x, y]] < 0, color[x, y, top[x, y] - 1], color[x, y, z0:top[x, y]])

    def put(cells, z, t, c=main):  # ordinary cells of the shape
        new = cells & ~chimney
        occ[:, :, z:z + t] |= new[:, :, None]
        color[:, :, z:z + t] = np.where(new[:, :, None] & (color[:, :, z:z + t] < 0), c, color[:, :, z:z + t])

    area = [[x0, x1], [y0, y1]]
    step, z = 0, z0
    limit = min(HEIGHT, highest + 2)
    while z + high <= limit:
        need = [sum(_SIDES[s][0] == axis for s in roof.planes) * deep for axis in (0, 1)]
        if any(area[a][1] - area[a][0] < need[a] for a in (0, 1)):
            break
        blocked = chimney.copy()
        (ax0, ax1), (ay0, ay1) = area
        if hipped:
            for (x, y), side in (((ax1 - 2, ay1 - 2), '+x'), ((ax0, ay1 - 2), '+y'), ((ax0, ay0), '-x'), ((ax1 - 2, ay0), '-y')):
                if not blocked[x:x + 2, y:y + 2].any():
                    parts.append((2, 2, x, y, z, BRICK, 'corner' + side, main))
                    blocked[x:x + 2, y:y + 2] = True
        for side in roof.planes:
            axis, sign = _SIDES[side]
            row = slice(area[axis][1] - deep, area[axis][1]) if sign > 0 else slice(area[axis][0], area[axis][0] + deep)
            lo, hi = area[1 - axis]
            strip = (blocked[row, lo:hi] if axis == 0 else blocked[lo:hi, row].T)
            slanted = slice(row.start + 1, row.stop) if sign > 0 else slice(row.start, row.stop - 1)
            clear = (pane[slanted, lo:hi] if axis == 0 else pane[lo:hi, slanted].T).mean(0) >= 0.5
            for c, here in ((main, ~clear), (PANE, clear)):
                for a, b in _runs(~strip.any(0) & here):
                    at = lo + a
                    for w in _tiles(b - a, widths[c], step % 2 == 1):
                        size, place = ((deep, w), (row.start, at)) if axis == 0 else ((w, deep), (at, row.start))
                        parts.append((*size, *place, z, high, kind + side, c))
                        at += w
            # next to a chimney, where a slope does not fit
            rest = np.zeros((WIDTH, WIDTH), bool)
            view = rest[row, lo:hi] if axis == 0 else rest[lo:hi, row].T
            view[:, strip.any(0)] = ~strip[:, strip.any(0)]
            put(rest, z, high)
        # the inside of this row: what was there, and something under the whole of the next row
        core = np.zeros((WIDTH, WIDTH), bool)
        core[ax0:ax1, ay0:ay1] = True
        inner = core.copy()
        for side in roof.planes:
            axis, sign = _SIDES[side]
            cut = slice(area[axis][1] - deep, area[axis][1]) if sign > 0 else slice(area[axis][0], area[axis][0] + deep)
            (inner[cut] if axis == 0 else inner[:, cut])[...] = False
        for t in range(high):
            occ[:, :, z + t] |= inner & old[:, :, z + t]
        under = np.zeros((WIDTH, WIDTH), bool)
        for side in roof.planes:
            axis, sign = _SIDES[side]
            band = (slice(area[axis][1] - 2 * deep + 1, area[axis][1] - deep) if sign > 0
                    else slice(area[axis][0] + deep, area[axis][0] + 2 * deep - 1))
            (under[band] if axis == 0 else under[:, band])[...] = True
        put(under & inner, z, high)
        for side in roof.planes:
            axis, sign = _SIDES[side]
            area[axis][1 if sign > 0 else 0] -= sign * run
        step, z = step + 1, z + high
    if step < 2 and not (step and len(roof.planes) == 1):
        return None

    # the ridge
    (ax0, ax1), (ay0, ay1) = area
    rest = np.zeros((WIDTH, WIDTH), bool)
    rest[ax0:ax1, ay0:ay1] = True
    if len(roof.planes) == 2 and kind == 'slope' and area[paired[0]][1] - area[paired[0]][0] == 2 and z + BRICK <= limit:
        axis = paired[0]
        lo, hi = area[1 - axis]
        ridge = sorted({w for _, w, _ in sizes('ridge', KEYS[main])})
        free = ~(chimney[ax0:ax1, ay0:ay1].any(axis))
        if ridge and (ridge[0] == 1 or all((b - a) % 2 == 0 for a, b in _runs(free))):
            for a, b in _runs(free):
                at = lo + a
                for w in _tiles(b - a, ridge, False):
                    size, place = ((2, w), (ax0, at)) if axis == 0 else ((w, 2), (at, ay0))
                    parts.append((*size, *place, z, BRICK, 'ridge' + '+' + 'xy'[axis], main))
                    at += w
            rest[:] = False
    if rest.any() and z + PLATE <= limit:
        for k in range(z, limit):  # a wide flat top keeps its height
            level = rest & old[:, :, k]
            if k == z or level.sum() >= 0.5 * rest.sum() and min(ax1 - ax0, ay1 - ay0) > 4:
                put(rest, k, PLATE)
    # even eaves: the part that hangs over the walls gets a thickness in whole bricks
    for x, y in np.argwhere(inside & ~chimney) if eaves else ():
        if z0 and occ[x, y, z0 - 1]:
            low = z0 - 1
            while low and occ[x, y, low - 1]:
                low -= 1
            if z0 - low <= 9 and low:
                want = min(z0 - BRICK, int(round(low / BRICK)) * BRICK)
                if want < low:
                    color[x, y, want:low] = color[x, y, low]
                occ[x, y, want:z0] = True
                occ[x, y, low:want] = False
        elif z0 >= BRICK and not occ[x, y, :z0].any():  # the roof has been widened by a row here
            occ[x, y, z0 - BRICK:z0] = True
            color[x, y, z0 - BRICK:z0] = main
    if eaves and z0 >= BRICK:  # what is seen right under the lowest row has one colour
        for side in roof.planes:
            axis, sign = _SIDES[side]
            edge = box[axis][1] - 1 if sign > 0 else box[axis][0]
            line = (edge, slice(*box[1])) if axis == 0 else (slice(*box[0]), edge)
            there = occ[line][:, z0 - BRICK:z0]
            seen = color[line][:, z0 - BRICK:z0]
            plain = there & (seen >= 0) & (seen < len(KEYS)) & ~(glass[line][:, z0 - BRICK:z0] if glass is not None else False)
            if plain.any():
                color[line][:, z0 - BRICK:z0][plain] = np.bincount(seen[plain]).argmax()
    for h, w, x, y, pz, t, _, c in parts:
        cells = (slice(x, x + h), slice(y, y + w), slice(pz, pz + t))
        if taken[cells].any():
            return None
        occ[cells], color[cells] = True, c
    return occ, color, parts


def fit_roofs(occ: np.ndarray, color: np.ndarray, kind: str, taken: np.ndarray | None = None, glass: np.ndarray | None = None):
    """(occ, color, parts): the shape with its roofs made even, and the slopes they consist of. `kind` of object: see
    brickwish.text3d.caption.KINDS. The same planes are the windscreens of vehicles. `taken`: cells of parts that are already
    fixed; `glass`: cells that are a window."""
    taken = np.zeros_like(occ) if taken is None else taken.copy()
    parts = []
    for roof in find_roofs(occ, kind in ('building', 'vehicle')):
        if kind not in ('building', 'vehicle') and min(p.cells.sum() for p in roof.planes.values()) < 16:
            continue  # the tip of a rocket has four small planes
        r = _build(occ, color, roof, taken, glass, eaves=kind != 'vehicle')
        if r is None:
            continue
        occ, color, new = r
        parts += new
        for h, w, x, y, z, t, *_ in new:
            taken[x:x + h, y:y + w, z:z + t] = True
    return occ, color, parts
