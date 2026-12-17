"""
Detailing pass for the language models, which write rectangular bricks only: their finished, stable structure -> official parts in
colours they were made in, with slopes and round bricks where they fit. Every part keeps the footprint and height of the brick
it replaces and loses no connection, so the structure stays as stable as the physics check found it.

- **Round brick 1x1**: a 1x1 brick in a free-standing column of 1x1 bricks (legs, trunks, posts).
- **Slope 45**: the edge of a step, such as that of a roof. The outer row has nothing on top and nothing in front of it.
- **Inverted slope 45**: the same from below, with nothing under the outer row.

An edge gets slopes along its whole length or not at all: single slopes between bricks look as if they were there by mistake.
"""
import numpy as np

from brickwish.data import BrickStructure
from brickwish.data.parts import BRICK, DIRECTIONS, existing_color, find_part


def detail(structure: BrickStructure, colors: list[str | None] | None = None) -> tuple[list[str | None], list[str | None]]:
    """(shapes, colours) per brick, see brickwish.data.parts. Colours stay unless the part was never made in them."""
    bricks = structure.bricks
    shapes: list[str | None] = [None] * len(bricks)
    colors = list(colors or shapes)
    d = structure.world_dim
    own = np.full((d + 2, d + 2, d + 2), -1)  # one empty cell around everything
    for i, b in enumerate(bricks):
        own[b.x + 1:b.x + b.h + 1, b.y + 1:b.y + b.w + 1, b.z + 1] = i
    occ = own >= 0

    for i, b in enumerate(bricks):
        if b.h == b.w == 1 and find_part('round', 1, 1, BRICK, colors[i]):
            x, y, z = b.x + 1, b.y + 1, b.z + 1
            alone = not (occ[x - 1, y, z] or occ[x + 1, y, z] or occ[x, y - 1, z] or occ[x, y + 1, z])
            column = [bricks[own[x, y, k]] for k in (z - 1, z + 1) if occ[x, y, k]]
            if alone and any(c.h == c.w == 1 for c in column):
                shapes[i] = 'round'

    def cells(b, direction):
        """(outer row, inner row) of a brick that is two studs deep in this direction, as places in `own`."""
        dx, dy = DIRECTIONS[direction]
        if (b.h if dx else b.w) != 2:
            return None
        rows = []
        for outer in (True, False):
            if dx:
                x = b.x + 1 + (outer == (dx > 0))
                rows.append([(x, b.y + 1 + k) for k in range(b.w)])
            else:
                y = b.y + 1 + (outer == (dy > 0))
                rows.append([(b.x + 1 + k, y) for k in range(b.h)])
        return rows

    for kind, up in (('slope', 1), ('inv', -1)):
        for direction, (dx, dy) in DIRECTIONS.items():
            free = occ & ~np.roll(occ, (-dx, -dy), (0, 1)) & ~np.roll(occ, -up, 2)
            if kind == 'inv':
                free[:, :, 1] = False  # it stands on the table
            fits = {}  # brick -> its outer row
            for i, b in enumerate(bricks):
                rows = cells(b, direction)
                if rows is None or shapes[i] or not find_part(kind, 2, len(rows[0]), BRICK, colors[i]):
                    continue
                if all(free[x, y, b.z + 1] for x, y in rows[0]) and any(occ[x, y, b.z + 1 + up] for x, y in rows[1]):
                    fits[i] = rows[0]
            ok = np.zeros_like(occ)
            for i, row in fits.items():
                for x, y in row:
                    ok[x, y, bricks[i].z + 1] = True
            for i, row in fits.items():
                z = bricks[i].z + 1
                whole = True
                for (x, y), step in ((row[0], -1), (row[-1], 1)):  # on to both ends of the edge
                    while free[x, y, z]:
                        whole &= bool(ok[x, y, z])
                        x, y = x + step * abs(dy), y + step * abs(dx)
                if whole:
                    shapes[i] = kind + direction
    for i, b in enumerate(bricks):
        if colors[i] and not shapes[i]:
            colors[i] = existing_color(colors[i], 'brick', *sorted((b.h, b.w)), BRICK)
    return shapes, colors
