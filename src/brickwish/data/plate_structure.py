"""
A structure of official parts of different heights and shapes: bricks, plates, slopes, windows (brickwish.data.parts).
Heights are counted in plates, a third of a brick.
"""
import re

import numpy as np

from brickwish.stability_analysis import StabilityConfig, brick_scores
from .brick_structure import Brick, BrickStructure
from .parts import BRICK, center_of_mass, masks, part_of

WIDTH, HEIGHT = 20, 60  # studs, plates
_LINE = re.compile(r'(\d+)x(\d+)x(\d+) \((\d+),(\d+),(\d+)\)(?: ([a-z]+\d*(?:[+-][xy])?))?')
_PHYSICS = StabilityConfig(world_dimension=(WIDTH, WIDTH, HEIGHT), brick_unit_height=0.0032)


class PlateStructure:
    def __init__(self, bricks: list[Brick]):
        """Raises ValueError for parts that do not exist, stick out of the grid or collide."""
        self.bricks = list(bricks)
        self.owner = np.full((WIDTH, WIDTH, HEIGHT), -1)  # which brick is in a cell
        self.parts = []
        for i, b in enumerate(self.bricks):
            part = part_of(b)
            if part is None:
                raise ValueError(f'no such part: {line(b)}')
            if b.x + b.h > WIDTH or b.y + b.w > WIDTH or b.z + b.t > HEIGHT or min(b.x, b.y, b.z) < 0:
                raise ValueError(f'out of bounds: {line(b)}')
            if (self.owner[box(b)] >= 0).any():
                raise ValueError(f'collision: {line(b)}')
            self.owner[box(b)] = i
            self.parts.append(part)

    def __len__(self):
        return len(self.bricks)

    def contacts(self) -> tuple[list[set[int]], list[set[int]]]:
        """For every brick, the bricks it is pushed onto, and those pushed onto it."""
        below, above = [set() for _ in self.bricks], [set() for _ in self.bricks]
        for i, b in enumerate(self.bricks):
            if b.z == 0:
                continue
            tubes = masks(b.h, b.w, b.shape)[1]
            for dx, dy in np.argwhere(tubes):
                j = self.owner[b.x + dx, b.y + dy, b.z - 1]
                if j >= 0 and masks(self.bricks[j].h, self.bricks[j].w, self.bricks[j].shape)[0][
                        b.x + dx - self.bricks[j].x, b.y + dy - self.bricks[j].y]:
                    below[i].add(int(j))
                    above[j].add(i)
        return below, above

    def grounded(self, carriers=()) -> set[int]:
        """The bricks connected to one on the ground, or to one of the `carriers` (bricks with the wheels) if there are any:
        without them the others would stay on the table."""
        below, above = self.contacts()
        seen = set(carriers) or {i for i, b in enumerate(self.bricks) if b.z == 0}
        stack = list(seen)
        while stack:
            i = stack.pop()
            new = (below[i] | above[i]) - seen
            seen |= new
            stack.extend(new)
        return seen

    def scores(self, supports: dict | None = None) -> np.ndarray:
        """Load per brick: 1 = it falls, [0, 1) = share of what its studs can hold. `supports`: see brickwish.wheels.supports."""
        data = []
        for b, part in zip(self.bricks, self.parts):
            studs, tubes = masks(b.h, b.w, b.shape)
            grams = part['grams'] * (1.28 if b.shape and b.shape.startswith('window') else 1)  # the frame and its glass
            data.append(dict(x=b.x, y=b.y, z=b.z, h=b.h, w=b.w, t=b.t, studs=studs, tubes=tubes, mass=grams / 1000,
                             off=center_of_mass(b.h, b.w, b.shape)))
        return brick_scores(data, _PHYSICS.world_dimension, _PHYSICS, supports)[0]

    def is_stable(self, supports: dict | None = None) -> bool:
        if not self.bricks or len(self.grounded()) < len(self.bricks):
            return False
        return bool(self.scores(supports).max() < 1)

    def to_txt(self) -> str:
        return ''.join(line(b) + '\n' for b in self.bricks)

    @classmethod
    def from_txt(cls, text: str):
        """Reads the text of `to_txt`, and that of a BrickStructure, whose layers are one brick high."""
        rows = [r.strip() for r in text.split('\n') if r.strip()]
        bricks = []
        for r in rows:
            m = _LINE.fullmatch(r)
            if m:
                h, w, t, x, y, z = map(int, m.group(1, 2, 3, 4, 5, 6))
                bricks.append(Brick(h=h, w=w, x=x, y=y, z=z, t=t, shape=m.group(7)))
            else:
                bricks.append(in_plates(Brick.from_txt(r)))
        return cls(bricks)

    @classmethod
    def from_bricks(cls, structure: BrickStructure, shapes: list[str | None] | None = None):
        return cls([in_plates(b, s) for b, s in zip(structure.bricks, shapes or [None] * len(structure.bricks))])


def in_plates(b: Brick, shape: str | None = None) -> Brick:
    return Brick(h=b.h, w=b.w, x=b.x, y=b.y, z=b.z * BRICK, t=BRICK, shape=shape)


def box(b: Brick) -> tuple[slice, slice, slice]:
    return slice(b.x, b.x + b.h), slice(b.y, b.y + b.w), slice(b.z, b.z + b.t)


def line(b: Brick) -> str:
    return f'{b.h}x{b.w}x{b.t} ({b.x},{b.y},{b.z})' + (f' {b.shape}' if b.shape else '')
