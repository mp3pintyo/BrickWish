"""
Assembly instructions for a structure of official parts: a build order a person can follow, grouped into small steps.

Building strictly layer by layer does not work for every structure: some bricks are held only by the brick above
them (about 9 % of the bricks in StableText2Brick). Such a brick can only be clicked on from below once the brick
above it is in place. The planner therefore places a brick as soon as it touches (stud contact, above or below) the
part that is already built, lowest first, and groups neighbours of about the same height into steps. A brick waits for everything
that belongs under it.

Each step can optionally be checked with the physics model: if the partial build is not stable on its own (e.g. an
overhang whose counterweight comes later), the step is flagged so the instructions can tell the builder to hold it.

The wheels of a vehicle (brickwish.wheels) are pushed on in a last step of their own: until then the body stands on the table.
"""
from dataclasses import dataclass, field

import math

import numpy as np

from brickwish.data import Brick, PlateStructure
from brickwish.data.parts import BRICK
from brickwish.ldraw import ldr_line
from brickwish.wheels import ldr_wheel, supports


@dataclass
class Step:
    bricks: list[int]                      # indices into the structure's brick list, in placement order
    z: int                                 # height of the lowest brick in this step, in plates
    from_below: list[int] = field(default_factory=list)  # bricks attached under an already placed brick
    stable: bool | None = None             # is the build stable after this step (None: not checked)
    wheels: list[dict] = field(default_factory=list)     # pushed on in this step

    def to_json(self) -> dict:
        return dict(bricks=self.bricks, z=self.z, from_below=self.from_below, stable=self.stable,
                    **(dict(wheels=self.wheels) if self.wheels else {}))


def _center(b: Brick) -> tuple[float, float]:
    return b.x + b.h / 2, b.y + b.w / 2


def is_stable(bricks: list[Brick]) -> bool:
    """For another process."""
    return PlateStructure(bricks).is_stable()


def plan_steps(structure: PlateStructure, max_per_step: int = 6, check_stability: bool = True,
               executor=None, wheels: list[dict] | None = None) -> list[Step]:
    """`executor`: a ProcessPoolExecutor for the physics checks. Threads would not help: the LP solver keeps the
    interpreter lock while it works, so they run one after the other and stall the whole process."""
    bricks = structure.bricks
    n = len(bricks)
    if n == 0:
        return []
    below, above = structure.contacts()
    under = [set(np.unique(structure.owner[b.x:b.x + b.h, b.y:b.y + b.w, :b.z]).tolist()) - {-1} for b in bricks]
    placed = np.zeros(n, dtype=bool)
    steps: list[Step] = []

    def available() -> list[int]:
        return [i for i in range(n) if not placed[i]
                and (bricks[i].z == 0 or any(placed[j] for j in below[i]) or any(placed[j] for j in above[i]))]

    while not placed.all():
        cand = available()
        if not cand:  # disconnected leftovers (should not happen for stable structures): place them bottom-up
            cand = [i for i in range(n) if not placed[i]]
            z = min(bricks[i].z for i in cand)
            cand = [i for i in cand if bricks[i].z == z]
        z = min(bricks[i].z for i in cand)
        layer = [i for i in cand if bricks[i].z == z]
        # bricks resting on something come before bricks clicked on from below
        supported = [i for i in layer if bricks[i].z == 0 or any(placed[j] for j in below[i])]
        if supported:  # with those a plate or two higher
            supported += [i for i in cand if z < bricks[i].z < z + BRICK and any(placed[j] for j in below[i]) and all(placed[j] for j in under[i])]
        group_from = supported or layer
        # balanced step sizes: 7 bricks -> 4 + 3 instead of 6 + 1, 13 -> 5 + 4 + 4 instead of 6 + 6 + 1
        size = math.ceil(len(group_from) / math.ceil(len(group_from) / max_per_step))
        # grow a spatially compact group: start at the corner-most brick, add nearest neighbours
        start = min(group_from, key=lambda i: (bricks[i].x, bricks[i].y))
        chosen = [start]
        rest = [i for i in group_from if i != start]
        while rest and len(chosen) < size:
            cx = np.mean([_center(bricks[i])[0] for i in chosen])
            cy = np.mean([_center(bricks[i])[1] for i in chosen])
            nxt = min(rest, key=lambda i: (_center(bricks[i])[0] - cx) ** 2 + (_center(bricks[i])[1] - cy) ** 2)
            chosen.append(nxt)
            rest.remove(nxt)
        from_below = [i for i in chosen if not (bricks[i].z == 0 or any(placed[j] for j in below[i]))]
        placed[chosen] = True
        steps.append(Step(bricks=chosen, z=z, from_below=from_below))

    if check_stability:
        prefixes, order = [], []
        for s in steps:
            order = order + s.bricks
            prefixes.append([bricks[i] for i in order])
        for s, f in zip(steps, (executor.map if executor else map)(is_stable, prefixes)):
            s.stable = f
    if wheels:
        stable = bool(structure.is_stable(supports=supports(structure, wheels))) if check_stability else None
        steps.append(Step(bricks=[], z=min(w['z'] for w in wheels), stable=stable, wheels=list(wheels)))
    return steps


def steps_to_ldr(structure: PlateStructure, steps: list[Step], colors: list | None = None) -> str:
    """LDraw file with one STEP per instruction step (opens step by step in LPub3D, Stud.io, LeoCAD...).
    `colors`: palette keys aligned with structure.bricks (optional)."""
    out = []
    for s in steps:
        out.extend(ldr_line(structure.bricks[i], colors[i] if colors else None) for i in s.bricks)
        out.extend(ldr_wheel(w) for w in s.wheels)
        out.append('0 STEP\n')
    return ''.join(out)
