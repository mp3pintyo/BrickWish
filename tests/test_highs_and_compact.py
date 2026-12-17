"""Tests for the licence-free HiGHS stability solver, the compact brick language and the fast-decoding helpers."""
import numpy as np
import pytest

from brickwish.data import Brick, BrickStructure
from brickwish.data.brick_library import brick_library
import brickwish.stability_analysis.highs_stability as hs
from brickwish.models.compact import CompactVocab
from brickwish.models.fast_decoding import valid_placements, library_dimensions


def score(txt):
    return hs.stability_score_highs(BrickStructure.from_txt(txt).to_json(), brick_library)[0]


@pytest.mark.parametrize('txt, unstable', [
    ('2x4 (0,0,0)\n', False),
    ('2x4 (0,0,0)\n2x4 (0,0,1)\n2x4 (0,0,2)\n', False),
    ('2x4 (0,0,0)\n2x4 (0,2,1)\n', False),  # half overhang held by the knobs
    ('2x4 (0,0,0)\n2x4 (5,5,1)\n', True),  # floating brick
    ('1x1 (0,0,0)\n1x1 (0,7,0)\n1x8 (0,0,1)\n', False),  # bridge
])
def test_highs_basic_physics(txt, unstable):
    assert (score(txt).max() >= 1) == unstable


def test_highs_staircase_tips_over():
    # 1x2 bricks shifted by one stud per layer: the top of a tall staircase cannot be held by the knob clutch
    s = score(''.join(f'1x2 (0,{k},{k})\n' for k in range(12)))
    per_layer = [s[:, :, z].max() >= 1 for z in range(12)]
    assert not any(per_layer[:4]) and all(per_layer[-3:])


def test_highs_lp_optimum_satisfies_complementarity():
    """The LP drops the n*f == 0 constraints of the Gurobi model; at the optimum they must hold anyway."""
    score('2x4 (0,0,0)\n2x4 (0,2,1)\n1x4 (1,4,2)\n1x1 (1,7,3)\n')
    assert hs.last_solve_info['max_complementarity'] < 1e-9


def test_stability_scores_default_solver_is_highs():
    bs = BrickStructure.from_txt('2x4 (0,0,0)\n2x4 (0,2,1)\n')
    assert bs.is_stable()  # works without a Gurobi licence


def test_valid_placements_matches_bruteforce():
    rng = np.random.default_rng(0)
    bs = BrickStructure([])
    for _ in range(30):
        h, w = library_dimensions()[rng.integers(14)]
        b = Brick(h=h, w=w, x=int(rng.integers(0, 20 - h + 1)), y=int(rng.integers(0, 20 - w + 1)),
                  z=int(rng.integers(0, 3)))
        if not bs.brick_collides(b):
            bs.add_brick(b)
    valid = valid_placements(bs.voxel_occupancy, library_dimensions())
    for (h, w), v in valid.items():
        for _ in range(200):
            x, y, z = (int(t) for t in rng.integers(0, 20, 3))
            b = Brick(h=h, w=w, x=x, y=y, z=z)
            expected = bs.brick_in_bounds(b) and not bs.brick_collides(b)
            assert v[x, y, z] == expected


class _FakeTokenizer:
    """Maps compact token strings to ids, enough for CompactVocab.bind()."""
    unk_token_id = -1

    def __init__(self, tokens):
        self.map = {t: 1000 + i for i, t in enumerate(tokens)}

    def convert_tokens_to_ids(self, toks):
        if isinstance(toks, str):
            return self.map.get(toks, self.unk_token_id)
        return [self.map.get(t, self.unk_token_id) for t in toks]


def test_compact_roundtrip_and_mask():
    v = CompactVocab()
    v.bind(_FakeTokenizer(v.all_tokens))
    bs = BrickStructure.from_txt('2x4 (0,0,0)\n1x2 (5,5,0)\n2x2 (0,0,1)\n4x1 (3,3,3)\n')
    ids = v.encode(bs)
    assert ids.count(v.up_id) == 3
    z, out = 0, []
    for i in ids:
        if i == v.up_id:
            z += 1
            continue
        h, w, x, y = v.id_to_brick[i]
        out.append(Brick(h=h, w=w, x=x, y=y, z=z))
    assert out == bs.bricks
    valid = valid_placements(bs.voxel_occupancy, v.dims)
    mask = v.valid_token_mask(valid, 0)
    occupied_tok = v.index[(2, 4)][0, 0]
    assert not mask[occupied_tok] and mask[v.index[(2, 4)][10, 10]]


def test_dihedral_augmentation_preserves_validity_and_stability():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location(
        'train_compact', pathlib.Path(__file__).parents[1] / 'tools' / 'train_compact.py')
    tc = importlib.util.module_from_spec(spec); spec.loader.exec_module(tc)
    v = CompactVocab()
    v.bind(_FakeTokenizer(v.all_tokens))
    eot = -7
    # an L-shaped overhang that is stable only thanks to the brick on top; touches the grid border
    bs = BrickStructure.from_txt('1x2 (18,16,0)\n2x4 (0,0,0)\n2x6 (0,2,1)\n1x8 (1,12,2)\n2x2 (0,6,2)\n')
    arr = tc.structure_array(bs)
    assert tc.transform_tokens(arr, 0, v, eot) == v.encode(bs) + [eot]
    base_stable = bs.is_stable()
    seen = set()
    for k in range(8):
        ids = tc.transform_tokens(arr, k, v, eot)
        assert ids[-1] == eot
        z, bricks = 0, []
        for i in ids[:-1]:
            if i == v.up_id:
                z += 1
                continue
            h, w, x, y = v.id_to_brick[i]
            bricks.append(Brick(h=h, w=w, x=x, y=y, z=z))
        t = BrickStructure(bricks)
        assert len(t.bricks) == len(bs.bricks) and not t.has_collisions() and not t.has_out_of_bounds_bricks()
        key = [(b.z, -b.x, -b.y) for b in t.bricks]
        assert key == sorted(key)
        assert t.is_stable() == base_stable
        seen.add(tuple(ids))
    assert len(seen) == 8


def test_instruction_steps_are_buildable():
    from brickwish.instructions import plan_steps, steps_to_ldr
    from brickwish.data import PlateStructure
    # a table whose top layer is partly held from above: the 1x2 at z=2 hangs under the 2x6 at z=3
    txt = ('2x2 (0,0,0)\n2x2 (0,4,0)\n2x2 (0,0,1)\n2x2 (0,4,1)\n1x2 (2,2,2)\n2x6 (0,0,2)\n2x6 (1,0,3)\n')
    bs = PlateStructure.from_txt(txt)
    steps = plan_steps(bs, max_per_step=2)
    order = [i for s in steps for i in s.bricks]
    assert sorted(order) == list(range(len(bs.bricks)))
    assert all(len(s.bricks) <= 2 for s in steps)
    below, above = bs.contacts()
    placed = set()
    for s in steps:
        for i in s.bricks:
            b = bs.bricks[i]
            on_ground_or_below = b.z == 0 or below[i] & placed
            assert on_ground_or_below or above[i] & placed, 'brick placed without touching the build'
            assert (i in s.from_below) == (not on_ground_or_below)
        placed |= set(s.bricks)
    assert [bs.bricks[i] for s in steps for i in s.from_below] == [bs.bricks[4]]  # the hanging 1x2
    assert all(s.stable is not None for s in steps)
    ldr = steps_to_ldr(bs, steps)
    assert ldr.count('0 STEP') == len(steps) and ldr.count('\n1 ') + ldr.startswith('1 ') == len(bs.bricks)


def test_colour_tokens_roundtrip_and_augmentation():
    import importlib.util, pathlib
    from brickwish.models.compact import COLOR_KEYS
    spec = importlib.util.spec_from_file_location(
        'train_compact', pathlib.Path(__file__).parents[1] / 'tools' / 'train_compact.py')
    tc = importlib.util.module_from_spec(spec); spec.loader.exec_module(tc)
    v = CompactVocab(colors=True)
    v.bind(_FakeTokenizer(v.all_tokens))
    plain = CompactVocab()
    plain.bind(_FakeTokenizer(CompactVocab(colors=True).all_tokens))  # colour tokens present -> colour model
    assert plain.colors and len(plain.color_ids) == len(COLOR_KEYS)
    bs = BrickStructure.from_txt('1x2 (5,5,0)\n2x4 (0,0,0)\n2x2 (0,0,1)\n')  # dataset order (z, -x, -y)
    cols = ['yellow', 'brown', 'red']
    ids = v.encode(bs, cols)
    assert len(ids) == 2 * len(bs.bricks) + 1  # brick, colour, brick, colour, <up>, brick, colour
    assert [v.color_id_to_key[i] for i in ids if i in v.color_id_to_key] == cols
    assert [v.color_id_to_key[i] for i in v.encode(bs) if i in v.color_id_to_key] == ['none'] * 3
    eot = -7
    arr = tc.structure_array(bs, cols)
    assert tc.transform_tokens(arr, 0, v, eot) == ids + [eot]
    for k in range(8):  # every brick keeps its colour under rotation / mirroring
        out = tc.transform_tokens(arr, k, v, eot)[:-1]
        pairs = [(v.id_to_brick[a][:2], v.color_id_to_key[b]) for a, b in zip(out, out[1:])
                 if a in v.id_to_brick and b in v.color_id_to_key]
        assert sorted(c for _, c in pairs) == sorted(cols)
        dims = {c: hw for hw, c in pairs}
        assert {tuple(sorted(dims[c])) for c in cols} == {(2, 4), (1, 2), (2, 2)}
