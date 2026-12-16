"""Real wheels on vehicles (brickwish.wheels): found, fitted, held by the bricks, and part of the guide and the LDraw file."""
import json
import math

import numpy as np
import pytest

from brickwish import mesh_to_bricks as m2b
from brickwish.data import BrickStructure
from brickwish.data.brick_library import brick_library
from brickwish.data.colors import KEYS
from brickwish.detailing import ldr_line
from brickwish.instructions import plan_steps, steps_to_ldr
from brickwish.wheels import TYRES, _beams, fit_wheels, pin_bricks, pin_shapes, supports

RED, BLACK, WHITE = (KEYS.index(k) for k in ('red', 'black', 'white'))


def car(width=11, wheel=4, between=10, tyre=BLACK):
    """Voxels of a simple car that is long along x: wheels of 4x3 cells, flush with the sides."""
    occ, color = np.zeros((20, 20, 20), bool), np.full((20, 20, 20), -1)
    y = slice(3, 3 + width)
    occ[:, y, 1:5] = True
    occ[5:15, y, 5:7] = True
    color[occ] = RED
    for x in (1, 1 + between):
        for side in (slice(3, 5), slice(1 + width, 3 + width)):
            occ[x:x + wheel, side, 0:3] = True
            color[x:x + wheel, side, 0:3] = tyre
    return occ, color


def laid(occ, color):
    r = m2b.lay_bricks(*(f := fit_wheels(occ, color))[:2], 8, 0.1, 0, *f[2:])
    return m2b.to_structure(r['bricks']), r


@pytest.mark.parametrize('width', [8, 9, 10, 11, 12, 13, 14, 16])
def test_a_car_stands_on_four_wheels(width):
    structure, r = laid(*car(width))
    assert r['stable'] and len(r['wheels']) == 4 and structure.is_connected()
    assert len(pin_bricks(structure, r['wheels'])) == 4
    assert structure.stability_scores(supports=supports(structure, r['wheels'])).max() < 0.5


def test_along_y_it_is_the_same_car():
    occ, color = car()
    a, b = fit_wheels(occ, color), fit_wheels(occ.transpose(1, 0, 2), color.transpose(1, 0, 2))
    assert (a[0].transpose(1, 0, 2) == b[0]).all() and {w['dir'] for w in b[3]} == {'+x', '-x'}
    assert m2b.lay_bricks(*b[:2], 8, 0.1, 0, *b[2:])['stable']


def test_no_brick_is_in_the_way_of_a_wheel():
    body, _, _, wheels = fit_wheels(*car())
    for w in wheels:
        radius, outside = TYRES[w['tyre']]['diameter'] / 2, (w['y'] - 2, w['y']) if w['dir'] == '-y' else (w['y'], w['y'] + 2)
        for x, _, z in np.argwhere(body[:, slice(*outside)]):
            dx = max(0, x * 8 - w['x'] * 8, w['x'] * 8 - (x + 1) * 8)
            assert math.hypot(dx, max(0, z * 9.6 - 5.6)) > radius


def test_without_clear_wheels_nothing_changes():
    assert fit_wheels(*car(tyre=WHITE)) is None  # nothing dark
    assert fit_wheels(*car(between=4)) is None  # one long dark block on every side
    occ, color = car()
    color[:, 8:] = np.where(color[:, 8:] == BLACK, RED, color[:, 8:])
    assert fit_wheels(occ, color) is None  # on one side only


def test_beams_are_bricks_that_exist_and_grip_both_pin_bricks():
    sizes = {(b['height'], b['width']) for b in brick_library.values()}
    for width in range(4, 17):
        beams = _beams(width)
        assert all((h, w) in sizes and 0 <= y and y + w <= width for h, w, _, y in beams)
        for pin in ((0, 1), (width - 2, width - 1)):
            assert any(all(y <= p < y + w for p in pin) and w >= 4 for _, w, _, y in beams)


def test_a_load_outside_of_the_supports_tips_over():
    tower = BrickStructure.from_txt('2x2 (0,0,0)\n2x6 (0,0,1)\n')
    assert tower.is_stable()
    # its centre of mass is at y = 2.5
    assert tower.stability_scores(supports={0: [(1, -1), (1, 3)]}).max() < 1
    assert tower.stability_scores(supports={0: [(1, -1), (1, 2)]}).max() == 1


def test_wheels_come_last_in_the_guide_and_in_the_file():
    structure, r = laid(*car())
    steps = plan_steps(structure, wheels=r['wheels'])
    assert steps[-1].to_json() == dict(bricks=[], z=0, from_below=[], stable=True, wheels=r['wheels'])
    assert 'wheels' not in steps[0].to_json()
    ldr = steps_to_ldr(structure, steps, shapes=pin_shapes(structure, r['wheels']))
    last = ldr.split('0 STEP\n')[-2]
    assert last.count('55981.dat') == last.count(TYRES[r['wheels'][0]['tyre']]['part']) == 4
    assert ldr.count('6232.dat') == 4 and ldr.count('55981.dat') == 4


@pytest.mark.parametrize('direction, pin', [('+x', (1, 0)), ('-x', (-1, 0)), ('+y', (0, 1)), ('-y', (0, -1))])
def test_the_pin_points_to_the_wheel(direction, pin):
    brick = BrickStructure.from_txt('2x2 (4,6,0)\n').bricks[0]
    line = ldr_line(brick, 'pin' + direction, 4).split()
    matrix = np.array([float(v) for v in line[5:14]]).reshape(3, 3)
    assert line[2:5] == ['100', '0', '140'] and line[-1] == '6232.dat'
    assert tuple(matrix @ (1, 0, 0)) == (pin[0], 0, pin[1])  # the pin of the part points along its +x


def test_the_server_knows_the_wheels():
    from brickwish.webui import server
    structure, r = laid(*car())
    plan = server.instructions(server.InstructionsIn(txt=structure.to_txt(), wheels=r['wheels'], check=False))
    assert plan['steps'][-1]['wheels'] == r['wheels']
    assert sum(str(s).startswith('pin') for s in plan['shapes']) == 4
    assert plan['ldr_plain'].count('6232.dat') == 4
    checked = server.stability(server.StructureIn(txt=structure.to_txt(), wheels=r['wheels']))
    assert checked['stable'] and len(checked['scores']) == len(structure)
    nowhere = [dict(r['wheels'][0], x=19)]
    assert server.detail_shapes(server.StructureIn(txt=structure.to_txt(), wheels=nowhere)).status_code == 400
    assert json.loads(server.detail_shapes(server.StructureIn(txt=structure.to_txt(), wheels=nowhere)).body)['error']
