"""Official parts only: the catalogue, plates, roofs, windows, the LDraw file and the wanted list for BrickLink."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from brickwish import layout, mesh_to_bricks as m2b
from brickwish.bricklink import wanted_items, wanted_list
from brickwish.data import PlateStructure
from brickwish.data.colors import BRICKLINK, KEYS, TRANS_KEYS
from brickwish.data.parts import BRICK, DIRECTIONS, PARTS, existing_color, footprints, kind_of, masks, part_of
from brickwish.ldraw import ldr_line

RED, BLUE, WHITE, LIGHT_BLUE = (KEYS.index(k) for k in ('red', 'blue', 'white', 'medium_blue'))


def house(roof=RED, glass=LIGHT_BLUE):
    """Cells of a white house: 14 x 12 studs, walls two studs thick, windows of 4 x 3 bricks, a 45 degree gable roof."""
    occ, color = np.zeros((20, 20, 60), bool), np.full((20, 20, 60), -1)
    occ[3:17, 4:16, :21] = True
    occ[5:15, 6:14, 3:21] = False
    color[occ] = WHITE
    for y in (4, 15):
        color[6:10, y, 6:15] = glass
    for k in range(7):
        occ[2:18, 3 + k:17 - k, 21 + BRICK * k:24 + BRICK * k] = True
        color[2:18, 3 + k:17 - k, 21 + BRICK * k:24 + BRICK * k] = roof
    return occ, color


def build(occ, color, kind):
    r = m2b.lay_parts(occ, color, kind, 8, 0.1, 0, False)
    return r, layout.to_structure(r['bricks'])


def test_the_catalogue_is_complete():
    assert {c for p in PARTS for c in p['colors']} <= set(BRICKLINK) and set(BRICKLINK) == set(KEYS + TRANS_KEYS)
    assert all(p['bricklink'] and p['ldraw'].endswith('.dat') and p['grams'] > 0 and p['colors'] for p in PARTS)
    for color in KEYS + TRANS_KEYS:  # any shape can be built in any colour
        assert (1, 1) in footprints('brick', color) and (1, 1) in footprints('plate', color)
    assert existing_color('red', 'brick', 2, 4, 3) == 'red'


def test_text_of_a_structure():
    text = '2x4x3 (0,0,0)\n2x2x1 (0,0,3)\n2x2x3 (0,2,3) slope+y\n'
    assert PlateStructure.from_txt(text).to_txt() == text
    assert PlateStructure.from_txt('2x4 (1,2,3)\n').to_txt() == '2x4x3 (1,2,9)\n'  # from before the plates
    for wrong in ('5x5x3 (0,0,0)', '2x4x3 (0,17,0)', '2x2x3 (0,0,0)\n2x2x3 (1,1,0)', '2x3x3 (0,0,0) slope+x9'):
        with pytest.raises(ValueError):
            PlateStructure.from_txt(wrong)


def test_a_part_holds_only_where_it_has_studs():
    on_the_slope = PlateStructure.from_txt('2x2x3 (0,0,0) slope+x\n1x2x1 (1,0,3)\n')
    on_the_studs = PlateStructure.from_txt('2x2x3 (0,0,0) slope+x\n1x2x1 (0,0,3)\n')
    assert len(on_the_slope.grounded()) == 1 and not on_the_slope.is_stable()
    assert on_the_studs.is_stable()


def test_plates_follow_the_shape_more_closely_than_bricks():
    occ = np.zeros((20, 20, 60), bool)
    occ[4:12, 4:12, :10] = True  # three bricks and a plate high
    r, structure = build(occ, np.where(occ, RED, -1), 'object')
    assert r['stable'] and (structure.owner >= 0).sum() == occ.sum()
    assert {b.t for b in structure.bricks} == {1, 3}


def test_a_roof_is_made_of_slopes():
    r, structure = build(*house(), 'building')
    assert r['stable'] and not layout.check_parts(r['bricks'])
    top = np.full((20, 20), -1)
    for z in range(60):
        top = np.where(structure.owner[:, :, z] >= 0, structure.owner[:, :, z], top)
    seen = [structure.bricks[i] for x in range(2, 18) for i in (*top[x, 3:8], *top[x, 12:17])]
    assert all(kind_of(b.shape) == 'slope' for b in seen)
    assert {b.shape for b in seen[:80]} == {'slope-y', 'slope+y'}


def test_a_roof_reaches_its_ends():
    occ, color = house()
    top = np.where(occ.any(2), 60 - occ[:, :, ::-1].argmax(2), 0)
    first = int(np.flatnonzero(top[:, 10] > 30)[0])
    # a raised edge along one gable, and at the other end one half of the roof is a stud shorter
    ys = np.flatnonzero(top[first])
    for y in ys:
        occ[first, y, :top[first, y] + 3] |= top[first, y] > 20
        color[first, y][occ[first, y] & (color[first, y] < 0)] = color[first, y, top[first, y] - 1]
    last = int(np.flatnonzero(top[:, 10] > 30)[-1])
    occ[last, :10, 20:] = False
    r, structure = build(occ, color, 'building')
    assert r['stable']
    for x in (first, last):
        assert {kind_of(b.shape) for b in structure.bricks if b.shape and b.x <= x < b.x + b.h} >= {'slope'}
        sides = {b.shape for b in structure.bricks if kind_of(b.shape) == 'slope' and b.x <= x < b.x + b.h}
        assert sides == {'slope-y', 'slope+y'}


def test_windows_are_real_windows():
    r, structure = build(*house(), 'building')
    windows = [b for b in structure.bricks if kind_of(b.shape) == 'window']
    assert sum(b.h * b.w * b.t for b in windows) == 2 * 4 * 9 and {b.shape for b in windows} == {'window-y', 'window+y'}
    for b in windows:  # nothing in front, a free cell behind
        dx, dy = DIRECTIONS[b.shape[-2:]]
        assert (structure.owner[b.x + dx, b.y + dy, b.z:b.z + b.t] < 0).all()
        assert (structure.owner[b.x - dx, b.y - dy, b.z:b.z + b.t] < 0).all()
    # an animal of the same colours has none
    r, _ = build(*house(), 'mammal')
    assert not any(b[7] in TRANS_KEYS or kind_of(b[6]) == 'window' for b in r['bricks'])


@pytest.mark.parametrize('color', range(len(KEYS)))
def test_only_parts_that_were_made_in_their_colour(color):
    r, _ = build(*house(roof=color), 'building')
    assert r['stable'] and layout.check_parts(r['bricks']) == []


def test_wanted_list():
    structure = PlateStructure.from_txt('2x4x3 (0,0,0)\n4x2x3 (4,0,0)\n4x1x9 (4,0,3) window-y\n')
    wheel = dict(x=0, y=0, z=0, dir='+x', tyre='24x14')
    items, recolored = wanted_items(structure, ['red', 'red', 'white'], [wheel, wheel])
    assert dict(items) == {('3001', 'red'): 2, ('60594', 'white'): 1, ('60603', 'trans_light_blue'): 1,
                           ('55981', 'light_gray'): 2, ('89201', 'black'): 2} and recolored == 0
    xml, _ = wanted_list(structure, ['red', 'red', 'white'])
    root = ET.fromstring(xml)
    assert xml.startswith('<INVENTORY>') and root.find("ITEM[ITEMID='3001']/COLOR").text == '5'
    assert root.find("ITEM[ITEMID='3001']/MINQTY").text == '2' and {i.text for i in root.iter('ITEMTYPE')} == {'P'}
    # a part that was never made in its colour is listed in the most similar one that was
    part, color = next((p, c) for p in PARTS for c in KEYS if p['kind'] == 'brick' and existing_color(c, 'brick', p['h'], p['w'], 3) != c)
    items, recolored = wanted_items(PlateStructure.from_txt(f"{part['h']}x{part['w']}x3 (0,0,0)"), [color])
    (number, other), = items
    assert recolored == 1 and number == part['bricklink'] and other in part['colors']


def test_ldraw_puts_the_stud_row_of_a_slope_in_its_place():
    """The numbers were checked with the official part files: their origin is in the stud row, their low side at -Z."""
    def line(text, color=None):
        return ldr_line(PlateStructure.from_txt(text).bricks[0], color)
    assert line('1x2x3 (3,6,0) slope+y', 'red') == '1 4 70 0 130 -1 0 0 0 1 0 0 0 -1 3040b.dat\n'
    assert line('2x2x3 (0,0,3) slope-x', 'white') == '1 15 30 -24 20 0 0 1 0 1 0 -1 0 0 3039.dat\n'
    assert line('1x1x3 (0,0,0) round').split()[-1] == '3062b.dat'
    assert line('4x2x1 (0,0,0)') == '1 14 40 16 20 -1 0 0 0 1 0 0 0 -1 3020.dat\n'
    assert line('4x1x9 (0,0,0) window-y', 'white') == ('1 15 40 -48 10 1 0 0 0 1 0 0 0 1 60594.dat\n'
                                                      '1 41 40 -42 13.5 1 0 0 0 1 0 0 0 1 60603.dat\n')
    for direction, (dx, dy) in DIRECTIONS.items():  # the corner's stud is on the side away from both slopes
        assert masks(2, 2, 'corner' + direction)[0].sum() == 1
        assert part_of(PlateStructure.from_txt(f'2x2x3 (0,0,0) corner{direction}').bricks[0])['bricklink'] == '3045'
