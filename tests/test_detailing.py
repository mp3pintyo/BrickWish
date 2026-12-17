from brickwish.data import Brick, BrickStructure, PlateStructure
from brickwish.data.parts import part_of
from brickwish.detailing import detail


def B(h, w, x, y, z):
    return Brick(h=h, w=w, x=x, y=y, z=z)


# a roof seen from the side: every layer is one stud narrower on both sides
ROOF = [B(1, 6, 5, 3, 0), B(1, 2, 5, 3, 1), B(1, 2, 5, 7, 1), B(1, 2, 5, 5, 1), B(1, 4, 5, 4, 2)]


def test_the_steps_of_a_roof_get_slopes():
    # the lowest brick and the ridge are too long for a slope, the middle is covered
    assert detail(BrickStructure(ROOF))[0] == [None, 'slope-y', 'slope+y', None, None]


def test_an_edge_gets_slopes_along_its_whole_length_or_none():
    wall = [B(2, 2, 2, 4, 0), B(2, 2, 4, 4, 0), B(1, 6, 1, 5, 1), B(1, 6, 2, 5, 1), B(2, 6, 3, 5, 1), B(1, 6, 5, 5, 1)]
    assert detail(BrickStructure(wall))[0][:2] == ['slope-y', 'slope-y']
    wall[1] = B(2, 3, 4, 4, 0)  # no slope is three studs deep here
    assert not any(detail(BrickStructure(wall))[0])


def test_free_standing_column_is_round():
    s = BrickStructure([B(1, 1, 3, 3, 0), B(1, 1, 3, 3, 1), B(1, 1, 3, 3, 2), B(2, 2, 3, 3, 3)])
    assert detail(s)[0][:3] == ['round'] * 3
    # a 1x1 with a neighbour at its side stays a plain brick
    s = BrickStructure([B(1, 1, 3, 3, 0), B(1, 1, 3, 3, 1), B(1, 1, 4, 3, 0)])
    assert detail(s)[0][0] is None


def test_overhang_gets_inverted_slope():
    assert detail(BrickStructure([B(1, 1, 5, 5, 0), B(1, 2, 5, 5, 1)]))[0][1] == 'inv+y'


def test_every_part_was_made_in_its_colour():
    bricks = BrickStructure(ROOF + [B(2, 6, 9, 3, 0), B(2, 4, 12, 3, 0), B(1, 1, 15, 3, 0)])
    for color in ('magenta', 'dark_orange', 'purple', 'lime', 'red'):
        shapes, colors = detail(bricks, [color] * len(bricks))
        structure = PlateStructure.from_bricks(bricks, shapes)
        assert all(part_of(b, c) for b, c in zip(structure.bricks, colors))
    assert set(colors) == {'red'}


def test_detailing_keeps_stability():
    s = BrickStructure(ROOF)
    assert s.is_stable() and PlateStructure.from_bricks(s, detail(s)[0]).is_stable()
