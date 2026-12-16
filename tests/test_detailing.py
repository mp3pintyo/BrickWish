from brickwish.data import Brick, BrickStructure
from brickwish.detailing import detail, ldr_line, part_id


def B(h, w, x, y, z):
    return Brick(h=h, w=w, x=x, y=y, z=z)


# a roof seen from the side: every layer is one stud narrower on both sides
ROOF = [B(1, 6, 5, 3, 0), B(1, 2, 5, 3, 1), B(1, 2, 5, 7, 1), B(1, 2, 5, 5, 1), B(1, 4, 5, 4, 2)]


def test_staircase_gets_slopes():
    s = BrickStructure(ROOF)
    shapes = detail(s)
    assert shapes[0] is None                 # bottom brick: carries bricks on both ends
    assert shapes[1] == 'slope-y'             # left step goes down towards -y
    assert shapes[2] == 'slope+y'             # right step goes down towards +y
    assert shapes[3] is None                  # middle: covered
    assert shapes[4] is None                  # ridge: 4 long, no slope part


def test_free_standing_column_is_round():
    s = BrickStructure([B(1, 1, 3, 3, 0), B(1, 1, 3, 3, 1), B(1, 1, 3, 3, 2), B(2, 2, 3, 3, 3)])
    assert detail(s)[:3] == ['round'] * 3
    # a 1x1 with a neighbour at its side stays a plain brick
    s = BrickStructure([B(1, 1, 3, 3, 0), B(1, 1, 3, 3, 1), B(1, 1, 4, 3, 0)])
    assert detail(s)[0] is None


def test_overhang_gets_inverted_slope():
    s = BrickStructure([B(1, 1, 5, 5, 0), B(1, 2, 5, 5, 1)])
    assert detail(s)[1] == 'inv+y'
    assert part_id(s.bricks[1], 'inv+y') == '3665.dat'


def test_slope_ldr_position():
    b = B(1, 2, 3, 6, 0)
    # going down towards +y: full row at y=6 -> LDraw z = 6.5 * 20, rotated 180 degrees
    assert ldr_line(b, 'slope+y', 4) == '1 4 70 0 130 -1 0 0 0 1 0 0 0 -1 3040b.dat\n'
    assert ldr_line(B(2, 2, 0, 0, 1), 'slope-x', 15).endswith(' 3039.dat\n')
    assert ldr_line(B(1, 1, 0, 0, 0), 'round', 15).split()[-1] == '3062b.dat'
    assert ldr_line(B(1, 2, 0, 0, 0), None, 15).split()[-1].lower() == '3004.dat'


def test_detailing_keeps_stability():
    s = BrickStructure(ROOF)
    assert any(detail(s))
    assert s.is_stable()
