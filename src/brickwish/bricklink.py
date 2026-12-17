"""
Wanted list for BrickLink (https://www.bricklink.com/v2/wanted/upload.page, "Upload BrickLink XML format"): every part of a model with
its number, colour and quantity in the BrickLink catalogue.

  uv run python -m brickwish.bricklink model.json > wanted.xml      # model.json: from brickwish.text3d.pipeline or .mesh_to_bricks
"""
from collections import Counter

from brickwish.data import PlateStructure
from brickwish.data.colors import BRICKLINK, NONE
from brickwish.data.parts import GLASS_COLOR, PARTS, existing_color, find_part, kind_of, part_of
from brickwish.wheels import RIM_COLOR, TYRES

WITHOUT_COLOR = 'yellow'  # as the bricks without a colour are shown


def wanted_items(structure: PlateStructure, colors: list[str | None] | None = None, wheels: list[dict] | None = None):
    """(Counter of (number of the part, key of its colour), number of bricks whose part was never made in their colour; the list has
    the most similar one instead). New models have none, models from before the parts were checked can."""
    items, recolored = Counter(), 0
    for b, color in zip(structure.bricks, colors or [None] * len(structure)):
        color = color if color and color != NONE else WITHOUT_COLOR
        part = part_of(b, color)
        if part is None:
            any_color = part_of(b)
            color = existing_color(color, kind_of(b.shape, b.t), any_color['h'], any_color['w'], b.t)
            part, recolored = part_of(b, color), recolored + 1
        items[part['bricklink'], color] += 1
        if part['kind'] == 'window':
            items[find_part('glass', part['h'], part['w'], part['t'], GLASS_COLOR)['bricklink'], GLASS_COLOR] += 1
    number = {p['ldraw']: p['bricklink'] for p in PARTS}
    for w in wheels or ():
        items[number['55981.dat'], RIM_COLOR] += 1
        items[number[TYRES[w['tyre']]['part']], 'black'] += 1
    return items, recolored


def wanted_list(structure: PlateStructure, colors: list[str | None] | None = None, wheels: list[dict] | None = None) -> tuple[str, int]:
    """(XML, see `wanted_items`)."""
    items, recolored = wanted_items(structure, colors, wheels)
    rows = [f'<ITEM>\n<ITEMTYPE>P</ITEMTYPE>\n<ITEMID>{part}</ITEMID>\n<COLOR>{BRICKLINK[color][0]}</COLOR>\n<MINQTY>{n}</MINQTY>\n</ITEM>\n'
            for (part, color), n in sorted(items.items())]
    return f'<INVENTORY>\n{"".join(rows)}</INVENTORY>\n', recolored


def main():
    import argparse
    import json
    from pathlib import Path
    from brickwish.layout import to_structure
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('model', type=Path)
    model = json.loads(ap.parse_args().model.read_text(encoding='utf-8'))
    print(wanted_list(to_structure(model['bricks']), [b[-1] for b in model['bricks']], model['wheels'])[0], end='')


if __name__ == '__main__':
    main()
