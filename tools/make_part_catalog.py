"""
Makes src/brickwish/data/parts.json: the official parts BrickWish may use and, for each of them, the colours it was really
made in. A part gets a colour only if two independent sources know it from at least one official set:

- Rebrickable's set inventories (https://rebrickable.com/downloads/, free for any use): inventory_parts.csv.gz, colors.csv.gz
- the "Known Colors" on the part's page in the BrickLink catalogue, saved as text: <number>.txt

  python tools/make_part_catalog.py --rebrickable <folder> --bricklink <folder>

Run it again when a part is added to PARTS.
"""
import argparse
import csv
import gzip
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from brickwish.data.colors import BRICKLINK, KEYS, LDRAW_CODE, TRANS_KEYS  # noqa: E402

# kind, studs along the slope (h) and across it (w), plates high, BrickLink number, LDraw file, Rebrickable number.
# Several parts of the same kind and size: the first one that exists in the wanted colour is used.
PARTS = [
    ('brick', 1, 1, 3, '3005', '3005', '3005'), ('brick', 1, 2, 3, '3004', '3004', '3004'),
    ('brick', 1, 2, 3, '3065', '3065', '3065'),  # without the tube: most transparent ones are this
    ('brick', 1, 3, 3, '3622', '3622', '3622'), ('brick', 1, 4, 3, '3010', '3010', '3010'),
    ('brick', 1, 6, 3, '3009', '3009', '3009'), ('brick', 1, 8, 3, '3008', '3008', '3008'),
    ('brick', 2, 2, 3, '3003', '3003', '3003'), ('brick', 2, 3, 3, '3002', '3002', '3002'),
    ('brick', 2, 4, 3, '3001', '3001', '3001'), ('brick', 2, 6, 3, '2456', '2456', '2456'),
    ('brick', 2, 8, 3, '3007', '3007', '3007'),
    ('plate', 1, 1, 1, '3024', '3024', '3024'), ('plate', 1, 2, 1, '3023', '3023', '3023'),
    ('plate', 1, 3, 1, '3623', '3623', '3623'), ('plate', 1, 4, 1, '3710', '3710', '3710'),
    ('plate', 1, 6, 1, '3666', '3666', '3666'), ('plate', 1, 8, 1, '3460', '3460', '3460'),
    ('plate', 2, 2, 1, '3022', '3022', '3022'), ('plate', 2, 3, 1, '3021', '3021', '3021'),
    ('plate', 2, 4, 1, '3020', '3020', '3020'), ('plate', 2, 6, 1, '3795', '3795', '3795'),
    ('plate', 2, 8, 1, '3034', '3034', '3034'), ('plate', 4, 4, 1, '3031', '3031', '3031'),
    ('plate', 4, 6, 1, '3032', '3032', '3032'), ('plate', 4, 8, 1, '3035', '3035', '3035'),
    ('round', 1, 1, 3, '3062', '3062b', '3062b'),
    ('slope', 2, 1, 3, '3040', '3040b', '3040b'), ('slope', 2, 2, 3, '3039', '3039', '3039'),
    ('slope', 2, 3, 3, '3038', '3038', '3038'), ('slope', 2, 4, 3, '3037', '3037', '3037'),
    ('slope33', 3, 1, 3, '4286', '4286', '4286'), ('slope33', 3, 2, 3, '3298', '3298', '3298'),
    ('slope33', 3, 4, 3, '3297', '3297', '3297'),
    ('slope65', 2, 1, 6, '60481', '60481', '60481'), ('slope65', 2, 2, 6, '3678b', '3678b', '3678b'),
    ('ridge', 2, 1, 3, '3044c', '3044c', '3044c'), ('ridge', 2, 2, 3, '3043', '3043', '3043'),
    ('ridge', 2, 4, 3, '3041', '3041', '3041'),
    ('corner', 2, 2, 3, '3045', '3045', '3045'),
    ('inv', 2, 1, 3, '3665', '3665', '3665'), ('inv', 2, 2, 3, '3660', '3660', '3660'),
    ('pin', 2, 2, 3, '6232', '6232', '6232'),
    ('window', 1, 2, 6, '60592', '60592', '60592'), ('window', 1, 2, 9, '60593', '60593', '60593'),
    ('window', 1, 4, 9, '60594', '60594', '60594'),
    ('glass', 1, 2, 6, '60601', '60601', '60601'), ('glass', 1, 2, 9, '60602', '60602', '60602'),
    ('glass', 1, 4, 9, '60603', '60603', '60603'),
    ('rim', 2, 2, 0, '55981', '55981', '55981'),
    ('tyre 24x14', 3, 3, 0, '89201', '89201', '89201'), ('tyre 30.4x14', 4, 4, 0, '92402', '92402', '92402'),
    ('tyre 37x14', 5, 5, 0, '35578', '35578', '35578'),
]


REBRICKABLE = LDRAW_CODE | dict(trans_orange=182)  # it uses LDraw's colour codes, with few exceptions


def rows(folder: Path, name: str):
    return csv.DictReader(io.TextIOWrapper(gzip.open(folder / f'{name}.csv.gz'), encoding='utf-8'))


def bricklink_page(text: str) -> tuple[str, float, Counter]:
    """Name, weight in grams and the number of sets per colour name."""
    name = text.split(' : Part', 1)[0].strip()
    weight = float(re.search(r'Weight: ([\d.]+)\s*g', text).group(1))
    known = text.split('Known Colors:', 1)[1]
    return name, weight, Counter({c.strip(): int(n) for c, n in re.findall(r'^(.+?) \((\d+)\)$', known, re.M)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rebrickable', type=Path, required=True)
    ap.add_argument('--bricklink', type=Path, required=True)
    args = ap.parse_args()
    made = defaultdict(Counter)
    wanted = {p[6] for p in PARTS}
    for r in rows(args.rebrickable, 'inventory_parts'):
        if r['part_num'] in wanted:
            made[r['part_num']][int(r['color_id'])] += 1
    out = []
    for kind, h, w, t, bricklink, ldraw, rebrickable in PARTS:
        name, grams, known = bricklink_page((args.bricklink / f'{bricklink}.txt').read_text(encoding='utf-8'))
        colors, only_one = [], []
        for key in KEYS + TRANS_KEYS:
            sources = made[rebrickable][REBRICKABLE[key]] > 0, known[BRICKLINK[key][1]] > 0
            if all(sources):
                colors.append(key)
            elif any(sources):
                only_one.append(key)
        out.append(dict(kind=kind, h=h, w=w, t=t, bricklink=bricklink, ldraw=f'{ldraw}.dat', name=name, grams=grams, colors=colors))
        print(f'{bricklink:6} {name[:45]:45} {grams:5} g  {len(colors):2} colours'
              + (f'  (known to one source only: {", ".join(only_one)})' if only_one else ''))
    text = '[\n' + ',\n'.join(' ' + json.dumps(p) for p in out) + '\n]\n'
    (ROOT / 'src' / 'brickwish' / 'data' / 'parts.json').write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
