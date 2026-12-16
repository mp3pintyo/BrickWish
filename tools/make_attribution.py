"""
Writes the attribution list of the Objaverse (Sketchfab) models whose brick versions are in the training data:
title, author, licence and source of every converted object. CC-BY and CC-BY-SA require this credit.

  python tools/make_attribution.py --bricks data/objaverse_bricks.jsonl --out data/OBJAVERSE_ATTRIBUTION.csv
"""
import argparse
import csv
import json

LICENSES = {'by': 'CC BY 4.0', 'by-sa': 'CC BY-SA 4.0', 'cc0': 'CC0 1.0'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bricks', default='data/objaverse_bricks.jsonl')
    ap.add_argument('--out', default='data/OBJAVERSE_ATTRIBUTION.csv')
    args = ap.parse_args()
    rows = []
    for line in open(args.bricks, encoding='utf-8'):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get('ok'):
            rows.append([r.get('title') or '', r.get('author') or '', LICENSES.get(r.get('license'), r.get('license')),
                         r.get('source') or '', r['uid'], r.get('category', '')])
    rows.sort(key=lambda x: (x[5], x[0].lower()))
    with open(args.out, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['title', 'author', 'license', 'source', 'objaverse_uid', 'category'])
        w.writerows(rows)
    print(f'{len(rows)} objects -> {args.out}')


if __name__ == '__main__':
    main()
