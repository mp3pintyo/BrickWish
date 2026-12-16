"""
Colour augmentation for the Objaverse brick data: recoloured copies of the objects whose top and bottom have
different colours, so the model sees many more "X with a Y roof / trunk / legs" examples than the 3D models give.

Only the two part colours are swapped for other palette colours (every brick of colour t becomes t', of colour b
becomes b'); shape, brick layout and stability stay the same. The copies get the uid "<uid>#c<k>" and no Cap3D
description (it would name the old colours). Objects held out for validation in train_compact.py (same uid hash
rule) get no copies, so no variant of a validation object leaks into training.

  uv run python tools/recolor_objaverse.py --bricks data/objaverse_bricks.jsonl --out data/objaverse_bricks_v3.jsonl
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_objaverse_captions import LEGGED, ROOFED, TRUNK, colour_phrases  # noqa: E402

# well distinguishable colours for the copies (no near-duplicates such as dark tan / tan)
COLOURS = ['red', 'blue', 'green', 'yellow', 'white', 'black', 'brown', 'orange', 'tan', 'light_gray', 'pink',
           'purple', 'lime', 'dark_red', 'dark_blue', 'dark_green', 'medium_blue']


def held_out(uid: str, share: float = 0.03) -> bool:
    return int(hashlib.md5(uid.encode()).hexdigest(), 16) % 10_000 < share * 10_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bricks', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--copies', type=int, default=3, help='recoloured copies per two-colour object')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    n_in = n_var = 0
    with open(args.out, 'w', encoding='utf-8') as f:
        for line in open(args.bricks, encoding='utf-8'):
            r = json.loads(line)
            f.write(line if line.endswith('\n') else line + '\n')
            n_in += 1
            if not (r.get('ok') and r.get('stable')) or held_out(r['uid']):
                continue
            share = 0.5 if r['category'] in TRUNK | ROOFED | LEGGED else 0.6
            _, tb = colour_phrases(r['bricks'], share)
            if not tb:
                continue
            t, b = tb
            seen = {(t, b)}
            for k in range(args.copies):
                for _ in range(20):
                    t2, b2 = rng.sample(COLOURS, 2)
                    if (t2, b2) not in seen:
                        break
                seen.add((t2, b2))
                m = {t: t2, b: b2}
                v = dict(r, uid=f"{r['uid']}#c{k}", cap3d=None,
                         bricks=[[*br[:5], m.get(br[5], br[5])] for br in r['bricks']])
                f.write(json.dumps(v, ensure_ascii=False) + '\n')
                n_var += 1
    print(f'{n_in} objects, {n_var} recoloured copies -> {args.out}')


if __name__ == '__main__':
    main()
