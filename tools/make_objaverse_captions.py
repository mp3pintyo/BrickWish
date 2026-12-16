"""
English and Hungarian captions for the structures built by tools/build_objaverse_bricks.py.

Per object (colours are read from the *built* brick structure, so captions and bricks agree):
  * the plain name: "dog", "A dog." / "kutya", "Egy kutya."
  * colour: "A brown dog." / "Egy barna kutya.", two colours: "A white and black horse." / "Egy fehér és fekete ló."
  * top / bottom colours: "A table with a brown top and yellow legs." / "Barna asztal sárga lábakkal." for furniture
    with legs, "A green tree with a brown trunk." / "Zöld fa barna törzzsel." for trees, "A white house with a red
    roof." / "Fehér ház piros tetővel." for buildings, "A dog with a brown top and a white bottom." style otherwise
  * the Cap3D description of the original 3D model, and its machine translation to Hungarian (opus-mt-en-hu).

  uv run python tools/make_objaverse_captions.py --bricks data/objaverse_bricks.jsonl --out data/objaverse_captions.jsonl
"""
import argparse
import json
import random
from collections import Counter

from brickwish.data.colors import NAME_EN, NAME_HU, NONE

LEGGED = {'table', 'dining_table', 'coffee_table', 'kitchen_table', 'desk', 'chair', 'stool', 'bench',
          'pew_(church_bench)', 'armchair', 'bed', 'bunk_bed', 'piano'}
# the bottom part of a tree is its trunk, the top part of a building is its roof
TRUNK = {'Christmas_tree', 'kw:tree', 'kw:palm tree', 'kw:pine tree'}
ROOFED = {'kw:house', 'kw:castle', 'kw:church', 'kw:lighthouse', 'kw:tower', 'birdhouse', 'dollhouse', 'kennel',
          'windmill', 'clock_tower', 'silo', 'telephone_booth'}


def article(word: str) -> str:
    return 'An' if word[:1].lower() in 'aeiou' else 'A'


def shares(bricks, zmin=None, zmax=None) -> list[tuple[str, float]]:
    vol = Counter()
    for h, w, x, y, z, c in bricks:
        if (zmin is None or z >= zmin) and (zmax is None or z <= zmax) and c != NONE:
            vol[c] += h * w
    tot = sum(vol.values())
    return [(c, v / tot) for c, v in vol.most_common()] if tot else []


def colour_phrases(bricks, part_share: float = 0.6):
    """(main colours, (top colour, bottom colour) or None); part_share: how dominant a colour must be in the top
    and bottom third"""
    s = shares(bricks)
    if not s:
        return [], None
    main = [s[0][0]] if s[0][1] >= 0.65 or len(s) == 1 else [s[0][0], s[1][0]] if s[1][1] >= 0.2 else [s[0][0]]
    zs = [b[4] for b in bricks]
    lo, hi = min(zs), max(zs)
    if hi - lo < 3:
        return main, None
    third = (hi - lo + 1) / 3
    top = shares(bricks, zmin=hi - third + 1)
    bot = shares(bricks, zmax=lo + third - 1)
    if top and bot and top[0][0] != bot[0][0] and top[0][1] >= part_share and bot[0][1] >= part_share:
        return main, (top[0][0], bot[0][0])
    return main, None


def captions_for(r: dict, hu_cap3d: str | None, rng: random.Random) -> list[str]:
    en, hu = r['name_en'], r['name_hu']
    out = [rng.choice([en, f'{article(en).lower()} {en}', f'{article(en)} {en}.']),
           rng.choice([hu, f'Egy {hu}.', f'egy {hu}'])]
    cat = r['category']
    main, tb = colour_phrases(r['bricks'], 0.5 if cat in TRUNK | ROOFED | LEGGED else 0.6)
    if main:
        ce = ' and '.join(NAME_EN[c] for c in main)
        ch = ' és '.join(NAME_HU[c] for c in main)
        out += [rng.choice([f'{article(ce)} {ce} {en}.', f'{ce} {en}', f'{article(ce)} {ce} {en}']),
                rng.choice([f'Egy {ch} {hu}.', f'{ch} {hu}', f'egy {ch} {hu}'])]
    if tb:
        # captions naming a part's colour are rare (about 1 object in 7) and are what multi-colour prompts need,
        # so every phrasing is kept instead of one random choice
        t, b = tb
        te, be, th, bh = NAME_EN[t], NAME_EN[b], NAME_HU[t], NAME_HU[b]
        if cat in TRUNK:
            out += [f'{article(te)} {te} {en} with a {be} trunk.', f'{te} {en} with a {be} trunk',
                    f'{th.capitalize()} {hu} {bh} törzzsel.', f'Egy {th} {hu} {bh} törzzsel.']
        elif cat in ROOFED:
            out += [f'{article(be)} {be} {en} with a {te} roof.', f'{be} {en} with a {te} roof',
                    f'{bh.capitalize()} {hu} {th} tetővel.', f'Egy {bh} {hu} {th} tetővel.']
        elif cat in LEGGED:
            out += [f'{article(te)} {te} {en} with {be} legs.', f'{article(en)} {en} with a {te} top and {be} legs.',
                    f'{th.capitalize()} {hu} {bh} lábakkal.', f'Egy {th} tetejű, {bh} lábú {hu}.']
        else:
            out += [f'{article(en)} {en} with a {te} top and a {be} bottom.',
                    f'Egy {th} tetejű, {bh} aljú {hu}.']
    if '#c' in r['uid']:  # recoloured copy (tools/recolor_objaverse.py): only the captions that name colours
        out = out[2:]
    if r.get('cap3d'):
        out.append(r['cap3d'])
        if hu_cap3d:
            out.append(hu_cap3d)
    return out


def translate(texts: list[str], batch: int = 96) -> list[str]:
    import torch
    from transformers import MarianMTModel, MarianTokenizer
    name = 'Helsinki-NLP/opus-mt-en-hu'
    tok = MarianTokenizer.from_pretrained(name)
    model = MarianMTModel.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
    out = []
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = [None] * len(texts)
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, truncation=True, max_length=128).to('cuda')
        with torch.inference_mode():
            gen = model.generate(**enc, num_beams=2, max_new_tokens=160)
        for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            res[i] = t
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bricks', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--no_translate', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    rows = [r for r in (json.loads(l) for l in open(args.bricks, encoding='utf-8')) if r.get('ok') and r.get('stable')]
    caps3d = sorted({r['cap3d'] for r in rows if r.get('cap3d')})
    hu = {}
    if not args.no_translate and caps3d:
        hu = dict(zip(caps3d, translate(caps3d)))
    rng = random.Random(args.seed)
    n = 0
    with open(args.out, 'w', encoding='utf-8') as f:
        for r in rows:
            c = captions_for(r, hu.get(r.get('cap3d')), rng)
            f.write(json.dumps(dict(uid=r['uid'], captions=c), ensure_ascii=False) + '\n')
            n += len(c)
    print(f'{len(rows)} objects, {n} captions -> {args.out}')


if __name__ == '__main__':
    main()
