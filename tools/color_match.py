"""
Colour fidelity of evaluation results: for every prompt that names colours, how many of the requested colours appear
in the generated model, and what share of the bricks carry one of them.

For prompts that name the colour of a part ("... with a red roof", "... barna törzzsel", "... with yellow legs"),
it also checks the place: the part colour must be the most common colour of the top third (roof, top) or the
bottom third (trunk, legs, bottom) of the model ("part colour right").

Usage: python tools/color_match.py results/v2_basic_en.jsonl results/v2_basic_hu.jsonl
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from brickwish.data.colors import NAME_EN, prompt_colors  # noqa: E402

TOP_WORDS = ('roof', 'top', 'tető', 'tetej')
BOTTOM_WORDS = ('trunk', 'legs', 'leg', 'bottom', 'törzs', 'láb', 'alj')


def part_requests(prompt: str) -> list[tuple[str, str]]:
    """(colour key, 'top' | 'bottom') for every colour word directly followed by a part word."""
    words = re.findall(r"[a-záéíóöőúüű]+", prompt.lower())
    out = []
    for i, w in enumerate(words[:-1]):
        cols = prompt_colors(w)
        nxt = words[i + 1]
        if cols and nxt.startswith(TOP_WORDS):
            out.append((cols[0], 'top'))
        elif cols and nxt.startswith(BOTTOM_WORDS):
            out.append((cols[0], 'bottom'))
        elif cols and nxt in ('tetejű', 'aljú'):
            out.append((cols[0], 'top' if nxt == 'tetejű' else 'bottom'))
    return out


def third_colour(bricks_txt: str, cols: list, part: str) -> str | None:
    rows = re.findall(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)', bricks_txt)
    zs = [int(r[4]) for r in rows]
    if not zs:
        return None
    lo, hi = min(zs), max(zs)
    third = (hi - lo + 1) / 3
    vol = Counter()
    for (h, w, _x, _y, z), c in zip(rows, cols):
        z = int(z)
        if (part == 'top' and z >= hi - third + 1) or (part == 'bottom' and z <= lo + third - 1):
            vol[c] += int(h) * int(w)
    return vol.most_common(1)[0][0] if vol else None


# Shades a prompt word may reasonably map to (e.g. "gray" may come out light or dark gray).
SIMILAR = {
    'light_gray': {'light_gray', 'dark_gray'}, 'dark_gray': {'dark_gray', 'light_gray'},
    'green': {'green', 'dark_green', 'lime'}, 'blue': {'blue', 'dark_blue', 'medium_blue'},
    'red': {'red', 'dark_red'}, 'brown': {'brown', 'dark_tan'}, 'tan': {'tan', 'dark_tan'},
}


def score(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    asked = hit = 0
    parts_asked = parts_right = 0
    share = []
    per_prompt = []
    for r in rows:
        want = prompt_colors(r['prompt'])
        if not want:
            continue
        cols = r.get('colors') or []
        counts = Counter(cols)
        n = max(1, len(cols))
        got = [w for w in want if any(counts[c] for c in SIMILAR.get(w, {w}))]
        asked += len(want)
        hit += len(got)
        ok = set().union(*(SIMILAR.get(w, {w}) for w in want))
        share.append(sum(counts[c] for c in ok) / n)
        top = ', '.join(f'{NAME_EN.get(c, c)} {k}' for c, k in counts.most_common(3))
        part_note = ''
        for col, part in part_requests(r['prompt']):
            parts_asked += 1
            got_part = third_colour(r.get('bricks', ''), cols, part)
            ok_part = got_part in SIMILAR.get(col, {col})
            parts_right += ok_part
            part_note += f"  [{part}: {'jó' if ok_part else NAME_EN.get(got_part, got_part)}]"
        per_prompt.append(f"  {r['prompt'][:42]:42s} kért: {'/'.join(want):22s} megvan: {len(got)}/{len(want)}  ({top}){part_note}")
    out = {
        'file': path.name, 'prompts_with_colour': len(share),
        'colours_found_pct': round(100 * hit / asked, 1) if asked else None,
        'mean_share_of_bricks_pct': round(100 * sum(share) / len(share), 1) if share else None,
        'part_colour_right_pct': round(100 * parts_right / parts_asked, 1) if parts_asked else None,
    }
    print(json.dumps(out, ensure_ascii=False))
    print('\n'.join(per_prompt))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+', type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    for f in a.files:
        score(f)


if __name__ == '__main__':
    main()
