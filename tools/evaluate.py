"""
Evaluates a brick language model / decoder on held-out captions from the StableText2Brick test split.

Metrics per prompt: generation time, #bricks, #physics rollbacks, final validity and physical stability,
plus "stable on first try" (structure stable before any rollback) -- the best indicator of raw model quality.

Usage:
  uv run python tools/evaluate.py --model AvaLovelace/BrickGPT --n 30 --out results/eval_brickgpt.jsonl
  # Hungarian prompts; a model not trained on Hungarian gets them translated to English first (as in the web UI)
  uv run python tools/evaluate.py --model AvaLovelace/BrickGPT --prompts_file tools/prompts/novel_hu.txt \
      --translate auto --out results/hu_brickgpt.jsonl
"""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import transformers
from datasets import load_dataset

from brickwish.models import BrickLM, BrickLMConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='AvaLovelace/BrickGPT')
    ap.add_argument('--decoder', default='fast', choices=['fast', 'legacy'])
    ap.add_argument('--n', type=int, default=30, help='number of test captions')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--temperature', type=float, default=0.6)
    ap.add_argument('--max_regenerations', type=int, default=100)
    ap.add_argument('--guidance', type=float, default=None,
                    help='compact models: classifier-free guidance strength (default: automatic, 1.5 for short '
                         'prompts; 0 = off, as in the v1-v3 results)')
    ap.add_argument('--guidance_decay', type=float, default=0.5, help='guidance factor after each rollback')
    ap.add_argument('--candidates', type=int, default=1,
                    help='compact models: build this many structures per prompt, keep the most prompt-specific one')
    ap.add_argument('--stability_check', default='physics', choices=['physics', 'connectivity'])
    ap.add_argument('--prompts_file', default=None, help='optional text file with one prompt per line')
    ap.add_argument('--translate', default='off', choices=['off', 'auto'],
                    help='auto: translate Hungarian prompts to English if the model was not trained on Hungarian')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    if args.prompts_file:
        prompts = [l.strip() for l in Path(args.prompts_file).read_text(encoding='utf-8').splitlines() if l.strip()]
        prompts = prompts[:args.n]
    else:
        ds = load_dataset('AvaLovelace/StableText2Brick', split='test')
        rng = random.Random(args.seed)
        idx = rng.sample(range(len(ds)), args.n)
        prompts = [ds[i]['captions'][rng.randrange(len(ds[i]['captions']))] for i in idx]

    cfg = BrickLMConfig(args.model, decoder=args.decoder, temperature=args.temperature,
                         max_regenerations=args.max_regenerations, stability_check=args.stability_check,
                         num_candidates=args.candidates, guidance=args.guidance,
                         guidance_decay=args.guidance_decay)
    model = BrickLM(cfg)
    translate = None
    if args.translate == 'auto':
        from brickwish.webui.server import _model_is_multilingual, looks_hungarian
        from brickwish.text3d.caption import translate_hu_en
        if not _model_is_multilingual(args.model):
            translate = lambda t: translate_hu_en(t) if looks_hungarian(t) else t

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out, 'w', encoding='utf-8') as f:
        for k, prompt in enumerate(prompts):
            transformers.set_seed(args.seed * 1000 + k)
            t = time.time()
            model_prompt = translate(prompt) if translate else prompt
            o = model(model_prompt)
            dt = time.time() - t
            bricks = o['bricks']
            stats = model.last_decode_stats
            valid = not bricks.has_collisions() and not bricks.has_out_of_bounds_bricks()
            row = dict(
                prompt=prompt, model_prompt=model_prompt, time=dt, n_bricks=len(bricks), n_regenerations=o['n_regenerations'],
                rejections=o['rejection_reasons'].total(), valid=valid,
                stable=bool(valid and bricks.is_stable()), connected=bool(valid and bricks.is_connected()),
                stable_first_try=o['n_regenerations'] == 0 and bool(valid and bricks.is_stable()),
                n_forward=sum(s.n_forward for s in stats), n_tokens=sum(s.n_tokens for s in stats),
                bricks=bricks.to_txt(),
            )
            if 'specificity' in o:
                row['specificity'] = o['specificity']
            if o.get('colors'):  # colour models: one palette key per brick (aligned with the lines of 'bricks')
                row['colors'] = list(o['colors'])
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            print(f'[{k + 1}/{len(prompts)}] {dt:6.1f}s bricks={len(bricks):3d} regen={o["n_regenerations"]:3d} '
                  f'stable={row["stable"]} | {prompt[:60]}', flush=True)

    def mean(key):
        return statistics.mean(float(r[key]) for r in rows)

    summary = dict(model=args.model, decoder=args.decoder, translate=translate is not None, n=len(rows), time_mean=mean('time'),
                   time_median=statistics.median(r['time'] for r in rows), bricks_mean=mean('n_bricks'),
                   regenerations_mean=mean('n_regenerations'), valid_rate=mean('valid'), stable_rate=mean('stable'),
                   stable_first_try_rate=mean('stable_first_try'), connected_rate=mean('connected'))
    print(json.dumps(summary, indent=1))
    out.with_suffix('.summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
