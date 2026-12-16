"""
Machine-translates StableText2Brick captions to Hungarian (Helsinki-NLP/opus-mt-en-hu, Apache-2.0), so the brick
model can be trained on Hungarian prompts as well.

Output: jsonl lines {"structure_id": ..., "captions": [<hungarian>, ...]} usable with train_compact.py --extra_captions.
  uv run python tools/translate_captions.py --per_structure 2 --out data/captions_hu_train.jsonl
"""
import argparse
import json
import random
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import MarianMTModel, MarianTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Helsinki-NLP/opus-mt-en-hu')
    ap.add_argument('--split', default='train')
    ap.add_argument('--per_structure', type=int, default=2)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    tok = MarianTokenizer.from_pretrained(args.model)
    model = MarianMTModel.from_pretrained(args.model, torch_dtype=torch.float16).cuda().eval()
    ds = load_dataset('AvaLovelace/StableText2Brick', split=args.split)
    rng = random.Random(0)
    jobs = []
    for row in ds:
        caps = list(row['captions'])
        rng.shuffle(caps)
        for c in caps[:args.per_structure]:
            jobs.append((row['structure_id'], c))
    # Sort by length for efficient batching
    order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][1]))
    out = {}
    with torch.inference_mode():
        for b in range(0, len(order), args.batch):
            idx = order[b:b + args.batch]
            enc = tok([jobs[i][1] for i in idx], return_tensors='pt', padding=True, truncation=True,
                      max_length=128).to('cuda')
            gen = model.generate(**enc, num_beams=3, max_new_tokens=128)
            for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
                out.setdefault(jobs[i][0], []).append(t.strip())
            if b // args.batch % 50 == 0:
                print(f'{b + len(idx)}/{len(jobs)}  e.g. {jobs[idx[0]][1]!r} -> {t!r}', flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        for sid, caps in out.items():
            f.write(json.dumps({'structure_id': sid, 'captions': caps}, ensure_ascii=False) + '\n')
    print('wrote', args.out, len(out), 'structures')


if __name__ == '__main__':
    main()
