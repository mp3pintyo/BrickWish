"""
Fine-tunes a causal LM on StableText2Brick in the compact brick language (one token per brick).

* New tokens (<b{h}x{w}_{x}_{y}>, <up>) are added with compositional initialisation (see brickwish/models/compact.py).
* The loss is computed only over the "option" tokens (brick tokens, <up>, end of turn): these are the only tokens
  the decoder can ever produce, and it avoids materialising logits over the full 150k+ vocabulary.
* --augment P: with probability P a training sample's structure is rotated by a multiple of 90° and/or mirrored
  (physical stability is invariant under these), then re-sorted in the dataset's (z, -x, -y) brick order.
  This fights memorisation: every structure is seen once per caption per epoch.
* Optional extra captions (e.g. Hungarian translations) can be mixed in via --extra_captions (jsonl with
  {"structure_id": ..., "captions": [...]}).
* --colors: colour model, every brick token is followed by a colour token (<c_brown>, ..., <c_none> for the
  colourless StableText2Brick data). --objaverse adds coloured structures built by tools/build_objaverse_bricks.py,
  with captions from tools/make_objaverse_captions.py (--objaverse_captions). --base may be an existing compact
  model: only the missing tokens are added.

Example (Windows, uv):
  uv run python tools/train_compact.py --base Qwen/Qwen3-0.6B --out models/qwen3-0.6b-compact

Interrupted runs continue from <out>/last with --resume (same arguments): weights, optimizer, schedule, data order.
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from brickwish.data import BrickStructure
from brickwish.data import Brick
from brickwish.data.colors import model_key
from brickwish.models.compact import (COLOR_KEYS, CompactVocab, add_compact_tokens, build_prompt_ids, end_of_turn_id,
                                     save_format_file)

NONE_COLOR = COLOR_KEYS.index('none')


def structure_array(bricks: BrickStructure, colors=None) -> np.ndarray:
    """(n, 6): h, w, x, y, z, colour index (into COLOR_KEYS)."""
    cols = [COLOR_KEYS.index(model_key(c)) for c in colors] if colors is not None else [NONE_COLOR] * len(bricks)
    return np.array([(b.h, b.w, b.x, b.y, b.z, c) for b, c in zip(bricks.bricks, cols)], dtype=np.int64)


def transform_tokens(arr: np.ndarray, k: int, vocab: CompactVocab, eot: int) -> list[int]:
    """Tokens of the structure after dihedral transform k (0..7; k % 4 quarter turns, k >= 4 mirrored)."""
    W = vocab.world_dim
    h, w, x, y, z, col = (arr[:, i].copy() for i in range(6))
    if k >= 4:
        x = W - x - h
    for _ in range(k % 4):
        h, w, x, y = w, h, y, W - x - h
    order = np.lexsort((-y, -x, z))
    out, cur = [], 0
    for i in order:
        while cur < z[i]:
            out.append(vocab.up_id)
            cur += 1
        out.append(int(vocab.brick_ids[vocab.index[(int(h[i]), int(w[i]))][x[i], y[i]]]))
        if vocab.colors:
            out.append(int(vocab.color_ids[col[i]]))
    return out + [eot]


def tokenize_objaverse(rows, captions: dict, tokenizer, vocab, eot, structs: list | None = None):
    """Coloured structures from build_objaverse_bricks.py: one sample per caption."""
    cache, samples = {}, []
    for r in rows:
        bricks = BrickStructure([Brick(h=h, w=w, x=x, y=y, z=z) for h, w, x, y, z, _c in r['bricks']])
        colors = [c for *_, c in r['bricks']]
        target = vocab.encode(bricks, colors) + [eot]
        sid = -1
        if structs is not None:
            sid = len(structs)
            structs.append(structure_array(bricks, colors))
        for c in captions.get(r['uid'], []):
            p = cache.get(c)
            if p is None:
                p = cache[c] = build_prompt_ids(tokenizer, c)
            samples.append((p, target, sid))
    return samples


def tokenize_split(split, tokenizer, vocab, eot, extra: dict | None, max_captions: int | None, seed=0,
                   structs: list | None = None, max_extra: int | None = None):
    """Samples are (prompt_ids, target_ids, structure_index); structure arrays are appended to `structs`."""
    rng = random.Random(seed)
    cache = {}
    samples = []
    for row in split:
        bricks = BrickStructure.from_txt(row['bricks'])
        target = vocab.encode(bricks) + [eot]
        sid = -1
        if structs is not None:
            sid = len(structs)
            structs.append(structure_array(bricks))
        caps = list(row['captions'])
        if max_captions:
            rng.shuffle(caps)
            caps = caps[:max_captions]
        if extra and row['structure_id'] in extra:
            ex = list(extra[row['structure_id']])
            if max_extra is not None:
                rng.shuffle(ex)
                ex = ex[:max_extra]
            caps += ex
        for c in caps:
            p = cache.get(c)
            if p is None:
                p = cache[c] = build_prompt_ids(tokenizer, c)
            samples.append((p, target, sid))
    return samples


def batches(samples, tokens_per_batch, shuffle=True, seed=0):
    """Length-grouped batches with a token budget (padding waste stays small)."""
    idx = list(range(len(samples)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(idx)
    # sort within chunks of 2048 by length
    out = []
    for c in range(0, len(idx), 2048):
        chunk = sorted(idx[c:c + 2048], key=lambda i: len(samples[i][0]) + len(samples[i][1]))
        cur, cur_max = [], 0
        for i in chunk:
            L = len(samples[i][0]) + len(samples[i][1])
            if cur and max(cur_max, L) * (len(cur) + 1) > tokens_per_batch:
                out.append(cur)
                cur, cur_max = [], 0
            cur.append(i)
            cur_max = max(cur_max, L)
        if cur:
            out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


def collate(samples, ids, pad_id, device, aug=None):
    """aug: optional (probability, rng, structs, vocab, eot) for random dihedral transforms."""
    if aug:
        prob, rng, structs, vocab, eot = aug
        samples = {i: (samples[i][0], transform_tokens(structs[samples[i][2]], rng.randrange(1, 8), vocab, eot)
                       if rng.random() < prob else samples[i][1]) for i in ids}
    seqs = [samples[i][0] + samples[i][1] for i in ids]
    L = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    lab = torch.full((len(seqs), L), -100, dtype=torch.long)
    for k, i in enumerate(ids):
        p, t = samples[i][0], samples[i][1]
        s = p + t
        inp[k, :len(s)] = torch.tensor(s)
        att[k, :len(s)] = 1
        # label at position j predicts token j+1 -> we store targets shifted
        lab[k, len(p) - 1:len(s) - 1] = torch.tensor(t)
    return inp.to(device), att.to(device), lab.to(device)


def option_loss(model, inp, att, lab, option_ids_t, opt_index):
    out = model.get_decoder()(input_ids=inp, attention_mask=att, use_cache=False)
    hidden = out.last_hidden_state
    sel = lab != -100
    h = hidden[sel]
    tgt = opt_index[lab[sel]]
    W = model.get_output_embeddings().weight[option_ids_t]
    logits = (h @ W.T).float()
    return F.cross_entropy(logits, tgt, reduction='sum'), int(sel.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='Qwen/Qwen3-0.6B')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=float, default=2.0)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--tokens_per_batch', type=int, default=16384)
    ap.add_argument('--grad_accum', type=int, default=2)
    ap.add_argument('--warmup', type=float, default=0.03)
    ap.add_argument('--max_captions', type=int, default=None, help='captions per structure per epoch (default all 5)')
    ap.add_argument('--extra_captions', default=None)
    ap.add_argument('--max_extra', type=int, default=None, help='extra captions per structure per epoch')
    ap.add_argument('--colors', action='store_true', help='colour model (a colour token after every brick)')
    ap.add_argument('--objaverse', default=None, help='jsonl from tools/build_objaverse_bricks.py')
    ap.add_argument('--objaverse_captions', default=None, help='jsonl from tools/make_objaverse_captions.py')
    ap.add_argument('--objaverse_val', type=float, default=0.03, help='share of objaverse objects held out')
    ap.add_argument('--languages', default='en', help='caption languages, e.g. "en,hu" (stored with the model)')
    ap.add_argument('--max_steps', type=int, default=None)
    ap.add_argument('--eval_every', type=int, default=500)
    ap.add_argument('--save_every', type=int, default=2000)
    ap.add_argument('--grad_ckpt', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--augment', type=float, default=0.0, help='probability of a random rotation/mirror per sample')
    ap.add_argument('--resume', action='store_true', help='continue from <out>/last if it has a trainer state')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / 'train_log.jsonl', 'a', encoding='utf-8')
    device = 'cuda'

    state_file = out_dir / 'last' / 'trainer_state.pt'
    resume = args.resume and state_file.exists()
    if resume:
        print(f'Resuming from {state_file.parent}', flush=True)
        tokenizer = AutoTokenizer.from_pretrained(state_file.parent)
        model = AutoModelForCausalLM.from_pretrained(state_file.parent, torch_dtype=torch.float32)
        vocab = CompactVocab().bind(tokenizer)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.base)
        model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32)
        vocab = add_compact_tokens(tokenizer, model, CompactVocab(colors=args.colors))
    model.config.use_cache = False
    model.to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eot = end_of_turn_id(tokenizer)

    option_ids = list(vocab.brick_ids) + [vocab.up_id, eot] + [int(i) for i in vocab.color_ids]
    option_ids_t = torch.tensor(option_ids, device=device)
    opt_index = torch.full((len(tokenizer),), -1, dtype=torch.long, device=device)
    opt_index[option_ids_t] = torch.arange(len(option_ids), device=device)

    print('Tokenizing...', flush=True)
    t0 = time.time()
    ds = load_dataset('AvaLovelace/StableText2Brick')
    extra = None
    if args.extra_captions:
        extra = {}
        for line in open(args.extra_captions, encoding='utf-8'):
            r = json.loads(line)
            extra.setdefault(r['structure_id'], []).extend(r['captions'])
    structs = []
    train = tokenize_split(ds['train'], tokenizer, vocab, eot, extra, args.max_captions, args.seed, structs,
                           args.max_extra)
    test = ds['test'].shuffle(seed=0).select(range(400))
    val = tokenize_split(test, tokenizer, vocab, eot, None, 1)
    if args.objaverse:
        import hashlib
        caps = {}
        for line in open(args.objaverse_captions, encoding='utf-8'):
            r = json.loads(line)
            caps[r['uid']] = r['captions']
        rows = [r for r in (json.loads(l) for l in open(args.objaverse, encoding='utf-8'))
                if r.get('ok') and r.get('stable') and r['uid'] in caps]
        # recoloured copies (tools/recolor_objaverse.py, uid "<uid>#c<k>") follow their original object
        held = lambda u: (int(hashlib.md5(u.split('#')[0].encode()).hexdigest(), 16) % 10_000
                          < args.objaverse_val * 10_000)
        tr_rows = [r for r in rows if not held(r['uid'])]
        va_rows = [r for r in rows if held(r['uid'])]
        (out_dir / 'objaverse_val_uids.txt').write_text('\n'.join(r['uid'] for r in va_rows), encoding='utf-8')
        n0 = len(train)
        train += tokenize_objaverse(tr_rows, caps, tokenizer, vocab, eot, structs)
        # validation: one caption per held-out object
        val += tokenize_objaverse(va_rows, {u: c[:1] for u, c in caps.items()}, tokenizer, vocab, eot)
        print(f'objaverse: {len(tr_rows)} train / {len(va_rows)} val objects, {len(train) - n0} train samples',
              flush=True)
    print(f'{len(train)} train samples, {len(val)} val samples, {time.time() - t0:.0f}s', flush=True)

    n_tok = sum(len(p) + len(t) for p, t, _ in train)
    print(f'avg tokens/sample {n_tok / len(train):.1f}', flush=True)

    # (Adam is invariant to per-parameter gradient scale, so the new embedding rows need no special treatment.)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.98), fused=True)

    epoch_batches = batches(train, args.tokens_per_batch, seed=args.seed)
    steps_per_epoch = math.ceil(len(epoch_batches) / args.grad_accum)
    total_steps = args.max_steps or int(steps_per_epoch * args.epochs)
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * args.warmup), total_steps)
    print(f'{len(epoch_batches)} micro-batches/epoch, {steps_per_epoch} steps/epoch, {total_steps} total steps',
          flush=True)

    def evaluate():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for ids in batches(val, args.tokens_per_batch, shuffle=False):
                inp, att, lab = collate(val, ids, tokenizer.pad_token_id, device)
                l, k = option_loss(model, inp, att, lab, option_ids_t, opt_index)
                tot += float(l); n += k
        model.train()
        return tot / n

    step, micro, epoch, pos, best = 0, 0, 0, 0, float('inf')

    def save(tag):
        d = out_dir / tag
        tmp = out_dir / (tag + '.tmp')
        model.config.use_cache = True
        model.save_pretrained(tmp, safe_serialization=True)
        tokenizer.save_pretrained(tmp)
        save_format_file(tmp, vocab, eot, args.languages.split(','))
        model.config.use_cache = False
        if tag == 'last':
            torch.save(dict(opt=opt.state_dict(), sched=sched.state_dict(), step=step, micro=micro, epoch=epoch,
                            pos=pos, best=best, total_steps=total_steps), tmp / 'trainer_state.pt')
        # replace atomically-ish so a crash during saving never destroys the previous checkpoint
        old = out_dir / (tag + '.old')
        if d.exists():
            if old.exists():
                import shutil; shutil.rmtree(old)
            d.rename(old)
        tmp.rename(d)
        if old.exists():
            import shutil; shutil.rmtree(old)
        print(f'saved {d}', flush=True)

    if resume:
        st = torch.load(state_file, map_location=device, weights_only=False)
        opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        step, micro, epoch, pos, best = st['step'], st['micro'], st['epoch'], st['pos'], st['best']
        assert st['total_steps'] == total_steps, 'arguments differ from the interrupted run'
        if epoch:
            epoch_batches = batches(train, args.tokens_per_batch, seed=args.seed + epoch)
        print(f'resumed at step {step}, epoch {epoch}, batch {pos}, best val {best:.4f}', flush=True)

    model.train()
    t_start = time.time()
    step0 = step
    run_loss, run_tok, seen_tok = 0.0, 0, 0
    while step < total_steps:
        for ids in epoch_batches[pos:]:
            pos += 1
            aug = None
            if args.augment > 0:
                aug = (args.augment, random.Random(args.seed * 1_000_003 + epoch * 100_003 + pos), structs, vocab, eot)
            inp, att, lab = collate(train, ids, tokenizer.pad_token_id, device, aug)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                l, k = option_loss(model, inp, att, lab, option_ids_t, opt_index)
            (l / k / args.grad_accum).backward()
            run_loss += float(l.detach()); run_tok += k; seen_tok += int(att.sum())
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                el = time.time() - t_start
                rec = dict(step=step, epoch=epoch, loss=run_loss / run_tok, lr=sched.get_last_lr()[0],
                           tok_per_s=seen_tok / el, elapsed_min=el / 60,
                           eta_min=el / (step - step0) * (total_steps - step) / 60)
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + '\n'); log.flush()
                run_loss, run_tok = 0.0, 0
            if step % args.eval_every == 0 or step == total_steps:
                v = evaluate()
                rec = dict(step=step, val_loss=v)
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + '\n'); log.flush()
                if v < best:
                    best = v
                    save('best')
            if step % args.save_every == 0:
                save('last')
            if step >= total_steps:
                break
        else:
            epoch += 1
            pos = 0
            epoch_batches = batches(train, args.tokens_per_batch, seed=args.seed + epoch)
            continue
        break
    save('last')


if __name__ == '__main__':
    main()
