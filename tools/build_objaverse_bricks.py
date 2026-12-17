"""
Builds extra, coloured training structures from Objaverse 3D models (animals, plants, vehicles, buildings,
everyday objects) with tools/mesh_to_bricks.py.

* Objects: Objaverse-LVIS categories from tools/objaverse_categories.py, plus keyword categories (tree, house, ...)
  found through Cap3D captions. Only licences that allow derivatives and commercial use (CC-BY, CC-BY-SA, CC0);
  author and licence of every object are kept for attribution.
* Each object is downloaded, converted (several worker processes) and deleted again, so disk use stays small.
* Output: jsonl, one line per object {uid, category, name_en, name_hu, bricks: [[h,w,x,y,z,colour]], stable, ...};
  re-running skips objects that are already in the output (resumable).

  uv run python tools/build_objaverse_bricks.py --out data/objaverse_bricks.jsonl
"""
import argparse
import csv
import gzip
import json
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from objaverse_categories import CATEGORIES, KEYWORD_CATEGORIES  # noqa: E402

REPO = 'allenai/objaverse'
OK_LICENSES = ('by', 'by-sa', 'cc0')
TOO_LARGE = 'too large'  # download() result: written as a failed row, so a re-run does not fetch it again


def hub(path: str) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, path, repo_type='dataset')


def load_cap3d() -> dict:
    from huggingface_hub import hf_hub_download
    p = hf_hub_download('tiange/Cap3D', 'Cap3D_automated_Objaverse_full.csv', repo_type='dataset')
    with open(p, encoding='utf-8') as f:
        return {r[0]: r[1] for r in csv.reader(f) if len(r) >= 2}


def license_key(meta: dict) -> str | None:
    """Objaverse (Sketchfab) licence codes: by, by-sa, by-nd, by-nc, by-nc-sa, by-nc-nd, cc0, ...
    Only licences that allow derivatives and commercial use are kept."""
    lic = (meta.get('license') or '').strip().lower()
    return lic if lic in OK_LICENSES else None


def select_objects(args, cap3d, paths) -> list[dict]:
    rng = random.Random(args.seed)
    lvis = json.load(gzip.open(hub('lvis-annotations.json.gz')))
    jobs, taken = [], set()
    for cat, (en, hu) in CATEGORIES.items():
        uids = [u for u in lvis.get(cat, []) if u in paths]
        if not uids:
            print(f'(no LVIS objects for {cat})', flush=True)
            continue
        rng.shuffle(uids)
        for u in uids[:args.per_category]:
            if u not in taken:
                taken.add(u)
                jobs.append(dict(uid=u, category=cat, name_en=en, name_hu=hu))
    for kw, (en, hu) in KEYWORD_CATEGORIES.items():
        # the caption has to be *about* the keyword: it is the head of the first noun phrase, singular
        rx = re.compile(rf'^(an? |the )?(3d model of |3d rendering of |low[- ]poly |cartoon |stylized )*(an? )?'
                        rf'([\w-]+,? ){{0,3}}{re.escape(kw)}\b(?!s\b)(?! (shaped|candle|holder|figurine|toy))', re.I)
        uids = [u for u, c in cap3d.items() if u in paths and u not in taken and rx.search(c)]
        rng.shuffle(uids)
        for u in uids[:args.per_keyword]:
            taken.add(u)
            jobs.append(dict(uid=u, category='kw:' + kw, name_en=en, name_hu=hu))
    return jobs


def attach_licenses(jobs, paths):
    shards = sorted({paths[j['uid']].split('/')[1] for j in jobs})
    meta = {}
    with ThreadPoolExecutor(8) as ex:
        for shard, d in zip(shards, ex.map(lambda s: json.load(gzip.open(hub(f'metadata/{s}.json.gz'))), shards)):
            meta.update({u: d[u] for u in d})
    out = []
    for j in jobs:
        m = meta.get(j['uid'], {})
        lic = license_key(m)
        if lic:
            user = m.get('user') or {}
            out.append(dict(j, license=lic, license_name=m.get('license'), author=user.get('displayName') or
                            user.get('username'), source=m.get('viewerUrl') or m.get('uri'), title=m.get('name')))
    return out


def convert_one(job: dict, glb_path: str, size: int) -> dict:
    from mesh_to_bricks import mesh_to_bricks
    try:
        r = mesh_to_bricks(glb_path, plates=False, size=size, seed=hash(job['uid']) % 1000)
        return dict(job, ok=True, **r)
    except Exception as e:
        return dict(job, ok=False, error=f'{type(e).__name__}: {str(e)[:200]}')
    finally:
        try:
            os.remove(glb_path)
        except OSError:
            pass


MAX_BYTES = 150 * 2 ** 20  # very large scenes take long and are rarely single objects
# The Hub allows 3000 "resolver" requests per 5 minutes without a token (header RateLimit-Policy). One plain GET per
# file (no extra metadata request), spaced by one shared limiter, stays under it; a 429 pauses every thread until the
# window the RateLimit header names is over.
HF_RATE = float(os.environ.get('HF_RATE', 8))  # requests per second
_rate_lock = threading.Lock()
_next_slot = [0.0]
_pause_until = [0.0]


def _rate_wait():
    with _rate_lock:
        now = time.time()
        t = max(now, _next_slot[0], _pause_until[0])
        _next_slot[0] = t + 1 / HF_RATE
    if t > now:
        time.sleep(t - now)


def download(job, paths, tmp_dir) -> str | None:
    path = job.get('path') or paths[job['uid']]
    url = f'https://huggingface.co/datasets/{REPO}/resolve/main/{path}'
    dst = Path(tmp_dir) / f"{job['uid']}.glb"
    for attempt in range(8):
        _rate_wait()
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'brickwish-data-build'})
            with urllib.request.urlopen(req, timeout=120) as r:  # follows the redirect to the file store
                if int(r.headers.get('Content-Length') or 0) > MAX_BYTES:
                    return TOO_LARGE
                with open(dst, 'wb') as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            if dst.stat().st_size > MAX_BYTES:
                dst.unlink()
                return TOO_LARGE
            return str(dst)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                m = re.search(r't=(\d+)', e.headers.get('RateLimit', '') or '')
                wait = int(m.group(1)) + 2 if m else 60
                with _rate_lock:
                    _pause_until[0] = max(_pause_until[0], time.time() + wait + random.random() * 3)
                continue
            if e.code >= 500:
                time.sleep(5 + random.random() * 5)
                continue
            print('download failed', job['uid'], e.code, flush=True)
            return None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            time.sleep(5 + random.random() * 5)
    print('download failed', job['uid'], 'gave up', flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--per_category', type=int, default=80)
    ap.add_argument('--per_keyword', type=int, default=150)
    ap.add_argument('--size', type=int, default=18)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--tmp', default='data/objaverse_tmp')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save_jobs', default=None,
                    help='only select the objects (minus those already in --out) and write them here as jsonl')
    ap.add_argument('--jobs', default=None, help='process the objects of a --save_jobs file (no selection step)')
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(l)['uid'] for l in open(out, encoding='utf-8') if l.strip()}
    if args.jobs:
        paths = {}
        jobs = [json.loads(l) for l in open(args.jobs, encoding='utf-8') if l.strip()]
    else:
        paths = json.load(gzip.open(hub('object-paths.json.gz')))
        cap3d = load_cap3d()
        jobs = select_objects(args, cap3d, paths)
        print(f'{len(jobs)} candidate objects ({time.time() - t0:.0f}s)', flush=True)
        jobs = attach_licenses(jobs, paths)
        print(f'{len(jobs)} with a usable licence', flush=True)
        for j in jobs:
            j['cap3d'] = cap3d.get(j['uid'])
            j['path'] = paths[j['uid']]
    jobs = [j for j in jobs if j['uid'] not in done]
    if args.limit:
        jobs = jobs[:args.limit]
    if args.save_jobs:
        with open(args.save_jobs, 'w', encoding='utf-8') as f:
            for j in jobs:
                f.write(json.dumps(j, ensure_ascii=False) + '\n')
        print(f'{len(jobs)} jobs written to {args.save_jobs} ({len(done)} already done)', flush=True)
        return
    print(f'{len(jobs)} to process ({len(done)} already done)', flush=True)

    Path(args.tmp).mkdir(parents=True, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(dir=args.tmp)
    n_ok = n_stable = 0
    with open(out, 'a', encoding='utf-8') as f, ProcessPoolExecutor(args.workers) as pool, \
            ThreadPoolExecutor(args.workers) as dl:
        pending = set()
        it = iter(jobs)

        def submit_next():
            j = next(it, None)
            if j is None:
                return False
            pending.add(dl.submit(lambda jj=j: (jj, download(jj, paths, tmp_dir))))
            return True

        for _ in range(args.workers * 2):
            submit_next()
        conv = set()
        k = 0
        while pending or conv:
            for fut in [p for p in pending if p.done()]:
                pending.discard(fut)
                j, p = fut.result()
                if p == TOO_LARGE:
                    f.write(json.dumps(dict(j, ok=False, error='too large (> 150 MB)'), ensure_ascii=False) + '\n')
                    f.flush()
                    k += 1
                elif p:
                    conv.add(pool.submit(convert_one, j, p, args.size))
                submit_next()
            for fut in [c for c in conv if c.done()]:
                conv.discard(fut)
                r = fut.result()
                k += 1
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
                f.flush()
                n_ok += r['ok']
                n_stable += bool(r.get('stable'))
                if k % 50 == 0:
                    el = time.time() - t0
                    print(f'{k}/{len(jobs)} ok={n_ok} stable={n_stable} {el / 60:.1f} min', flush=True)
            time.sleep(0.05)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f'done: {k} processed, {n_ok} converted, {n_stable} stable, {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
