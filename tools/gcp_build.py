"""
Runs the Objaverse brick build (tools/build_objaverse_bricks.py) on a Google Cloud Spot VM and streams the results
back into the local output file:

1. pick the best value Spot machine right now: Google's own price list (Cloud Billing Catalog, cached for a day in
   data/cloud-prices.json) per vCPU-hour, divided by the speed per vCPU, within the project's quotas per region;
   the largest size that fits; every zone of the region is tried in turn (Spot capacity is per zone);
2. pack src/brickwish + tools + the job list (objects not yet in the local output), create the VM (it deletes itself
   after --max_hours even if this script dies), install Python packages, start the build detached on the VM;
3. every poll, the new output lines are appended to the local output file, so a reclaimed Spot VM loses nothing:
   run the script again and it continues with what is left;
4. the VM is deleted at the end (also on errors), unless --keep.

  python tools/gcp_build.py --out data/objaverse_bricks.jsonl [--machine auto|c2d-highcpu-56] [--zone ...]
Needs the Google Cloud CLI logged in, a project with Compute Engine + billing (--project, default: the one set in gcloud).
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data' / 'cloud-prices.json'
GCLOUD = (str(Path(os.environ.get('LOCALAPPDATA', '')) / 'Google/Cloud SDK/google-cloud-sdk/bin/gcloud.cmd')
          if sys.platform == 'win32' else 'gcloud')
# families: shape, RAM GB per vCPU, speed per vCPU (n2 = 1; c2d measured 1.12; t2d has one
# physical core per vCPU, no SMT: 1.5 is an estimate), sizes, quota metric
FAMILIES = {
    'n2': dict(sku='N2', shape='highcpu', ram=1, speed=1.0, sizes=[96, 64, 48, 32, 16], quota='N2_CPUS'),
    'n2d': dict(sku='N2D AMD', shape='highcpu', ram=1, speed=1.0, sizes=[96, 64, 48, 32, 16], quota='N2D_CPUS'),
    'c2d': dict(sku='C2D AMD', shape='highcpu', ram=2, speed=1.12, sizes=[112, 56, 32, 16], quota='C2D_CPUS'),
    'c3d': dict(sku='C3D', shape='highcpu', ram=2, speed=1.25, sizes=[90, 60, 30, 16], quota='C3D_CPUS'),
    't2d': dict(sku='T2D AMD', shape='standard', ram=4, speed=1.5, sizes=[60, 48, 32, 16], quota='T2D_CPUS'),
}
LAST_ERROR = ''
GB_PER_WORKER = 3  # big meshes + trimesh + voxels: 1.5 GB let a 96 GB VM thrash on the largest models


def gcloud(args, allow_fail=False, live=False):
    cmd = [GCLOUD] + args
    if sys.platform == 'win32':  # gcloud.cmd needs cmd.exe: quote what cmd would otherwise interpret (| & < > ^)
        cmd = ' '.join(f'"{a}"' if re.search(r'[\s|&<>^()]', a) else a for a in cmd)
    try:
        if live:
            subprocess.run(cmd, shell=sys.platform == 'win32', check=True)
            return ''
        r = subprocess.run(cmd, shell=sys.platform == 'win32', capture_output=True, text=True, encoding='utf-8',
                           errors='replace', check=True)
        return r.stdout
    except subprocess.CalledProcessError as e:
        global LAST_ERROR
        LAST_ERROR = next((l for l in reversed((e.stderr or '').splitlines()) if l.strip() and 'WARNING' not in l), '')
        if allow_fail:
            return None
        raise RuntimeError(f'gcloud {" ".join(args[:3])}: {(e.stderr or "").strip().splitlines()[-1:] }') from e


def prices(project):
    try:
        c = json.loads(CACHE.read_text())
        if time.time() - c['at'] < 24 * 3600 and all(any(r['fam'] == f for r in c['rows']) for f in FAMILIES):
            return c['rows']
    except (OSError, ValueError, KeyError):
        pass
    tok = gcloud(['auth', 'print-access-token']).strip()
    skus, page = [], ''
    while True:
        url = ('https://cloudbilling.googleapis.com/v1/services/6F81-5844-456A/skus?currencyCode=USD&pageSize=5000'
               + (f'&pageToken={page}' if page else ''))
        req = urllib.request.Request(url, headers={'Authorization': f'Bearer {tok}', 'x-goog-user-project': project})
        r = json.load(urllib.request.urlopen(req))
        skus += [s for s in r.get('skus', []) if s['description'].startswith('Spot Preemptible ')]
        page = r.get('nextPageToken')
        if not page:
            break

    def unit(s):
        p = s['pricingInfo'][0]['pricingExpression']['tieredRates'][-1]['unitPrice']
        return int(p.get('units', 0)) + p.get('nanos', 0) / 1e9

    rows = []
    for fam, F in FAMILIES.items():
        core = [s for s in skus if s['description'].startswith(f"Spot Preemptible {F['sku']} Instance Core")]
        ram = [s for s in skus if s['description'].startswith(f"Spot Preemptible {F['sku']} Instance Ram")]
        for c in core:
            for region in c['serviceRegions']:
                m = next((s for s in ram if region in s['serviceRegions']), None)
                if m:
                    rows.append(dict(fam=fam, region=region, perVcpu=unit(c) + F['ram'] * unit(m)))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(dict(at=time.time(), rows=rows)))
    return rows


def pick_machines(project, scan=90, min_vcpus=16):
    """every usable (machine, region): best value first, then the bigger size (small sizes are a fallback, because
    Spot capacity for the big ones runs out often); only regions open to the project, sizes within the quotas"""
    rows = sorted(({**r, 'cost': r['perVcpu'] / FAMILIES[r['fam']]['speed']} for r in prices(project)),
                  key=lambda r: r['cost'])
    pq = json.loads(gcloud(['compute', 'project-info', 'describe', f'--project={project}', '--format=json']))
    g = next((q for q in pq.get('quotas', []) if q['metric'] == 'CPUS_ALL_REGIONS'), None)
    global_room = g['limit'] - g['usage'] if g else 32
    quotas = {}
    out = []
    for r in rows[:scan]:
        if r['region'] not in quotas:
            raw = gcloud(['compute', 'regions', 'describe', r['region'], f'--project={project}', '--format=json'],
                         allow_fail=True)
            quotas[r['region']] = ({x['metric']: x['limit'] - x['usage'] for x in json.loads(raw).get('quotas', [])}
                                   if raw else None)
        q = quotas[r['region']]
        if q is None:
            continue  # region not open to the project
        F = FAMILIES[r['fam']]
        room = min(global_room, q.get('CPUS', 0), q.get(F['quota'], 0))
        fits = [n for n in F['sizes'] if min_vcpus <= n <= room]
        for rank, size in enumerate(fits):
            out.append(dict(machine=f"{r['fam']}-{F['shape']}-{size}", region=r['region'], vcpus=size, rank=rank,
                            ram=size * F['ram'], perVcpu=r['perVcpu'], cost=r['cost']))
    # first the biggest size of every region (best value first), then the next size everywhere, ...: a region
    # without Spot capacity for its big machines rarely has it for the smaller ones a minute later
    return sorted(out, key=lambda m: (m['rank'], m['cost']))


def machine_zones(project, machines):
    """{machine type: [zones offering it]} in one call (the price list has SKUs where a type is missing)"""
    names = ','.join(sorted({m['machine'] for m in machines}))  # no '|': gcloud.cmd re-parses its arguments
    raw = gcloud(['compute', 'machine-types', 'list', f'--project={project}', f'--filter=name=({names})',
                  '--format=value(name,zone)'], allow_fail=True) or ''
    zones = {}
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) == 2:
            zones.setdefault(parts[0], []).append(parts[1])
    return zones


STARTUP = r'''#!/bin/bash
set -e
export HOME=/root
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
uv venv /opt/venv --python 3.11
uv pip install --python /opt/venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python /opt/venv/bin/python "numpy<2" scipy networkx "trimesh==5.2.5" pillow huggingface_hub hf-xet \
  "transformers==4.51.3"
touch /opt/ready
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/objaverse_bricks.jsonl')
    ap.add_argument('--project', default='', help='default: the active gcloud project')
    ap.add_argument('--machine', default='auto')
    ap.add_argument('--zone', default='')
    ap.add_argument('--max_hours', type=float, default=3)
    ap.add_argument('--keep', action='store_true')
    ap.add_argument('--limit', type=int, default=None, help='only this many objects (smoke test)')
    ap.add_argument('--dry_run', action='store_true', help='only show the machine choice')
    args = ap.parse_args()
    args.project = args.project or gcloud(['config', 'get', 'project']).strip()
    out = (ROOT / args.out).resolve()
    name = f'brickwish-build-{int(time.time()):x}'
    tmp = Path(tempfile.mkdtemp(prefix='brickwish-cloud-'))

    # ---------------------------------------------------------------- 1. machine
    if args.machine == 'auto':
        cands = pick_machines(args.project)
        if not cands:
            sys.exit('[cloud] no machine fits the quotas right now')
        print('[cloud] best value now: ' + ' | '.join(
            f"{m['machine']}@{m['region']} ${m['perVcpu'] * m['vcpus']:.3f}/h" for m in cands[:6]), flush=True)
        zones = machine_zones(args.project, cands)
        tries = [(m, z) for m in cands for z in sorted(zones.get(m['machine'], [])) if z.startswith(m['region'] + '-')]
        if not tries:
            sys.exit('[cloud] none of the best value machine types exist in their regions')
    else:
        fam, _, n = args.machine.split('-')
        m = dict(machine=args.machine, vcpus=int(n), ram=int(n) * FAMILIES[fam]['ram'], perVcpu=None)
        tries = [(m, args.zone or 'europe-west4-a')]
    if args.dry_run:
        print(f'[cloud] {len(tries)} tries: ' + ', '.join(f"{m['machine']}@{z}" for m, z in tries[:12]))
        return

    # ---------------------------------------------------------------- 2. the job list + the code
    jobs_file = tmp / 'jobs.jsonl'
    cmd = [sys.executable, str(ROOT / 'tools/build_objaverse_bricks.py'), '--out', str(out),
           '--save_jobs', str(jobs_file)] + (['--limit', str(args.limit)] if args.limit else [])
    subprocess.run(cmd, check=True, env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')})
    n_jobs = sum(1 for _ in open(jobs_file, encoding='utf-8'))
    if not n_jobs:
        print('[cloud] nothing left to build')
        return
    tar = tmp / 'brickwish.tgz'
    with tarfile.open(tar, 'w:gz') as t:
        t.add(ROOT / 'src/brickwish', 'src/brickwish', filter=lambda i: None if ('__pycache__' in i.name or
                                                                                '/webui' in i.name) else i)
        for f in ['mesh_to_bricks.py', 'build_objaverse_bricks.py', 'objaverse_categories.py']:
            t.add(ROOT / 'tools' / f, f'tools/{f}')
        t.add(jobs_file, 'jobs.jsonl')
    (tmp / 'startup.sh').write_text(STARTUP, newline='\n')

    machine = zone = None
    for m, z in tries:
        print(f"[cloud] creating {name} ({m['machine']}, Spot, {z}, auto-delete after {args.max_hours} h)...",
              flush=True)
        ok = gcloud(['compute', 'instances', 'create', name, f'--project={args.project}', f'--zone={z}',
                     f"--machine-type={m['machine']}", '--provisioning-model=SPOT',
                     '--instance-termination-action=DELETE', f'--max-run-duration={int(args.max_hours * 3600)}s',
                     '--image-family=debian-12', '--image-project=debian-cloud', '--boot-disk-size=30GB',
                     f'--metadata-from-file=startup-script={tmp / "startup.sh"}', '--quiet'], allow_fail=True)
        if ok is not None:
            machine, zone = m, z
            break
        print(f'[cloud]   failed: {LAST_ERROR.strip()[:200]}', flush=True)
    if not machine:
        sys.exit('[cloud] could not create a VM anywhere')
    workers = max(1, min(machine['vcpus'], int(machine['ram'] / GB_PER_WORKER)))
    t0 = time.time()

    def ssh(remote, allow_fail=True):
        return gcloud(['compute', 'ssh', name, f'--project={args.project}', f'--zone={zone}', '--quiet',
                       '--command', remote], allow_fail=allow_fail)

    failed = None
    got = 0
    try:
        # ------------------------------------------------------------ 3. wait for the packages
        for i in range(80):
            r = ssh('test -f /opt/ready && echo READY')
            if r and 'READY' in r:
                break
            time.sleep(15)
        else:
            raise RuntimeError('the VM did not get ready in time')
        print(f'[cloud] ready after {(time.time() - t0) / 60:.1f} min; {n_jobs} objects, {workers} workers',
              flush=True)
        gcloud(['compute', 'scp', str(tar), f'{name}:brickwish.tgz', f'--project={args.project}', f'--zone={zone}',
                '--quiet'])
        job = (f'cd ~/b && PYTHONPATH=src:tools /opt/venv/bin/python -u tools/build_objaverse_bricks.py '
               f'--jobs jobs.jsonl --out out.jsonl --workers {workers} --tmp /tmp/objv; echo $? > done')
        (tmp / 'job.sh').write_text('#!/bin/bash\n' + job + '\n', newline='\n')
        gcloud(['compute', 'scp', str(tmp / 'job.sh'), f'{name}:job.sh', f'--project={args.project}',
                f'--zone={zone}', '--quiet'])
        ssh('mkdir -p ~/b && cd ~/b && tar -xzf ~/brickwish.tgz && (nohup bash ~/job.sh > ~/b/run.log 2>&1 &) '
            '&& echo started', allow_fail=False)
        # ------------------------------------------------------------ 4. poll: log + new result lines
        shown, misses, rc = 0, 0, None
        with open(out, 'a', encoding='utf-8') as f:
            while rc is None:
                time.sleep(30)
                r = ssh(f'cd ~/b && tail -n +{shown + 1} run.log 2>/dev/null; printf @@OUT:; tail -n +{got + 1} out.jsonl 2>/dev/null | '
                        f'gzip | base64 -w0; printf @@DONE:; cat done 2>/dev/null; true')
                if r is None:
                    st = gcloud(['compute', 'instances', 'describe', name, f'--project={args.project}',
                                 f'--zone={zone}', '--format=value(status)'], allow_fail=True)
                    if not st or re.search('TERMINATED|STOPPING|SUSPENDED', st):
                        raise RuntimeError(f'the Spot VM is gone ({(st or "deleted").strip()}): Google reclaimed '
                                           'it; run again to continue with what is left')
                    misses += 1
                    if misses > 10:
                        raise RuntimeError('lost the VM (no answer for 5 minutes)')
                    continue
                misses = 0
                log, rest = r.split('@@OUT:', 1)
                blob, done = rest.split('@@DONE:', 1)
                raw = log.splitlines()
                shown += len(raw)  # every raw line, so the next tail starts right after them
                for l in raw:
                    if l.strip() and 'UserWarning' not in l and 'warnings.warn' not in l:
                        print('  ' + l, flush=True)
                if blob.strip():
                    import base64
                    import gzip
                    new = gzip.decompress(base64.b64decode(blob.strip())).decode('utf-8')
                    rows = [l for l in new.split('\n') if l.strip()]
                    # only whole lines: the last one may still be being written
                    if not new.endswith('\n') and rows:
                        rows = rows[:-1]
                    for l in rows:
                        f.write(l + '\n')
                    f.flush()
                    got += len(rows)
                if done.strip().isdigit():
                    rc = int(done.strip())
        if rc != 0:
            raise RuntimeError(f'the build exited with {rc} on the VM')
        print(f'[cloud] {got} objects back into {out}', flush=True)
    except Exception as e:  # noqa: BLE001
        failed = e
        print(f'[cloud] {e}', flush=True)
    finally:
        mins = (time.time() - t0) / 60
        if args.keep:
            print(f'[cloud] --keep: {name} still runs (gcloud compute instances delete {name} --zone={zone})')
        else:
            print(f'[cloud] deleting {name}...', flush=True)
            gcloud(['compute', 'instances', 'delete', name, f'--project={args.project}', f'--zone={zone}',
                    '--quiet'], allow_fail=True)
        price = f", about ${machine['perVcpu'] * machine['vcpus'] * mins / 60:.2f}" if machine.get('perVcpu') else ''
        print(f'[cloud] {mins:.1f} min on the VM{price}; {got} objects back', flush=True)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
