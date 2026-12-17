"""
Makes the models shown on the project page (site/models). Each one is a real, unedited run of the program: the request, the
picture, the 3D model, the bricks, the load on every brick and the building steps.

  uv run python tools/make_site_models.py build              # needs the GPU, 1-2 minutes per request; skips finished ones
  uv run --with fast-simplification --with scikit-image python tools/make_site_models.py pack

`build` keeps the raw results in outputs/site (git-ignored); `pack` writes the small files the page loads.
"""
import argparse
import base64
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW, SITE = ROOT / 'outputs' / 'site', ROOT / 'site' / 'models'
SEED = 42
PAUSE = 30  # seconds between two models, for the graphics card to cool down

# id: (language, request)
REQUESTS = {
    'duck': ('en', 'yellow duck'),
    'house': ('hu', 'fehér ház piros tetővel'),
    'snowman': ('hu', 'hóember'),
    'sailboat': ('hu', 'vitorláshajó'),
    'tree': ('en', 'a green tree with a brown trunk'),
    'car': ('de', 'ein rotes Auto'),
    'dinosaur': ('es', 'un dinosaurio verde'),
    'rocket': ('fr', 'une fusée blanche et rouge'),
    'elephant': ('ja', '青い象'),
    'cat': ('it', 'un gatto arancione'),
    'submarine': ('pl', 'żółta łódź podwodna'),
}


def build(only):
    from brickwish import layout, mesh_to_bricks as m2b
    from brickwish.instructions import plan_steps
    from brickwish.text3d import pipeline, trellis2
    from brickwish.wheels import supports
    RAW.mkdir(parents=True, exist_ok=True)
    seen = {}
    image_to_mesh, voxelize = trellis2.image_to_mesh, m2b.voxelize
    sample_arrays = m2b.sample_arrays

    def keep_mesh(*a, **k):
        seen['mesh'] = image_to_mesh(*a, **k)
        return seen['mesh']

    def keep_samples(*a, **k):
        pts, cols = sample_arrays(*a, **k)
        seen['before'] = pts.copy()
        return pts, cols

    def keep_grid(pts, cols, size=18, *a, **k):
        # mesh coordinates -> brick grid (x, y in studs, z in bricks of three plates), as an affine map
        lo, hi = pts.min(0), pts.max(0)
        scale = (size - 1e-3) / (hi - lo).max()
        dims = np.floor((hi - lo) * scale).astype(int) + 1
        grid = (pts - lo) * scale + [(m2b.W - dims[0]) // 2, (m2b.W - dims[1]) // 2, 0]
        src = np.c_[seen['before'], np.ones(len(pts))]
        seen['affine'], *_ = np.linalg.lstsq(src, grid, rcond=None)
        assert np.abs(src @ seen['affine'] - grid).max() < 1e-3
        return voxelize(pts, cols, size, *a, **k)

    trellis2.image_to_mesh, m2b.sample_arrays, m2b.voxelize = keep_mesh, keep_samples, keep_grid
    todo = [key for key in only or REQUESTS if not (RAW / f'{key}.json').exists()]
    for key in todo:
        if key != todo[0]:
            time.sleep(PAUSE)
        lang, request = REQUESTS[key]
        started = time.time()
        try:
            r = pipeline.build(request, seed=SEED, wheels=True)
        except ValueError as e:
            print(f'{key}: FAILED: {e}', flush=True)
            continue
        took = time.time() - started
        bricks = layout.to_structure(r['bricks'])
        load = [float(s) for s in bricks.scores(supports(bricks, r['wheels']) if r['wheels'] else None)]
        steps = [s.to_json() for s in plan_steps(bricks, check_stability=True, wheels=r['wheels'])]
        r.pop('picture').save(RAW / f'{key}.png')
        r.pop('cutout').save(RAW / f'{key}.cutout.png')
        v, f, c = seen['mesh']
        np.savez_compressed(RAW / f'{key}.npz', v=np.c_[v, np.ones(len(v))] @ seen['affine'], f=f, c=c)
        (RAW / f'{key}.json').write_text(json.dumps(dict(r, request=request, lang=lang, load=load, steps=steps,
                                                         took=round(took, 1)), ensure_ascii=False), encoding='utf-8')
        print(f"{key}: \"{request}\" -> \"{r['english']}\", {len(r['bricks'])} parts, all official {not layout.check_parts(r['bricks'])}, {len(r['wheels'])} wheels, stable {r['stable']}, attempts "
              f"{r['attempts']}, {len(steps)} steps, {took:.0f} s, max load {max(load):.2f}", flush=True)


def small_mesh(v, f, c, picture, cells=150, faces=16000):
    """The generated mesh has millions of triangles and an inner shell. This keeps the outer surface only: fills the
    object on a fine grid, takes the surface of that, colours it from the original and simplifies it."""
    import fast_simplification
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    from brickwish.mesh_to_bricks import image_foreground, match_image_tone, sample_arrays
    pts, cols = sample_arrays(v * [1, 1, 1.2], f, c, n_points=1_500_000)   # hidden samples come back without a colour
    cols = match_image_tone(cols, image_foreground(picture))                # as the program does before it picks brick colours
    lo = pts.min(0)
    step = np.ptp(pts, axis=0).max() / cells
    cell = np.floor((pts - lo) / step).astype(int) + 4
    solid = np.zeros(cell.max(0) + 5, bool)
    solid[tuple(cell.T)] = True
    solid = ndimage.binary_fill_holes(ndimage.binary_closing(solid, iterations=2))
    solid = ndimage.binary_erosion(solid, iterations=1) | (solid & ~ndimage.binary_dilation(ndimage.binary_erosion(solid, iterations=2), iterations=3))
    mv, mf, *_ = marching_cubes(ndimage.gaussian_filter(solid.astype(np.float32), 0.9), 0.4)
    sv, sf = fast_simplification.simplify(mv.astype(np.float32), mf.astype(np.int32),
                                          target_reduction=max(0.0, 1 - faces / len(mf)))
    sv = (sv - 4 + 0.5) * step + lo
    seen = ~np.isnan(cols).any(1)
    near = cKDTree(pts[seen]).query(sv, k=6)[1]
    return sv / [1, 1, 1.2], sf[:, ::-1], np.median(cols[seen][near], axis=1)


def pack(only):
    from PIL import Image
    from brickwish.data.colors import HEX, KEYS, LDRAW_CODE, NAME_EN, NAME_HU, TRANS_KEYS
    from brickwish.wheels import LAYERS, PIN_HEIGHT, PLATE, TYRES
    keys = KEYS + TRANS_KEYS
    SITE.mkdir(parents=True, exist_ok=True)
    index = []
    for key in REQUESTS:
        raw = RAW / f'{key}.json'
        if not raw.exists():
            continue
        r = json.loads(raw.read_text(encoding='utf-8'))
        picture = Image.open(RAW / f'{key}.cutout.png')
        picture = picture.crop(picture.getchannel('A').getbbox())
        wheels = r.get('wheels', [])
        index.append(dict(id=key, lang=r['lang'], request=r['request'], english=r['english'], bricks=len(r['bricks']),
                          **(dict(wheels=len(wheels)) if wheels else {}), steps=len(r['steps']), stable=r['stable'],
                          seconds=r['seconds'], attempts=r['attempts'], load=round(100 * max(r['load']), 1), size=picture.size))
        if only and key not in only:
            continue
        picture.save(SITE / f'{key}.webp', quality=88)
        z = np.load(RAW / f'{key}.npz')
        v, f, c = small_mesh(z['v'], z['f'], z['c'], picture)
        if wheels:  # the lowest layer is off the ground then, the mesh still stands on it
            v[:, 2] -= (TYRES[wheels[0]['tyre']]['diameter'] / 2 - PIN_HEIGHT) / (LAYERS * PLATE)
        order = [i for s in r['steps'] for i in s['bricks']]
        step = {i: k for k, s in enumerate(r['steps']) for i in s['bricks']}
        b64 = lambda a: base64.b64encode(a.tobytes()).decode()
        data = dict(
            # [h, w, x, y, z, colour, load in 0.01 %, step, t, shape unless it is a brick or plate], in building order; z and t
            # are in plates, the shapes are those of brickwish/data/parts.py
            bricks=[[h, w, x, y, z, keys.index(color), round(10000 * load), k, t, *([shape] if shape else [])]
                    for (h, w, x, y, z, t, shape, color), load, k in ((r['bricks'][i], r['load'][i], step[i]) for i in order)],
            hold=[k for k, s in enumerate(r['steps']) if not s['stable']],  # steps after which something must be held
            below=[order.index(i) for s in r['steps'] for i in s['from_below']],
            mesh=dict(v=b64(np.clip(np.round(v * 2048 + 4096), 0, 65535).astype('<u2')), c=b64(np.round(c.clip(0, 1) * 255).astype('u1')),
                      f=b64(f.astype('<u2'))))
        if wheels:  # [x, y, z, direction of the pin, tyre], see brickwish.wheels; pushed on in the last step
            data['wheels'] = [[w[k] for k in ('x', 'y', 'z', 'dir', 'tyre')] for w in wheels]
        assert len(v) < 65536
        (SITE / f'{key}.json').write_text(json.dumps(data, separators=(',', ':')), encoding='utf-8')
        print(key, len(f), 'faces', (SITE / f'{key}.json').stat().st_size // 1024, 'KB')
    palette = [[HEX[k], NAME_EN[k], NAME_HU[k], LDRAW_CODE[k]] for k in keys]  # glass last, with its opacity
    (SITE / 'index.json').write_text(json.dumps(dict(palette=palette, models=index), ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')  # requests in any script, also on a Windows console
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['build', 'pack'])
    ap.add_argument('only', nargs='*', help='ids to build or pack (default: all)')
    args = ap.parse_args()
    build(args.only) if args.what == 'build' else pack(args.only)
