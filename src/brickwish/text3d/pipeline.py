"""
Request in any language -> English -> description -> picture -> cutout -> 3D model -> coloured, stable bricks.

Everything runs in this Python process. The networks take turns on the GPU, so the peak is that of the largest one
(9.6 GB), not their sum.

  uv run python -m brickwish.text3d.pipeline "fehér ház piros tetővel" --out house
"""
import argparse
import gc
import json
import logging
import time
from pathlib import Path

import torch

ATTEMPTS = 3  # pictures drawn before giving up
logger = logging.getLogger(__name__)


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def draw(context, negative, seed, device='cuda', size=512, steps=25, progress=None):
    """Text features -> picture."""
    from brickwish.text3d import moss_image
    net = moss_image.load_transformer(device)
    latents = moss_image.sample(net, context, negative, seed=seed, size=size, steps=steps, progress=progress)
    del net
    free_gpu()
    return moss_image.decode(latents)


def build(request: str, seed: int = 42, size: int = 20, device: str = 'cuda', notify=None, wheels: bool = False) -> dict:
    """`notify(event, data)`: 'stage' (name, fraction), 'english' str, 'picture' PIL image with transparent background.
    `wheels`: vehicles get real wheels.
    Returns the result of `mesh_to_bricks` plus english, caption, kind, picture and seconds per stage."""
    from brickwish.mesh_to_bricks import mesh_to_bricks
    from brickwish.text3d.caption import NEGATIVE, Writer, picture_caption
    from brickwish.text3d.cutout import cut_out
    from brickwish.text3d.trellis2 import image_to_mesh
    notify = notify or (lambda event, data: None)
    seconds, started = {}, time.time()

    def done(stage):
        nonlocal started
        free_gpu()
        seconds[stage] = round(seconds.get(stage, 0) + time.time() - started, 1)
        started = time.time()

    notify('stage', ('caption', 0.0))
    writer = Writer(device)
    english = writer.translate(request)
    notify('english', english)
    caption = writer.describe(english)
    kind = writer.kind
    context, negative = writer.encode(picture_caption(caption)), writer.encode(NEGATIVE)
    del writer
    done('caption')

    for attempt in range(ATTEMPTS):
        try:
            notify('stage', ('picture', 0.0))
            picture = draw(context, negative, seed + attempt, device,
                           progress=lambda f: notify('stage', ('picture', f)))
            cutout = cut_out(picture)
            notify('picture', cutout)
            done('picture')

            notify('stage', ('model', 0.0))
            mesh = image_to_mesh(cutout, seed=seed, device=device, progress=lambda f: notify('stage', ('model', f)))
            done('model')

            notify('stage', ('bricks', 0.0))
            result = mesh_to_bricks(mesh, size=size, tries=8, max_drop=0.1, seed=seed,
                                    prompt=f'{request}, {english}', image=cutout,
                                    description=caption, wheels=wheels and kind == 'vehicle', kind=kind)
            done('bricks')
        except ValueError as e:  # no clear object in the picture, or its parts do not hang together
            logger.warning(f'Attempt {attempt + 1} for "{request}" failed: {e}')
            if attempt == ATTEMPTS - 1:
                raise
            free_gpu()
        else:
            break
    return dict(result, english=english, caption=caption, kind=kind, picture=picture, cutout=cutout, seconds=seconds, attempts=attempt + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('request', nargs='+')
    ap.add_argument('--out', default='model', help='output name without extension (several requests: -1, -2, ...)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--size', type=int, default=20, help='longest side in studs')
    ap.add_argument('--no-wheels', action='store_true', help='vehicles get wheels made of bricks, not real ones')
    args = ap.parse_args()
    for i, request in enumerate(args.request):
        out = Path(args.out if len(args.request) == 1 else f'{args.out}-{i + 1}')
        torch.cuda.reset_peak_memory_stats()
        r = build(request, seed=args.seed, size=args.size, wheels=not args.no_wheels)
        r.pop('picture').save(f'{out}.png')
        r.pop('cutout').save(f'{out}.cutout.png')
        r['request'], r['peak_gb'] = request, round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
        Path(f'{out}.json').write_text(json.dumps(r, ensure_ascii=False), encoding='utf-8')
        print(f"{request}: {len(r['bricks'])} bricks, {len(r['wheels'])} wheels, stable: {r['stable']}, dropped {r['n_dropped']}/{r['voxels']}, "
              f"{r['seconds']}, attempts {r['attempts']}, peak {r['peak_gb']} GB\n  {r['caption']}", flush=True)


if __name__ == '__main__':
    main()
