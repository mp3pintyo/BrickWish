"""
BrickWish web UI: a local FastAPI server with a WebGL (three.js) viewer.

Two kinds of builders: 'text3d' (text -> picture -> 3D model -> bricks, see brickwish.text3d) and the language models that
write the bricks directly.

  uv run brickwish                      # http://127.0.0.1:7860
  uv run brickwish --model path/to/language-model --port 7860

The networks of text3d leave the GPU as soon as their step is done. Everything else that stays loaded between requests (a
language model, the dictionary, the physics processes) is dropped after --idle-minutes without work.

Progress is streamed to the browser with Server-Sent Events; language models brick by brick (including physics rollbacks).
"""
import argparse
import base64
import contextlib
import functools
import io
import json
import os
import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

STATIC = Path(__file__).parent / 'static'
TEXT3D = 'text3d'

app = FastAPI(title='BrickWish')
app.mount('/static', StaticFiles(directory=STATIC), name='static')

_state = dict(models=[], default=None, loaded_name=None, model=None)
_gpu_lock = threading.Lock()

_use = dict(running=0, last=0.0, loaded=False)  # what the idle watch looks at
_use_lock = threading.Lock()


@contextlib.contextmanager
def _working():
    """Around everything that may load something: no unloading meanwhile, and the idle time starts at its end."""
    with _use_lock:
        _use.update(running=_use['running'] + 1, loaded=True)
    try:
        yield
    finally:
        with _use_lock:
            _use.update(running=_use['running'] - 1, last=time.monotonic())


def unload_if_idle(seconds: float) -> bool:
    """Frees the models and the physics processes when nothing has run for `seconds`. They load again when needed."""
    with _use_lock:  # new work waits until the unloading is done
        if _use['running'] or not _use['loaded'] or time.monotonic() - _use['last'] < seconds:
            return False
        if _physics_pool.cache_info().currsize:
            _physics_pool().shutdown()
            _physics_pool.cache_clear()
        from brickwish.text3d.caption import forget_dictionary
        forget_dictionary()
        _unload_model()
        _use['loaded'] = False
        return True


def _watch_idle(seconds: float):
    while True:
        time.sleep(min(30, seconds / 4))
        try:
            if unload_if_idle(seconds):
                print(f'Idle for {seconds / 60:g} min: models unloaded.', flush=True)
        except Exception:  # the watch must survive
            import traceback
            traceback.print_exc()


@functools.cache
def _physics_pool() -> ProcessPoolExecutor:
    """Processes for the physics checks of the instructions, started at the first use."""
    return ProcessPoolExecutor(max_workers=max(1, min(6, (os.cpu_count() or 2) // 2)))


def _discover_models(extra: list[str]) -> list[dict]:
    """Builders offered in the UI: explicit --model paths, text3d, local compact checkpoints, the original BrickGPT."""
    found, seen = [], set()

    def add(path, label):
        if path not in seen:
            seen.add(path)
            found.append(dict(id=path, label=label, kind='text3d' if path == TEXT3D else 'bricks'))

    for m in extra:
        add(m, Path(m).name if os.path.exists(m) else m)
    add(TEXT3D, 'Picture → 3D shape → bricks (recommended)')
    root = Path(os.environ.get('BRICKWISH_MODELS_DIR', 'models'))
    if root.exists():
        # Newest run first; within a run the checkpoint named in its RECOMMENDED file (default 'best') comes
        # first, so the default is the freshest model's chosen checkpoint.
        def preferred(run: Path) -> str:
            try:
                return (run / 'RECOMMENDED').read_text(encoding='utf-8').strip() or 'best'
            except OSError:
                return 'best'

        fmts = sorted(root.glob('*/*/brick_format.json'),
                      key=lambda p: (-p.parent.parent.stat().st_mtime, p.parent.name != preferred(p.parent.parent)))
        for fmt in fmts:
            d = fmt.parent
            add(str(d), f'{d.parent.name}/{d.name}')
    add('AvaLovelace/BrickGPT', 'AvaLovelace/BrickGPT (original, Llama-1B)')
    return found


def _unload_model():
    import gc
    import torch
    _state['model'] = _state['loaded_name'] = None
    gc.collect()
    torch.cuda.empty_cache()


def _get_model(name: str):
    from brickwish.models import BrickLM, BrickLMConfig
    if _state['loaded_name'] != name:
        _unload_model()
        _state['model'] = BrickLM(BrickLMConfig(name))
        _state['loaded_name'] = name
    return _state['model']


_HU_CHARS = set('áéíóöőúüűÁÉÍÓÖŐÚÜŰ')
_HU_WORDS = {'egy', 'és', 'a', 'az', 'négy', 'lábú', 'szék', 'asztal', 'ház', 'hajó', 'autó', 'kis', 'nagy',
             'piros', 'kék', 'magas', 'alacsony', 'kerek', 'lapos', 'tető', 'ablak', 'torony', 'vonat'}


def looks_hungarian(text: str) -> bool:
    words = {w.strip('.,!?;:').lower() for w in text.split()}
    return bool(_HU_CHARS & set(text)) or len(words & _HU_WORDS) >= 2


def _model_is_multilingual(name: str) -> bool:
    from brickwish.models.compact import model_languages
    return 'hu' in model_languages(name)


@app.get('/')
def index():
    return FileResponse(STATIC / 'index.html')


@app.get('/api/models')
def models():
    return dict(models=_state['models'], default=_state['default'], loaded=_state['loaded_name'])


def _brick_json(b, color: str | None = None) -> list:
    """[h, w, x, y, z] plus the brick's colour as a CSS hex string for colour models."""
    from brickwish.data.colors import HEX
    out = [b.h, b.w, b.x, b.y, b.z]
    if color in HEX:
        out.append(HEX[color])
    return out


def _hex_to_key(c) -> str | None:
    from brickwish.data.colors import HEX
    rev = {v.lower(): k for k, v in HEX.items()}
    return rev.get(str(c).lower()) if c else None


def _ldr(bricks, colors, shapes=None, wheels=()) -> str:
    from brickwish.instructions import ldr_line
    from brickwish.wheels import ldr_wheel
    return ''.join(ldr_line(b, colors[i] if colors else None, shapes[i] if shapes else None) + '0 STEP\n'
                   for i, b in enumerate(bricks.bricks)) + (''.join(map(ldr_wheel, wheels)) + '0 STEP\n' if wheels else '')


def _shapes(bricks, wheels=()) -> list:
    """Slopes and round bricks where they fit (brickwish.detailing) and the bricks with the wheels; the structure itself is
    unchanged."""
    from brickwish.detailing import detail
    from brickwish.wheels import pin_shapes
    if not len(bricks) or bricks.has_collisions() or bricks.has_out_of_bounds_bricks():
        return [None] * len(bricks)
    return [pin or shape for pin, shape in zip(pin_shapes(bricks, wheels), detail(bricks))]


# Share of the progress bar. Only names of stages are sent; their text is in static/i18n.js, in every interface language.
_STAGE_SPAN = dict(caption=(0, 0.2), picture=(0.2, 0.5), model=(0.5, 0.95), bricks=(0.95, 1))


def _data_url(image, size: int) -> str:
    small = image.copy()
    small.thumbnail((size, size))
    buf = io.BytesIO()
    small.save(buf, 'WEBP', quality=85)
    return 'data:image/webp;base64,' + base64.b64encode(buf.getvalue()).decode()


def _build_text3d(prompt: str, seed: int, size: int, wheels: bool, send) -> dict:
    """Runs the text -> picture -> 3D -> bricks pipeline; returns the data of the 'done' event."""
    from brickwish.mesh_to_bricks import to_structure
    from brickwish.text3d.pipeline import build
    from brickwish.wheels import pin_shapes
    _unload_model()
    picture = english = None

    def notify(event, data):
        nonlocal picture, english
        if event == 'stage':
            lo, hi = _STAGE_SPAN[data[0]]
            send('status', dict(stage=data[0], progress=round(lo + (hi - lo) * data[1], 3)))
        elif event == 'english':
            english = data
            send('translated', dict(text=english))
        elif event == 'picture':
            picture = _data_url(data, 320)
            send('picture', dict(src=picture, english=english))

    t0 = time.time()
    r = build(prompt, seed=seed, size=size, notify=notify, wheels=wheels)
    bricks, wheels = to_structure(r['bricks']), r['wheels']
    colors = [b[5] for b in r['bricks']]
    shapes = _shapes(bricks, wheels)
    return dict(bricks=[_brick_json(b, c) for b, c in zip(bricks.bricks, colors)], scores=_brick_scores(bricks, wheels),
                txt=bricks.to_txt(), shapes=shapes, wheels=wheels, ldr=_ldr(bricks, colors, shapes, wheels),
                ldr_plain=_ldr(bricks, colors, pin_shapes(bricks, wheels), wheels),
                time=time.time() - t0, seconds=r['seconds'], n_regenerations=0, stable=r['stable'], caption=r['caption'],
                model=TEXT3D, picture=picture, english=english, n_candidates=1)


@app.get('/api/generate')
def generate(prompt: str, model: str | None = None, seed: int = 42, temperature: float = 0.6,
             max_regenerations: int = 100, candidates: int = Query(1, ge=1, le=16),
             guidance: float | None = Query(None, ge=0, le=8),
             translate: str = Query('auto', pattern='^(auto|on|off)$'), size: int = Query(20, ge=8, le=20),
             wheels: bool = True):
    events: queue.Queue = queue.Queue()

    def run():
        import transformers
        from brickwish.text3d.pipeline import free_gpu
        try:
            with _working(), _gpu_lock:
                name = model or _state['default']
                if name == TEXT3D:
                    events.put(('done', _build_text3d(prompt, seed, size, wheels,
                                                        lambda ev, data: events.put((ev, data)))))
                    return
                events.put(('status', dict(stage='load', name=name)))
                m = _get_model(name)
                caption = prompt
                if translate == 'on' or (translate == 'auto' and looks_hungarian(prompt)
                                         and not _model_is_multilingual(name)):
                    from brickwish.text3d.caption import translate_hu_en
                    caption = translate_hu_en(prompt)
                    events.put(('translated', dict(text=caption)))
                m.temperature = temperature
                m.max_regenerations = max_regenerations
                m.num_candidates = candidates
                m.guidance = guidance
                transformers.set_seed(seed)
                events.put(('status', dict(stage='generate')))
                t0 = time.time()

                def cb(event, data):
                    if event == 'brick':
                        events.put(('brick', _brick_json(data, getattr(m, 'brick_color', lambda b: None)(data))))
                    elif event == 'rollback':
                        events.put(('rollback', dict(keep=data)))
                    elif event == 'candidate':
                        events.put(('candidate', dict(k=data[0], n=data[1])))

                out = m(caption, callback=cb)
                dt = time.time() - t0
                bricks = out['bricks']
                stable = bool(bricks.is_stable()) if len(bricks) else False
                scores = _brick_scores(bricks)
                colors = out.get('colors')
                shapes = _shapes(bricks)
                events.put(('done', dict(
                    bricks=[_brick_json(b, colors[i] if colors else None) for i, b in enumerate(bricks.bricks)],
                    scores=scores, txt=bricks.to_txt(), shapes=shapes, ldr=_ldr(bricks, colors, shapes),
                    ldr_plain=_ldr(bricks, colors), time=dt, n_regenerations=out['n_regenerations'], stable=stable,
                    rejections=out['rejection_reasons'].total(), caption=caption, model=name,
                    n_candidates=out.get('n_candidates', 1), specificity=out.get('specificity'))))
        except Exception as e:  # report errors to the UI
            import traceback
            traceback.print_exc()
            events.put(('error', dict(message=f'{type(e).__name__}: {e}')))
        finally:
            free_gpu()  # an error kept the half-done step alive until here
            events.put(None)

    threading.Thread(target=run, daemon=True).start()

    def stream():
        while True:
            item = events.get()
            if item is None:
                break
            ev, data = item
            yield f'event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'

    return StreamingResponse(stream(), media_type='text/event-stream',
                             headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


def _brick_scores(bricks, wheels=()) -> list[float]:
    """Per-brick physics stability score (0 = no stress, -> 1 = at clutch limit, 1 = unstable); with `wheels`, standing on
    them."""
    from brickwish.wheels import supports
    if not len(bricks) or bricks.has_collisions() or bricks.has_out_of_bounds_bricks():
        return []
    s = bricks.stability_scores(supports=supports(bricks, wheels) if wheels else None)
    return [float(np.max(s[b.slice])) for b in bricks.bricks]


class Wheel(BaseModel):
    """See brickwish.wheels."""
    x: int
    y: int
    z: int
    dir: Literal['+x', '-x', '+y', '-y']
    tyre: Literal['24x14', '30.4x14', '37x14']


class StructureIn(BaseModel):
    txt: str
    wheels: list[Wheel] = []

    def read(self):
        """The structure and its wheels. Raises ValueError if one of them makes no sense."""
        from brickwish.data import BrickStructure
        from brickwish.wheels import pin_bricks
        bricks, wheels = BrickStructure.from_txt(self.txt), [w.model_dump() for w in self.wheels]
        pin_bricks(bricks, wheels)
        return bricks, wheels


@app.post('/api/stability')
def stability(body: StructureIn):
    from brickwish.wheels import supports
    try:
        bricks, wheels = body.read()
    except ValueError as e:
        return JSONResponse(dict(error=str(e)), status_code=400)
    stable = len(bricks) and bricks.is_stable(supports=supports(bricks, wheels) if wheels else None)
    return dict(scores=_brick_scores(bricks, wheels), stable=bool(stable),
                connected=bool(bricks.is_connected()) if len(bricks) else False)


@app.post('/api/detail')
def detail_shapes(body: StructureIn):
    """Detailing shapes for a stored structure (e.g. an older history entry)."""
    try:
        bricks, wheels = body.read()
    except ValueError as e:
        return JSONResponse(dict(error=str(e)), status_code=400)
    return dict(shapes=_shapes(bricks, wheels))


class InstructionsIn(StructureIn):
    max_per_step: int = 6
    check: bool = True  # physics check of every step; half a minute for 500 bricks, so the UI asks for it separately
    colors: list[str | None] | None = None  # CSS hex colour per brick (colour models)


@app.post('/api/instructions')
def instructions(body: InstructionsIn):
    """Assembly instructions: build order grouped into steps, each checked for stability unless `check` is false
    (see brickwish.instructions)."""
    from brickwish.instructions import plan_steps, steps_to_ldr
    from brickwish.wheels import pin_shapes
    try:
        bricks, wheels = body.read()
    except ValueError as e:
        return JSONResponse(dict(error=str(e)), status_code=400)
    with _working() if body.check else contextlib.nullcontext():
        steps = plan_steps(bricks, max_per_step=max(1, min(20, body.max_per_step)), check_stability=body.check,
                           executor=_physics_pool() if body.check else None, wheels=wheels)
    colors = [_hex_to_key(c) for c in body.colors] if body.colors and len(body.colors) == len(bricks) else None
    shapes = _shapes(bricks, wheels)
    return dict(steps=[s.to_json() for s in steps], shapes=shapes, ldr=steps_to_ldr(bricks, steps, colors, shapes),
                ldr_plain=steps_to_ldr(bricks, steps, colors, pin_shapes(bricks, wheels)))


def main():
    ap = argparse.ArgumentParser(description='BrickWish web UI')
    ap.add_argument('--model', action='append', default=[], help='model path or HF id (repeatable)')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=7860)
    ap.add_argument('--idle-minutes', type=float, default=10,
                    help='unload everything after this many minutes without work (0: never)')
    args = ap.parse_args()
    _state['models'] = _discover_models(args.model)
    _state['default'] = _state['models'][0]['id']
    print(f'BrickWish web UI: http://{args.host}:{args.port}/  (default model: {_state["default"]})')
    if args.idle_minutes > 0:
        threading.Thread(target=_watch_idle, args=(args.idle_minutes * 60,), daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')


if __name__ == '__main__':
    main()
