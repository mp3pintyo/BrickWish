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


def _hex_to_key(c) -> str | None:
    from brickwish.data.colors import HEX
    rev = {v.lower(): k for k, v in HEX.items()}
    return rev.get(str(c).lower()) if c else None


def _brick_json(b, color: str | None = None) -> list:
    """[h, w, x, y, z, colour, height]: z and height in plates, the colour as a CSS hex string or null. The shape is sent
    separately (see brickwish.data.parts)."""
    from brickwish.data.colors import HEX
    return [b.h, b.w, b.x, b.y, b.z, HEX.get(color), b.t]


def _model_json(structure, colors=None, wheels=()) -> dict:
    """The part of the 'done' event that describes the model."""
    from brickwish.ldraw import ldr_line
    from brickwish.wheels import ldr_wheel
    colors = colors or [None] * len(structure)
    ldr = ''.join(ldr_line(b, c) + '0 STEP\n' for b, c in zip(structure.bricks, colors))
    if wheels:
        ldr += ''.join(map(ldr_wheel, wheels)) + '0 STEP\n'
    return dict(bricks=[_brick_json(b, c) for b, c in zip(structure.bricks, colors)], shapes=[b.shape for b in structure.bricks],
                wheels=wheels, scores=_brick_scores(structure, wheels), txt=structure.to_txt(), ldr=ldr)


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
    from brickwish.layout import to_structure
    from brickwish.text3d.pipeline import build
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
    return dict(_model_json(to_structure(r['bricks']), [b[-1] for b in r['bricks']], r['wheels']),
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
        from brickwish.data import PlateStructure
        from brickwish.data.plate_structure import in_plates
        from brickwish.detailing import detail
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
                        events.put(('brick', _brick_json(in_plates(data), getattr(m, 'brick_color', lambda b: None)(data))))
                    elif event == 'rollback':
                        events.put(('rollback', dict(keep=data)))
                    elif event == 'candidate':
                        events.put(('candidate', dict(k=data[0], n=data[1])))

                out = m(caption, callback=cb)
                dt = time.time() - t0
                bricks = out['bricks']
                shapes, colors = detail(bricks, out.get('colors'))
                structure = PlateStructure.from_bricks(bricks, shapes)
                events.put(('done', dict(
                    _model_json(structure, colors), time=dt, n_regenerations=out['n_regenerations'], stable=structure.is_stable(),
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


def _brick_scores(structure, wheels=()) -> list[float]:
    """Load of every brick (0 = none, -> 1 = at the limit of the grip, 1 = it falls); with `wheels`, standing on them."""
    from brickwish.wheels import supports
    if not len(structure):
        return []
    return [float(s) for s in structure.scores(supports(structure, wheels) if wheels else None)]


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
    colors: list[str | None] | None = None  # CSS hex colour per brick

    def read(self):
        """The structure, its wheels and the keys of its colours. Raises ValueError if one of them makes no sense."""
        from brickwish.data import PlateStructure
        from brickwish.wheels import pin_bricks
        structure, wheels = PlateStructure.from_txt(self.txt), [w.model_dump() for w in self.wheels]
        pin_bricks(structure, wheels)
        if self.colors is not None and len(self.colors) != len(structure):
            raise ValueError('not one colour per brick')
        return structure, wheels, [_hex_to_key(c) for c in self.colors or [None] * len(structure)]


@app.exception_handler(ValueError)
def bad_structure(request, error):
    return JSONResponse(dict(error=str(error)), status_code=400)


@app.post('/api/stability')
def stability(body: StructureIn):
    from brickwish.wheels import supports
    structure, wheels, _ = body.read()
    return dict(scores=_brick_scores(structure, wheels), stable=structure.is_stable(supports(structure, wheels) if wheels else None),
                connected=len(structure) > 0 and len(structure.grounded()) == len(structure))


@app.post('/api/wanted')
def wanted(body: StructureIn):
    """The parts as a wanted list for BrickLink (see brickwish.bricklink)."""
    from brickwish.bricklink import wanted_list
    structure, wheels, colors = body.read()
    xml, recolored = wanted_list(structure, colors, wheels)
    return dict(xml=xml, recolored=recolored)


class InstructionsIn(StructureIn):
    max_per_step: int = 6
    check: bool = True  # physics check of every step; half a minute for 500 bricks, so the UI asks for it separately


@app.post('/api/instructions')
def instructions(body: InstructionsIn):
    """Assembly instructions: build order grouped into steps, each checked for stability unless `check` is false
    (see brickwish.instructions)."""
    from brickwish.instructions import plan_steps, steps_to_ldr
    structure, wheels, colors = body.read()
    with _working() if body.check else contextlib.nullcontext():
        steps = plan_steps(structure, max_per_step=max(1, min(20, body.max_per_step)), check_stability=body.check,
                           executor=_physics_pool() if body.check else None, wheels=wheels)
    return dict(steps=[s.to_json() for s in steps], ldr=steps_to_ldr(structure, steps, colors))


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
