"""Text -> picture -> 3D model -> bricks, without the network weights."""
import asyncio
import json
import weakref
import os

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw, ImageFilter

import brickwish.mesh_to_bricks as m2b
from brickwish.data.colors import MODEL_KEYS, model_key
from brickwish.text3d import caption, moss_image, pipeline, trellis2
from brickwish.text3d.caption import background_for
from brickwish.text3d.cutout import cut_out


def box(lo, hi, color):
    """Triangulated box: (vertices, triangles, vertex colours)."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    v = np.array([[(hi if k >> a & 1 else lo)[a] for a in range(3)] for k in range(8)])
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    f = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    return v, f, np.tile(np.array(color, float), (8, 1))


def join(*parts):
    v, f, c, n = [], [], [], 0
    for pv, pf, pc in parts:
        v.append(pv), f.append(pf + n), c.append(pc)
        n += len(pv)
    return np.concatenate(v), np.concatenate(f), np.concatenate(c)


# ---------------------------------------------------------------- picture -> cutout
def picture(shadow):
    im = Image.new('RGB', (512, 512), (250, 251, 251))
    if shadow:
        s = Image.new('L', im.size, 0)
        ImageDraw.Draw(s).ellipse((90, 380, 430, 450), fill=110)
        im.paste((90, 90, 90), mask=s.filter(ImageFilter.GaussianBlur(22)))
    d = ImageDraw.Draw(im)
    d.rectangle((140, 120, 380, 300), fill=(225, 225, 225))  # a light grey table top, close to the background
    for x in (140, 330):
        d.rectangle((x, 300, x + 50, 420), fill=(180, 30, 20))
    return im.filter(ImageFilter.GaussianBlur(0.7))


@pytest.mark.parametrize('shadow', [False, True])
def test_cutout_keeps_light_parts_and_opens_the_gap_between_the_legs(shadow):
    a = np.asarray(cut_out(picture(shadow)))[..., 3] > 127
    assert a[130:290, 150:370].all()         # the light top stays
    assert a[310:400, 150:180].all()         # so do the legs
    assert a[315:400, 205:315].mean() < 0.1  # the space between them is empty
    assert not a[:100].any() and a[440:].mean() < 0.02


def test_cutout_of_an_empty_picture_fails():
    with pytest.raises(ValueError):
        cut_out(Image.new('RGB', (256, 256), 'white'))


def test_cutout_keeps_a_white_object_on_a_coloured_background():
    im = Image.new('RGB', (512, 512), (205, 235, 205))
    ImageDraw.Draw(im).rectangle((130, 150, 380, 420), fill=(246, 247, 246))
    a = np.asarray(cut_out(im.filter(ImageFilter.GaussianBlur(0.7))))[..., 3] > 127
    assert a[160:410, 140:370].all() and not a[:140].any() and not a[:, :120].any()


@pytest.mark.parametrize('text, background', [('a red cat with green eyes', 'white'),
                                                 ('a white house with a red roof', 'light green'),
                                                 ('a white house with a green door', 'light pink'),
                                                 ('a white vase, green leaves, a pink flower', 'light blue')])
def test_background_has_a_colour_the_object_does_not_have(text, background):
    assert background_for(text) == background


def test_the_writer_gets_only_the_rule_of_this_kind_of_object():
    answers, seen = {caption.KIND: 'Boat.', caption.TRANSLATE: 'sailboat'}, []

    class Writer(caption.Writer):
        def __init__(self):
            pass

        def _answer(self, system, request, max_new_tokens):
            seen.append(system)
            return answers.get(system, 'A single sailboat.')

    assert Writer().describe('sailboat') == 'A single sailboat.'
    assert caption.KINDS['boat'] in seen[-1] and caption.KINDS['mammal'] not in seen[-1]
    assert all(k in caption.KIND for k in caption.KINDS)


# ---------------------------------------------------------------- networks
def test_moss_time_grid():
    grid = moss_image.time_grid(25)
    assert grid[0] == 1 and grid[-1] == 0 and len(grid) == 26
    assert all(a > b for a, b in zip(grid, grid[1:]))


def test_moss_transformer_runs_and_can_skip_a_block():
    torch.manual_seed(0)
    net = moss_image.MossTransformer(dim=64, ffn_dim=96, num_heads=4, num_layers=3, text_dim=32, freq_dim=16,
                                     latent_channels=8)
    x, context = torch.randn(1, 8, 4, 6), torch.randn(1, 5, 32)
    with torch.inference_mode():
        full, skipped = net(x, 500.0, context), net(x, 500.0, context, skip=1)
    assert full.shape == x.shape and full.isfinite().all()
    assert not torch.allclose(full, skipped)


def test_sparse_convolution_equals_the_dense_one():
    torch.manual_seed(0)
    conv = trellis2.SparseConv3d(4, 6)
    torch.nn.init.normal_(conv.weight)
    torch.nn.init.normal_(conv.bias)
    coords = torch.argwhere(torch.rand(7, 7, 7) > 0.6)
    x = torch.randn(len(coords), 4)
    dense = torch.zeros(1, 4, 7, 7, 7)
    dense[0, :, coords[:, 0], coords[:, 1], coords[:, 2]] = x.T
    expected = torch.nn.functional.conv3d(dense, conv.weight.permute(0, 4, 1, 2, 3), conv.bias, padding=1)
    expected = expected[0, :, coords[:, 0], coords[:, 1], coords[:, 2]].T
    assert torch.allclose(conv(x, conv.neighbours(coords)), expected, atol=1e-5)


def test_transformers_may_not_download_code():
    from transformers.integrations.hub_kernels import _kernels_enabled
    assert os.environ['USE_HUB_KERNELS'] == 'NO' and not _kernels_enabled()


# ---------------------------------------------------------------- 3D model -> bricks
RED, WHITE, GREEN = (0.8, 0.1, 0.05), (0.95, 0.95, 0.95), (0.1, 0.5, 0.2)


def extent(result):
    b = np.array([r[:6] for r in result['bricks']])
    return (b[:, 2] + b[:, 0]).max() - b[:, 2].min(), (b[:, 3] + b[:, 1]).max() - b[:, 3].min(), (b[:, 4] + b[:, 5]).max()


def test_bricks_are_higher_than_a_stud_is_wide():
    r = m2b.mesh_to_bricks(box((0, 0, 0), (1, 1, 1), RED), size=12)
    assert extent(r) == (12, 12, 30)  # a cube: 12 studs of 8 mm = 30 plates of 3.2 mm
    assert r['stable'] and {b[-1] for b in r['bricks']} == {'red'}


def test_a_turned_object_is_aligned_with_the_studs():
    v, f, c = box((-0.5, -0.25, 0), (0.5, 0.25, 0.4), RED)
    a = np.radians(20)
    v = v @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    assert sorted(extent(m2b.mesh_to_bricks((v, f, c), size=12))[:2]) == [6, 12]


def test_brown_is_not_orange():
    r = m2b.mesh_to_bricks(box((0, 0, 0), (1, 1, 1), (0.63, 0.38, 0.18)), size=8)  # fur
    assert {b[-1] for b in r['bricks']} == {'dark_orange'}
    assert model_key('dark_orange') == 'brown' and len(MODEL_KEYS) == 19


def test_colours_of_the_inner_shell_do_not_count():
    inner = 1 / 128
    mesh = join(box((0, 0, 0), (1, 1, 1), RED), box((inner,) * 3, (1 - inner,) * 3, GREEN))
    assert {b[-1] for b in m2b.mesh_to_bricks(mesh, size=10)['bricks']} == {'red'}


@pytest.mark.parametrize('size', [0.07, 0.045])  # about one brick, half a brick wide
def test_small_dark_eyes_survive_the_colour_vote(size):
    eyes = [box((x, -0.004, 0.6), (x + size, 0.01, 0.6 + size), (0.02, 0.02, 0.02)) for x in (0.26, 0.66)]
    mesh = join(box((0, 0, 0), (1, 1, 1), (0.95, 0.8, 0.1)), *eyes)
    colours = [b[-1] for b in m2b.mesh_to_bricks(mesh, size=12)['bricks']]
    assert 'black' in colours and colours.count('yellow') > len(colours) / 2


def lopsided():
    """A white box with a red +x side and a green tower at its +y end."""
    return join(box((-0.5, -0.3, 0), (0.5, 0.3, 0.4), WHITE), box((0.5, -0.3, 0), (0.52, 0.3, 0.4), RED),
                box((-0.5, 0.1, 0.4), (-0.2, 0.3, 0.8), GREEN))


def snowman():
    """The same from the front (-y) and from the back, except for the eyes and the buttons."""
    dark = [box((x, y - 0.01, z), (x + 0.05, y + 0.01, z + 0.05), (0.02, 0.02, 0.02))
            for x, y, z in ((-0.1, -0.2, 0.8), (0.05, -0.2, 0.8), (-0.025, -0.3, 0.45), (-0.025, -0.3, 0.3))]
    return join(box((-0.3, -0.3, 0), (0.3, 0.3, 0.6), WHITE), box((-0.2, -0.2, 0.6), (0.2, 0.2, 1), WHITE), *dark)


def seen_from(azimuth, mesh):
    """The points of the mesh and its picture from the given direction."""
    pts, cols = m2b.sample_arrays(*mesh)
    q = pts - (pts.min(0) + pts.max(0)) / 2
    a, e = np.radians(azimuth), np.radians(15)
    toward = q[:, 0] * np.cos(a) + q[:, 1] * np.sin(a)
    near = toward * np.cos(e) + q[:, 2] * np.sin(e)
    scale = 400 / (3 - near)
    x = (256 + (q[:, 1] * np.cos(a) - q[:, 0] * np.sin(a)) * scale * 1.5).astype(int)
    y = (256 + (toward * np.sin(e) - q[:, 2] * np.cos(e)) * scale * 1.5).astype(int)
    order = np.argsort(near)
    order = order[~np.isnan(cols[order]).any(1)]
    rgba = np.zeros((512, 512, 4), np.uint8)
    rgba[y[order], x[order]] = np.c_[cols[order] * 255, np.full(len(order), 255)]
    return pts, cols, Image.fromarray(rgba).resize((256, 256), Image.BOX)


@pytest.mark.parametrize('mesh, azimuth', [(lopsided, 40), (lopsided, 130), (lopsided, 220), (lopsided, 310),
                                           (snowman, 250), (snowman, 290)])
def test_view_direction_of_the_picture_is_found(mesh, azimuth):
    found = np.degrees(m2b.view_direction(*seen_from(azimuth, mesh())))
    assert abs((found - azimuth + 180) % 360 - 180) <= 15


# ---------------------------------------------------------------- pipeline and web UI
def test_web_ui_streams_the_pipeline(monkeypatch):
    from brickwish.webui import server

    def build(request, seed, size, notify, wheels):
        notify('stage', ('picture', 0.5))
        notify('english', 'box')
        notify('picture', cut_out(picture(False)))
        mesh = join(box((0, 0, 0), (1, 1, 0.5), WHITE), box((0.2, 0.2, 0.5), (0.8, 0.8, 1), RED))
        return dict(m2b.mesh_to_bricks(mesh, size=size), caption='a box', seconds={})

    monkeypatch.setattr(pipeline, 'build', build)

    async def read():
        response = server.generate('doboz', model=server.TEXT3D, seed=1, temperature=0.6, max_regenerations=1,
                                   candidates=1, guidance=None, translate='auto', size=10)
        return ''.join([part async for part in response.body_iterator])

    events = [e.split('\ndata: ') for e in asyncio.run(read()).strip().split('\n\n')]
    assert [e[0] for e in events] == ['event: status', 'event: translated', 'event: picture', 'event: done']
    assert json.loads(events[0][1])['progress'] == 0.35
    done = json.loads(events[3][1])
    assert done['stable'] and done['picture'].startswith('data:image/webp') and len(done['scores']) == len(done['bricks'])
    assert {b[5] for b in done['bricks']} == {'#F4F4F4', '#C91A09'}


def test_everything_is_unloaded_after_idle_time_but_never_during_work(monkeypatch):
    from brickwish.webui import server
    monkeypatch.setattr(server, '_use', dict(running=0, last=0.0, loaded=False))
    assert not server.unload_if_idle(0)  # nothing was loaded

    with server._working():
        server._state.update(model=object(), loaded_name='some model')
        pool = server._physics_pool()
        assert pool.submit(abs, -1).result() == 1
        assert not server.unload_if_idle(0)
    assert not server.unload_if_idle(60) and server._state['loaded_name'] == 'some model'

    assert server.unload_if_idle(0)
    assert server._state['model'] is None and server._state['loaded_name'] is None
    with pytest.raises(RuntimeError):
        pool.submit(abs, -1)
    assert server._physics_pool().submit(abs, -1).result() == 1  # starts again when needed
    assert not server.unload_if_idle(0)
    server._physics_pool().shutdown()
    server._physics_pool.cache_clear()


def test_a_failed_request_leaves_nothing_loaded(monkeypatch):
    from brickwish.webui import server
    alive = []

    def build(request, seed, size, notify, wheels):
        network = torch.nn.Linear(2, 2)
        alive.append(weakref.ref(network))
        raise RuntimeError('out of memory')

    monkeypatch.setattr(pipeline, 'build', build)

    async def read():
        response = server.generate('doboz', model=server.TEXT3D, seed=1, temperature=0.6, max_regenerations=1,
                                   candidates=1, guidance=None, translate='auto', size=10)
        return ''.join([part async for part in response.body_iterator])

    assert 'event: error' in asyncio.run(read())
    assert alive[0]() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='loads to the GPU')
def test_weights_are_loaded_bit_for_bit(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from brickwish.text3d import weights
    monkeypatch.setattr(weights, 'CHUNK', 1000)  # many chunks, also ones that end inside a number
    tensors = dict(a=torch.randn(37, 11), b=torch.randn(301).to(torch.bfloat16), c=torch.arange(5, dtype=torch.uint8), d=torch.tensor(2.5))
    save_file(tensors, tmp_path / 'x.safetensors')
    loaded = weights.load_file(tmp_path / 'x.safetensors')
    assert loaded.keys() == tensors.keys()
    assert all(loaded[k].dtype == v.dtype and torch.equal(loaded[k].cpu(), v) for k, v in tensors.items())
