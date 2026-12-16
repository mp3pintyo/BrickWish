"""
Classifier-free guidance and candidate ranking of the compact decoder. Needs a local compact model and a GPU, so it
is skipped elsewhere (set BRICKWISH_TEST_MODEL to point at one).
"""
import os

import pytest
import torch

MODEL = os.environ.get('BRICKWISH_TEST_MODEL', '')
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and os.path.isdir(MODEL)),
                                reason='needs a local compact model and CUDA')


@pytest.fixture(scope='module')
def model():
    from brickwish.models import BrickLM, BrickLMConfig
    return BrickLM(BrickLMConfig(MODEL, max_bricks=60, max_regenerations=2))


def _valid(bricks):
    return len(bricks) > 0 and not bricks.has_collisions() and not bricks.has_out_of_bounds_bricks()


def test_guided_and_unguided_generation_are_valid(model):
    import transformers
    for g in (0.0, 1.5):
        model.guidance, model.num_candidates = g, 1
        transformers.set_seed(1)
        out = model('car')
        assert _valid(out['bricks'])
        assert len(out['colors']) == len(out['bricks'])
        assert out['n_candidates'] == 1


def test_guidance_changes_the_distribution(model):
    import transformers
    res = []
    for g in (0.0, 3.0):
        model.guidance, model.num_candidates = g, 1
        transformers.set_seed(5)
        res.append(model('cat')['bricks'].to_txt())
    assert res[0] != res[1]


def test_candidates_keep_the_most_specific(model):
    import transformers
    model.guidance, model.num_candidates = 0.0, 3
    seen = []
    model._callback = None
    transformers.set_seed(2)
    out = model('dog', callback=lambda ev, d: seen.append(d) if ev == 'candidate' else None)
    assert seen == [(0, 3), (1, 3), (2, 3)]
    assert out['n_candidates'] == 3 and isinstance(out['specificity'], float)
    # the reported score is the specificity of the structure that was kept
    assert out['specificity'] == pytest.approx(model.specificity('dog', out['bricks'], out['colors']), abs=1e-3)


def test_automatic_guidance_is_for_short_captions(model):
    model.guidance = None
    assert model.effective_guidance('cat') == 1.5
    assert model.effective_guidance('Egy barna kutya.') == 1.5
    assert model.effective_guidance('A castle with four towers.') == 0.0
    model.guidance = 0.5
    assert model.effective_guidance('A castle with four towers.') == 0.5
