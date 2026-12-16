import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import make_objaverse_captions as caps  # noqa: E402
import recolor_objaverse as rec  # noqa: E402


def house(uid):
    # 4 layers of white walls with a 2-layer red roof on top
    bricks = [[1, 4, 5, y, z, 'white'] for z in range(4) for y in (4, 8)]
    bricks += [[1, 4, 5, y, z, 'red'] for z in (4, 5) for y in (4, 8)]
    return dict(uid=uid, category='kw:house', name_en='house', name_hu='ház', cap3d='A white house with a red roof.',
                ok=True, stable=True, bricks=bricks)


def test_roof_caption():
    out = caps.captions_for(house('a'), None, __import__('random').Random(0))
    assert 'A white house with a red roof.' in out
    assert 'Fehér ház piros tetővel.' in out


def test_recolored_copies(tmp_path):
    uids = [f'u{i}' for i in range(200)]
    src = tmp_path / 'in.jsonl'
    src.write_text(''.join(json.dumps(house(u)) + '\n' for u in uids), encoding='utf-8')
    out = tmp_path / 'out.jsonl'
    sys.argv = ['x', '--bricks', str(src), '--out', str(out), '--copies', '3']
    rec.main()
    rows = [json.loads(l) for l in out.read_text(encoding='utf-8').splitlines()]
    copies = [r for r in rows if '#c' in r['uid']]
    held = [u for u in uids if rec.held_out(u)]
    assert held, 'the sample should contain held-out objects'
    assert len(copies) == 3 * (len(uids) - len(held))
    assert not any(r['uid'].split('#')[0] in held for r in copies)
    for r in copies[:20]:
        assert r['cap3d'] is None
        assert [b[:5] for b in r['bricks']] == [b[:5] for b in house('x')['bricks']]   # same shape
        top = {b[5] for b in r['bricks'] if b[4] >= 4}
        bottom = {b[5] for b in r['bricks'] if b[4] < 4}
        assert len(top) == len(bottom) == 1 and top != bottom
        c = caps.captions_for(r, None, __import__('random').Random(0))
        assert any('roof' in s for s in c) and not any(s in ('house', 'a house', 'A house.') for s in c)
