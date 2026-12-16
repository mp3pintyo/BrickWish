import json, sys
from pathlib import Path
d = Path(sys.argv[1])
src = (d / 'src.html').read_text(encoding='utf-8')
data = json.dumps(json.loads((d / 'models.json').read_text(encoding='utf-8')), ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
assert src.count('/*DATA*/') == 1
(d / 'index.html').write_text(src.replace('/*DATA*/', data), encoding='utf-8')
print('ok', (d / 'index.html').stat().st_size)
