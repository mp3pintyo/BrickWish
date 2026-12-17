"""
Pictures that are taken from the project page itself: the still shown without WebGL (site/img/poster.webp), the one shown when
the link is shared (site/img/share.jpg) and the examples in the README (assets/examples.webp).

  uv run --with playwright python tools/make_site_pictures.py     # needs Chrome or `playwright install chromium`
"""
import base64
import functools
import html
import http.server
import io
import json
import threading
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / 'site'
EXAMPLES = 'house', 'duck', 'snowman', 'sailboat', 'tree', 'car'
TABLE = """<!DOCTYPE html><meta charset="utf-8"><style>
@font-face {{ font-family: Chivo; src: url(vendor/chivo-latin.woff2); font-weight: 100 900 }}
@font-face {{ font-family: Chivo; src: url(vendor/chivo-latin-ext.woff2); font-weight: 100 900; unicode-range: U+0100-02FF }}
body {{ margin: 0; font: 23px Chivo; color: #1b2a34 }}
table {{ width: 2100px; border-collapse: collapse; table-layout: fixed; text-align: center; background: #dae3eb; border-radius: 22px; overflow: hidden }}
th {{ width: 150px; text-align: left; padding-left: 30px }} td {{ padding: 16px 10px }} tr:nth-child(2) {{ background: #fff }}
b {{ display: inline-block; font-weight: 400; border: 3px solid; border-radius: 4px; background: #fff; padding: 12px 16px; max-width: 250px }}
img {{ display: block; margin: 0 auto 12px; max-width: 100% }} tr:nth-child(2) img {{ height: 250px; object-fit: contain }} tr:nth-child(3) img {{ height: 320px; object-fit: contain }}
</style><table><tr><th>You type{}</tr><tr><th>It draws{}</tr><tr><th>It builds{}</tr></table>"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.js': 'text/javascript'}

    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Quiet, directory=str(SITE)))
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f'http://127.0.0.1:{server.server_port}/'
ALONE = 'body,.story{background:transparent!important}header,.txt{display:none!important}'


def data_url(picture: Image.Image) -> str:
    out = io.BytesIO()
    picture.save(out, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(out.getvalue()).decode()


with sync_playwright() as p:
    browser = p.chromium.launch(channel='chrome', headless=True, args=['--use-angle=d3d11', '--ignore-gpu-blocklist', '--hide-scrollbars'])

    def shoot(width, height, css, model='duck', **options):
        page = browser.new_page(viewport=dict(width=width, height=height))
        page.goto(f'{base}?lang=en&model={model}&u=0')
        page.wait_for_function("document.documentElement.classList.contains('live')")
        page.add_style_tag(content=css + '*{transition:none!important}')
        page.wait_for_timeout(1500)
        return Image.open(io.BytesIO(page.screenshot(**options)))

    def alone(model):
        still = shoot(1900, 1150, ALONE, model, omit_background=True)
        return still.crop(still.getchannel('A').getbbox())

    still = alone('duck')
    still.thumbnail((1100, 1100))
    still.save(SITE / 'img' / 'poster.webp', quality=86)
    share = shoot(1200, 630, 'nav,fieldset,.go,.facts,.lead{display:none!important}h1{font-size:60px!important}.txt{width:46%!important;padding:40px 0!important}'
                             'header{padding-top:34px!important}')
    share.convert('RGB').save(SITE / 'img' / 'share.jpg', quality=88)
    print('poster', still.size, 'share', share.size)

    index = {m['id']: m for m in json.loads((SITE / 'models' / 'index.json').read_text(encoding='utf-8'))['models']}
    models = [index[k] for k in EXAMPLES]
    page = browser.new_page(viewport=dict(width=2100, height=900))
    page.goto(base + 'models/index.json')  # for the addresses of the pictures and the typeface
    page.set_content(TABLE.format(''.join(f'<td><b>{html.escape(m["request"])}</b>' for m in models),
                                  ''.join(f'<td><img src="{base}models/{m["id"]}.webp">' for m in models),
                                  ''.join(f'<td><img src="{data_url(alone(m["id"]))}">{m["bricks"]} parts' for m in models))
                     .replace('url(vendor', f'url({base}vendor'))
    page.evaluate('document.fonts.ready')
    page.wait_for_timeout(500)
    examples = Image.open(io.BytesIO(page.locator('table').screenshot(omit_background=True)))
    examples.save(ROOT / 'assets' / 'examples.webp', quality=88, method=6)
    print('examples', examples.size)
    browser.close()
