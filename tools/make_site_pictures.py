"""
Pictures of the project page that are taken from the page itself: the still shown without WebGL (site/img/poster.webp) and the
one shown when the link is shared (site/img/share.jpg).

  uv run --with playwright python tools/make_site_pictures.py     # needs Chrome or `playwright install chromium`
"""
import functools
import http.server
import io
import threading
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

SITE = Path(__file__).resolve().parent.parent / 'site'


class Quiet(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.js': 'text/javascript'}

    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Quiet, directory=str(SITE)))
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f'http://127.0.0.1:{server.server_port}/?lang=en&model=duck&u=0'
with sync_playwright() as p:
    browser = p.chromium.launch(channel='chrome', headless=True, args=['--use-angle=d3d11', '--ignore-gpu-blocklist', '--hide-scrollbars'])

    def shoot(width, height, css, **options):
        page = browser.new_page(viewport=dict(width=width, height=height))
        page.goto(url)
        page.wait_for_function("document.documentElement.classList.contains('live')")
        page.add_style_tag(content=css + '*{transition:none!important}')
        page.wait_for_timeout(1500)
        return Image.open(io.BytesIO(page.screenshot(**options)))

    still = shoot(1900, 1150, 'body,.story{background:transparent!important}header,.txt{display:none!important}', omit_background=True)
    still = still.crop(still.getchannel('A').getbbox())
    still.thumbnail((1100, 1100))
    still.save(SITE / 'img' / 'poster.webp', quality=86)
    share = shoot(1200, 630, 'nav,fieldset,.go,.facts,.lead{display:none!important}h1{font-size:60px!important}.txt{width:46%!important;padding:40px 0!important}'
                             'header{padding-top:34px!important}')
    share.convert('RGB').save(SITE / 'img' / 'share.jpg', quality=88)
    print('poster', still.size, 'share', share.size)
    browser.close()
