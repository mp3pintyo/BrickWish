"""
Pictures of the program itself in both interface languages, each from a real build: the interface (web-ui) and three pages of
the printed guide (guide). English ones go to assets/ (README) and site/img/, the Hungarian ones (-hu) to site/img/.

  uv run brickwish                                              # in another window
  uv run --with playwright python tools/make_ui_pictures.py     # two builds; needs Chrome
"""
import argparse
import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
WISHES = dict(en='yellow duck', hu='sárga kacsa')
PAGES, PAGE_HEIGHT, GAP = (1, 2, 6), 900, 36

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--url', default='http://127.0.0.1:7860/')
args = ap.parse_args()


def image(png: bytes) -> Image.Image:
    return Image.open(io.BytesIO(png)).convert('RGB')


def save(picture: Image.Image, name: str, lang: str):
    folders = [ROOT / 'assets', ROOT / 'site' / 'img'] if lang == 'en' else [ROOT / 'site' / 'img']
    for folder in folders:
        picture.save(folder / f"{name}{'' if lang == 'en' else '-' + lang}.webp", quality=88, method=6)
    print(name, lang, picture.size, flush=True)


with sync_playwright() as p:
    browser = p.chromium.launch(channel='chrome', headless=True, args=['--use-angle=d3d11', '--ignore-gpu-blocklist'])
    for lang, wish in WISHES.items():
        # the interface takes its language from the browser
        context = browser.new_context(viewport=dict(width=1500, height=896), device_scale_factor=1.2, locale=lang)
        page = context.new_page()
        page.goto(args.url)
        page.wait_for_function("document.querySelector('#model').options.length > 0")
        page.fill('#prompt', wish)
        page.click('#build-btn')
        page.wait_for_selector('#guide-btn:not([hidden])', timeout=600_000)
        page.wait_for_timeout(1500)
        save(image(page.screenshot()), 'web-ui', lang)

        with context.expect_page() as popup:
            page.click('#guide-btn')
        guide = popup.value
        guide.wait_for_function('window.guideReady')
        guide.emulate_media(media='print')  # pages of exactly A4
        sheets = [image(guide.locator('.page').nth(n - 1).screenshot()) for n in PAGES]
        sheets = [s.resize((round(s.width * PAGE_HEIGHT / s.height), PAGE_HEIGHT), Image.LANCZOS) for s in sheets]
        out = Image.new('RGB', (sum(s.width + GAP for s in sheets) + GAP, PAGE_HEIGHT + 2 * GAP), '#d9e2ea')
        x = GAP
        for s in sheets:
            out.paste(s, (x, GAP))
            x += s.width + GAP
        save(out, 'guide', lang)
        context.close()
    browser.close()
