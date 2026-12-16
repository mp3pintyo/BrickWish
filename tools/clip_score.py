"""
Prompt-adherence metric: renders generated structures with the WebGL render page (headless Chromium via Playwright)
from 4 views and computes the CLIP score (100 * cosine similarity) between the images and the prompt text.

  uv run --with playwright --with pillow python tools/clip_score.py results/eval_a.jsonl results/eval_b.jsonl
  # Hungarian prompts: score against the English versions (same line order)
  uv run --with playwright --with pillow python tools/clip_score.py results/hu.jsonl --text_file tools/prompts/novel_en.txt
"""
import argparse
import functools
import http.server
import json
import statistics
import threading
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

WEB_ROOT = Path(__file__).parents[1] / 'src' / 'brickwish' / 'webui'


def serve():
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a, **k):
            pass
    handler = functools.partial(Quiet, directory=str(WEB_ROOT))
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def parse_txt(txt: str) -> list[list[int]]:
    import re
    out = []
    for line in txt.strip().splitlines():
        m = re.fullmatch(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)', line.strip())
        if m:
            out.append([int(v) for v in m.groups()])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--text_file', default=None, help='score against these texts (by row order) instead of prompts')
    ap.add_argument('--clip', default='openai/clip-vit-large-patch14')
    ap.add_argument('--save_images', default=None)
    args = ap.parse_args()

    from playwright.sync_api import sync_playwright
    srv = serve()
    url = f'http://127.0.0.1:{srv.server_address[1]}/static/render.html'
    model = CLIPModel.from_pretrained(args.clip, torch_dtype=torch.float16).cuda().eval()
    proc = CLIPProcessor.from_pretrained(args.clip)
    texts_override = None
    if args.text_file:
        texts_override = [l.strip() for l in Path(args.text_file).read_text(encoding='utf-8').splitlines() if l.strip()]

    summary = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(args=['--use-angle=d3d11'])
        page = browser.new_page(viewport={'width': 512, 'height': 512})
        page.goto(url)
        page.wait_for_function('window.ready === true')
        for f in args.files:
            rows = [json.loads(l) for l in open(f, encoding='utf-8')]
            scores = []
            for k, r in enumerate(rows):
                bricks = parse_txt(r['bricks'])
                if r.get('colors') and len(r['colors']) == len(bricks):  # colour model: render its colours
                    from brickwish.data.colors import HEX
                    bricks = [b + [HEX[c]] if c in HEX else b for b, c in zip(bricks, r['colors'])]
                text = texts_override[k] if texts_override else r['prompt']
                if not bricks:
                    scores.append(0.0)
                    continue
                imgs = []
                for az in (0.8, 2.37, 3.93, 5.5):
                    page.evaluate(f'window.renderBricks({json.dumps(bricks)}, {az}, 0.55)')
                    png = page.locator('canvas').screenshot()
                    import io
                    imgs.append(Image.open(io.BytesIO(png)).convert('RGB'))
                if args.save_images:
                    Path(args.save_images).mkdir(parents=True, exist_ok=True)
                    imgs[0].save(Path(args.save_images) / f'{Path(f).stem}_{k:03d}.png')
                with torch.inference_mode():
                    inp = proc(text=[text], images=imgs, return_tensors='pt', padding=True).to('cuda')
                    out = model(**{k2: (v.half() if v.dtype == torch.float32 else v) for k2, v in inp.items()})
                    ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
                    te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
                    s = float((ie @ te.T).mean() * 100)
                scores.append(s)
            summary[f] = dict(n=len(scores), clip_mean=statistics.mean(scores), clip_median=statistics.median(scores))
            print(f, json.dumps(summary[f]), flush=True)
            Path(f).with_suffix('.clip.json').write_text(json.dumps(dict(summary[f], per_row=scores), indent=1))
        browser.close()
    srv.shutdown()


if __name__ == '__main__':
    main()
