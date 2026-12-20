"""Record docs/playground.gif: draw a loop on the live page and race it, then race the hand-drawn hairpin track.

    python -m http.server 8765 --directory web          (in another terminal)
    python -m tools.record_playground [--url http://127.0.0.1:8765/]

Needs `pip install playwright` and uses the installed Microsoft Edge (channel "msedge"), so no browser download.
"""

import argparse
import io
import math
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "playground.gif"
WIDTH = 800  # GIF width in pixels
HEIGHT = 830  # viewport height: the whole canvas fits
FRAME_MS = 90


def loop_points(n: int = 160) -> list[tuple[float, float]]:
    """A bean: an oval with a pocket pushed into its top and bottom (world 1100 x 750, fold-free at width 70)."""
    pts = []
    for i in range(n + 1):
        t = 2 * math.pi * i / n
        x, y = 550 + 430 * math.cos(t), 375 + 270 * math.sin(t)
        for centre in (math.pi / 2, 3 * math.pi / 2):
            u = ((t - centre + 3 * math.pi) % (2 * math.pi) - math.pi) / 0.3
            y -= 216 * math.exp(-u * u) * math.sin(t)
        pts.append((x, y))
    return pts


def main() -> None:
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description="Record the playground GIF")
    parser.add_argument("--url", default="http://127.0.0.1:8765/")
    parser.add_argument("--race-seconds", type=float, default=12.0)
    args = parser.parse_args()

    frames: list[Image.Image] = []

    def grab(page) -> None:
        shot = Image.open(io.BytesIO(page.screenshot(clip={"x": 0, "y": 0, "width": 1280, "height": HEIGHT})))
        frames.append(shot.convert("RGB").resize((WIDTH, round(HEIGHT * WIDTH / 1280)), Image.LANCZOS))

    def race(page, seconds: float) -> None:
        page.click("#go")
        elapsed = 0.0
        while elapsed < seconds:
            page.wait_for_timeout(FRAME_MS)
            grab(page)
            elapsed += FRAME_MS / 1000 + 0.03
            if page.inner_text("#go").strip().startswith("⟲"):
                break
        for _ in range(12):
            grab(page)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": HEIGHT}, device_scale_factor=1)
        page.goto(args.url)
        page.wait_for_function("document.getElementById('go') && !document.getElementById('go').disabled")
        page.wait_for_timeout(400)
        for _ in range(8):
            grab(page)
        box = page.locator("#track").bounding_box()
        to_screen = lambda x, y: (box["x"] + x * box["width"] / 1100, box["y"] + y * box["height"] / 750)  # noqa: E731
        pts = loop_points()
        page.mouse.move(*to_screen(*pts[0]))
        page.mouse.down()
        for i, (x, y) in enumerate(pts[1:], start=1):
            page.mouse.move(*to_screen(x, y), steps=2)
            if i % 5 == 0:
                grab(page)
        page.mouse.up()
        page.wait_for_timeout(300)
        for _ in range(6):
            grab(page)
        page.select_option("#driver", "all")
        page.click("[data-speed='4']")
        race(page, 6)  # act 1: the drawn loop
        page.select_option("#samples", "hand_drawn")  # act 2: the hand-drawn hairpin track
        page.wait_for_timeout(200)
        for _ in range(8):
            grab(page)
        race(page, args.race_seconds)
        browser.close()

    palette_frames = [f.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    palette_frames[0].save(OUT, save_all=True, append_images=palette_frames[1:], duration=FRAME_MS, loop=0, optimize=True, disposal=1)
    print(f"wrote {OUT} ({len(frames)} frames, {OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
