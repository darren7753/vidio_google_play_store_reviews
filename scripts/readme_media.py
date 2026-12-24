"""Remake the README's screenshots and GIF from the real dashboard.

    uv run --with playwright python -m scripts.readme_media

Needs Google Chrome and ffmpeg.
"""

import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "docs" / "media"
PORT = 8611
URL = f"http://localhost:{PORT}"
EXAMPLE_WEEK = "2026-W50"  # it has an unusual day
ROW, HEADER = 31, 46  # table row height, and the middle of the first row, in pixels

# A dot that shows where the mouse is in the GIF.
CURSOR = """([x, y, down]) => {
  let dot = document.getElementById('cursor');
  if (!dot) {
    dot = document.createElement('div'); dot.id = 'cursor';
    dot.style.cssText = 'position:fixed;z-index:9999999;width:22px;height:22px;border-radius:50%;' +
      'border:2px solid #fff;box-shadow:0 0 6px rgba(0,0,0,.4);pointer-events:none;transform:translate(-50%,-50%)';
    document.documentElement.appendChild(dot);
  }
  dot.style.left = x + 'px'; dot.style.top = y + 'px';
  dot.style.background = down ? 'rgba(252,15,58,.8)' : 'rgba(30,30,30,.35)';
}"""


def table_point(page: Page, x: int, row: int) -> tuple[float, float]:
    box = page.locator("[data-testid=stDataFrame]").first.bounding_box()
    return box["x"] + x, box["y"] + HEADER + ROW * row


def open_page(page: Page, path: str = "", wait: int = 4500) -> None:
    page.goto(f"{URL}/{path}")
    page.wait_for_timeout(wait)


def pick_period(page: Page, text: str) -> None:
    page.locator("[data-testid=stSelectbox] input").first.click()
    page.keyboard.type(text)
    page.wait_for_timeout(700)
    page.keyboard.press("Enter")
    page.wait_for_timeout(2500)


def still(mode: str, out: Path) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        size = {"width": 1360, "height": 1250}
        page = browser.new_context(viewport=size, color_scheme=mode, device_scale_factor=1.5).new_page()
        open_page(page, wait=5500)
        page.screenshot(path=out / f"overview-{mode}.png")
        if mode == "dark":
            open_page(page, "releases")
            page.screenshot(path=out / "releases.png")
        else:
            open_page(page, "topics")
            page.mouse.click(*table_point(page, 17, 2))
            page.wait_for_timeout(3000)
            page.screenshot(path=out / "topics.png")
            page.set_viewport_size({"width": 1360, "height": 900})
            open_page(page, "reviews")
            page.get_by_text("Since 2023", exact=True).click()
            page.wait_for_timeout(2500)
            page.get_by_placeholder("Search the reviews").fill("drama")
            page.wait_for_timeout(2500)
            page.mouse.click(*table_point(page, 45, 1))
            page.wait_for_timeout(2000)
            page.screenshot(path=out / "reviews.png")
        browser.close()


def demo(out: Path) -> None:
    """From an unusual day to its reviews, then to a topic."""
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_context(viewport={"width": 1200, "height": 800}, color_scheme="light").new_page()
        count = 0
        at = [600.0, 400.0]

        def snap(frames: int = 1) -> None:
            nonlocal count
            image = page.screenshot()
            for _ in range(frames):
                (out / f"{count:04d}.png").write_bytes(image)
                count += 1

        def click(x: float, y: float, wait: int, hold: int) -> None:
            start = tuple(at)
            for step in range(1, 8):
                t = step / 7
                t = t * t * (3 - 2 * t)
                page.evaluate(CURSOR, [start[0] + (x - start[0]) * t, start[1] + (y - start[1]) * t, False])
                snap()
            at[:] = [x, y]
            page.evaluate(CURSOR, [x, y, True])
            snap(2)
            page.mouse.click(x, y)
            page.wait_for_timeout(wait)
            page.evaluate(CURSOR, [x, y, False])
            snap(hold)

        def scroll(*stops: int) -> None:
            for top in stops:
                page.locator("[data-testid=stMain]").evaluate("(e, top) => e.scrollTo(0, top)", top)
                page.wait_for_timeout(120)
                snap()
            page.wait_for_timeout(500)

        open_page(page, wait=5000)
        pick_period(page, EXAMPLE_WEEK)
        page.evaluate(CURSOR, [*at, False])
        snap(14)
        title = page.locator(".st-key-summary summary").bounding_box()
        click(title["x"] + 90, title["y"] + title["height"] / 2, 1200, 10)
        scroll(100, 200, 300, 400, 500, 600)
        snap(8)
        button = page.get_by_role("button", name="Read 12 Dec")
        while (read := button.bounding_box())["y"] < 300:  # it's at the end of the summary
            scroll(int(page.locator("[data-testid=stMain]").evaluate("e => e.scrollTop")) - 100)
        click(read["x"] + 45, read["y"] + 12, 3800, 14)
        click(*table_point(page, 45, 2), 1800, 20)
        page.keyboard.press("Escape")
        page.wait_for_timeout(900)
        snap(3)
        link = page.get_by_role("link", name="Topics").first.bounding_box()
        click(link["x"] + 40, link["y"] + 12, 4500, 12)
        click(*table_point(page, 17, 2), 2600, 10)
        scroll(90, 180, 270)
        snap(20)
        browser.close()


def main() -> None:
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", ROOT / "streamlit_app.py", "--server.headless=true",
         f"--server.port={PORT}", "--client.toolbarMode=minimal"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    work = Path(tempfile.mkdtemp())
    frames = work / "frames"
    frames.mkdir()
    MEDIA.mkdir(parents=True, exist_ok=True)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        with ThreadPoolExecutor(3) as pool:
            jobs = [pool.submit(still, "light", work), pool.submit(still, "dark", work), pool.submit(demo, frames)]
            for job in jobs:
                job.result()
        ffmpeg = ["ffmpeg", "-v", "error", "-y"]
        for image in work.glob("*.png"):
            target = MEDIA / f"{image.stem}.webp"
            subprocess.run([*ffmpeg, "-i", image, "-c:v", "libwebp", "-quality", "88", target], check=True)
        palette = (
            "scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
        )
        source = ["-framerate", "10", "-i", frames / "%04d.png"]
        subprocess.run([*ffmpeg, *source, "-vf", palette, MEDIA / "demo.gif"], check=True)
    finally:
        server.terminate()
        shutil.rmtree(work)
    print("saved", *sorted(f.name for f in MEDIA.iterdir()))


if __name__ == "__main__":
    main()
