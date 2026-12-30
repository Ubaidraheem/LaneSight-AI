"""Capture the running local Streamlit app with an isolated Chrome profile.

Optional authoring dependency: pip install playwright==1.66.1
Requires Google Chrome; start Streamlit first. Never uses a personal profile.
"""
from pathlib import Path
from playwright.sync_api import sync_playwright


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "screenshots"
    output.mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 1050}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto("http://127.0.0.1:8501", wait_until="domcontentloaded")
        page.get_by_text("Original frame", exact=True).wait_for(timeout=180000)
        page.locator('[data-testid="stImage"] img').last.wait_for(state="visible")
        page.wait_for_function("Array.from(document.images).every(i => i.complete)")
        page.get_by_role("button", name="Stop", exact=True).wait_for(state="hidden", timeout=120000)
        page.screenshot(path=str(output / "AppOverview.png"))
        page.get_by_role("button", name="Detect lanes in full video", exact=True).scroll_into_view_if_needed()
        page.screenshot(path=str(output / "LanePreview.png"))
        page.get_by_text("Show segmentation mask", exact=True).click()
        page.get_by_text("Segmentation diagnostic", exact=True).wait_for(timeout=120000)
        page.wait_for_function("Array.from(document.images).every(i => i.complete)")
        page.get_by_role("button", name="Stop", exact=True).wait_for(state="hidden", timeout=120000)
        page.screenshot(path=str(output / "SegmentationView.png"))
        page.get_by_text("Show segmentation mask", exact=True).click()
        page.get_by_text("Lane detection", exact=True).wait_for(timeout=120000)
        page.get_by_text("Auto-adjust to each video", exact=True).click()
        page.get_by_text("Road starts at", exact=True).wait_for()
        page.wait_for_timeout(1500)
        page.screenshot(path=str(output / "ManualSettings.png"))
        recorded = page.get_by_text("See the recorded full-video result", exact=True)
        if recorded.count():
            recorded.click()
            page.get_by_text("Recorded run · supplied mountain-road video", exact=True).scroll_into_view_if_needed()
            page.wait_for_function("Array.from(document.querySelectorAll('video')).some(v => v.readyState >= 2)", timeout=120000)
            page.locator('video').last.evaluate("v => { v.currentTime = 2; }")
            page.wait_for_timeout(1000)
            page.get_by_role("button", name="Download recorded report", exact=True).scroll_into_view_if_needed()
            page.screenshot(path=str(output / "VideoExport.png"))
        if errors:
            raise RuntimeError(f"Browser errors: {errors}")
        print("Captured local app screenshots; no browser page errors.", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
