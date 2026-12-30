"""Exercise upload, real inference, full export and both downloads in local Chrome.

Requires the running app, downloaded model, Google Chrome and playwright==1.66.1.
Uses a temporary 30-frame clip derived from the included sample.
"""
import json
import tempfile
from pathlib import Path

import cv2
from playwright.sync_api import sync_playwright


def main():
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="lanesight-ui-check-") as directory:
        directory = Path(directory)
        source = directory / "smoke.avi"
        cap = cv2.VideoCapture(str(root / "samples" / "driving.mp4"))
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 358))
        for _ in range(30):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Sample has fewer than 30 readable frames")
            writer.write(cv2.resize(frame, (640, 358)))
        writer.release()
        cap.release()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1600, "height": 1050})
            page.goto("http://127.0.0.1:8501", wait_until="domcontentloaded")
            page.get_by_text("Original frame", exact=True).wait_for(timeout=180000)
            page.get_by_role("button", name="Stop", exact=True).wait_for(state="hidden", timeout=180000)
            page.get_by_text("Upload your own", exact=True).click()
            page.locator('input[type="file"]').set_input_files(str(source))
            page.get_by_text("input.avi", exact=False).wait_for(timeout=180000)
            page.get_by_role("button", name="Stop", exact=True).wait_for(state="hidden", timeout=180000)
            page.get_by_role("button", name="Detect lanes in full video", exact=True).click()
            page.get_by_text("Your road, traced.", exact=True).wait_for(timeout=240000)
            with page.expect_download() as downloaded:
                page.get_by_role("button", name="Download result", exact=True).click()
            destination = directory / "result.mp4"
            downloaded.value.save_as(str(destination))
            result = cv2.VideoCapture(str(destination))
            decoded = 0
            while result.read()[0]:
                decoded += 1
            result.release()
            assert decoded == 30, f"Expected 30 decoded export frames, got {decoded}"
            with page.expect_download() as downloaded:
                page.get_by_role("button", name="Download run report", exact=True).click()
            report_path = directory / "report.json"
            downloaded.value.save_as(str(report_path))
            report = json.loads(report_path.read_text())
            assert report["frames_processed"] == 30
            assert report["source_fps"] == 30
            # An unrelated rerun must retain completed exports.
            page.get_by_text("See the recorded full-video result", exact=True).count()
            preview = page.get_by_role("slider", name="Preview frame")
            preview.focus()
            preview.press("ArrowRight")
            page.get_by_role("button", name="Download result", exact=True).wait_for(timeout=120000)
            assert page.get_by_test_id("stException").count() == 0
            print(json.dumps({"ui_upload": "passed", "full_export_frames": decoded,
                              "mp4_download": "passed", "json_download": "passed",
                              "result_survives_preview_rerun": "passed"}, indent=2), flush=True)
            browser.close()


if __name__ == "__main__":
    main()
