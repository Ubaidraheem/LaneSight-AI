"""Shared, browser-playable video export for the UI and command-line evaluator."""
from pathlib import Path
from time import perf_counter

import cv2
import imageio_ffmpeg

from detector import LaneDetector


def process_video(source, destination, settings, *, debug=False, max_width=960,
                  progress=None, on_frame=None):
    """Process every decoded frame; return coverage and measured throughput.

    Coverage counts validated, visible pairs, including short tracked holds.
    It is not a labeled accuracy metric. Output is silent H.264, yuv420p.
    """
    if max_width < 2:
        raise ValueError("max_width must be at least 2")
    cap = cv2.VideoCapture(str(source))
    writer = None
    started = perf_counter()
    count = both = 0
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        detector = LaneDetector(**settings)
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None:
                h, w = frame.shape[:2]
                ow = min(w, max_width) // 2 * 2
                oh = max(2, int(h * ow / w) // 2 * 2)
                writer = imageio_ffmpeg.write_frames(
                    str(destination), (ow, oh), fps=fps, codec="libx264",
                    pix_fmt_out="yuv420p", macro_block_size=2,
                    output_params=["-movflags", "+faststart"],
                )
                writer.send(None)
            resized = cv2.resize(frame, (ow, oh))
            out = detector.process(resized, debug)
            writer.send(cv2.cvtColor(out, cv2.COLOR_BGR2RGB).tobytes())
            both += int(all(lane is not None for lane in detector.visible_lanes))
            if on_frame:
                on_frame(count, resized, out, detector)
            count += 1
            if progress and count % 10 == 0:
                progress(count, total)
        if count == 0:
            raise ValueError(f"No readable frames in video: {source}")
    finally:
        cap.release()
        if writer is not None:
            writer.close()
    elapsed = perf_counter() - started
    if progress:
        progress(count, max(count, total))
    return {
        "frames_processed": count, "source_fps": fps, "duration_seconds": count / fps,
        "output_width": ow, "output_height": oh,
        "both_boundaries_visible_frames": both,
        "both_boundaries_visible_fraction": both / count,
        "processing_seconds": elapsed, "processing_fps": count / elapsed,
        "settings": settings, "debug_overlay": debug,
    }
