"""Export annotated videos and coverage reports (not labeled accuracy)."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from autotune import auto_settings
from model import PATH
from pipeline import process_video


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Video file or directory")
    parser.add_argument("destination", type=Path, help="Output directory")
    parser.add_argument("--max-width", type=int, default=960)
    parser.add_argument("--screenshots", type=Path, help="Save input, result and mask frames")
    args = parser.parse_args()
    if not args.source.exists():
        parser.error(f"Source does not exist: {args.source}")
    files = [args.source] if args.source.is_file() else sorted(args.source.iterdir())
    files = [p for p in files if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}]
    if not files:
        parser.error("No supported videos found")
    args.destination.mkdir(parents=True, exist_ok=True)
    for path in files:
        if path.resolve().parent == args.destination.resolve():
            parser.error("Use a separate destination directory")
        tuned = auto_settings(str(path))
        if not tuned:
            raise ValueError(f"No readable frames: {path}")
        quality = tuned.pop("quality")
        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(cap.get(3)), int(cap.get(4))
        cap.release()
        selected = {0, total // 2, max(total - 1, 0)}
        if args.screenshots:
            args.screenshots.mkdir(parents=True, exist_ok=True)

        def capture(index, raw, out, detector):
            if args.screenshots and index in selected:
                prefix = args.screenshots / f"{path.stem}_{index:05d}"
                cv2.imwrite(f"{prefix}_input.jpg", raw)
                cv2.imwrite(f"{prefix}_result.jpg", out)
                from postprocess import find_lanes
                _, mask = find_lanes(*detector.model(raw), detector.rows,
                                     detector.center, detector.prob)
                diagnostic = raw.copy()
                diagnostic[cv2.resize(mask, (raw.shape[1], raw.shape[0]),
                                     interpolation=cv2.INTER_NEAREST) > 0] = (255, 255, 0)
                cv2.imwrite(f"{prefix}_mask.jpg", diagnostic)

        report = process_video(path, args.destination / f"{path.stem}_detected.mp4",
                               tuned, max_width=args.max_width, on_frame=capture,
                               progress=lambda n, t: print(f"{path.name}: {n}/{t}", flush=True)
                               if n % 100 == 0 or n == t else None)
        report.update(source_name=path.name, source_sha256=sha256(path),
                      source_width=width, source_height=height, model_sha256=sha256(PATH),
                      sampled_boundary_coverage=quality,
                      python=platform.python_version(), platform=platform.platform(),
                      opencv=cv2.__version__, numpy=np.__version__, onnxruntime=ort.__version__,
                      providers=ort.get_available_providers(),
                      interpretation="Unlabeled tracking coverage; not detection accuracy. "
                      "Timing includes inference, callbacks and encoding; excludes auto-adjust.")
        report_path = args.destination / f"{path.stem}_report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
