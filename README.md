<div align="center">

# 🛣️ LaneSight AI

### Video Lane Detection & Tracking

**Read the road. Trace the boundaries. Follow every curve.**

A Streamlit computer-vision app that turns driving footage into annotated lane videos using pretrained YOLOP perception, geometric validation, and temporal tracking.

[![Python checks](https://github.com/Ubaidraheem/LaneSight-AI/actions/workflows/checks.yml/badge.svg)](https://github.com/Ubaidraheem/LaneSight-AI/actions/workflows/checks.yml)
![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX_Runtime-ff5a1f)
[![MIT License](https://img.shields.io/badge/Code-MIT-green)](LICENSE)

[Explore the app](#explore-the-app) · [See the video results](#verified-video-run) · [Run locally](#run-it-locally) · [Understand the pipeline](#under-the-hood)

</div>

---

| **1** pretrained model | **2** lane boundaries | **927** demo frames | **30.9 s** driving clip |
| :---: | :---: | :---: | :---: |

![LaneSight AI running Streamlit application](screenshots/AppOverview.png)

## From driving footage to a traced lane

> **“Can the visible lane boundaries be followed as this mountain road curves?”**

LaneSight predicts lane markings and drivable road, removes distracting regions, fits the nearest boundary on each side, and stabilizes the result across frames. **Orange lines** mark tracked boundaries; **green fill** highlights a geometrically valid lane pair.

Start with the included driving demo or upload an MP4, MOV, AVI, or MKV. Inspect any frame, switch to the segmentation diagnostic, adjust the road region, and export the entire annotated video with its run report. The app runs on CPU and does not require a training step.

![Excerpt of the real annotated mountain-road video](screenshots/LaneDetection.gif)

[Watch or download the full annotated MP4](samples/lane_detected.mp4) · [Read the validation report](reports/validation.md)

## Verified video run

<!-- VERIFIED_RESULTS -->
The real YOLOP model processed the **complete 30.9-second supplied clip**, with these observed results:

| Measurement | Result |
| --- | ---: |
| Frames processed | **927 / 927** |
| Frames with both validated boundaries visible | **912 (98.4% coverage)** |
| Export | **960 × 538 · 30 FPS · H.264 MP4** |
| Measured CPU processing speed | **0.80 FPS** |
| Full-run processing time | **19 min 18 s** |

The [JSON run report](reports/original_video.json) records source/model hashes, settings, versions and timings. This was a local CPU run with other work in progress, not an isolated performance benchmark.
<!-- END_VERIFIED_RESULTS -->

**Coverage is not accuracy.** It counts frames with both validated boundaries visible, including short tracking holds. The video has no ground-truth lane annotations, so this project does not report lane accuracy, IoU, F1, or a general benchmark score. The validation report includes real frames from the beginning, middle, and end of the clip.

## Explore the app

<table>
<tr>
<td width="50%"><strong>01 · Original &amp; detected preview</strong><br>Inspect the same frame before and after lane detection.<br><a href="screenshots/LanePreview.png"><img src="screenshots/LanePreview.png" alt="Original and detected video preview" width="100%"></a></td>
<td width="50%"><strong>02 · Segmentation diagnostic</strong><br>Inspect cyan model-mask pixels alongside the untouched input.<br><a href="screenshots/SegmentationView.png"><img src="screenshots/SegmentationView.png" alt="Segmentation mask diagnostic" width="100%"></a></td>
</tr>
<tr>
<td><strong>03 · Detection controls</strong><br>Auto-adjust the road region or set it manually; tune confidence and smoothing.<br><a href="screenshots/ManualSettings.png"><img src="screenshots/ManualSettings.png" alt="Manual detection settings" width="100%"></a></td>
<td><strong>04 · Recorded complete export</strong><br>Inspect the saved 927-frame run, measured coverage, annotated MP4 and JSON report.<br><a href="screenshots/VideoExport.png"><img src="screenshots/VideoExport.png" alt="Recorded full-video export and download controls" width="100%"></a></td>
</tr>
</table>

## Run it locally

Tested with **Python 3.14 on Windows**, using the pinned dependencies in [`requirements.txt`](requirements.txt). The source and automated checks also target Python 3.14 on Linux.

```powershell
git clone https://github.com/Ubaidraheem/LaneSight-AI.git
cd LaneSight-AI
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open **http://localhost:8501**. The bundled demo is selected automatically. Model setup downloads about 36 MB once from the official YOLOP repository and verifies its SHA-256 digest. The app then runs locally.

<details>
<summary><strong>macOS / Linux commands</strong></summary>

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_model.py
python -m streamlit run app.py
```

</details>

### Using the controls

1. Choose **Included driving demo** or **Upload your own** (up to 100 MB).
2. Leave **Auto-adjust to each video** enabled for the initial road region and camera center.
3. Scrub **Preview frame** to inspect the road. Each preview starts a fresh tracker.
4. Turn on **Show segmentation mask** to inspect the filtered model mask, or disable auto-adjust to tune the road region and lane confidence threshold.
5. Select **Detect lanes in full video**. This processes the clip sequentially with temporal tracking; CPU processing can take several minutes.
6. Download the silent annotated MP4 and JSON run report. Export is capped at 960 pixels wide and keeps the source frame rate.

## Reproduce a video run

```powershell
.\.venv\Scripts\python.exe evaluate.py samples/driving.mp4 outputs/demo --screenshots outputs/demo/frames
```

This writes a browser-compatible annotated video, a JSON report, and beginning/middle/end input, result, and diagnostic frames. Pass a video directory instead of a file to process multiple clips. Use `--max-width` to change the export width.

The included input and annotated videos are smaller full-length distribution copies. The published original-input report records the original file's hash; compression can change predictions slightly. Details are in [`samples/README.md`](samples/README.md).

## Under the hood

```mermaid
flowchart LR
    A[Driving video] --> B[640 × 640 letterbox]
    B --> C[YOLOP · ONNX Runtime]
    C --> D[Lane + road + vehicle masks]
    D --> E[Segment linking + curve fitting]
    E --> F[Geometry checks]
    F --> G[Confidence gates + temporal tracking]
    G --> H[Annotated MP4 + run report]
```

YOLOP supplies pretrained scene perception. OpenCV and NumPy handle mask cleanup, geometry, and rendering. Streamlit provides the interface, while FFmpeg encodes a browser-compatible H.264 result. This repository performs **inference**, not model training.

Read [`docs/architecture.md`](docs/architecture.md) for preprocessing, lane selection, tracking gates, and metric definitions.

<details>
<summary><strong>Repository map</strong></summary>

```text
LaneSight-AI/
├── app.py                  # Streamlit interface
├── model.py                # Cached YOLOP ONNX inference
├── postprocess.py          # Masks, segment linking, curves, pair checks
├── tracker.py              # Confidence-gated temporal tracking
├── detector.py             # Lane selection and overlay rendering
├── autotune.py             # Sample-based road-region estimates
├── pipeline.py             # Shared full-video export
├── evaluate.py             # CLI evaluation, screenshots, JSON evidence
├── download_model.py       # Pinned, checksum-verified model setup
├── test_pipeline.py        # Synthetic lane geometry and dropout checks
├── tests/                  # Complete export and invalid-input checks
├── samples/                # Driving demo and annotated MP4
├── screenshots/            # Real app captures, animation, result frames
├── reports/                # Validation notes and measured run evidence
├── docs/                   # Architecture and metric definitions
├── tools/                  # Optional screenshot authoring helper
├── weights/                # Downloaded model, excluded from Git
└── .github/workflows/      # Automated Python checks
```

</details>

### Configuration

| Setting | Purpose |
| --- | --- |
| `LANESIGHT_MODEL` | Override the ONNX weights path. |
| `LANESIGHT_THREADS` | CPU inference threads; default `4`. |
| `.streamlit/config.toml` | Dark theme, orange accent, 100 MB upload limit. |

The pinned environment uses CPU ONNX Runtime. CUDA inference requires replacing `onnxruntime` with a compatible `onnxruntime-gpu` installation and matching CUDA libraries; GPU performance has not been measured here.

## Checks and validation

```powershell
.\.venv\Scripts\python.exe test_pipeline.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The checks cover straight/curved synthetic lanes, short dropouts, stale-track removal, empty masks, complete MP4 export, frame-rate preservation, and unreadable input. They run without downloading weights. The [validation report](reports/validation.md) separately documents the real-video run and UI checks.

To refresh the app screenshots, optionally install `playwright==1.66.1`, start Streamlit, and run `python tools/capture_screenshots.py` with Google Chrome installed. It uses an isolated browser profile.

## Interpretation and limitations

- Validated on **one supplied daytime mountain-road clip**. This does not establish performance on other roads, cameras, weather, or traffic.
- The two nearest boundaries around the configured camera center are used; they are not guaranteed to be the correct ego-lane boundaries at junctions or during lane changes.
- Night glare, rain, snow, faded markings, occlusions, sharp hairpins, and unusual camera mounts can cause missing or incorrect detections.
- Missing tracks can persist for eight frames; green fill has a shorter three-frame hold. These are frame-based windows, not time-based guarantees.
- No lane-departure warning, steering control, distance calibration, or safety-critical use is supported. This is a research and portfolio demonstration.

## Credits and license

Built by **[Ubaid Raheem](https://github.com/Ubaidraheem)** with [Streamlit](https://streamlit.io/), [OpenCV](https://opencv.org/), [ONNX Runtime](https://onnxruntime.ai/), and pretrained [YOLOP](https://github.com/hustvl/YOLOP) by the Hust Visual Learning Team.

Project code is [MIT licensed](LICENSE). Model, dataset, footage, and runtime attribution are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

<div align="center"><strong>A clear view of what the model sees — and evidence for what the app does.</strong></div>
