# Validation evidence

## Full supplied-video run

The real YOLOP ONNX model processed **all 927 frames** of the supplied
`17210293_1282_720_30fps.mp4`, a 30.9-second daytime mountain-road clip.
The complete [annotated MP4](../samples/lane_detected.mp4) is included.
The distributed MP4 is a smaller 900 kb/s copy of the full annotated export,
preserving its 927 frames, 960 × 538 dimensions and 30 FPS. The full-quality
export remains local in `outputs/original/`; the timing below describes
that original detection/export run before distribution compression.
The unedited [JSON run report](original_video.json) contains source and
model SHA-256 digests, settings, software versions and timings.

| Measurement | Observed result |
| --- | ---: |
| Source resolution | 1282 × 720 |
| Source frame rate | 30 FPS |
| Frames processed | 927 / 927 |
| Annotated output resolution | 960 × 538 |
| Frames with both validated boundaries visible | 912 |
| Both-boundary coverage | 98.38% |
| Frames without a validated visible pair | 15 |
| Measured full-run processing time | 1,158.42 s |
| Measured full-run throughput | 0.80 FPS |
| Auto-adjust sample boundary coverage | 95% |

The run used Windows 10, Python 3.14.0, OpenCV 5.1.0, NumPy 2.6.0 and ONNX
Runtime 1.32.0. Inference used CPU with four threads. The JSON `providers`
field lists available providers; the model selects CPU on this machine.
UI and documentation work ran concurrently, so this is an observed run,
not an isolated performance benchmark. The timing includes inference,
postprocessing, three diagnostic-frame callbacks and H.264 encoding;
it excludes the initial ten-frame auto-adjust step.

The chosen settings were road start `0.68`, road end `0.98`, camera center
`0.42` and threshold slider `22` (mask cutoff `0.5`). Detector defaults were
smoothing `0.7` and lane fill enabled. The model is pretrained; no training
or fine-tuning was performed.

### What the number means

Coverage counts frames where both boundaries pass the final pair check and
are drawn. It includes short held tracks and does not require a fresh
observation on each frame. It does not establish whether the boundaries
match the true lane. No lane annotations were supplied, so accuracy, IoU,
precision, recall and F1 are **not measured**.

The 95% auto-adjust figure is a separate, per-boundary score over ten sampled
frames. It is not interchangeable with the 98.38% full-video pair coverage.

## Real frame gallery

These are actual exported frames from the full sequential run. The mask
views show filtered model pixels; they are not ground-truth annotations.

| Time / frame | Input | Tracked result | Filtered mask |
| --- | --- | --- | --- |
| 0.00 s / 0 | ![First input](../screenshots/frames/17210293_1282_720_30fps_00000_input.jpg) | ![First result](../screenshots/frames/17210293_1282_720_30fps_00000_result.jpg) | ![First mask](../screenshots/frames/17210293_1282_720_30fps_00000_mask.jpg) |
| 15.43 s / 463 | ![Middle input](../screenshots/frames/17210293_1282_720_30fps_00463_input.jpg) | ![Middle result](../screenshots/frames/17210293_1282_720_30fps_00463_result.jpg) | ![Middle mask](../screenshots/frames/17210293_1282_720_30fps_00463_mask.jpg) |
| 30.87 s / 926 | ![Last input](../screenshots/frames/17210293_1282_720_30fps_00926_input.jpg) | ![Last result](../screenshots/frames/17210293_1282_720_30fps_00926_result.jpg) | ![Last mask](../screenshots/frames/17210293_1282_720_30fps_00926_mask.jpg) |

The GIF in the README is an eight-second excerpt at 6 FPS. The MP4 retains
the full clip at 30 FPS. Screenshots were captured from the local Streamlit
app with an isolated headless Chrome profile.

## Automated checks

`python test_pipeline.py` checks straight and curved synthetic masks,
bridging short dropouts, clearing stale tracks and rejecting empty input.
It passed with no weights required.

`python -m unittest discover -s tests -v` passed both checks: complete
H.264 export with all expected frames and preserved frame rate/dimensions,
and a clear failure on unreadable input. The exported test MP4 is decoded
fully, rather than relying only on container metadata.

The complete original-video export was also decoded locally to verify
that all 927 frames are readable. Source files were compiled successfully.

## Interface validation

The default sample and upload-empty states were checked using Streamlit
AppTest with no app exceptions. Real browser checks exercised the preview,
segmentation toggle and manual settings; no browser page errors were raised.
The app gallery shows these actual rendered views.

A separate real-browser smoke check uploaded a 30-frame clip derived from
the bundled sample, ran full sequential inference, downloaded the MP4 and
JSON report, and verified that the downloaded video decodes to 30 frames
at the expected 30 FPS. Both downloads passed, and the completed result
remained available after changing the preview frame. Reproduce this check
with `python tools/smoke_ui.py` while the local app is running.

The recorded-result panel displays the original run's saved video and
metrics, clearly marked as recorded. It allows a visitor to inspect a
complete example immediately. New full-video processing uses the live
pipeline and fresh tracking state.

## Reproduction

```powershell
python download_model.py
python test_pipeline.py
python -m unittest discover -s tests -v
python evaluate.py samples/driving.mp4 outputs/demo --screenshots outputs/demo/frames
```

The bundled sample is a 960 × 538 H.264 transcode of the complete source
clip. Its compression can slightly alter predictions, so its results need
not exactly match the original-input report. The original 40.7 MB source
remains local and is excluded from Git. If you have that original, repeat:

```powershell
python evaluate.py 17210293_1282_720_30fps.mp4 outputs/original --screenshots outputs/original/frames
```

Hashes for the distributed demo assets are recorded in
[`asset_manifest.json`](asset_manifest.json). Other roads, night scenes,
rain, snow and different cameras have not been validated by this clip.
