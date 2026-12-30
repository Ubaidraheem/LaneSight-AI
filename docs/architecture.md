# How detection works

## Per-frame inference

`model.py` letterboxes a BGR input into a 640 × 640 canvas, converts it to
RGB, scales to 0–1, applies ImageNet mean/std normalization and creates a
NCHW tensor. ONNX Runtime returns vehicle detections, drivable-area scores
and lane-line scores. Padding is removed before geometric processing.
One cached model session is shared within a process. Four CPU inference
threads are used by default; set `LANESIGHT_THREADS` to adjust this.

## Mask cleanup and lane selection

`postprocess.py` keeps lane-mask pixels near the drivable-area mask and
removes pixels inside predicted vehicle boxes. Short marking segments are
linked bottom-up. Candidate chains are fitted with linear or quadratic
curves, with straight extrapolation below the observed paint. The nearest
candidate on each side of the configured camera center is selected.

Pair checks reject crossing lines, implausible widths, reversed perspective
and a midpoint outside the road mask. Geometry uses normalized coordinates,
so inference and output images can have different resolutions.

## Temporal tracking

`tracker.py` tracks each side independently. New tracks require confidence
0.45; existing tracks may continue at 0.25. Normal motion is smoothed;
large changes need four agreeing observations. Missing observations can
hold a track for eight frames, after which it is cleared. At 30 FPS, eight
frames are about 0.27 seconds; these windows are not time-based.

`detector.py` performs a final pair check before drawing. Green fill is
restricted to a valid pair whose longest missing-observation streak is at
most three frames. Orange boundaries can persist for the longer hold.
No opposite boundary is manufactured when a side is missing.

## Video workflow

`autotune.py` samples ten frames to estimate the vertical road region and
camera center. Its sample coverage describes whether boundaries were found
in those samples, not correctness or full-video performance.

`pipeline.py` processes every decoded frame and exports a silent H.264 MP4
at the source frame rate, capped at 960 pixels wide with even dimensions.
The UI and `evaluate.py` use this same export path. Each full run starts
fresh tracking state; a preview frame also starts a fresh tracker.

The report counts frames where both validated boundaries are visible,
including held tracks. Frames with invalid pairs are excluded. This is
**coverage**, not an accuracy estimate. It can be high even if the chosen
boundaries are wrong. Ground-truth annotations are required for accuracy.

## Scope

The app is an offline research demonstration. It does not measure lane
departure, real-world lane width, steering angle, collision risk or calibrated
uncertainty. Night, rain, glare, snow, worn paint, hairpins, occlusions and
unusual camera placement have not been validated by the included single clip.
