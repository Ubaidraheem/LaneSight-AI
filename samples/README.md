# Included driving demo

`driving.mp4` contains the full 30.9-second mountain-road clip supplied with
the project, transcoded from 1282 × 720 to 960 × 538 with H.264 at 900 kb/s,
yuv420p and no audio. It retains all 927 frames at 30 FPS.

The original 40.7 MB file remains local and is excluded by `.gitignore`.
Compression can change model predictions slightly; the report identifies
which exact input was processed by its SHA-256 digest.

`lane_detected.mp4` is a 900 kb/s distribution copy of the full annotated
export of the original supplied clip. It retains all 927 frames, the
960 × 538 output dimensions and 30 FPS. The original full-quality export
remains local under `outputs/original/`. The original-input run is documented in
[`reports/validation.md`](../reports/validation.md).

See [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) for asset attribution.
