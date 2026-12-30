"""Synthetic checks of geometry and tracking (no weights needed). python test_pipeline.py"""
import cv2
import numpy as np
from detector import LaneDetector

def fake(w=640, h=360, bend=0, lines=True):
    lane, road = np.zeros((2, h, w), np.float32)
    ys = np.arange(200, h)
    t = (h - ys) / (h - 200)
    left, right = 120 + 170 * t + bend * t * t, 520 - 170 * t + bend * t * t
    cv2.fillPoly(road, [np.int32(np.r_[np.c_[left, ys], np.c_[right, ys][::-1]])], 1)
    if lines:
        for x in (left, right):
            cv2.polylines(lane, [np.int32(np.c_[x, ys])], False, 1, 6)
    return lambda frame: (lane, road, [])

def run(det):
    det.process(np.zeros((720, 1280, 3), np.uint8))
    return [t.lane for t in det.tracks]

for bend in (0, 80, -80):
    det = LaneDetector(0.55, 0.98, model=fake(bend=bend))
    assert all(run(det)), f"missed lanes, bend={bend}"
det.model = fake(lines=False)
for _ in range(3):
    assert all(run(det)), "should bridge a short dropout"
for _ in range(8):
    run(det)
assert not any(run(det)), "stale lanes were kept"
assert not any(run(LaneDetector(model=fake(lines=False)))), "invented lanes"
print("All synthetic checks passed")
