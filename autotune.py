"""Pick road start, road end and camera centre from the model's own predictions."""
import cv2
import numpy as np
from model import get_model
from postprocess import find_lanes

def auto_settings(path, n=10, model=None):
    model = model or get_model()
    cap = cv2.VideoCapture(path)
    total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    outputs = []
    for i in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            outputs.append(model(frame))
    cap.release()
    if not outputs:
        return None
    tops, bottoms = [], []
    for _, road, _ in outputs:
        ys = np.flatnonzero((road > 0.5).mean(axis=1) > 0.02)
        if len(ys):
            tops.append(ys[0] / road.shape[0])
            bottoms.append((ys[-1] + 1) / road.shape[0])
    top = float(np.clip(np.median(tops) + 0.02, 0.40, 0.80)) if tops else 0.55
    bottom = float(np.clip(np.median(bottoms), max(0.70, top + 0.15), 0.98)) if bottoms else 0.95
    rows = np.linspace(top, bottom, 32)
    score, mids = 0.0, []
    for out in outputs:
        (left, right), _ = find_lanes(*out, rows)
        score += 0.5 * ((left is not None) + (right is not None))
        if left and right:
            mids.append((left.xs[-1] + right.xs[-1]) / 2)
    center = float(np.clip(np.median(mids), 0.40, 0.60)) if mids else 0.5
    return dict(top=round(top, 2), bottom=round(bottom, 2), center=round(center, 2),
                thr=22, quality=score / len(outputs))
