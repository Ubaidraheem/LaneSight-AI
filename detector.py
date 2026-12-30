"""Lane detection interface used by the app: YOLOP, geometry checks, tracking."""
import cv2
import numpy as np
from model import get_model
from postprocess import find_lanes, valid_pair
from tracker import Track

class LaneDetector:
    def __init__(self, top=0.55, bottom=0.95, center=0.5, thr=22, smooth=0.7, fill=True, model=None):
        self.model = model or get_model()
        self.rows = np.linspace(top, bottom, 32)
        self.center, self.smooth, self.fill = center, smooth, fill
        self.prob = float(np.clip(thr / 44, 0.2, 0.8))        # the threshold slider: 22 means 0.5
        self.tracks = [Track(), Track()]
        self.visible_lanes = [None, None]

    def process(self, frame, debug=False):
        h, w = frame.shape[:2]
        found, mask = find_lanes(*self.model(frame), self.rows, self.center, self.prob)
        for track, new in zip(self.tracks, found):
            track.update(new, self.smooth)
        lanes = [t.lane for t in self.tracks]
        if all(lanes) and not valid_pair(*lanes, self.rows):
            weak = max((0, 1), key=lambda i: (self.tracks[i].miss, -lanes[i].conf))
            lanes[weak] = None
        self.visible_lanes = lanes
        pts = []
        for lane in lanes:
            if lane is None:
                pts.append(None)
                continue
            keep = self.rows >= lane.top
            pts.append(np.int32(np.column_stack([lane.xs[keep] * w, self.rows[keep] * h])))
        out = frame.copy()
        if (self.fill and all(lanes) and max(t.miss for t in self.tracks) <= 3
                and all(len(p) > 1 for p in pts)):
            y0 = max(p[0, 1] for p in pts)
            a, b = (p[p[:, 1] >= y0] for p in pts)
            layer = out.copy()
            cv2.fillPoly(layer, [np.vstack([a, b[::-1]])], (80, 200, 60))
            out = cv2.addWeighted(layer, 0.35, out, 0.65, 0)
        for p in pts:
            if p is not None and len(p) > 1:
                cv2.polylines(out, [p], False, (0, 106, 255), max(3, w // 160), cv2.LINE_AA)
        if debug:
            out[cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0] = (255, 255, 0)
        return out
