"""YOLOP (ONNX) loading and inference."""
import os
from functools import lru_cache
import cv2
import numpy as np
import onnxruntime as ort
from download_model import ensure_weights

PATH = os.getenv("LANESIGHT_MODEL", os.path.join(os.path.dirname(__file__), "weights", "yolop-640-640.onnx"))
SIZE = 640
MEAN = np.float32([0.485, 0.456, 0.406])
STD = np.float32([0.229, 0.224, 0.225])

class YolopModel:
    def __init__(self, path=PATH):
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            ensure_weights(path)
        available = ort.get_available_providers()
        wanted = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(os.getenv("LANESIGHT_THREADS", "4")))
        self.session = ort.InferenceSession(path, sess_options=options, providers=wanted)
        self.input = self.session.get_inputs()[0].name

    def __call__(self, frame):
        """Return lane probability, road probability and vehicle boxes, without letterbox padding."""
        h, w = frame.shape[:2]
        k = SIZE / max(h, w)
        nw, nh = round(w * k), round(h * k)
        x, y = (SIZE - nw) // 2, (SIZE - nh) // 2
        canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
        canvas[y:y + nh, x:x + nw] = cv2.resize(frame, (nw, nh))
        blob = ((canvas[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        det, road, lane = self.session.run(["det_out", "drive_area_seg", "lane_line_seg"], {self.input: blob})
        crop = lambda m: m[0, 1, y:y + nh, x:x + nw]
        d = det[0][det[0][:, 4] * det[0][:, 5] > 0.35]        # filter in NumPy, not per row
        half = d[:, 2:4] / 2
        boxes = (np.hstack([d[:, :2] - half, d[:, :2] + half]) - [x, y, x, y]).tolist()
        return crop(lane), crop(road), boxes

@lru_cache(maxsize=1)
def get_model():
    return YolopModel()
