"""Turn model masks into at most two validated ego-lane boundaries."""
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class Lane:
    xs: np.ndarray   # x / width on the detector's fixed row grid
    top: float       # highest observed point, y / height
    conf: float

def clean_masks(lane, road, boxes, thr):
    h, w = lane.shape
    road = (road > 0.5).astype(np.uint8)
    k = max(3, w // 25) | 1
    near_road = cv2.dilate(road, np.ones((k, k), np.uint8))   # edge lines sit just off the road mask
    mask = (lane > thr).astype(np.uint8) & near_road
    for x1, y1, x2, y2 in boxes:                              # nothing on a vehicle is paint
        if x2 - x1 < 0.6 * w:                                 # ignore own-bonnet style giant boxes
            mask[max(int(y1), 0):max(int(y2), 0), max(int(x1), 0):max(int(x2), 0)] = 0
    return mask, road

def link(mask, top, bottom):
    """Chain segment centres bottom-up, predicting each chain's direction."""
    h, w = mask.shape
    chains = []
    for y in range(bottom, top - 1, -3):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], mask[y], [0])).astype(np.int8)))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a > 0.09 * w:                              # stop lines, crossings, barriers
                continue
            x = (a + b - 1) / 2
            best, best_d = None, 1e9
            for c in chains:
                lx, ly = c[-1]
                gap = ly - y
                if not 0 < gap <= 0.3 * (bottom - top):
                    continue
                px, py = c[max(0, len(c) - 8)]
                slope = (lx - px) / (py - ly) if py > ly else 0
                d = abs(lx + slope * gap - x)
                limit = 0.012 * w + gap * (0.35 if len(c) > 3 else 1.8)
                if d < limit and d < best_d:
                    best, best_d = c, d
            if best is None:
                chains.append([(x, y)])
            else:
                best.append((x, y))
    return chains

def find_lanes(lane, road, boxes, rows, center=0.5, thr=0.5):
    """rows: increasing y/height values from road start to road end."""
    h, w = lane.shape
    mask, road = clean_masks(lane, road, boxes, thr)
    top, bottom = int(rows[0] * h), min(int(rows[-1] * h), h - 1)
    road_rows = np.flatnonzero(road[:bottom + 1].mean(axis=1) > 0.02)
    if len(road_rows) < 0.08 * h:
        return [None, None], mask
    top = max(top, int(road_rows[0]))                         # never reach into the sky
    height = max(bottom - top, 1)
    sides = [[], []]
    for chain in link(mask, top, bottom):
        pts = np.array(chain)
        if len(pts) < 6 or np.ptp(pts[:, 1]) < 0.2 * height:
            continue
        x, y = pts[:, 0], pts[:, 1]
        deg = 2 if np.ptp(y) > 0.45 * height else 1
        poly = np.polyfit(y, x, deg)
        good = np.abs(np.polyval(poly, y) - x) < 0.015 * w
        if good.sum() < 6 or good.mean() < 0.7:
            continue
        x, y = x[good], y[good]
        poly = np.polyfit(y, x, deg)
        # straight-line extrapolation below the paint, so a curve cannot whip sideways
        slope = np.polyfit(y[:12], x[:12], 1)[0]
        ry = rows * h
        xs = np.where(ry > y[0], np.polyval(poly, y[0]) + slope * (ry - y[0]), np.polyval(poly, ry))
        offset = xs[-1] / w - center
        if abs(offset) > 0.75:
            continue
        prob = lane[y.astype(int), x.astype(int)].mean()
        conf = float(prob * min(1, np.ptp(y) / (0.45 * height)) * good.mean())
        sides[int(offset > 0)].append((abs(offset), -conf, Lane(xs / w, float(y.min() / h), conf)))
    found = [min(s, key=lambda t: t[:2])[2] if s else None for s in sides]
    if all(found) and not valid_pair(*found, rows, road):
        found[int(found[0].conf >= found[1].conf)] = None
    return found, mask

def valid_pair(left, right, rows, road=None):
    seen = rows >= max(left.top, right.top)
    if seen.sum() < 2:
        return False
    width = right.xs - left.xs
    visible = width[seen]
    if visible.min() <= 0.01 or not 0.2 < width[-1] < 1.2 or visible[0] > 0.9 * visible[-1]:
        return False
    if road is None:
        return True
    h, w = road.shape
    mid = np.clip(((left.xs + right.xs) / 2 * w).astype(int), 0, w - 1)
    y = np.clip((rows * h).astype(int), 0, h - 1)
    return road[y[seen], mid[seen]].mean() > 0.6             # the lane itself must be road
