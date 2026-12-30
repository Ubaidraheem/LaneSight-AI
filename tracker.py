"""Confidence-gated temporal tracking of the two boundaries."""
import numpy as np
from postprocess import Lane

START, KEEP, GATE, MAX_MISS = 0.45, 0.25, 0.06, 8

class Track:
    def __init__(self):
        self.lane, self.miss = None, 0
        self.pending, self.count = None, 0

    def update(self, new, smooth):
        old = self.lane
        if new is not None and new.conf < (KEEP if old else START):
            new = None
        if new is not None and old is None:
            self.lane, self.miss, self.count = new, 0, 0
            return
        if new is not None:
            diff = float(np.mean(np.abs(new.xs - old.xs)[len(new.xs) // 3:]))
            if diff <= GATE:
                a = smooth * (1 - 0.6 * diff / GATE)           # follow real movement faster
                self.lane = Lane(a * old.xs + (1 - a) * new.xs,
                                 a * old.top + (1 - a) * new.top,
                                 a * old.conf + (1 - a) * new.conf)
                self.miss = self.count = 0
                return
            # a jump is accepted only once it repeats, e.g. after a lane change
            same = self.pending is not None and np.mean(np.abs(new.xs - self.pending.xs)) < GATE
            self.count = self.count + 1 if same else 1
            self.pending = new
            if self.count >= 4 and new.conf >= START:
                self.lane, self.miss, self.count = new, 0, 0
                return
        else:
            self.count = 0
        if old is not None:
            self.miss += 1
            if self.miss > MAX_MISS:
                self.lane = None
