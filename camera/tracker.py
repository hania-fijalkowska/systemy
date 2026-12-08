"""Groups detections of the same bird in consecutive frames into one visit (a track).

Without it one bird sitting at the feeder for a minute would give hundreds of database rows.
A detection continues a track when its box overlaps the last box of the track (IoU) or when
its centre lies inside that box. A track ends when the bird has not been seen for `timeout`
seconds. Times are in seconds on any clock that only has to be consistent.
"""
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def centre_inside(point_box, box) -> bool:
    cx, cy = (point_box[0] + point_box[2]) / 2, (point_box[1] + point_box[3]) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


@dataclass
class Track:
    id: int
    box: tuple
    first_dt: datetime
    last_t: float
    detections: int = 1
    prob_sum: Optional[np.ndarray] = None       # sum of class probabilities of the classified photos
    classified: int = 0                         # photos already classified
    pending: int = 0                            # photos sent to the classifier, answer not back yet
    last_submitted_t: float = -1e9
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    best_crop: object = None                    # photo of the most certain detection
    best_confidence: float = -1.0
    best_box: tuple = field(default=None)

    def wants_classification(self, t: float, max_classifications: int, min_gap: float) -> bool:
        # one photo per visit at a time: the queue then holds at most one photo per bird in view
        return self.pending == 0 and self.classified < max_classifications and t - self.last_submitted_t >= min_gap

    def mark_submitted(self, t: float) -> None:
        with self.lock:
            self.pending += 1
            self.last_submitted_t = t

    def add_classification(self, probs: np.ndarray, t: float) -> None:
        """Called by the classifier (possibly from another thread) when an answer is ready."""
        with self.lock:
            self.prob_sum = probs.copy() if self.prob_sum is None else self.prob_sum + probs
            self.classified += 1
            self.pending = max(0, self.pending - 1)

    def mean_probs(self) -> Optional[np.ndarray]:
        with self.lock:
            return None if self.classified == 0 else self.prob_sum / self.classified

    def offer_photo(self, crop, detector_confidence: float, box) -> None:
        """Keep the photo of the detection the detector was most sure about."""
        if detector_confidence > self.best_confidence:
            self.best_crop, self.best_confidence, self.best_box = crop, detector_confidence, box


class Tracker:
    def __init__(self, iou_threshold: float = 0.3, timeout: float = 5.0):
        self.iou_threshold, self.timeout = iou_threshold, timeout
        self.tracks: list = []
        self._next_id = 1

    def update(self, boxes: list, t: float, dt: datetime) -> list:
        """Match the boxes of one frame to tracks. Returns [(track, box index), ...]."""
        pairs = []
        for i, box in enumerate(boxes):
            for track in self.tracks:
                score = iou(box, track.box)
                if score >= self.iou_threshold or centre_inside(box, track.box):
                    pairs.append((max(score, 1e-6), i, track))
        pairs.sort(key=lambda p: -p[0])
        used_boxes, used_tracks, result = set(), set(), []
        for _, i, track in pairs:
            if i in used_boxes or track.id in used_tracks:
                continue
            used_boxes.add(i)
            used_tracks.add(track.id)
            track.box, track.last_t = boxes[i], t
            track.detections += 1
            result.append((track, i))
        for i, box in enumerate(boxes):
            if i not in used_boxes:
                track = Track(id=self._next_id, box=box, first_dt=dt, last_t=t)
                self._next_id += 1
                self.tracks.append(track)
                result.append((track, i))
        return result

    def pop_finished(self, t: float, everything: bool = False) -> list:
        """Tracks whose bird has not been seen for `timeout` seconds (all of them at the end)."""
        done = [tr for tr in self.tracks if everything or t - tr.last_t > self.timeout]
        self.tracks = [tr for tr in self.tracks if tr not in done]
        return done
