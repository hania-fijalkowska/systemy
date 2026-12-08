"""Tests of the monitor without a camera and without the neural networks.

A synthetic video shows a coloured rectangle ("bird") that appears twice; a stub detector finds
the rectangle and a stub classifier decides the species from its colour. This checks the tracker,
the database, the saved photos and the main loop. Run:  python test_pipeline.py
"""
import os
import tempfile
import time
import unittest
from datetime import datetime
from collections import namedtuple

import cv2
import numpy as np

from database import ObservationDatabase
from monitor import ClassificationWorker, Options, run
from source import FileSource
from tracker import Track, iou

Detection = namedtuple("Detection", "box confidence")
FPS, SIZE = 10, (640, 480)


def make_video(path, visits, flicker_times=(), seconds=26):
    """visits: [(start, end, colour BGR, (x, y))]; a flicker is a bird visible in a single frame."""
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
    for index in range(seconds * FPS):
        t = index / FPS
        frame = np.full((SIZE[1], SIZE[0], 3), 90, dtype=np.uint8)
        for start, end, colour, (x, y) in visits:
            if start <= t < end:
                dx = int(10 * np.sin(t * 3))                    # the bird moves a little
                frame[y:y + 60, x + dx:x + dx + 80] = colour
        if any(abs(t - f) < 0.5 / FPS for f in flicker_times):
            frame[400:440, 500:560] = (0, 0, 255)
        writer.write(frame)
    writer.release()


class StubDetector:
    def __call__(self, frame):
        red = (frame[:, :, 2] > 200) & (frame[:, :, 1] < 80)
        ys, xs = np.nonzero(red)
        if len(xs) < 200:
            return []
        return [Detection((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), 0.9)]


class StubClassifier:
    class_names = ["Parus major", "Erithacus rubecula", "Passer domesticus"]

    def predict(self, crop):
        centre = crop[crop.shape[0] // 2, crop.shape[1] // 2]
        species = 1 if centre[0] > 100 else 0                   # blue channel: purple bird = robin
        probs = np.array([0.1, 0.1, 0.1])
        probs[species] = 0.8
        return probs


class PipelineTest(unittest.TestCase):
    def run_pipeline(self, visits, flicker=()):
        folder = tempfile.mkdtemp()
        video = os.path.join(folder, "test.avi")
        make_video(video, visits, flicker)
        database = ObservationDatabase(os.path.join(folder, "obs", "observations.db"))
        run(FileSource(video), StubDetector(), StubClassifier(), database, Options(), log=lambda *_: None)
        rows = database.rows()
        database.close()
        return folder, rows

    def test_two_visits_two_rows(self):
        visits = [(2, 7, (0, 0, 255), (100, 100)), (16, 22, (200, 0, 255), (300, 200))]
        folder, rows = self.run_pipeline(visits)
        self.assertEqual(len(rows), 2)
        self.assertEqual([r[1] for r in rows], ["Parus major", "Erithacus rubecula"])
        self.assertAlmostEqual(rows[0][2], 0.8, places=2)               # mean of equal classifications
        for row in rows:
            self.assertGreaterEqual(row[5], 2)                           # frames with the bird
            photo = cv2.imread(os.path.join(folder, "obs", row[4]))
            self.assertIsNotNone(photo)
            self.assertGreater(photo.shape[0], 50)
        self.assertTrue(rows[0][3] < rows[1][3])                         # ISO times sort correctly

    def test_single_frame_visit_can_be_allowed(self):
        folder = tempfile.mkdtemp()
        video = os.path.join(folder, "test.avi")
        make_video(video, [], flicker_times=(5.0,))
        database = ObservationDatabase(os.path.join(folder, "obs", "observations.db"))
        run(FileSource(video), StubDetector(), StubClassifier(), database,
            Options(min_detections=1), log=lambda *_: None)
        self.assertEqual(len(database.rows()), 1)
        database.close()

    def test_low_confidence_visit_is_not_saved(self):
        folder = tempfile.mkdtemp()
        video = os.path.join(folder, "test.avi")
        make_video(video, [(2, 7, (0, 0, 255), (100, 100))])
        database = ObservationDatabase(os.path.join(folder, "obs", "observations.db"))
        run(FileSource(video), StubDetector(), StubClassifier(), database,
            Options(min_confidence=0.9), log=lambda *_: None)      # the stub is 80% sure
        self.assertEqual(database.rows(), [])
        database.close()

    def test_background_classification_gives_the_same_rows(self):
        visits = [(2, 7, (0, 0, 255), (100, 100)), (16, 22, (200, 0, 255), (300, 200))]
        folder = tempfile.mkdtemp()
        video = os.path.join(folder, "test.avi")
        make_video(video, visits)
        database = ObservationDatabase(os.path.join(folder, "obs", "observations.db"))
        run(FileSource(video), StubDetector(), StubClassifier(), database,
            Options(background=True), log=lambda *_: None)
        rows = database.rows()
        database.close()
        self.assertEqual([r[1] for r in rows], ["Parus major", "Erithacus rubecula"])

    def test_flicker_is_ignored(self):
        folder, rows = self.run_pipeline([(2, 7, (0, 0, 255), (100, 100))], flicker=(12.0,))
        self.assertEqual(len(rows), 1)

    def test_bird_still_visible_at_the_end_is_saved(self):
        folder, rows = self.run_pipeline([(20, 26, (0, 0, 255), (100, 100))])
        self.assertEqual(len(rows), 1)

    def test_empty_video_gives_no_rows(self):
        folder, rows = self.run_pipeline([])
        self.assertEqual(rows, [])

    def test_iou(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)

    def test_first_photos_are_classified_before_additional_photos(self):
        order = []

        class Slow:
            class_names = ["a", "b"]

            def predict(self, crop):
                time.sleep(0.05)
                order.append(int(crop[0, 0, 0]))
                return np.array([0.9, 0.1])

        def track(track_id, classified):
            result = Track(id=track_id, box=(0, 0, 1, 1), first_dt=datetime.now(), last_t=0.0)
            result.classified = classified
            return result

        worker = ClassificationWorker(Slow(), log=lambda message: None)
        photo = lambda value: np.full((2, 2, 3), value, np.uint8)
        worker.submit(track(1, 0), photo(1), 0.0)           # the classifier starts on this one
        time.sleep(0.02)
        worker.submit(track(2, 1), photo(2), 0.0)           # additional photos of known visits
        worker.submit(track(3, 1), photo(3), 0.0)
        worker.submit(track(4, 0), photo(4), 0.0)           # a new bird waits only for the running photo
        worker.close()
        self.assertEqual(order, [1, 4, 2, 3])


if __name__ == "__main__":
    unittest.main()
