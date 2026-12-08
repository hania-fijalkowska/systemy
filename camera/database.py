"""SQLite storage of the observations (species, date and time, photo).

The database file keeps one row per bird visit. The photo is saved as a JPEG file next to the
database and the row stores its path relative to the database folder, so the whole folder can
be moved or copied without breaking the paths.
"""
import os
import sqlite3
import uuid
from datetime import datetime

import cv2

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    species     TEXT    NOT NULL,   -- species name (Latin), the most likely class of the visit
    confidence  REAL    NOT NULL,   -- mean probability of that class over the classified photos
    top5        TEXT,               -- the five most likely species with probabilities
    observed_at TEXT    NOT NULL,   -- local date and time when the bird was first seen (ISO 8601)
    image_path  TEXT    NOT NULL,   -- photo of the bird, relative to the database folder
    detections  INTEGER NOT NULL    -- number of frames in which the bird was detected
)
"""


class ObservationDatabase:
    def __init__(self, db_path: str = "observations/observations.db", image_dir: str = "images"):
        self.root = os.path.dirname(os.path.abspath(db_path))
        self.image_dir = image_dir                       # relative to the database folder
        os.makedirs(self.root, exist_ok=True)
        self.connection = sqlite3.connect(db_path)
        self.connection.execute(SCHEMA)
        self.connection.commit()

    def add(self, species: str, confidence: float, top5: str, observed_at: datetime,
            photo_bgr, detections: int) -> int:
        """Save the photo and the row; returns the id of the new observation."""
        folder = os.path.join(self.image_dir, observed_at.strftime("%Y-%m-%d"))
        name = f"{observed_at.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
        relative = os.path.join(folder, name)
        os.makedirs(os.path.join(self.root, folder), exist_ok=True)
        ok, encoded = cv2.imencode(".jpg", photo_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError("could not encode the photo")
        with open(os.path.join(self.root, relative), "wb") as f:     # works with any path characters
            f.write(encoded.tobytes())
        cursor = self.connection.execute(
            "INSERT INTO observations (species, confidence, top5, observed_at, image_path, detections) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (species, float(confidence), top5, observed_at.isoformat(timespec="seconds"),
             relative.replace("\\", "/"), int(detections)))
        self.connection.commit()
        return cursor.lastrowid

    def rows(self):
        return self.connection.execute(
            "SELECT id, species, confidence, observed_at, image_path, detections "
            "FROM observations ORDER BY id").fetchall()

    def close(self) -> None:
        self.connection.close()
