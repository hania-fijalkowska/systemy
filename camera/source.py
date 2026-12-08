"""Frame sources: a live camera stream (RTSP) or a video file.

Every source yields (frame, t, moment): the BGR image, a time in seconds and the date and time
of the frame. For a camera, t is the clock time of the computer and `moment` is "now". For a
video file, t is the position in the video and `moment` is the start of the run plus that
position, so a test run gives the same result however fast the computer is.
"""
import os
import threading
import time
from datetime import datetime, timedelta

import cv2

# RTSP over TCP is slower to start but does not drop packets (no green, broken frames)
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")


class LiveStream:
    """Reads the camera in a background thread and always hands out the newest frame.

    If the classifier is slower than the camera, old frames are dropped instead of piling up,
    so the system never falls behind the real time. The stream reconnects after a failure.
    """

    def __init__(self, source, reconnect_delay: float = 5.0):
        self.source = int(source) if str(source).isdigit() else source      # "0" = a USB webcam
        self.reconnect_delay = reconnect_delay
        self._frame, self._counter, self._time = None, 0, 0.0
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        while self._running:
            capture = cv2.VideoCapture(self.source)
            if not capture.isOpened():
                print(f"Cannot open the stream, retrying in {self.reconnect_delay:.0f} s", flush=True)
                time.sleep(self.reconnect_delay)
                continue
            print("Stream connected", flush=True)
            while self._running:
                ok, frame = capture.read()
                if not ok:
                    print("Stream lost, reconnecting", flush=True)
                    break
                with self._lock:
                    self._frame, self._time = frame, time.monotonic()
                    self._counter += 1
            capture.release()
            time.sleep(self.reconnect_delay)

    def __iter__(self):
        last = 0
        while self._running:
            with self._lock:
                fresh = self._counter != last
                frame, stamp, last = self._frame, self._time, self._counter
            if fresh:
                yield frame, stamp, datetime.now()
            else:
                time.sleep(0.01)

    def close(self) -> None:
        self._running = False


class FileSource:
    def __init__(self, path: str):
        self.capture = cv2.VideoCapture(path)
        if not self.capture.isOpened():
            raise SystemExit(f"Cannot open the video file: {path}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 25.0

    def __iter__(self):
        start, index = datetime.now(), 0
        while True:
            ok, frame = self.capture.read()
            if not ok:
                return
            t = index / self.fps
            yield frame, t, start + timedelta(seconds=t)
            index += 1

    def close(self) -> None:
        self.capture.release()


def open_source(source: str):
    """rtsp://... or http://... or a camera number -> LiveStream, anything else -> a video file."""
    if str(source).isdigit() or str(source).lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return LiveStream(source)
    return FileSource(source)
