"""Live bird species monitor: camera -> bird detector -> species classifier -> database.

Usage (camera stream; the address contains the camera password, so keep it in a variable and
never write it into a file that goes to Git):
    set TAPO_RTSP_URL=rtsp://USER:PASSWORD@CAMERA_IP:554/stream1
    python monitor.py --run-dir ../finetuning/runs/bioclip2/bioclip2_336_lr5e-6 --show

Usage (a recorded video instead of the camera, e.g. for a repeatable test):
    python monitor.py --source video.mp4 --run-dir ../finetuning/runs/bioclip2/bioclip2_336_lr5e-6

How it works: the newest frame goes to the detector as often as the computer can manage (at most
every --interval seconds). Detections in consecutive frames are joined into one visit (tracker.py).
The species is decided by the classifier, which runs in a BACKGROUND THREAD: a slow classifier
(about a second per photo on a CPU) never blocks the detector, so a bird that stays for only a
second or two is still followed in many frames. Each visit is classified on up to
--max-classifications photos and the probabilities are averaged. When the bird has been gone for
--timeout seconds and its photos are classified, one row (species, date and time, photo) is
written to the database.

Needs: pip install opencv-python ultralytics (and the packages of train_classifier.py)
Output: observations/observations.db (table observations) and observations/images/<date>/*.jpg
Stop with Ctrl+C (visits still open are saved) or, with --show, with the key q in the window.
"""
import argparse
import csv
import itertools
import os
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from database import ObservationDatabase
from source import open_source
from tracker import Tracker


@dataclass
class Options:
    interval: float = 0.2               # shortest time in seconds between two frames sent to the detector
    timeout: float = 5.0                # seconds without the bird before a visit ends
    min_detections: int = 2             # visits seen in fewer frames are ignored (false alarms)
    min_confidence: float = 0.0         # visits whose species probability is lower are not saved
    max_classifications: int = 5        # photos classified per visit
    classify_gap: float = 0.3           # at least this many seconds between two photos of one visit
    margin: float = 0.15                # context around the detector box, as a fraction of the box
    iou_threshold: float = 0.3
    background: bool = False            # classify in a background thread (the command line turns it on)
    show: bool = False
    box_seconds: float = 1.0            # preview: how long a box stays after the bird has left
    names_file: Optional[str] = None    # CSV latin,display_name: names shown in the preview


class ClassificationWorker:
    """Runs the classifier in a background thread, so the detection loop never waits for it."""

    def __init__(self, classifier, log=print, max_queue: int = 8, on_result=None):
        self.classifier, self.log, self.on_result = classifier, log, on_result
        self.names = classifier.class_names
        self.queue = queue.PriorityQueue()   # first photos of visits go before additional photos
        self.max_queue = max_queue
        self.counter = itertools.count()     # keeps the order of equal priorities
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, track, crop, t: float) -> bool:
        """Queue a photo. The first photo of a visit is always accepted and is classified before any
        additional photos; an additional photo is skipped when the classifier is too far behind."""
        priority = 0 if track.classified == 0 else 1
        if priority == 1 and self.queue.qsize() >= self.max_queue:
            return False
        track.mark_submitted(t)
        self.queue.put((priority, next(self.counter), track, crop, t))
        return True

    def _loop(self) -> None:
        while True:
            _, _, track, crop, t = self.queue.get()
            if track is None:
                return
            started = time.monotonic()
            try:
                probs = self.classifier.predict(crop)
            except Exception as error:                      # one bad photo must not stop the thread
                self.log(f"  classifier error: {error}")
                probs = None
            if probs is None:
                with track.lock:
                    track.pending = max(0, track.pending - 1)
            else:
                track.add_classification(probs, t)
                log_classification(track, self.names, datetime.now(), self.log, time.monotonic() - started)
                if self.on_result is not None:
                    self.on_result(track)

    def close(self) -> None:
        """Wait until all queued photos are classified."""
        self.queue.put((99, next(self.counter), None, None, 0))      # after every queued photo
        self.thread.join()


def crop_with_margin(frame, box, margin: float):
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    h, w = frame.shape[:2]
    return frame[max(0, y1 - my):min(h, y2 + my), max(0, x1 - mx):min(w, x2 + mx)].copy()


def describe(track, class_names, top: int = 5) -> str:
    probs = track.mean_probs()
    order = np.argsort(-probs)[:top]
    return "; ".join(f"{class_names[i]} {probs[i]:.2f}" for i in order)


def log_classification(track, class_names, moment, log, seconds=None) -> None:
    probs = track.mean_probs()
    took = "" if seconds is None else f", {seconds:.1f} s"
    log(f"[{moment:%H:%M:%S}] bird #{track.id}: {class_names[int(np.argmax(probs))]} "
        f"({probs.max():.0%}, photo {track.classified}{took})")


def save_visit(track, class_names, database, options, log) -> Optional[int]:
    if track.detections < options.min_detections:
        log(f"  ignored a short detection ({track.detections} frame(s))")
        return None
    if track.classified == 0:
        log("  ignored a visit that could not be classified")
        return None
    probs = track.mean_probs()
    best = int(np.argmax(probs))
    if probs[best] < options.min_confidence:
        log(f"  ignored a visit: {class_names[best]} only {probs[best]:.0%} (below {options.min_confidence:.0%})")
        return None
    row_id = database.add(class_names[best], probs[best], describe(track, class_names),
                          track.first_dt, track.best_crop, track.detections)
    log(f"SAVED #{row_id}: {class_names[best]} ({probs[best]:.0%}) at "
        f"{track.first_dt:%Y-%m-%d %H:%M:%S}, seen in {track.detections} frames")
    return row_id


FONT_FILES = ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/Library/Fonts/Arial Bold.ttf"]
_fonts = {}
_FOLD = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")


def get_font(size: int):
    """A TrueType font (OpenCV's own fonts cannot draw Polish letters); None when none is found."""
    if size not in _fonts:
        _fonts[size] = None
        for path in FONT_FILES:
            try:
                _fonts[size] = ImageFont.truetype(path, size)
                break
            except OSError:
                continue
    return _fonts[size]


def put_text(image, text: str, x: int, y: int, size: int, color, background=None) -> int:
    """Writes `text` with its top-left corner at (x, y); returns the text height."""
    font = get_font(size)
    if font is None:                                        # no font file: ASCII only
        text = text.translate(_FOLD)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size / 32, 2)
        if background is not None:
            cv2.rectangle(image, (x, y), (x + w + 12, y + h + 12), background, -1)
        cv2.putText(image, text, (x + 6, y + h + 3), cv2.FONT_HERSHEY_SIMPLEX, size / 32, color, 2)
        return h + 12
    left, top, right, bottom = font.getbbox(text)
    w, h = right + 12, bottom + 8
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).text((6, 2), text, font=font, fill=255)
    alpha = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(image.shape[1], x + w), min(image.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return h
    alpha = alpha[y0 - y:y1 - y, x0 - x:x1 - x]
    region = image[y0:y1, x0:x1].astype(np.float32)
    if background is not None:
        region[:] = background
    image[y0:y1, x0:x1] = (region * (1 - alpha) + np.array(color, dtype=np.float32) * alpha).astype(np.uint8)
    return h


def load_display_names(path, class_names):
    """Names shown in the preview. `path` is a CSV with a header and the columns latin_name and
    polish_name (the species file of the dataset; search_name and col_name are used as alternative
    spellings), or a headerless two-column CSV (model name, name to show). Species missing from
    the file keep their own name."""
    shown = {name: name for name in class_names}
    if path:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        if rows and "latin_name" in rows[0] and "polish_name" in rows[0]:
            header = rows[0]
            keys = [header.index(c) for c in ("latin_name", "search_name", "col_name") if c in header]
            display_col = header.index("polish_name")
            pairs = [(row[k].strip(), row[display_col].strip()) for row in rows[1:]
                     if len(row) > display_col for k in keys if k < len(row)]
        else:
            pairs = [(row[0].strip(), row[1].strip()) for row in rows if len(row) >= 2]
        for latin, display in pairs:
            if latin in shown and display and shown[latin] == latin:
                shown[latin] = display[0].upper() + display[1:]
    return [shown[name] for name in class_names]


def draw(frame, tracker, display, t: float, max_age: float = 1.0):
    """One box and one label ("Name 91%") per bird seen in the last `max_age` seconds (a visit stays
    open longer, but the box would then show where the bird WAS). The label is "..." until the first
    result is ready."""
    image = frame.copy()
    for track in tracker.tracks:
        if t - track.last_t > max_age:
            continue
        x1, y1, x2, y2 = track.box
        probs = track.mean_probs()
        label = "..." if probs is None else f"{display[int(np.argmax(probs))]} {probs.max():.0%}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 0), 3)
        put_text(image, label, x1, max(0, y1 - 62), 54, (0, 0, 0), background=(0, 200, 0))
    width = 1280
    if image.shape[1] > width:
        image = cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])))
    return image


def run(frames, detector, classifier, database, options: Options = Options(), log=print) -> None:
    """Main loop. `frames` yields (frame, t, moment); detector and classifier are callables."""
    tracker = Tracker(options.iou_threshold, options.timeout)
    names = classifier.class_names
    display = load_display_names(options.names_file, names)
    if options.names_file:
        found = sum(1 for latin, shown in zip(names, display) if latin != shown)
        log(f"Display names: {found} of {len(names)} species found in {options.names_file}")
    worker = ClassificationWorker(classifier, log) if options.background else None
    closing = []                         # finished visits that wait for their last classifications
    last_processed, t = -1e9, 0.0
    speed, last_report = None, time.monotonic()      # average time of one detector call
    try:
        for frame, t, moment in frames:
            if t - last_processed < options.interval - 1e-6:
                continue
            last_processed = t
            started = time.monotonic()
            detections = detector(frame)
            spent = time.monotonic() - started
            speed = spent if speed is None else 0.9 * speed + 0.1 * spent
            if time.monotonic() - last_report > 30:
                last_report = time.monotonic()
                log(f"  detector: {speed:.2f} s per frame ({1 / speed:.1f} frames/s)")
            for track, i in tracker.update([d.box for d in detections], t, moment):
                crop = crop_with_margin(frame, detections[i].box, options.margin)
                track.offer_photo(crop, detections[i].confidence, detections[i].box)
                # a bird seen in a single frame is a false alarm or too short to be saved: do not spend
                # classifier time on it
                if track.detections >= options.min_detections and \
                        track.wants_classification(t, options.max_classifications, options.classify_gap):
                    # the first photo is sent at once; later ones are the best photo seen so far
                    photo = crop if track.classified == 0 or track.best_crop is None else track.best_crop
                    if worker is not None:
                        worker.submit(track, photo, t)
                    else:
                        track.mark_submitted(t)
                        track.add_classification(classifier.predict(photo), t)
                        log_classification(track, names, moment, log)
            closing.extend(tracker.pop_finished(t))
            for track in [tr for tr in closing if tr.pending == 0]:
                closing.remove(track)
                save_visit(track, names, database, options, log)
            if options.show:
                cv2.imshow("bird monitor (q = quit)", draw(frame, tracker, display, t, options.box_seconds))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        log("Stopping...")
    finally:
        if worker is not None:
            worker.close()
        closing.extend(tracker.pop_finished(t, everything=True))
        for track in closing:
            save_visit(track, names, database, options, log)
        if options.show:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=os.environ.get("TAPO_RTSP_URL"),
                        help="RTSP address of the camera, a video file, or a camera number "
                             "(default: the variable TAPO_RTSP_URL)")
    parser.add_argument("--run-dir", required=True, help="fine-tuned model: folder with best.pt and config.json")
    parser.add_argument("--database", default="observations/observations.db")
    parser.add_argument("--species-list", default=None,
                        help="text file with one species name per line: the classifier chooses only among them")
    parser.add_argument("--detector-weights", default="yolov8s.pt",
                        help="yolov8n.pt is faster and a little less accurate")
    parser.add_argument("--detector-confidence", type=float, default=0.35)
    parser.add_argument("--detector-size", type=int, default=640,
                        help="input size of the detector in pixels (larger finds smaller birds but is slower)")
    parser.add_argument("--names-file", default=None,
                        help="species CSV with the columns latin_name and polish_name: the preview shows the "
                             "Polish names; the database always keeps the model's name")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda when available)")
    parser.add_argument("--show", action="store_true", help="show the video with boxes and species")
    parser.add_argument("--box-seconds", type=float, default=1.0,
                        help="preview only: how long a box with the name stays after the bird has left")
    parser.add_argument("--no-background", action="store_true",
                        help="classify in the main loop instead of a background thread (slower)")
    defaults = Options()
    parser.add_argument("--interval", type=float, default=defaults.interval)
    parser.add_argument("--timeout", type=float, default=defaults.timeout)
    parser.add_argument("--min-detections", type=int, default=defaults.min_detections)
    parser.add_argument("--max-classifications", type=int, default=defaults.max_classifications)
    parser.add_argument("--min-confidence", type=float, default=defaults.min_confidence,
                        help="do not save visits whose species probability is lower (0-1)")
    args = parser.parse_args()
    if not args.source:
        parser.error("give --source or set the variable TAPO_RTSP_URL")

    from classifier import BirdClassifier
    from detector import YoloBirdDetector
    species = None
    if args.species_list:
        with open(args.species_list, encoding="utf-8") as f:
            species = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    classifier = BirdClassifier(args.run_dir, args.device, species)
    detector = YoloBirdDetector(args.detector_weights, args.detector_confidence, args.detector_size, args.device)
    database = ObservationDatabase(args.database)
    options = Options(interval=args.interval, timeout=args.timeout, min_detections=args.min_detections,
                      min_confidence=args.min_confidence, max_classifications=args.max_classifications,
                      background=not args.no_background, show=args.show, box_seconds=args.box_seconds,
                      names_file=args.names_file)
    source = open_source(args.source)
    print("Monitoring started. Ctrl+C to stop.", flush=True)
    try:
        run(source, detector, classifier, database, options)
    finally:
        source.close()
        database.close()


if __name__ == "__main__":
    main()
