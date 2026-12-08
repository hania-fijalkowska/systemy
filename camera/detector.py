"""Finds birds in a camera frame (a pretrained YOLO detector, COCO class "bird").

The species classifier needs a photo with one bird in it, while a camera frame is mostly
background. The detector cuts the birds out. It only says "a bird is here"; the species is
decided later by the classifier.
"""
from dataclasses import dataclass

COCO_BIRD = 14


@dataclass
class Detection:
    box: tuple          # (x1, y1, x2, y2) in pixels
    confidence: float   # how sure the detector is that this is a bird


class YoloBirdDetector:
    def __init__(self, weights: str = "yolov8s.pt", confidence: float = 0.35, image_size: int = 1280,
                 device=None):
        from ultralytics import YOLO       # imported here so the rest of the code works without it
        self.model = YOLO(weights)
        self.confidence, self.image_size, self.device = confidence, image_size, device

    def __call__(self, frame_bgr) -> list:
        result = self.model.predict(frame_bgr, classes=[COCO_BIRD], conf=self.confidence,
                                    imgsz=self.image_size, device=self.device, verbose=False)[0]
        detections = []
        for box, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = (int(v) for v in box)
            detections.append(Detection((x1, y1, x2, y2), float(score)))
        return detections
