"""Species classifier: loads a model fine-tuned by finetuning/train_classifier.py.

Needs the run folder with best.pt and config.json, e.g.
    finetuning/runs/bioclip2/bioclip2_336_lr5e-6
Works with every model family trained by that script (BioCLIP, BioCLIP 2, timm ViT).
"""
import json
import os
import sys

import numpy as np

FINETUNING_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "finetuning")


class BirdClassifier:
    def __init__(self, run_dir: str, device=None, species_list=None):
        import torch
        sys.path.insert(0, os.path.abspath(FINETUNING_DIR))
        import train_classifier as trainer          # the same model definition as in training

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
        checkpoint = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu")
        self.class_names = list(checkpoint["classes"])
        # pretrained=False: the weights come from best.pt, no download of the original model
        model, _ = trainer.build_model(config["model"], self.class_names, pretrained=False,
                                       template=config.get("template", trainer.DEFAULT_TEMPLATE),
                                       image_size=config.get("image_size"))
        model.load_state_dict(checkpoint["model"])
        self.model = model.to(self.device).eval()
        data = config["data_config"]
        self.size = int(data["input_size"][-1])
        self.mean = np.array(data["mean"], dtype=np.float32)
        self.std = np.array(data["std"], dtype=np.float32)
        self.mask = None
        if species_list:
            allowed = set(species_list)
            unknown = sorted(allowed - set(self.class_names))
            if unknown:
                raise SystemExit(f"Species not known to the model: {unknown}")
            self.mask = np.array([n in allowed for n in self.class_names])
        print(f"Classifier: {config['model']} at {self.size} px on {self.device}, "
              f"{len(self.class_names)} species" + (f" (restricted to {int(self.mask.sum())})" if self.mask is not None else ""),
              flush=True)

    def _prepare(self, crop_bgr):
        """Pad the crop to a square (no distortion), resize and normalise."""
        import cv2
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        side = max(h, w)
        canvas = np.empty((side, side, 3), dtype=np.uint8)
        canvas[:] = (self.mean * 255).astype(np.uint8)              # grey padding
        top, left = (side - h) // 2, (side - w) // 2
        canvas[top:top + h, left:left + w] = rgb
        resized = cv2.resize(canvas, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        array = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        return self.torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)

    def predict(self, crop_bgr) -> np.ndarray:
        """Probabilities of all species for one photo of a bird."""
        with self.torch.inference_mode():
            logits = self.model(self._prepare(crop_bgr).to(self.device)).float()[0].cpu().numpy()
        if self.mask is not None:
            logits = np.where(self.mask, logits, -np.inf)
        logits = logits - logits.max()
        probs = np.exp(logits)
        return probs / probs.sum()
