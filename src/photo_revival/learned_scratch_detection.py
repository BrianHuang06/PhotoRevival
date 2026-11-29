"""Local pretrained scratch segmentation with automatic overlapping tiles.

Reuses Microsoft Bringing-Old-Photos-Back-to-Life (MIT), including its local
UNet and checkpoint. This is an integration, not a newly trained model.
"""
from __future__ import annotations
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
from PIL import Image

from photo_revival.paths import THIRD_PARTY_DIR
from photo_revival.scratch_detection import ScratchDetection, ScratchDetector as RidgeDetector

MODEL_DIR = THIRD_PARTY_DIR / "Bringing-Old-Photos-Back-to-Life/Global"
CHECKPOINT = MODEL_DIR / "checkpoints/detection/FT_Epoch_latest.pt"
_LOCK = threading.RLock()


def _hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@lru_cache(maxsize=1)
def _load_model():
    import torch
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Local scratch detector weights missing: {CHECKPOINT}")
    directory = MODEL_DIR / "detection_models"
    if "detection_models" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "detection_models", directory / "__init__.py", submodule_search_locations=[str(directory)])
        package = importlib.util.module_from_spec(spec)
        sys.modules["detection_models"] = package
        spec.loader.exec_module(package)
    elif Path(sys.modules["detection_models"].__file__).resolve() != (directory / "__init__.py").resolve():
        raise RuntimeError("Conflicting detection_models package already loaded")
    from detection_models.networks import UNet
    model = UNet(in_channels=1, out_channels=1, depth=4, conv_num=2, wf=6,
                 padding=True, batch_norm=True, up_mode="upsample", with_tanh=False,
                 sync_bn=False, antialiasing=True)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval().requires_grad_(False)
    provenance = {"weights_sha256": _hash(CHECKPOINT),
                  "network_sha256": _hash(directory / "networks.py"),
                  "weights_path": str(CHECKPOINT),
                  "model_source": "Microsoft/Bringing-Old-Photos-Back-to-Life (MIT)"}
    return model, provenance


class LearnedScratchDetector:
    """Image-only segmentation; CPU float32, one tile at a time, no downloads.

    Scores are sigmoid model outputs, not calibrated damage probabilities.
    Tile locations depend only on image dimensions, never annotations/ROIs.
    """
    VERSION = "local-unet-overlap-v1"

    def __init__(self, sensitivity=0.5, max_side=1600):
        validated = RidgeDetector(sensitivity, max_side)
        self.sensitivity = validated.sensitivity
        self.max_side = validated.max_side

    def detect(self, image):
        return self.detect_with_details(image).mask

    @staticmethod
    def _predict(model, gray):
        import torch
        import torch.nn.functional as F
        h, w = gray.shape
        scale = min(256 / min(h, w), 512 / max(h, w))
        height = max(32, round(h*scale/16)*16)
        width = max(32, round(w*scale/16)*16)
        # Match upstream RGB->PIL grayscale, [-1, 1], bilinear network input.
        tensor = torch.from_numpy(gray.copy()).float()[None, None] / 127.5 - 1
        tensor = F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)
        with torch.inference_mode():
            probability = torch.sigmoid(model(tensor))
        if not torch.isfinite(probability).all():
            raise RuntimeError("Scratch detector produced non-finite values")
        return cv2.resize(probability[0, 0].numpy(), (w, h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _positions(length, tile=512, stride=384):
        if length <= tile:
            return [0]
        return sorted(set([*range(0, length-tile+1, stride), length-tile]))

    def detect_with_details(self, image):
        started = time.perf_counter()
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.ndim not in (2, 3) or 0 in image.shape:
            raise ValueError("image must be a nonempty uint8 grayscale, RGB or RGBA array")
        if image.ndim == 3 and image.shape[2] not in (3, 4):
            raise ValueError("image must have 3 RGB or 4 RGBA channels")
        gray = np.asarray(Image.fromarray(image[..., :3] if image.ndim == 3 else image).convert("L"))
        original_h, original_w = gray.shape
        scale = min(1., self.max_side / max(gray.shape))
        if scale < 1:
            gray = cv2.resize(gray, (max(1, round(original_w*scale)), max(1, round(original_h*scale))), interpolation=cv2.INTER_AREA)
        h, w = gray.shape
        tiles = []
        with _LOCK:
            model, provenance = _load_model()
            probability = self._predict(model, gray)
            if max(h, w) > 768:
                accumulated, weights = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
                for y in self._positions(h):
                    for x in self._positions(w):
                        crop = gray[y:y+512, x:x+512]
                        tile_prob = self._predict(model, crop)
                        ch, cw = crop.shape
                        window = np.maximum(np.outer(np.hanning(ch), np.hanning(cw)), .05).astype(np.float32)
                        accumulated[y:y+ch, x:x+cw] += tile_prob*window
                        weights[y:y+ch, x:x+cw] += window
                        tiles.append([x, y, x+cw, y+ch])
                # Retain coarse context and fine detections from uniform tiles.
                probability = np.maximum(probability, accumulated / np.maximum(weights, 1e-6))
        if scale < 1:
            probability = cv2.resize(probability, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
        threshold = .7 - .6*self.sensitivity  # upstream default 0.4 at sensitivity 0.5
        mask = (probability >= threshold).astype(np.uint8)*255
        n, _, _, _ = cv2.connectedComponentsWithStats(mask, 8)
        return ScratchDetection(mask, probability, {
            "algorithm": self.VERSION, "mask_origin": "automatic_algorithm", "uses_annotations": False,
            "score_is_probability": False, "score_type": "uncalibrated_sigmoid",
            "device": "cpu", "sensitivity": self.sensitivity, "max_side": self.max_side,
            "threshold": threshold, "original_size": [original_w, original_h], "working_size": [w, h],
            "tiles": tiles, "network_calls": 1+len(tiles), "components": n-1,
            "coverage": float(np.count_nonzero(mask)/mask.size), "seconds": time.perf_counter()-started,
            "warnings": ["Pretrained model, not newly trained on MarkedImages; real-photo accuracy is not established.",
                         "Hair, writing, folds or picture borders can be false positives; missing content can be missed."],
            **provenance,
        })
