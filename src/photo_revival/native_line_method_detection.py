"""Opt-in research scratch detection with native512 overlapping image tiles."""
from __future__ import annotations
from functools import lru_cache
import json
from pathlib import Path
import threading

import numpy as np
import torch

from photo_revival import line_method_models as models
from photo_revival.scratch_detection import ScratchDetection

_LOCK = threading.RLock()


@lru_cache(maxsize=2)
def _load(config_path, device):
    path = Path(config_path)
    config = json.loads(path.read_text(encoding="utf-8"))
    assert config["schema"] == "native512_line_research_detector_v1"
    assert models.sha(models.__file__) == config["model_implementation_sha256"]
    assert models.sha(config["checkpoint"]) == config["checkpoint_sha256"]
    assert models.sha(config["protocol"]) == config["protocol_sha256"]
    checkpoint = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    assert checkpoint["arm"] == config["arm"] and checkpoint["protocol_sha256"] == config["protocol_sha256"]
    model = models.build(config["arm"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).float().eval().requires_grad_(False), config


class NativeLineMethodDetector:
    """Original pixels -> automatic tiles -> mask; no labels or resizing."""

    def __init__(self, config_path, device="cpu"):
        self.config_path = str(Path(config_path).resolve())
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        self.device = device

    @staticmethod
    def positions(length):
        if length <= 512:
            return [0]
        return sorted({*range(0, length - 512 + 1, 384), length - 512})

    def detect(self, image):
        return self.detect_with_details(image).mask

    def detect_with_details(self, image):
        array = np.asarray(image)
        if array.dtype != np.uint8 or array.ndim not in (2, 3) or 0 in array.shape:
            raise ValueError("Expected nonempty uint8 grayscale, RGB or RGBA")
        if array.ndim == 2:
            array = np.repeat(array[:, :, None], 3, axis=2)
        elif array.shape[2] not in (3, 4):
            raise ValueError("Expected RGB or RGBA channels")
        array = array[:, :, :3]
        h, w = array.shape[:2]
        padded = np.pad(array, ((0, max(0, 512 - h)), (0, max(0, 512 - w)), (0, 0)),
                        mode="reflect" if min(h, w) > 1 else "edge")
        tiles = []
        with _LOCK, torch.inference_mode():
            model, config = _load(self.config_path, self.device)
            if padded.shape[:2] == (512, 512):
                response = model(models.tensor(padded, self.device)).sigmoid()[0, 0].cpu().numpy()[:h, :w]
                tiles = [[0, 0, min(w, 512), min(h, 512)]]
            else:
                ph, pw = padded.shape[:2]
                accumulation, weight = np.zeros((ph, pw), np.float32), np.zeros((ph, pw), np.float32)
                window = np.maximum(np.outer(np.hanning(512), np.hanning(512)), .05).astype(np.float32)
                for y in self.positions(ph):
                    for x in self.positions(pw):
                        crop = padded[y:y + 512, x:x + 512]
                        score = model(models.tensor(crop, self.device)).sigmoid()[0, 0].cpu().numpy()
                        accumulation[y:y + 512, x:x + 512] += score * window
                        weight[y:y + 512, x:x + 512] += window
                        tiles.append([x, y, min(x + 512, w), min(y + 512, h)])
                assert np.all(weight > 0)
                response = (accumulation / weight)[:h, :w]
        assert response.shape == (h, w) and np.isfinite(response).all()
        mask = (response >= config["threshold"]).astype(np.uint8) * 255
        return ScratchDetection(mask, response, {
            "algorithm": "native512-line-" + config["arm"], "mask_origin": "automatic_algorithm",
            "uses_annotations": False, "score_is_probability": False, "threshold": config["threshold"],
            "native_tile_size": 512, "tile_stride": 384, "tiles": tiles,
            "resize": False, "device": self.device, "research_only": True,
            "checkpoint_sha256": config["checkpoint_sha256"],
            "protocol_sha256": config["protocol_sha256"],
        })
