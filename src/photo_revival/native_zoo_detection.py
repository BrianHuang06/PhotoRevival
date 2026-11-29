"""Explicit research configs for the four native512 scratch segmentation methods."""
from __future__ import annotations
from functools import lru_cache
import json
from pathlib import Path
import threading
import numpy as np
import torch
from photo_revival import detector_zoo_models as models
from photo_revival.scratch_detection import ScratchDetection

_LOCK = threading.RLock()


@lru_cache(maxsize=2)
def _load(path, device):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    assert config["schema"] == "native512_detector_zoo_research_v1"
    assert models.sha(models.__file__) == config["model_implementation_sha256"]
    assert models.sha(models.lines.__file__) == config["line_models_sha256"]
    assert models.sha(config["checkpoint"]) == config["checkpoint_sha256"]
    assert models.sha(config["protocol"]) == config["protocol_sha256"]
    saved = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    assert saved["arm"] == config["arm"] and saved["protocol_sha256"] == config["protocol_sha256"]
    model = models.build(config["arm"], pretrained=False)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).float().eval().requires_grad_(False), config


class NativeZooScratchDetector:
    def __init__(self, config_path, device="cpu"):
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        self.path, self.device = str(Path(config_path).resolve()), device

    @staticmethod
    def positions(length):
        return [0] if length <= 512 else sorted({*range(0, length - 512 + 1, 384), length - 512})

    def detect(self, image):
        return self.detect_with_details(image).mask

    def detect_with_details(self, image):
        array = np.asarray(image)
        if array.dtype != np.uint8 or array.ndim not in (2, 3) or 0 in array.shape:
            raise ValueError("Expected nonempty uint8 image")
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=2)
        elif array.shape[2] not in (3, 4):
            raise ValueError("Expected RGB or RGBA")
        array = array[..., :3]
        h, w = array.shape[:2]
        padded = np.pad(array, ((0, max(0, 512 - h)), (0, max(0, 512 - w)), (0, 0)), mode="reflect" if min(h, w) > 1 else "edge")
        tiles = []
        with _LOCK, torch.inference_mode():
            model, config = _load(self.path, self.device)
            if padded.shape[:2] == (512, 512):
                score = model(models.tensor(padded, self.device)).sigmoid()[0, 0].cpu().numpy()[:h, :w]
                tiles = [[0, 0, w, h]]
            else:
                ph, pw = padded.shape[:2]
                total, weights = np.zeros((ph, pw), np.float32), np.zeros((ph, pw), np.float32)
                window = np.maximum(np.outer(np.hanning(512), np.hanning(512)), .05).astype(np.float32)
                for y in self.positions(ph):
                    for x in self.positions(pw):
                        response = model(models.tensor(padded[y:y + 512, x:x + 512], self.device)).sigmoid()[0, 0].cpu().numpy()
                        total[y:y + 512, x:x + 512] += response * window
                        weights[y:y + 512, x:x + 512] += window
                        tiles.append([x, y, min(w, x + 512), min(h, y + 512)])
                assert np.all(weights > 0)
                score = (total / weights)[:h, :w]
        assert score.shape == (h, w) and np.isfinite(score).all()
        mask = (score >= config["threshold"]).astype(np.uint8) * 255
        return ScratchDetection(mask, score, {"algorithm": "native512-zoo-" + config["arm"], "mask_origin": "automatic_algorithm", "uses_annotations": False,
                    "score_is_probability": False, "threshold": config["threshold"], "native_tile_size": 512, "tile_stride": 384, "tiles": tiles,
                    "resize": False, "device": self.device, "research_only": True, "checkpoint_sha256": config["checkpoint_sha256"], "protocol_sha256": config["protocol_sha256"]})
