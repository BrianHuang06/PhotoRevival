"""Research-only line detector fine-tuned with normal-structure controls."""
from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
import json
import threading

import numpy as np
from PIL import Image

from photo_revival.learned_scratch_detection import LearnedScratchDetector
from photo_revival.paths import PROJECT_ROOT
from photo_revival.scratch_detection import ScratchDetection
from photo_revival.synthetic_line_scratch_detection import (
    LINE_CHECKPOINT, _load_line_model,
)

EXPERIMENT = PROJECT_ROOT / "artifacts/evaluations/synthetic_line_hard_negatives_20261022"
CHECKPOINT = EXPERIMENT / "decoder_step300.pt"
_LOCK = threading.RLock()


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=1)
def _load_model():
    import torch

    runtime = json.loads((EXPERIMENT / "training_runtime.json").read_text(encoding="utf-8"))
    assert runtime["status"] == "complete"
    assert _sha(CHECKPOINT) == runtime["checkpoint_sha256"]
    parent, provenance = _load_line_model()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    assert checkpoint["arm"] == "line_hard_negatives" and checkpoint["steps"] == 300
    assert checkpoint["parent_line_sha256"] == _sha(LINE_CHECKPOINT)
    assert checkpoint["base_sha256"] == provenance["weights_sha256"]
    for key, filename in (("protocol_sha256", "protocol.json"),
                          ("mining_sha256", "mining.json"),
                          ("schedule_sha256", "schedule.json")):
        assert checkpoint[key] == _sha(EXPERIMENT / filename)
    model = copy.deepcopy(parent).cpu().float().eval().requires_grad_(False)
    params = dict(model.named_parameters())
    assert set(checkpoint["trainable_state"]) <= set(params)
    with torch.no_grad():
        for name, value in checkpoint["trainable_state"].items():
            assert params[name].shape == value.shape
            params[name].copy_(value)
    return model, {**provenance, "hard_negative_weights_sha256": _sha(CHECKPOINT),
                   "hard_negative_protocol_sha256": _sha(EXPERIMENT / "protocol.json")}


class HardNegativeSyntheticLineDetector:
    """Detect exact injected line-like marks using both intensity polarities."""

    VERSION = "synthetic-line-hard-negative-v1"

    def __init__(self, threshold: float = .5):
        if not isinstance(threshold, (int, float)) or not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        self.threshold = float(threshold)

    def response(self, image: np.ndarray) -> np.ndarray:
        array = np.asarray(image)
        if array.dtype != np.uint8 or array.ndim not in (2, 3) or 0 in array.shape:
            raise ValueError("image must be nonempty uint8 grayscale, RGB or RGBA")
        if array.ndim == 3 and array.shape[2] not in (3, 4):
            raise ValueError("image must have 3 RGB or 4 RGBA channels")
        gray = np.asarray(Image.fromarray(array[..., :3] if array.ndim == 3 else array).convert("L"))
        with _LOCK:
            model, _ = _load_model()
            original = LearnedScratchDetector._predict(model, gray)
            inverted = LearnedScratchDetector._predict(model, 255 - gray)
        return np.maximum(original, inverted)

    def detect(self, image: np.ndarray) -> np.ndarray:
        return (self.response(image) >= self.threshold).astype(np.uint8) * 255

    def detect_with_details(self, image: np.ndarray) -> ScratchDetection:
        response = self.response(image)
        mask = (response >= self.threshold).astype(np.uint8) * 255
        _, provenance = _load_model()
        return ScratchDetection(mask, response, {
            "algorithm": self.VERSION,
            "mask_origin": "automatic_algorithm",
            "uses_annotations": False,
            "score_is_probability": False,
            "score_type": "uncalibrated_sigmoid_max_of_two_polarities",
            "threshold": self.threshold,
            "training_scope": "synthetic lines and weak normal-structure controls; real-photo transfer not established",
            **provenance,
        })
