"""Research detector for existing synthetic bright and dark scratch strokes.

This adapter makes the archived line-trained decoder reproducible without
changing the default detector used for real-photo restoration.
"""
from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
from pathlib import Path
import threading

import numpy as np
from PIL import Image

from photo_revival.learned_scratch_detection import (
    CHECKPOINT as BASE_CHECKPOINT,
    LearnedScratchDetector,
    _load_model as _load_base,
)
from photo_revival.paths import PROJECT_ROOT
from photo_revival.scratch_detection import ScratchDetection


EXPERIMENT = PROJECT_ROOT / "artifacts/evaluations/mixed_scratch_pilot_20260915"
LINE_CHECKPOINT = EXPERIMENT / "lines/decoder_step300.pt"
LINE_RUNTIME = EXPERIMENT / "lines/runtime.json"
_LOCK = threading.RLock()


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=1)
def _load_line_model():
    import json
    import torch

    runtime = json.loads(LINE_RUNTIME.read_text(encoding="utf-8"))
    assert _sha(LINE_CHECKPOINT) == runtime["checkpoint"]["sha256"]
    base, provenance = _load_base()
    assert provenance["weights_sha256"] == _sha(BASE_CHECKPOINT)
    archive = torch.load(LINE_CHECKPOINT, map_location="cpu", weights_only=True)
    assert archive["arm"] == "lines" and archive["steps"] == 300
    assert archive["base_sha256"] == provenance["weights_sha256"]
    assert archive["protocol_sha256"] == _sha(EXPERIMENT / "protocol.json")
    model = copy.deepcopy(base).cpu().float().eval().requires_grad_(False)
    params = dict(model.named_parameters())
    assert set(archive["trainable_state"]) <= set(params)
    with torch.no_grad():
        for name, value in archive["trainable_state"].items():
            assert params[name].shape == value.shape
            params[name].copy_(value)
    return model, {**provenance, "line_weights_sha256": _sha(LINE_CHECKPOINT),
                   "line_training_protocol_sha256": _sha(EXPERIMENT / "protocol.json")}


class SyntheticLineScratchDetector:
    """Image-only synthetic-line detector; original and intensity-inverted views."""

    VERSION = "synthetic-line-dual-polarity-v1"

    def __init__(self, threshold: float = .4):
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
            model, _ = _load_line_model()
            original = LearnedScratchDetector._predict(model, gray)
            inverted = LearnedScratchDetector._predict(model, 255 - gray)
        return np.maximum(original, inverted)

    def detect(self, image: np.ndarray) -> np.ndarray:
        return (self.response(image) >= self.threshold).astype(np.uint8) * 255

    def detect_with_details(self, image: np.ndarray) -> ScratchDetection:
        response = self.response(image)
        mask = (response >= self.threshold).astype(np.uint8) * 255
        _, provenance = _load_line_model()
        return ScratchDetection(mask, response, {
            "algorithm": self.VERSION,
            "mask_origin": "automatic_algorithm",
            "uses_annotations": False,
            "score_is_probability": False,
            "score_type": "uncalibrated_sigmoid_max_of_two_polarities",
            "threshold": self.threshold,
            "training_scope": "synthetic lines; real-photo transfer not established",
            **provenance,
        })
