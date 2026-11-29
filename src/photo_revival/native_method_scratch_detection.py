"""Explicitly configured native512 research detector from the method pilot."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
from photo_revival import native_damage_models as models
from photo_revival.scratch_detection import ScratchDetection

ROOT = Path(__file__).resolve().parents[2]


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class NativeMethod512ScratchDetector:
    """Load a confirmed full-state checkpoint; accept existing native512 images."""

    def __init__(self, config_path):
        import importlib.metadata
        import torch
        self.config_path = Path(config_path).resolve()
        self.config = json.loads(self.config_path.read_text(encoding="utf-8-sig"))
        c = self.config
        t = c["threshold"]
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or not 0 <= t <= 1:
            raise ValueError("Invalid threshold")
        if c["native_size"] != 512 or c["confirmation_gate_passed"] is not True or c["arm"] not in models.ARMS:
            raise ValueError("A confirmed native512 method configuration is required")
        for path, expected in c["bindings"].items():
            if _sha(ROOT / path) != expected:
                raise ValueError("Changed bound experiment file: " + path)
        for package, version in c["versions"].items():
            if importlib.metadata.version(package) != version:
                raise ValueError("Model runtime version changed: " + package)
        selection = json.loads((ROOT / c["selection_path"]).read_text(encoding="utf-8"))
        summary = json.loads((ROOT / c["summary_path"]).read_text(encoding="utf-8"))
        if (selection["selected_arm"] != c["arm"] or selection["arms"][c["arm"]]["threshold"] != t
                or summary["accepted"] is not True or summary["selected_arm"] != c["arm"]):
            raise ValueError("Configuration differs from the confirmed preselection")
        path = ROOT / c["checkpoint_path"]
        if _sha(path) != c["checkpoint_sha256"]:
            raise ValueError("Checkpoint digest mismatch")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["protocol_sha256"] != c["protocol_sha256"] or ck["arm"] != c["arm"] or ck["native_size"] != 512 or ck["steps"] != 900:
            raise ValueError("Checkpoint configuration mismatch")
        if not all(bool(torch.isfinite(v).all()) for v in ck["state_dict"].values()):
            raise ValueError("Nonfinite checkpoint")
        self.arm, self.threshold = c["arm"], float(t)
        self.model = models.build(self.arm, pretrained=False)
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.eval().requires_grad_(False)

    def detect(self, image):
        return self.detect_with_details(image).mask

    def detect_with_details(self, image):
        started = time.perf_counter()
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.shape[:2] != (512, 512):
            raise ValueError("Requires native512 uint8 input")
        if image.ndim != 2 and not (image.ndim == 3 and image.shape[2] in (3, 4)):
            raise ValueError("Expected grayscale, RGB or RGBA")
        rgb = np.array(Image.fromarray(image[..., :3] if image.ndim == 3 else image).convert("RGB"))
        score = models.predict(self.model, rgb, self.arm)
        mask = (score >= self.threshold).astype(np.uint8) * 255
        return ScratchDetection(mask, score, dict(
            algorithm="native512-method-pilot-v1", arm=self.arm, threshold=self.threshold,
            device="cpu", network_size=[512, 512], network_calls=1, uses_annotations=False,
            mask_origin="automatic_algorithm", score_is_probability=False, score_type="uncalibrated_sigmoid",
            checkpoint_path=self.config["checkpoint_path"], checkpoint_sha256=self.config["checkpoint_sha256"],
            training_protocol_sha256=self.config["protocol_sha256"], configuration_path=str(self.config_path),
            coverage=float(np.count_nonzero(mask) / mask.size), seconds=time.perf_counter() - started,
            limitations=self.config["limitations"]))
