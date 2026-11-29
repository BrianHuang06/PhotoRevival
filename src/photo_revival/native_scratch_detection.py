"""Native512 research candidate selected on12 development photo sources.

Reuses the unchanged BOPBTL checkpoint. This entry deliberately accepts only
native512 inputs: arbitrary-size tiling and deployment are not validated here.
The established production detector remains unchanged.
"""
from __future__ import annotations

import math
from numbers import Real
import time

import numpy as np
from PIL import Image

from photo_revival.learned_scratch_detection import _LOCK, _load_model
from photo_revival.scratch_detection import ScratchDetection


class Native512ScratchDetector:
    """Image-only CPU float32 segmentation with a development-selected threshold.

    Use detect_with_details() for the score map and model provenance. These
    sigmoid scores are uncalibrated. No reference image or true mask is accepted.
    """

    VERSION = 'local-unet-native512-v1'
    SELECTED_THRESHOLD = 0.6

    def __init__(self, threshold: float = SELECTED_THRESHOLD):
        if isinstance(threshold, bool) or not isinstance(threshold, Real) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('threshold must be a finite number between 0 and 1')
        self.threshold = float(threshold)

    def detect(self, image: np.ndarray) -> np.ndarray:
        return self.detect_with_details(image).mask

    def detect_with_details(self, image: np.ndarray) -> ScratchDetection:
        import torch
        started = time.perf_counter()
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.shape[:2] != (512, 512):
            raise ValueError('Native512ScratchDetector requires native512 uint8 input')
        if image.ndim != 2 and not (image.ndim == 3 and image.shape[2] in (3, 4)):
            raise ValueError('image must be grayscale, RGB or RGBA')
        gray = np.array(Image.fromarray(image[..., :3] if image.ndim == 3 else image).convert('L'))
        tensor = torch.from_numpy(gray).float()[None, None] / 127.5 - 1
        with _LOCK:
            model, provenance = _load_model()
            with torch.inference_mode():
                score = torch.sigmoid(model(tensor))[0, 0].numpy().copy()
        if not np.isfinite(score).all():
            raise RuntimeError('Scratch detector produced nonfinite scores')
        mask = (score >= self.threshold).astype(np.uint8) * 255
        return ScratchDetection(mask, score, dict(
            algorithm=self.VERSION, mask_origin='automatic_algorithm', uses_annotations=False,
            score_is_probability=False, score_type='uncalibrated_sigmoid', device='cpu',
            threshold=self.threshold, original_size=[512, 512], network_size=[512, 512],
            tiles=[], network_calls=1, coverage=float(np.count_nonzero(mask)/mask.size),
            seconds=time.perf_counter()-started,
            selection='12-source development; fixed54-source historical validation confirmation',
            limitations=['Native512 research entry; real-photo efficacy and arbitrary-size inference are not established.',
                         'Default threshold is development-selected; changing it invalidates the associated evaluation.'],
            **provenance,
        ))
