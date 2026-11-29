"""Deterministic, CPU-only detection of thin light and dark scratch candidates.

This is a geometric detector, not a semantic damage classifier. Hair, writing,
wires and seams can look identical to scratches. Scores are filter responses,
not calibrated probabilities. No model, annotation or reference image is read.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
import math
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class ScratchDetection:
    mask: np.ndarray
    score: np.ndarray
    metadata: dict


class ScratchDetector:
    """Find bilateral ridges at multiple widths; reject blobs and step edges.

    Input: uint8 grayscale, RGB or RGBA. Output: original-size uint8 mask,
    exactly 0/255. Increasing sensitivity lowers the evidence threshold.
    Work resolution is bounded independently of diffusion resolution.
    """

    VERSION = "bilateral-ridge-v3"
    SCALES = (0.7, 1.2, 2.0, 3.3, 5.0)

    def __init__(self, sensitivity: float = 0.5, max_side: int = 1600):
        if (isinstance(sensitivity, bool) or not isinstance(sensitivity, Real)
                or not math.isfinite(sensitivity) or not 0 <= sensitivity <= 1):
            raise ValueError("sensitivity must be a finite number between 0 and 1")
        if isinstance(max_side, bool) or not isinstance(max_side, Integral) or max_side < 64:
            raise ValueError("max_side must be an integer >= 64")
        self.sensitivity = float(sensitivity)
        self.max_side = int(max_side)

    def detect(self, image: np.ndarray) -> np.ndarray:
        return self.detect_with_details(image).mask

    def detect_with_details(self, image: np.ndarray) -> ScratchDetection:
        started = time.perf_counter()
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.ndim not in (2, 3) or 0 in image.shape:
            raise ValueError("image must be a nonempty uint8 grayscale, RGB or RGBA array")
        if image.ndim == 3 and image.shape[2] not in (3, 4):
            raise ValueError("image must have 3 RGB or 4 RGBA channels")
        gray = (cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)
                if image.ndim == 3 else image)
        original_h, original_w = gray.shape
        scale = min(1.0, self.max_side / max(gray.shape))
        if scale < 1:
            gray = cv2.resize(gray, (max(1, round(original_w * scale)),
                                     max(1, round(original_h * scale))), interpolation=cv2.INTER_AREA)
        score = self._ridge_score(gray)
        high = 0.75 - 0.28 * self.sensitivity
        low = high * 0.85
        mask, count = self._trace(score, low, high)
        working_h, working_w = gray.shape
        if scale < 1:
            mask = cv2.resize(mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
            score = cv2.resize(score, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
        coverage = float(np.count_nonzero(mask) / mask.size)
        warnings = ["Geometric candidates; hair, text, wires and seams may be false positives.",
                    "Broad abrasion, fading and missing image content are outside the thin-scratch scope."]
        if coverage > 0.15:
            warnings.append("High coverage: inspect possible texture false positives before restoration.")
        return ScratchDetection(mask, score, {
            "algorithm": self.VERSION, "mask_origin": "automatic_algorithm",
            "uses_annotations": False, "score_is_probability": False,
            "sensitivity": self.sensitivity, "max_side": self.max_side,
            "scales": list(self.SCALES), "threshold_high": high, "threshold_low": low,
            "original_size": [original_w, original_h], "working_size": [working_w, working_h],
            "coverage": coverage, "components": count,
            "seconds": time.perf_counter() - started, "warnings": warnings,
        })

    @classmethod
    def _ridge_score(cls, gray: np.ndarray) -> np.ndarray:
        h, w = gray.shape
        if min(h, w) < 8:
            return np.zeros((h, w), np.float32)
        src = gray.astype(np.float32)
        detail = cv2.GaussianBlur(src, (0, 0), 0.55)
        # Local robust high-frequency residual raises the bar in textured areas.
        residual = cv2.absdiff(gray, cv2.medianBlur(gray, 3)).astype(np.float32)
        noise = cv2.boxFilter(residual, -1, (21, 21), normalize=True)
        normalizer = 12.0 + 2.5 * noise
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        best = np.zeros((h, w), np.float32)
        for sigma in cls.SCALES:
            smooth = cv2.GaussianBlur(src, (0, 0), sigma)
            a = cv2.Sobel(smooth, cv2.CV_32F, 2, 0, ksize=3)
            b = cv2.Sobel(smooth, cv2.CV_32F, 1, 1, ksize=3)
            c = cv2.Sobel(smooth, cv2.CV_32F, 0, 2, ksize=3)
            delta = np.sqrt((a - c) ** 2 + 4 * b ** 2)
            plus, minus = (a + c + delta) * 0.5, (a + c - delta) * 0.5
            choose_minus = np.abs(minus) > np.abs(plus)
            normal = np.where(choose_minus, minus, plus)
            tangent = np.where(choose_minus, plus, minus)
            anisotropy = np.clip(1 - np.abs(tangent) / (np.abs(normal) + 1e-6), 0, 1)
            theta = 0.5 * np.arctan2(2 * b, a - c) + choose_minus * (np.pi * 0.5)
            dx = (np.cos(theta) * (2.8 * sigma)).astype(np.float32)
            dy = (np.sin(theta) * (2.8 * sigma)).astype(np.float32)
            left = cv2.remap(detail, xx - dx, yy - dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            right = cv2.remap(detail, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            # A step edge has only one contrasting side and receives no vote.
            # Measure support on the fine image, not the scale-blurred ridge:
            # otherwise broad Gaussian halos become false mask pixels.
            bright = np.minimum(detail - left, detail - right)
            dark = np.minimum(left - detail, right - detail)
            contrast = np.maximum(np.where(normal < 0, bright, dark), 0)
            response = contrast / (contrast + normalizer) * np.sqrt(anisotropy)
            response[anisotropy < 0.55] = 0
            np.maximum(best, response, out=best)
        # Do not interpret the external scan boundary as a scratch. This small
        # exclusion is automatic and documented; border damage can be missed.
        border = max(2, round(min(h, w) * 0.003))
        best[:border] = best[-border:] = 0
        best[:, :border] = best[:, -border:] = 0
        return best

    @staticmethod
    def _trace(score: np.ndarray, low: float, high: float) -> tuple[np.ndarray, int]:
        candidate = (score >= low).astype(np.uint8)
        # Require local directional continuity BEFORE grouping components.
        # Rejecting a whole branched component loses a real scratch whenever
        # it touches texture, writing or another scratch.
        radius = max(12, round(min(score.shape) * 0.018))
        radius = min(radius, 24)
        continuity = np.zeros_like(score)
        for angle in np.linspace(0, np.pi, 16, endpoint=False):
            dx, dy = round(radius*np.cos(angle)), round(radius*np.sin(angle))
            kernel = np.zeros((2*radius+1, 2*radius+1), np.float32)
            cv2.line(kernel, (radius-dx, radius-dy), (radius+dx, radius+dy), 1, 1)
            kernel /= kernel.sum()
            support = cv2.filter2D(candidate.astype(np.float32), -1, kernel)
            np.maximum(continuity, support, out=continuity)
        coherent = (candidate & (continuity >= 0.85)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(coherent, connectivity=8)
        # Vectorized hysteresis; keep an actual strong response in each trace.
        peaks = np.zeros(n, np.float32)
        np.maximum.at(peaks, labels.ravel(), score.ravel())
        minimum_length = 2 * radius
        keep = ((stats[:, cv2.CC_STAT_AREA] >= minimum_length)
                & (np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= minimum_length*.65)
                & (peaks >= high)).astype(np.uint8)*255
        keep[0] = 0
        # Restore one pixel of cross-section at trace edges, always restricted
        # to measured candidates. Never fill contours or bridge empty space.
        mask = cv2.dilate(keep[labels], np.ones((3, 3), np.uint8)) * candidate
        return mask, int(np.count_nonzero(keep))
