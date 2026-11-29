"""Integration contracts without downloading or loading large model weights."""
import unittest
from unittest.mock import patch

import numpy as np

from photo_revival.learned_scratch_detection import LearnedScratchDetector, _load_model


class LearnedScratchTests(unittest.TestCase):
    def test_overlapping_tiles_cover_every_pixel_without_coordinate_shift(self):
        height, width = 900, 1300
        image = np.zeros((height, width), np.uint8)
        image[75:850, 601:608] = 255
        calls = []
        def predict(model, crop):
            calls.append(crop.shape)
            return crop.astype(np.float32)/255
        with patch("photo_revival.learned_scratch_detection._load_model", return_value=(object(), {})), patch.object(
                LearnedScratchDetector, "_predict", side_effect=predict):
            result = LearnedScratchDetector().detect_with_details(image)
        np.testing.assert_array_equal(result.mask, image)
        coverage = np.zeros(image.shape, np.uint8)
        for x1, y1, x2, y2 in result.metadata["tiles"]:
            coverage[y1:y2, x1:x2] += 1
        self.assertTrue(np.all(coverage > 0))
        self.assertTrue(np.any(coverage > 1))
        self.assertEqual(len(calls), result.metadata["network_calls"])
        self.assertEqual(result.metadata["device"], "cpu")
        self.assertFalse(result.metadata["uses_annotations"])

    def test_sensitivity_threshold_and_original_size(self):
        image = np.full((1800, 300), 128, np.uint8)
        with patch("photo_revival.learned_scratch_detection._load_model", return_value=(object(), {})), patch.object(
                LearnedScratchDetector, "_predict", side_effect=lambda model, crop: np.full(crop.shape, .5, np.float32)):
            low = LearnedScratchDetector(0, max_side=800).detect(image)
            high = LearnedScratchDetector(1, max_side=800).detect(image)
        self.assertEqual(low.shape, image.shape)
        self.assertFalse(low.any())
        self.assertTrue(np.all(high == 255))

    def test_missing_checkpoint_fails_without_network_or_fallback(self):
        from pathlib import Path
        _load_model.cache_clear()
        with patch("photo_revival.learned_scratch_detection.CHECKPOINT", Path("missing-checkpoint-for-test.pt")):
            with self.assertRaisesRegex(FileNotFoundError, "Local scratch detector"):
                _load_model()
        _load_model.cache_clear()

    def test_invalid_image_and_sensitivity(self):
        with self.assertRaises(ValueError):
            LearnedScratchDetector(float("nan"))
        for image in (np.zeros((0, 2), np.uint8), np.zeros((10, 10)), np.zeros((10, 10, 2), np.uint8)):
            with self.assertRaises(ValueError):
                LearnedScratchDetector().detect(image)


if __name__ == "__main__":
    unittest.main()
