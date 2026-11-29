"""Behavior checks against algorithmically generated scratch ground truth."""
import unittest

import cv2
import numpy as np

from photo_revival.scratch_detection import ScratchDetector


def scratch_case(polarity=1, curved=False):
    image = np.full((256, 320), 125, np.uint8)
    truth = np.zeros_like(image)
    if curved:
        points = np.array([[30, 70], [85, 65], [135, 90], [190, 135], [280, 155]], np.int32)
        cv2.polylines(truth, [points], False, 255, 3)
    else:
        cv2.line(truth, (45, 35), (265, 215), 255, 3)
    image[truth > 0] = 225 if polarity > 0 else 25
    return image, truth


class ScratchDetectionTests(unittest.TestCase):
    def test_light_dark_and_curved_scratches(self):
        for polarity in (-1, 1):
            for curved in (False, True):
                with self.subTest(polarity=polarity, curved=curved):
                    image, truth = scratch_case(polarity, curved)
                    mask = ScratchDetector().detect(image)
                    recall = np.mean(mask[truth > 0] > 0)
                    self.assertGreater(recall, 0.72)
                    tolerance = cv2.dilate(truth, np.ones((3, 3), np.uint8)) > 0
                    self.assertLess(np.mean(mask[~tolerance] > 0), 0.002)
                    self.assertEqual(mask.shape, image.shape)
                    self.assertEqual(mask.dtype, np.uint8)
                    self.assertLessEqual(set(np.unique(mask)), {0, 255})

    def test_uniform_extremes_steps_and_blobs_do_not_fill_natural_regions(self):
        for value in (0, 4, 128, 252, 255):
            image = np.full((192, 256), value, np.uint8)
            self.assertFalse(ScratchDetector().detect(image).any())
        image = np.zeros((256, 320), np.uint8)
        image[:, 160:] = 250
        self.assertLess(np.mean(ScratchDetector().detect(image) > 0), 0.001)
        image = np.full((256, 320), 120, np.uint8)
        cv2.circle(image, (160, 128), 35, 245, -1)
        self.assertLess(np.mean(ScratchDetector().detect(image) > 0), 0.001)

    def test_higher_sensitivity_detects_fainter_line(self):
        image, truth = scratch_case()
        image[truth > 0] = 165
        conservative = ScratchDetector(0).detect(image)
        sensitive = ScratchDetector(1).detect(image)
        self.assertGreater(np.count_nonzero(sensitive), np.count_nonzero(conservative))

    def test_long_scratch_survives_crossing_texture(self):
        image, truth = scratch_case(curved=True)
        texture = np.clip(np.random.default_rng(412).normal(120, 35, image.shape), 0, 255).astype(np.uint8)
        image[100:] = texture[100:]
        image[truth > 0] = 245
        mask = ScratchDetector().detect(image)
        self.assertGreater(np.mean(mask[truth > 0] > 0), 0.65)

    def test_noise_rejected_and_holes_not_filled(self):
        noise = np.clip(np.random.default_rng(902).normal(125, 4, (256, 320)), 0, 255).astype(np.uint8)
        self.assertLess(np.mean(ScratchDetector().detect(noise) > 0), 0.001)
        image = np.full((256, 320), 120, np.uint8)
        cv2.ellipse(image, (160, 128), (80, 45), 0, 0, 360, 225, 3)
        mask = ScratchDetector().detect(image)
        self.assertFalse(mask[100:150, 130:190].any())
        self.assertTrue(mask.any())

    def test_size_channels_determinism_and_metadata(self):
        image, _ = scratch_case()
        rgb = np.repeat(image[..., None], 3, axis=-1)
        before = rgb.copy()
        detector = ScratchDetector(max_side=160)
        first = detector.detect_with_details(rgb)
        second = detector.detect(rgb)
        np.testing.assert_array_equal(first.mask, second)
        np.testing.assert_array_equal(before, rgb)
        self.assertEqual(first.mask.shape, image.shape)
        self.assertTrue(np.isfinite(first.score).all())
        self.assertEqual(first.metadata["working_size"], [160, 128])
        self.assertEqual(first.metadata["mask_origin"], "automatic_algorithm")
        self.assertFalse(first.metadata["uses_annotations"])

    def test_invalid_input_rejected(self):
        for value in (-1, 2, float("nan"), True):
            with self.assertRaises(ValueError):
                ScratchDetector(value)
        for image in (np.zeros((0, 10), np.uint8), np.zeros((10, 10)), np.zeros((10, 10, 2), np.uint8)):
            with self.assertRaises(ValueError):
                ScratchDetector().detect(image)


if __name__ == "__main__":
    unittest.main()
