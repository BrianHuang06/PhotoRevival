"""Mask-role independence and local-writeback containment without model weights."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageFilter

from photo_revival import restoration_inputs as inputs
from photo_revival.spatial_lora import image_mask_to_latent
from photo_revival.training.config import TrainingConfig
from photo_revival.training.lora_trainer import _training_loss
from photo_revival.two_stage_restoration import TwoStageRestorationPipeline


class MaskRoleTests(unittest.TestCase):
    def test_expanding_generation_does_not_change_loss_support_or_loss(self):
        support = torch.zeros(1, 1, 32, 32)
        support[..., 8:16, 8:16] = 1
        narrow = inputs.build_latent_mask_roles(generation_support=support, loss_support=support, size=(4, 4))
        broad = inputs.build_latent_mask_roles(generation_support=torch.ones_like(support), loss_support=support, size=(4, 4))
        self.assertGreater(float(broad.unet_input.sum()), float(narrow.unet_input.sum()))
        torch.testing.assert_close(narrow.loss_supervision, broad.loss_supervision)
        # Intentionally enormous errors far from the supervised damage and ring.
        prediction = torch.zeros(1, 4, 4, 4, requires_grad=True)
        with torch.no_grad():
            prediction[..., 3, 3] = 1000
        scheduler = SimpleNamespace(config=SimpleNamespace(prediction_type="epsilon"))
        for role in (narrow, broad):
            loss, _ = _training_loss(prediction, torch.zeros_like(prediction), prediction,
                torch.zeros(1, 3, 32, 32), torch.tensor([0]), scheduler, None, 1,
                TrainingConfig(mask_normalized_loss=True, snr_gamma=0), None, role.loss_supervision)
            self.assertEqual(float(loss.detach()), 0)

    def test_changing_labels_does_not_change_input_or_spatial_gate(self):
        generation = torch.zeros(1, 1, 32, 32)
        generation[..., 1, 1] = 1
        generation[..., 16:32, 16:32] = 1
        one = inputs.build_latent_mask_roles(generation_support=generation, loss_support=generation, size=(4, 4))
        two = inputs.build_latent_mask_roles(generation_support=generation, loss_support=torch.ones_like(generation), size=(4, 4))
        torch.testing.assert_close(one.unet_input, two.unet_input)
        torch.testing.assert_close(one.spatial_gate, two.spatial_gate)
        self.assertFalse(torch.equal(one.loss_supervision, two.loss_supervision))
        image = Image.fromarray((generation[0, 0].numpy()*255).astype(np.uint8))
        torch.testing.assert_close(two.spatial_gate, image_mask_to_latent(image, (4, 4)))

    def test_invalid_tensor_roles_fail_before_broadcasting(self):
        support = torch.ones(1, 1, 32, 32)
        with self.assertRaisesRegex(ValueError, "share shape"):
            inputs.build_latent_mask_roles(generation_support=support, loss_support=support[..., :16], size=(4, 4))
        with self.assertRaisesRegex(ValueError, "binary"):
            inputs.build_latent_mask_roles(generation_support=support*.2, loss_support=support, size=(4, 4))
        with self.assertRaisesRegex(ValueError, "Valid content"):
            inputs.build_latent_mask_roles(generation_support=support, loss_support=support, size=(4, 4), valid=support[..., :16])

    @staticmethod
    def sample():
        y, x = np.indices((117, 233))
        image = Image.fromarray(np.stack([x % 211, y % 173, (x+y) % 191], axis=-1).astype(np.uint8))
        support = Image.new("L", image.size, 0)
        support.paste(255, (51, 13, 57, 101))
        generation = support.filter(ImageFilter.MaxFilter(17))
        return image, support, generation

    def test_expanded_generation_cannot_expand_original_writeback(self):
        image, support, generation = self.sample()
        pipeline = TwoStageRestorationPipeline("unused", device="cpu")
        observed = []
        def fake_model(image, model_mask, *args):
            observed.append(model_mask.copy())
            return Image.new("RGB", image.size, "white")
        support_before, generation_before = support.tobytes(), generation.tobytes()
        with patch.object(pipeline, "_run_sdxl", side_effect=fake_model):
            result = pipeline.run(image, external_mask=support, generation_mask=generation,
                                  use_swinir=False, stage2_strength=0, target_size=128)
        work, fitted = inputs.prepare_working_image(image, 128)
        expected_generation = inputs.mask_to_working(generation, fitted, work.size)
        self.assertEqual(observed[0].tobytes(), expected_generation.tobytes())
        outside = np.asarray(support) == 0
        for key in ("stage1_repaired", "stage2_enhanced", "final"):
            np.testing.assert_array_equal(np.asarray(result[key])[outside], np.asarray(image)[outside])
        self.assertTrue(np.any(np.asarray(result["final"])[~outside] != np.asarray(image)[~outside]))
        self.assertEqual(result["scratch_mask"].tobytes(), support_before)
        self.assertEqual(result["generation_mask"].tobytes(), generation_before)
        self.assertEqual(support.tobytes(), support_before)
        self.assertEqual(generation.tobytes(), generation_before)

    def test_empty_writeback_skips_model_even_when_generation_is_full(self):
        pipeline = TwoStageRestorationPipeline("unused", device="cpu")
        image = Image.new("RGB", (128, 64), "gray")
        with patch.object(pipeline, "_run_sdxl", side_effect=AssertionError("must skip")):
            result = pipeline.stage1_repair(image, Image.new("L", image.size, 255),
                                           writeback_mask=Image.new("L", image.size, 0))
        self.assertEqual(result.tobytes(), image.tobytes())

    def test_invalid_explicit_masks_are_rejected_before_model_loading(self):
        image, support, generation = self.sample()
        pipeline = TwoStageRestorationPipeline("unused", device="cpu")
        with patch.object(pipeline, "_run_swinir_working", side_effect=AssertionError("must validate first")):
            for mask, message in ((Image.new("L", image.size, 0), "contained"),
                                  (Image.new("L", image.size, 128), "binary"),
                                  (Image.new("L", (10, 10), 255), "dimensions")):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    pipeline.run(image, external_mask=support, generation_mask=mask, use_swinir=True)

    def test_default_and_explicit_equal_masks_produce_identical_results(self):
        image, support, _ = self.sample()
        pipeline = TwoStageRestorationPipeline("unused", device="cpu")
        with patch.object(pipeline, "_run_sdxl", side_effect=lambda image, *args: Image.new("RGB", image.size, "white")):
            default = pipeline.run(image, external_mask=support, use_swinir=False, stage2_strength=0, target_size=128)
            explicit = pipeline.run(image, external_mask=support, generation_mask=support,
                                    use_swinir=False, stage2_strength=0, target_size=128)
        for name in default:
            self.assertEqual(default[name].tobytes(), explicit[name].tobytes())


if __name__ == "__main__":
    unittest.main()
