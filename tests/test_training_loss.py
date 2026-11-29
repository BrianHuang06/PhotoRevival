"""Focused tests for local, mask-normalized diffusion supervision."""

import unittest
from types import SimpleNamespace

import torch

from photo_revival.training.config import TrainingConfig
from photo_revival.training.lora_trainer import _training_loss


class MaskNormalizedLossTests(unittest.TestCase):
    @staticmethod
    def scheduler():
        return SimpleNamespace(
            alphas_cumprod=torch.tensor([0.5]),
            config=SimpleNamespace(prediction_type="epsilon"),
        )

    def test_damage_and_one_pixel_context_are_normalized_independently(self):
        prediction = torch.zeros(1, 2, 5, 5, requires_grad=True)
        with torch.no_grad():
            prediction[:, :, 2, 2] = 2.0
            prediction[:, :, 1:4, 1:4] += 1.0
            prediction[:, :, 2, 2] = 2.0
            prediction[:, :, 0, 0] = 100.0
        target = torch.zeros_like(prediction)
        mask = torch.zeros(1, 1, 5, 5)
        mask[:, :, 2, 2] = 1
        config = TrainingConfig(
            manifest="manifest.csv",
            mask_mode="external",
            mask_normalized_loss=True,
            mask_context_weight=0.05,
            snr_gamma=0,
        )

        loss, values = _training_loss(
            prediction,
            target,
            torch.zeros_like(prediction),
            torch.zeros(1, 3, 5, 5),
            torch.zeros(1, dtype=torch.long),
            self.scheduler(),
            None,
            1.0,
            config,
            None,
            mask,
        )

        self.assertAlmostEqual(float(loss.detach()), 4.05, places=5)
        self.assertAlmostEqual(values["damage_mse"], 4.0, places=5)
        self.assertAlmostEqual(values["context_mse"], 1.0, places=5)
        self.assertAlmostEqual(values["latent_mask_coverage"], 1 / 25, places=5)
        loss.backward()
        self.assertEqual(float(prediction.grad[:, :, 0, 0].abs().sum()), 0.0)
        self.assertGreater(float(prediction.grad[:, :, 2, 2].abs().sum()), 0.0)

    def test_empty_mask_is_rejected_per_sample(self):
        tensor = torch.zeros(1, 2, 2, 2)
        config = TrainingConfig(mask_normalized_loss=True, mask_mode="external", manifest="x")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            _training_loss(
                tensor, tensor, tensor, torch.zeros(1, 3, 2, 2),
                torch.zeros(1, dtype=torch.long), self.scheduler(), None, 1.0,
                config, None, torch.zeros(1, 1, 2, 2),
            )


if __name__ == "__main__":
    unittest.main()
