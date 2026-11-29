"""CPU tests for strict spatial gating of a PEFT-shaped LoRA layer."""

import tempfile
import unittest
from pathlib import Path

import torch

from photo_revival.spatial_lora import (
    SpatialLoRAGateController,
    checkpoint_uses_spatial_lora,
    load_adapter_metadata,
    lora_target_modules,
    resize_binary_mask,
    save_adapter_metadata,
)
from photo_revival.training.config import TrainingConfig


class ToyLoRALayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base_layer = torch.nn.Linear(1, 1, bias=False)
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(1, 1, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(1, 1, bias=False)})
        with torch.no_grad():
            self.base_layer.weight.fill_(2)
            self.lora_A["default"].weight.fill_(1)
            self.lora_B["default"].weight.fill_(3)

    def forward(self, values):
        return self.base_layer(values) + self.lora_B["default"](self.lora_A["default"](values))


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = ToyLoRALayer()

    def forward(self, values):
        return self.projection(values)


class ActualPeftTarget(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = torch.nn.Linear(1, 1, bias=False)

    def forward(self, values):
        return self.to_q(values)


class SpatialLoRATests(unittest.TestCase):
    def test_only_lora_delta_is_gated_and_base_output_remains_everywhere(self):
        model = ToyModel()
        controller = SpatialLoRAGateController(model)
        values = torch.ones(1, 4, 1)
        mask = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])
        with controller.use_mask(mask):
            result = model(values)
        torch.testing.assert_close(result.flatten(), torch.tensor([5.0, 2.0, 2.0, 2.0]))
        self.assertEqual(controller.hook_count, 1)

    def test_controller_gates_an_actual_peft_lora_projection(self):
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            ActualPeftTarget(),
            LoraConfig(r=1, lora_alpha=1, target_modules=["to_q"], bias="none"),
        )
        layer = model.base_model.model.to_q
        with torch.no_grad():
            layer.base_layer.weight.fill_(2)
            layer.lora_A["default"].weight.fill_(1)
            layer.lora_B["default"].weight.fill_(3)
        controller = SpatialLoRAGateController(model)
        mask = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])
        with controller.use_mask(mask):
            result = model(torch.ones(1, 4, 1))
        torch.testing.assert_close(result.flatten(), torch.tensor([5.0, 2.0, 2.0, 2.0]))

    def test_unmatched_text_tokens_receive_no_lora_update(self):
        model = ToyModel()
        controller = SpatialLoRAGateController(model)
        with controller.use_mask(torch.ones(1, 1, 2, 2)):
            result = model(torch.ones(1, 3, 1))
        torch.testing.assert_close(result, torch.full((1, 3, 1), 2.0))
        self.assertGreater(controller.unmatched_calls, 0)

    def test_forward_without_mask_fails_instead_of_silently_running_global_lora(self):
        model = ToyModel()
        SpatialLoRAGateController(model)
        with self.assertRaisesRegex(RuntimeError, "active damage-mask context"):
            model(torch.ones(1, 4, 1))

    def test_downsampling_preserves_a_thin_damage_pixel(self):
        mask = torch.zeros(1, 1, 8, 8)
        mask[0, 0, 1, 1] = 1
        resized = resize_binary_mask(mask, (2, 2))
        self.assertEqual(float(resized.sum()), 1.0)

    def test_spatial_targets_exclude_global_cross_attention_key_value_updates(self):
        self.assertEqual(lora_target_modules(True), ["to_q", "to_out.0"])
        self.assertEqual(lora_target_modules(False), ["to_q", "to_k", "to_v", "to_out.0"])
        self.assertEqual(lora_target_modules(False, "q_out"), ["to_q", "to_out.0"])
        with self.assertRaisesRegex(ValueError, "cannot update"):
            lora_target_modules(True, "qkv_out")

    def test_metadata_round_trip_and_legacy_checkpoint_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(checkpoint_uses_spatial_lora(root))
            save_adapter_metadata(root, True)
            self.assertTrue(checkpoint_uses_spatial_lora(root))
            self.assertEqual(load_adapter_metadata(root)["gate"]["mode"], "binary_max_pool")

    def test_parameter_matched_standard_metadata_is_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_adapter_metadata(root, False, lora_target_modules(False, "q_out"))
            metadata = load_adapter_metadata(root)
            self.assertFalse(metadata["spatial_lora"])
            self.assertEqual(metadata["target_modules"], ["to_q", "to_out.0"])

    def test_spatial_lora_rejects_a_full_image_training_mask(self):
        with self.assertRaisesRegex(ValueError, "local damage mask"):
            TrainingConfig(spatial_lora=True, mask_mode="full").validate()

    def test_local_loss_and_spatial_targets_reject_incompatible_configuration(self):
        with self.assertRaisesRegex(ValueError, "local damage mask"):
            TrainingConfig(mask_normalized_loss=True, mask_mode="full").validate()
        with self.assertRaisesRegex(ValueError, "q_out"):
            TrainingConfig(spatial_lora=True, lora_targets="qkv_out").validate()


if __name__ == "__main__":
    unittest.main()
