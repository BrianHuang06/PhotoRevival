"""Recovery checks; miniature random models validate execution, not SDXL quality/VRAM."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from photo_revival.training.diffusion_mainline import DiffusionLoRAConfig, preflight
from photo_revival.training import diffusion_lora_trainer as trainer


class MainlineTests(unittest.TestCase):
    def test_missing_weights_cannot_pass_with_metadata_only(self):
        with tempfile.TemporaryDirectory() as folder:
            config = DiffusionLoRAConfig(base_model=folder, manifest="absent.csv", mask_mode="external")
            Path(folder, "model_index.json").write_text('{}')
            with patch("photo_revival.training.diffusion_mainline.validate_precision"):
                result = preflight(config)
            self.assertFalse(result["ready_for_data_validation_and_loading"])
            self.assertEqual(sum("safetensors" in x for x in result["blockers"]), 4)
            self.assertFalse(result["training_started"])

    def test_loader_requests_bf16_independently_of_fp16_file_variant(self):
        calls = []
        def unet_load(*args, **kwargs):
            calls.append(kwargs)
            return object()
        def pipe_load(*args, **kwargs):
            calls.append(kwargs)
            return object()
        modules = SimpleNamespace(
            UNet2DConditionModel=SimpleNamespace(from_pretrained=unet_load),
            StableDiffusionXLInpaintPipeline=SimpleNamespace(from_pretrained=pipe_load))
        with patch.dict("sys.modules", {"diffusers": modules}):
            trainer._load_inpaint_pipeline(DiffusionLoRAConfig())
        for call in calls:
            self.assertEqual(call["torch_dtype"], torch.bfloat16)
            self.assertEqual(call["variant"], "fp16")
            self.assertTrue(call["local_files_only"])

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required")
    def test_actual_bf16_backward_updates_only_lora_and_saves_adapter(self):
        from diffusers import UNet2DConditionModel, AutoencoderKL, DDPMScheduler
        torch.manual_seed(42)
        unet = UNet2DConditionModel(
            sample_size=8, in_channels=9, out_channels=4, layers_per_block=1,
            block_out_channels=(32, 64), down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
            up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), cross_attention_dim=32,
            attention_head_dim=8, addition_embed_type="text_time", addition_time_embed_dim=8,
            projection_class_embeddings_input_dim=80).to(dtype=torch.bfloat16)
        base_weights = [(p, p.detach().cpu().clone()) for p in unet.parameters()]
        vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4,
            down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(8, 16, 16, 16), norm_num_groups=8, layers_per_block=1)
        pipe = SimpleNamespace(unet=unet, vae=vae, scheduler=DDPMScheduler(num_train_timesteps=20),
            encode_prompt=lambda *a, **kw: (torch.zeros(1, 4, 32, dtype=torch.bfloat16), None,
                                           torch.zeros(1, 32, dtype=torch.bfloat16), None))
        observed = []
        hook = unet.register_forward_hook(lambda m, a, result: observed.append(result.sample.dtype))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = np.random.default_rng(42).integers(0, 256, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(image).save(root / "clean.png")
            image[20:35, 30:33] = 255
            Image.fromarray(image).save(root / "input.png")
            mask = np.zeros((64, 64), np.uint8)
            mask[20:35, 30:33] = 255
            Image.fromarray(mask).save(root / "mask.png")
            samples = [(root / "input.png", root / "clean.png", root / "mask.png", "tiny")] * 2
            config = DiffusionLoRAConfig(manifest="synthetic_execution_check", mask_mode="external",
                output_dir=str(root / "run"), resolution=64, lora_r=2, lora_alpha=2,
                lora_targets="qkv_out", use_ema=False, gradient_accumulation=1, epochs=1,
                smoke=True, max_train_steps=2, mask_normalized_loss=True, memory_profile=True)
            with patch.object(trainer, "_load_inpaint_pipeline", return_value=pipe):
                final = trainer.train_lora(samples, [], config)
            summary = json.loads((root / "run/training_summary.json").read_text())
            self.assertEqual(summary["optimizer_steps"], 2)
            self.assertFalse(summary["grad_scaler"])
            self.assertEqual(summary["method"], "SDXL Inpainting + LoRA")
            trace = [json.loads(line) for line in (root / "run/training_memory.jsonl").read_text().splitlines()]
            updates = [row for row in trace if row["stage"] == "after_optimizer_step"]
            self.assertEqual([row["optimizer_steps"] for row in updates], [1, 2])
            self.assertTrue(all(row["peak_allocated_bytes"] > 0 for row in updates))
            self.assertTrue((final / "adapter_model.safetensors").is_file())
            self.assertTrue(observed and all(t == torch.bfloat16 for t in observed))
            self.assertTrue(all(torch.equal(p.detach().cpu(), old) for p, old in base_weights))
            self.assertTrue(all(p.dtype == torch.float32 for p in unet.parameters() if p.requires_grad))
            self.assertTrue(any(p.detach().abs().sum() > 0 for n, p in unet.named_parameters() if "lora_B" in n))
        hook.remove()


if __name__ == "__main__":
    unittest.main()
