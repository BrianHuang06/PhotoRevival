"""CPU mocks for the Windows UNet-first loading workaround; no model files loaded."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from photo_revival.training.config import TrainingConfig
from photo_revival.training.lora_trainer import _load_inpaint_pipeline, evaluate_checkpoint, train_lora


class TrainingLoadingTests(unittest.TestCase):
    def fake_modules(self, unet_loader, pipeline_loader):
        return {
            "diffusers": SimpleNamespace(
                UNet2DConditionModel=SimpleNamespace(from_pretrained=unet_loader),
                StableDiffusionXLInpaintPipeline=SimpleNamespace(from_pretrained=pipeline_loader),
                DDPMScheduler=Mock(),
            ),
            "diffusers.optimization": SimpleNamespace(get_scheduler=Mock()),
            "peft": SimpleNamespace(PeftModel=Mock(), LoraConfig=Mock(), get_peft_model=Mock()),
        }

    def test_unet_is_loaded_first_and_injected_with_explicit_local_fp16_flags(self):
        calls = []
        unet, pipeline = object(), object()
        def load_unet(path, **kwargs):
            calls.append(("unet", path, kwargs))
            return unet
        def load_pipeline(path, **kwargs):
            calls.append(("pipeline", path, kwargs))
            return pipeline
        config = TrainingConfig(base_model="local/base")
        with patch.dict("sys.modules", self.fake_modules(load_unet, load_pipeline)):
            self.assertIs(_load_inpaint_pipeline(config), pipeline)
        self.assertEqual([entry[0] for entry in calls], ["unet", "pipeline"])
        self.assertEqual(Path(calls[0][1]), Path(config.base_model) / "unet")
        self.assertIs(calls[1][2]["unet"], unet)
        for _, _, kwargs in calls:
            self.assertIs(kwargs["torch_dtype"], torch.float16)
            self.assertEqual(kwargs["variant"], "fp16")
            for key in ("local_files_only", "low_cpu_mem_usage", "use_safetensors"):
                self.assertIs(kwargs[key], True)
            self.assertNotIn("device_map", kwargs)

    def test_unet_failure_stops_before_pipeline_assembly(self):
        unet_loader = Mock(side_effect=OSError("UNet load failed"))
        pipeline_loader = Mock()
        with patch.dict("sys.modules", self.fake_modules(unet_loader, pipeline_loader)):
            with self.assertRaisesRegex(OSError, "UNet load failed"):
                _load_inpaint_pipeline(TrainingConfig())
        pipeline_loader.assert_not_called()

    def test_pipeline_assembly_failure_propagates(self):
        modules = self.fake_modules(Mock(return_value=object()), Mock(side_effect=OSError("assembly failed")))
        with patch.dict("sys.modules", modules):
            with self.assertRaisesRegex(OSError, "assembly failed"):
                _load_inpaint_pipeline(TrainingConfig())

    def test_training_uses_shared_loader_and_failure_cannot_save_success(self):
        modules = self.fake_modules(Mock(), Mock())
        with tempfile.TemporaryDirectory() as directory:
            config = TrainingConfig(output_dir=directory)
            samples = [(Path("input.png"), Path("clean.png"), None, "example")]
            with patch.dict("sys.modules", modules), patch("torch.cuda.is_available", return_value=True), \
                 patch("photo_revival.training.lora_trainer._load_inpaint_pipeline", side_effect=OSError("load failed")) as loader:
                with self.assertRaisesRegex(OSError, "load failed"):
                    train_lora(samples, [], config)
            loader.assert_called_once_with(config)
            self.assertFalse((Path(directory) / "final").exists())
            self.assertFalse((Path(directory) / "training_summary.json").exists())

    def test_evaluation_uses_shared_loader_and_propagates_failure(self):
        config = TrainingConfig()
        with patch.dict("sys.modules", self.fake_modules(Mock(), Mock())), \
             patch("photo_revival.training.lora_trainer._load_inpaint_pipeline", side_effect=OSError("load failed")) as loader:
            with self.assertRaisesRegex(OSError, "load failed"):
                evaluate_checkpoint(Path("checkpoint"), [], config)
        loader.assert_called_once_with(config)


if __name__ == "__main__":
    unittest.main()
