"""Real CPU preprocessing parity plus pipeline integration, without model weights."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageOps
from diffusers import StableDiffusionXLInpaintPipeline
from diffusers.image_processor import VaeImageProcessor

from photo_revival import restoration_inputs as inputs
from photo_revival.training.config import TrainingConfig
from photo_revival.training.lora_trainer import _training_loss, _unified_sample, evaluate_checkpoint
from photo_revival.two_stage_restoration import TwoStageRestorationPipeline


class UnifiedInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def pair(self, size=(123, 237)):
        rng = np.random.default_rng(921)
        clean = Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))
        mask = Image.new("L", size, 0)
        mask.paste(255, (20, 20, 29, size[1]-20))
        condition = Image.composite(Image.new("RGB", size, "white"), clean, mask)
        return condition, clean, mask

    def test_training_matches_real_diffusers_image_and_unet_mask_processing(self):
        processor = VaeImageProcessor(vae_scale_factor=8)
        mask_processor = VaeImageProcessor(vae_scale_factor=8, do_normalize=False,
                                           do_binarize=True, do_convert_grayscale=True)
        for size in ((123, 237), (237, 123), (256, 256)):
            with self.subTest(size=size):
                condition, clean, mask = self.pair(size)
                path = self.root / "mask.png"
                mask.save(path)
                target, training, support, valid, fitted = _unified_sample(condition, clean, path, 256, "cpu")
                work, infer_fit = TwoStageRestorationPipeline._prepare_working_image(condition, 256)
                infer_mask = TwoStageRestorationPipeline._mask_to_working(mask, infer_fit, work.size)
                self.assertEqual(fitted, infer_fit)
                expected_image = processor.preprocess(work, height=work.height, width=work.width)
                expected_support = mask_processor.preprocess(infer_mask, height=work.height, width=work.width)
                torch.testing.assert_close(training, expected_image, rtol=0, atol=0)
                torch.testing.assert_close(support, expected_support, rtol=0, atol=0)
                shape = (work.height//8, work.width//8)
                actual_mask, supervision, validity = inputs.latent_masks(support, shape, valid)
                expected_mask, _ = StableDiffusionXLInpaintPipeline.prepare_mask_latents(
                    SimpleNamespace(vae_scale_factor=8), expected_support, torch.zeros(1, 4, *shape),
                    1, work.height, work.width, torch.float32, "cpu", None, False)
                torch.testing.assert_close(actual_mask, expected_mask, rtol=0, atol=0)
                self.assertEqual(target.shape, training.shape)
                self.assertTrue((supervision >= actual_mask).all())
                torch.testing.assert_close(training*(support < .5), expected_image*(expected_support < .5))
                self.assertGreater(float(validity.sum()), 0)

    def test_thin_line_is_retained_for_loss_without_changing_unet_mask(self):
        mask = torch.zeros(1, 1, 256, 256)
        mask[:, :, :, 1] = 1
        condition, loss_mask, _ = inputs.latent_masks(mask, (32, 32))
        self.assertEqual(float(condition.sum()), 0)
        self.assertEqual(float(loss_mask.sum()), 32)

    def test_flip_occurs_before_padding_and_pair_remains_aligned(self):
        condition, clean, mask = self.pair()
        path = self.root / "mask.png"
        mask.save(path)
        actual = _unified_sample(condition, clean, path, 256, "cpu", flip=True)
        expected = inputs.prepare_pair(ImageOps.mirror(condition), ImageOps.mirror(clean),
                                       ImageOps.mirror(mask), 256)
        torch.testing.assert_close(actual[0], inputs.image_tensor(expected[1]))
        torch.testing.assert_close(actual[1], inputs.image_tensor(expected[0]))
        torch.testing.assert_close(actual[2], inputs.mask_tensor(expected[2]))
        width, _ = actual[-1]
        self.assertEqual(float(actual[3][..., width:].sum()), 0)

    def test_orientation_and_mask_alignment_are_checked(self):
        condition, clean, mask = self.pair()
        for image in (condition, clean, mask):
            image.getexif()[274] = 6
        work, target, support, valid, fitted = inputs.prepare_pair(condition, clean, mask, 256)
        self.assertEqual(fitted[0], 256)
        self.assertEqual(work.size, target.size)
        self.assertEqual(work.size, support.size)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            inputs.prepare_pair(condition, clean, Image.new("L", (12, 12)), 256)
        with self.assertRaisesRegex(ValueError, "binary"):
            inputs.prepare_pair(ImageOps.exif_transpose(condition), ImageOps.exif_transpose(clean),
                                Image.new("L", (237, 123), 128), 256)

    def test_padding_contributes_neither_loss_nor_gradients(self):
        for localized in (True, False):
            with self.subTest(localized=localized):
                prediction = torch.ones(1, 4, 4, 4, requires_grad=True)
                with torch.no_grad():
                    prediction[..., 2:] = 1000
                support = torch.zeros(1, 1, 4, 4)
                support[..., 0, 1] = 1
                valid = torch.zeros_like(support)
                valid[..., :2] = 1
                config = TrainingConfig(mask_normalized_loss=localized, snr_gamma=0)
                scheduler = SimpleNamespace(alphas_cumprod=torch.tensor([.5]), config=SimpleNamespace(prediction_type="epsilon"))
                loss, _ = _training_loss(prediction, torch.zeros_like(prediction), prediction,
                    torch.zeros(1, 3, 32, 32), torch.tensor([0]), scheduler, None, 1, config, None,
                    support, valid)
                self.assertAlmostEqual(float(loss.detach()), 1.05 if localized else 1., places=5)
                loss.backward()
                self.assertEqual(float(prediction.grad[..., 2:].abs().sum()), 0)

    def test_fractional_valid_context_is_normalized_by_its_actual_weight(self):
        prediction = torch.ones(1, 1, 1, 2)
        support = torch.tensor([[[[1., 0.]]]])
        valid = torch.tensor([[[[1., .25]]]])
        scheduler = SimpleNamespace(alphas_cumprod=torch.tensor([.5]), config=SimpleNamespace(prediction_type="epsilon"))
        loss, stats = _training_loss(prediction, torch.zeros_like(prediction), prediction,
            torch.zeros(1, 3, 8, 16), torch.tensor([0]), scheduler, None, 1,
            TrainingConfig(mask_normalized_loss=True, snr_gamma=0), None, support, valid)
        self.assertAlmostEqual(stats["context_mse"], 1)
        self.assertAlmostEqual(float(loss), 1.05, places=5)

    def test_new_config_default_and_old_json_are_distinct(self):
        self.assertEqual(TrainingConfig().preprocessing_version, inputs.UNIFIED)
        path = self.root / "old.json"
        path.write_text(json.dumps({"resolution": 256, "preprocessor": "none"}), encoding="utf-8")
        self.assertEqual(TrainingConfig.from_json(path).preprocessing_version, inputs.LEGACY)
        with self.assertRaisesRegex(ValueError, "legacy SwinIR"):
            TrainingConfig(preprocessor="swinir").validate()
        saved = self.root / "new.json"
        TrainingConfig(resolution=256).save(saved)
        self.assertEqual(TrainingConfig.from_json(saved).preprocessing_version, inputs.UNIFIED)

    def test_resume_cannot_silently_change_preprocessing(self):
        with self.assertRaisesRegex(ValueError, "Resume preprocessing mismatch"):
            inputs.validate_resume_contract(self.root, inputs.UNIFIED, 256)
        inputs.validate_resume_contract(self.root, inputs.LEGACY, 256)
        inputs.save_preprocessing_contract(self.root, inputs.UNIFIED, 256)
        inputs.validate_resume_contract(self.root, inputs.UNIFIED, 256)
        with self.assertRaisesRegex(ValueError, "resolution"):
            inputs.validate_resume_contract(self.root, inputs.UNIFIED, 512)

    def test_checkpoint_resolves_inference_size_and_prevents_silent_transfer(self):
        inputs.save_preprocessing_contract(self.root, inputs.UNIFIED, 256)
        pipeline = TwoStageRestorationPipeline("unused", lora_path=str(self.root), device="cpu")
        condition, _, mask = self.pair()
        calls = []
        def run_sdxl(image, mask, *args):
            calls.append(image.size)
            return image.copy()
        with patch.object(pipeline, "_run_sdxl", side_effect=run_sdxl):
            result = pipeline.run(condition, external_mask=mask, stage2_strength=0)
            self.assertEqual(calls, [(192, 256)])
            self.assertEqual(result["final"].size, condition.size)
            with self.assertRaisesRegex(ValueError, "allow_resolution_mismatch"):
                pipeline.run(condition, external_mask=mask, target_size=512)
            pipeline.run(condition, external_mask=mask, target_size=512,
                         allow_resolution_mismatch=True, stage2_strength=0)
            self.assertEqual(calls[-1], (320, 512))

    def test_unified_load_does_not_eagerly_load_unused_swinir(self):
        inputs.save_preprocessing_contract(self.root, inputs.UNIFIED, 256)
        pipeline = TwoStageRestorationPipeline("unused", lora_path=str(self.root), device="cpu")
        with patch.object(pipeline, "load_swinir") as swinir, patch.object(pipeline, "load_sdxl") as sdxl:
            pipeline.load(load_sdxl=False)
        swinir.assert_not_called()
        sdxl.assert_not_called()

    def test_benchmark_resolves_one_size_before_running_base_and_lora(self):
        from scripts.evaluation.benchmark_restoration import resolve_target_size
        inputs.save_preprocessing_contract(self.root, inputs.UNIFIED, 256)
        args = SimpleNamespace(lora_path=str(self.root), target_size=None)
        self.assertEqual(resolve_target_size(args, ["sdxl", "lora"]), 256)
        self.assertEqual(resolve_target_size(args, ["sdxl"]), 512)
        args.target_size = 512
        with self.assertRaisesRegex(ValueError, "transfer experiment"):
            resolve_target_size(args, ["sdxl", "lora"])
        args.allow_resolution_mismatch = True
        self.assertEqual(resolve_target_size(args, ["sdxl", "lora"]), 512)

    def test_checkpoint_evaluation_projects_and_composites_without_padding_metrics(self):
        condition, clean, mask = self.pair()
        for name, image in (("condition", condition), ("clean", clean), ("mask", mask)):
            image.save(self.root / f"{name}.png")
        calls = []
        class FakePipeline:
            vae_scale_factor = 8
            unet = object()
            def enable_model_cpu_offload(self):
                pass
            def __call__(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(images=[Image.new("RGB", kwargs["image"].size, "black")])
        class FakePeft:
            @staticmethod
            def from_pretrained(unet, *args, **kwargs):
                return unet
        sample = tuple(self.root / f"{name}.png" for name in ("condition", "clean", "mask")) + ("sample",)
        observed = []
        def metric(a, b, **kwargs):
            self.assertEqual(a.shape, (237, 123, 3))
            np.testing.assert_array_equal(b[np.asarray(mask) == 0], np.asarray(condition)[np.asarray(mask) == 0])
            observed.append(True)
            return 1.
        with patch("photo_revival.training.lora_trainer._load_inpaint_pipeline", return_value=FakePipeline()), \
             patch("peft.PeftModel", FakePeft), \
             patch("skimage.metrics.peak_signal_noise_ratio", side_effect=metric), \
             patch("skimage.metrics.structural_similarity", side_effect=metric):
            evaluate_checkpoint(self.root, [sample], TrainingConfig(resolution=256))
        self.assertEqual(len(observed), 2)
        self.assertEqual((calls[0]["height"], calls[0]["width"]), (256, 192))


if __name__ == "__main__":
    unittest.main()
