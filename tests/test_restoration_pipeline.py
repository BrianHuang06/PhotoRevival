"""CPU-only pipeline contracts; fake models never load checkpoints or use CUDA."""

from contextlib import contextmanager
import tempfile
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image, ImageDraw

from photo_revival.two_stage_restoration import TwoStageRestorationPipeline


class RecordingSwinIR(torch.nn.Module):
    def __init__(self, fill=None):
        super().__init__()
        self.inputs = []
        self.fill = fill

    def forward(self, image):
        self.inputs.append(image.clone())
        return image.clone() if self.fill is None else torch.full_like(image, self.fill)


class RecordingSDXL:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(images=[Image.new("RGB", kwargs["image"].size, (240, 180, 60))])


class RecordingSpatialGate:
    def __init__(self):
        self.masks = []
        self.entered = 0

    @contextmanager
    def use_mask(self, mask):
        self.masks.append(mask.clone())
        self.entered += 1
        yield self


def make_pipeline():
    pipeline = TwoStageRestorationPipeline("unused-sdxl", device="cpu")
    pipeline.swinir_model = RecordingSwinIR()
    pipeline.sdxl_pipe = RecordingSDXL()
    return pipeline


def patterned_image(size=(300, 180)):
    width, height = size
    y, x = np.mgrid[:height, :width]
    return Image.fromarray(np.stack((x % 200, y % 160, (x + y) % 220), axis=-1).astype(np.uint8))


class RestorationPipelineTests(unittest.TestCase):
    def test_enhance_only_runs_swinir_without_sdxl_or_detection(self):
        pipeline = make_pipeline()
        original = patterned_image()
        with patch.object(pipeline, "load_sdxl", side_effect=AssertionError("SDXL must not load")), patch.object(
            pipeline, "detect_preview", side_effect=AssertionError("Detection must not run")
        ):
            result = pipeline.run(original, mode="enhance_only", target_size=128)
        self.assertEqual(len(pipeline.swinir_model.inputs), 1)
        self.assertEqual(tuple(pipeline.swinir_model.inputs[0].shape), (1, 3, 128, 128))
        self.assertFalse(pipeline.sdxl_pipe.calls)
        self.assertEqual(result["scratch_mask"].getbbox(), None)
        self.assertTrue(all(image.size == original.size for image in result.values()))

    def test_legacy_positional_run_arguments_still_work(self):
        pipeline = make_pipeline()
        original = patterned_image()
        result = pipeline.run(
            original, 0, 0, False, "repair", "enhance", 7, False, "unused",
            external_mask=Image.new("L", original.size, 255), target_size=128,
        )
        np.testing.assert_array_equal(np.asarray(result["final"]), np.asarray(original))
        self.assertFalse(pipeline.sdxl_pipe.calls)
        self.assertFalse(pipeline.swinir_model.inputs)

    def test_parameters_dimensions_and_binary_mask_reach_both_stages(self):
        pipeline = make_pipeline()
        original = patterned_image()
        result = pipeline.run(
            original, use_swinir=False, external_mask=Image.new("L", original.size, 255),
            target_size=128, stage1_strength=0.6, stage2_strength=0.3,
            guidance_scale=11.5, num_inference_steps=10, seed=123,
        )
        self.assertEqual(len(pipeline.sdxl_pipe.calls), 2)
        first, second = pipeline.sdxl_pipe.calls
        for call in (first, second):
            self.assertEqual((call["width"], call["height"]), (128, 128))
            self.assertEqual(call["image"].size, (128, 128))
            self.assertEqual(call["guidance_scale"], 11.5)
            self.assertEqual(call["num_inference_steps"], 10)
            self.assertEqual(call["generator"].initial_seed(), 123)
        self.assertEqual(first["strength"], 0.6)
        self.assertEqual(second["strength"], 0.3)
        # The 300:180 content becomes 128:77, with unmasked bottom padding.
        self.assertEqual(first["mask_image"].getbbox(), (0, 0, 128, 77))
        self.assertEqual(set(np.unique(first["mask_image"])), {0, 255})
        self.assertEqual(second["mask_image"].getbbox(), (0, 0, 128, 128))
        self.assertTrue(all(image.size == original.size for image in result.values()))

    def test_spatial_lora_uses_the_same_repair_mask_during_inference(self):
        pipeline = make_pipeline()
        gate = RecordingSpatialGate()
        pipeline.spatial_lora_gate = gate
        image = Image.new("RGB", (128, 64), (20, 30, 40))
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).rectangle((8, 8, 15, 15), fill=255)
        pipeline.stage1_repair(image, mask, strength=0.5, num_inference_steps=4)
        self.assertEqual(gate.entered, 1)
        self.assertEqual(tuple(gate.masks[0].shape), (1, 1, 8, 16))
        self.assertGreater(float(gate.masks[0].sum()), 0)

    def test_fitted_content_keeps_aspect_ratio_and_padding_is_removed(self):
        for size, content_size, padded_size in (
            ((300, 180), (128, 77), (128, 128)),
            ((180, 300), (77, 128), (128, 128)),
            ((800, 200), (128, 32), (128, 64)),
        ):
            with self.subTest(size=size):
                image = Image.new("RGB", size, (15, 90, 170))
                working, resized_size = TwoStageRestorationPipeline._prepare_working_image(image, 128)
                self.assertEqual(resized_size, content_size)
                self.assertEqual(working.size, padded_size)
                restored = TwoStageRestorationPipeline._to_original(working, resized_size, size)
                np.testing.assert_array_equal(np.asarray(restored), np.asarray(image))

    def test_local_repair_protects_every_unmasked_original_pixel(self):
        pipeline = make_pipeline()
        original = patterned_image()
        mask = Image.new("L", original.size, 0)
        ImageDraw.Draw(mask).rectangle((70, 45, 190, 130), fill=255)
        result = pipeline.run(
            original, use_swinir=False, external_mask=mask, stage2_strength=0, target_size=128,
        )
        outside = np.asarray(mask) == 0
        for key in ("stage1_repaired", "stage2_enhanced", "final"):
            np.testing.assert_array_equal(np.asarray(result[key])[outside], np.asarray(original)[outside])
        np.testing.assert_array_equal(np.asarray(result["scratch_mask"]), np.asarray(mask))
        self.assertNotEqual(result["final"].getpixel((120, 80)), original.getpixel((120, 80)))
        # The model paints its entire output; the explicit composition protects
        # the working image too, before a subsequent global stage could use it.
        call = pipeline.sdxl_pipe.calls[0]
        direct = pipeline.stage1_repair(call["image"], call["mask_image"])
        working_outside = np.asarray(call["mask_image"]) == 0
        np.testing.assert_array_equal(np.asarray(direct)[working_outside], np.asarray(call["image"])[working_outside])

    def test_external_mask_size_is_validated_before_loading_models(self):
        pipeline = make_pipeline()
        with patch.object(pipeline, "load_swinir") as load_swinir, patch.object(pipeline, "load_sdxl") as load_sdxl:
            with self.assertRaisesRegex(ValueError, "original image dimensions"):
                pipeline.run(patterned_image(), external_mask=Image.new("L", (20, 20)), target_size=128)
            load_swinir.assert_not_called()
            load_sdxl.assert_not_called()

    def test_preview_and_restore_detect_the_same_original_without_diffusion_resize(self):
        pipeline = make_pipeline()
        pipeline.swinir_model = RecordingSwinIR(fill=0)
        original = Image.new("RGB", (300, 180), (140, 140, 140))
        detector_inputs = []
        sensitivities = []

        def detector_factory(sensitivity):
            sensitivities.append(sensitivity)

            def detect(array):
                detector_inputs.append(array.copy())
                mask = np.zeros(array.shape[:2], dtype=np.uint8)
                mask[10:30, 20:60] = 255
                return mask

            return SimpleNamespace(detect=detect)

        with patch("photo_revival.two_stage_restoration.ScratchDetector", side_effect=detector_factory):
            preview = pipeline.detect_preview(original, sensitivity=0.7, target_size=128)
            result = pipeline.run(
                original, stage1_strength=0, stage2_strength=0,
                detection_sensitivity=0.7, target_size=128,
            )
        self.assertEqual(sensitivities, [0.7, 0.7])
        self.assertEqual(detector_inputs[0].shape, (180, 300, 3))
        self.assertTrue(np.all(detector_inputs[0] == 140))
        np.testing.assert_array_equal(detector_inputs[0], detector_inputs[1])
        np.testing.assert_array_equal(np.asarray(preview), np.asarray(result["scratch_mask"]))

    def test_zero_or_substep_strength_skips_sdxl_loading(self):
        for strength in (0, 0.01):
            with self.subTest(strength=strength):
                pipeline = make_pipeline()
                original = patterned_image()
                with patch.object(pipeline, "load_sdxl", side_effect=AssertionError("SDXL must not load")):
                    result = pipeline.run(
                        original, use_swinir=False, stage1_strength=strength, stage2_strength=strength,
                        num_inference_steps=25, external_mask=Image.new("L", original.size, 255), target_size=128,
                    )
                np.testing.assert_array_equal(np.asarray(result["final"]), np.asarray(original))
                self.assertFalse(pipeline.sdxl_pipe.calls)

    def test_automatic_preview_is_independent_of_diffusion_resolution(self):
        original = Image.new("RGB", (640, 400), (120, 120, 120))
        ImageDraw.Draw(original).line((70, 40, 550, 340), fill=(235, 235, 235), width=3)
        with patch("photo_revival.learned_scratch_detection._load_model", return_value=(object(), {})), patch(
            "photo_revival.learned_scratch_detection.LearnedScratchDetector._predict",
            side_effect=lambda model, gray: (gray > 200).astype(np.float32),
        ):
            small = TwoStageRestorationPipeline.detect_preview(original, target_size=128)
            large = TwoStageRestorationPipeline.detect_preview(original, target_size=1024)
        np.testing.assert_array_equal(np.asarray(small), np.asarray(large))
        self.assertEqual(small.size, original.size)
        self.assertTrue(small.getbbox())
        with self.assertRaisesRegex(ValueError, "PIL image"):
            TwoStageRestorationPipeline.detect_preview(np.asarray(original))

    def test_one_step_strength_boundary_runs_and_invalid_steps_fail(self):
        pipeline = make_pipeline()
        original = Image.new("RGB", (128, 64), (30, 40, 50))
        pipeline.run(
            original, use_swinir=False, stage1_strength=0.04, stage2_strength=0,
            num_inference_steps=25, external_mask=Image.new("L", original.size, 255), target_size=128,
        )
        self.assertEqual(len(pipeline.sdxl_pipe.calls), 1)
        for invalid in (0, -1, 1.5, True):
            with self.subTest(steps=invalid), self.assertRaisesRegex(ValueError, "positive integer"):
                pipeline.run(original, num_inference_steps=invalid)

    def test_empty_mask_skips_local_sdxl_and_blend_factor_is_applied(self):
        original = Image.new("RGB", (128, 64), (20, 40, 60))
        pipeline = make_pipeline()
        result = pipeline.run(
            original, use_swinir=False, external_mask=Image.new("L", original.size, 0),
            stage2_strength=0, target_size=128,
        )
        self.assertFalse(pipeline.sdxl_pipe.calls)
        np.testing.assert_array_equal(np.asarray(result["final"]), np.asarray(original))
        for blend in (0, 0.25, 1):
            with self.subTest(blend=blend):
                result = pipeline.run(
                    original, use_swinir=False, external_mask=Image.new("L", original.size, 255),
                    stage2_strength=0, blend_factor=blend, target_size=128,
                )
                expected = Image.blend(original, Image.new("RGB", original.size, (240, 180, 60)), blend)
                np.testing.assert_array_equal(np.asarray(result["final"]), np.asarray(expected))

    def test_load_without_sdxl_and_repeated_loads_keep_existing_models(self):
        pipeline = make_pipeline()
        swinir = pipeline.swinir_model
        sdxl = pipeline.sdxl_pipe
        pipeline.sdxl_pipe = None
        with patch.object(pipeline, "load_sdxl", side_effect=AssertionError("SDXL must not load")):
            self.assertIs(pipeline.load(load_sdxl=False), pipeline)
        self.assertIs(pipeline.swinir_model, swinir)
        self.assertIsNone(pipeline.sdxl_pipe)
        pipeline.sdxl_pipe = sdxl
        self.assertIs(pipeline.load(), pipeline)
        self.assertIs(pipeline.swinir_model, swinir)
        self.assertIs(pipeline.sdxl_pipe, sdxl)

    def test_missing_local_weights_raise_without_network_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline = TwoStageRestorationPipeline(
                str(Path(directory) / "missing-sdxl"),
                swinir_model_path=str(Path(directory) / "missing-swinir.pth"), device="cpu",
            )
            with self.assertRaisesRegex(FileNotFoundError, "SwinIR weights not found"):
                pipeline.load(load_sdxl=False)
            with self.assertRaisesRegex(FileNotFoundError, "Local SDXL"):
                pipeline.load_sdxl()
            self.assertIsNone(pipeline.swinir_model)
            self.assertIsNone(pipeline.sdxl_pipe)

    def test_incompatible_swinir_weights_fail_without_publishing_model(self):
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "wrong-architecture.pth"
            weights.touch()
            model = Mock()
            model.load_state_dict.side_effect = RuntimeError("size mismatch")
            module = SimpleNamespace(SwinIR=Mock(return_value=model))
            spec = SimpleNamespace(loader=SimpleNamespace(exec_module=Mock()))
            pipeline = TwoStageRestorationPipeline("unused", swinir_model_path=str(weights), device="cpu")
            with patch("importlib.util.spec_from_file_location", return_value=spec), patch(
                "importlib.util.module_from_spec", return_value=module
            ), patch("photo_revival.two_stage_restoration.torch.load", return_value={"weight": torch.zeros(1)}):
                with self.assertRaisesRegex(RuntimeError, "incompatible with the DiffBIR architecture"):
                    pipeline.load_swinir()
            self.assertIsNone(pipeline.swinir_model)

    def test_sdxl_loads_unet_first_and_injects_it_without_loading_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            order = []
            unet = object()
            loaded_pipe = Mock()

            def load_unet(*args, **kwargs):
                order.append("unet")
                return unet

            def load_pipeline(*args, **kwargs):
                order.append("pipeline")
                self.assertIs(kwargs["unet"], unet)
                return loaded_pipe

            unet_loader = Mock(side_effect=load_unet)
            pipeline_loader = Mock(side_effect=load_pipeline)
            fake_diffusers = SimpleNamespace(
                UNet2DConditionModel=SimpleNamespace(from_pretrained=unet_loader),
                StableDiffusionXLInpaintPipeline=SimpleNamespace(from_pretrained=pipeline_loader),
            )
            pipeline = TwoStageRestorationPipeline(directory, device="cpu")
            with patch.dict(sys.modules, {"diffusers": fake_diffusers}):
                self.assertIs(pipeline.load_sdxl(), pipeline)
                self.assertIs(pipeline.load_sdxl(), pipeline)
            self.assertEqual(order, ["unet", "pipeline"])
            unet_loader.assert_called_once_with(
                str(Path(directory) / "unet"), torch_dtype=torch.float32, variant="fp16",
                local_files_only=True, low_cpu_mem_usage=True, use_safetensors=True,
            )
            pipeline_loader.assert_called_once_with(
                directory, torch_dtype=torch.float32, variant=None, local_files_only=True,
                low_cpu_mem_usage=True, use_safetensors=True, unet=unet,
            )
            loaded_pipe.to.assert_called_once_with("cpu")
            self.assertIs(pipeline.sdxl_pipe, loaded_pipe)

    def test_sdxl_component_loading_failures_never_publish_partial_pipeline(self):
        for failing_component in ("unet", "pipeline", "placement"):
            with self.subTest(component=failing_component), tempfile.TemporaryDirectory() as directory:
                loaded_pipe = Mock()
                unet_loader = Mock(return_value=object())
                pipeline_loader = Mock(return_value=loaded_pipe)
                failing_call = {
                    "unet": unet_loader, "pipeline": pipeline_loader, "placement": loaded_pipe.to,
                }[failing_component]
                failing_call.side_effect = RuntimeError(f"fake {failing_component} failure")
                fake_diffusers = SimpleNamespace(
                    UNet2DConditionModel=SimpleNamespace(from_pretrained=unet_loader),
                    StableDiffusionXLInpaintPipeline=SimpleNamespace(from_pretrained=pipeline_loader),
                )
                pipeline = TwoStageRestorationPipeline(directory, device="cpu")
                with patch.dict(sys.modules, {"diffusers": fake_diffusers}):
                    with self.assertRaisesRegex(RuntimeError, "fake .* failure"):
                        pipeline.load_sdxl()
                    self.assertIsNone(pipeline.sdxl_pipe)
                    if failing_component == "unet":
                        pipeline_loader.assert_not_called()
                    # A subsequent attempt must actually load again, not return
                    # a half-initialized object left by the failed attempt.
                    failing_call.side_effect = None
                    pipeline.load_sdxl()
                self.assertIs(pipeline.sdxl_pipe, loaded_pipe)
                self.assertEqual(unet_loader.call_count, 2)


if __name__ == "__main__":
    unittest.main()
