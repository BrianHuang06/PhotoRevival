"""Evaluation integrity tests, including an actual CPU-only input benchmark."""

import ast
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.evaluation.benchmark_restoration import paired_metrics, run_benchmark, parse_args


class BenchmarkTests(unittest.TestCase):
    def test_cli_parameter_names_and_types_match_runner(self):
        with patch("sys.argv", ["benchmark_restoration", "--real-dir", "MarkedImages",
            "--methods", "input,sdxl,lora", "--split", "validation", "--dataset-class", "all",
            "--sample-ids", "example", "--limit", "2", "--lora-path", "weights/lora",
            "--target-size", "256", "--num-inference-steps", "10", "--strength", "0.4",
            "--guidance-scale", "6", "--blend-factor", "0.8", "--detection-sensitivity", "0.3",
            "--seed", "817", "--allow-assistant-visual"]):
            args = parse_args()
        self.assertEqual((args.real_dir, args.manifest, args.sample_ids), ("MarkedImages", None, "example"))
        self.assertEqual((args.limit, args.target_size, args.num_inference_steps, args.seed), (2, 256, 10, 817))
        self.assertEqual((args.strength, args.guidance_scale, args.blend_factor, args.detection_sensitivity),
                         (0.4, 6.0, 0.8, 0.3))
        self.assertTrue(args.allow_assistant_visual)

    def test_real_input_never_receives_full_reference_scores(self):
        result = paired_metrics(None, Image.new("RGB", (20, 10), "red"))
        self.assertFalse(result["full_reference_available"])
        self.assertIsNone(result["psnr_db"])
        self.assertIsNone(result["ssim"])
        self.assertNotIn("dice", result)

    def test_perfect_and_local_scores(self):
        reference = Image.new("RGB", (16, 16), (100, 100, 100))
        result = paired_metrics(reference, reference)
        self.assertTrue(result["psnr_infinite"])
        self.assertEqual(result["ssim"], 1)
        output = reference.copy()
        output.putpixel((4, 4), (110, 110, 110))
        mask = Image.new("L", reference.size, 0)
        mask.putpixel((4, 4), 255)
        result = paired_metrics(reference, output, mask)
        self.assertEqual(result["masked_mse"], 100)
        self.assertEqual(result["outside_mask_mae"], 0)

    def test_input_only_writes_json_csv_and_comparison_without_loading_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / "real"
            image_dir.mkdir()
            Image.new("RGB", (60, 25), "red").save(image_dir / "portrait.png")
            args = Namespace(manifest=None, real_dir=str(image_dir), split="all", dataset_class="all",
                sample_ids=None, allow_assistant_visual=False, limit=1, methods="input", output_dir=str(root / "results"),
                lora_path=None, base_model="missing-model-should-not-load", swinir_weights="missing-swinir",
                device="cpu", seed=42, strength=0.4, guidance_scale=7.5, num_inference_steps=20,
                target_size=256, blend_factor=1.0, detection_sensitivity=0.5)
            with patch.dict("sys.modules", {"photo_revival.two_stage_restoration": None}):
                output = run_benchmark(args)
            rows = json.loads((output / "per_image.json").read_text(encoding="utf-8"))
            self.assertEqual(rows[0]["status"], "ok")
            self.assertEqual((rows[0]["width"], rows[0]["height"]), (60, 25))
            self.assertIsNone(rows[0]["psnr_db"])
            self.assertTrue((output / "per_image.csv").exists())
            self.assertEqual(len(list((output / "comparisons").glob("*.png"))), 1)
            with self.assertRaisesRegex(FileExistsError, "empty directory"):
                run_benchmark(args)

    def test_niqe_import_failure_is_unavailable_not_a_fake_number(self):
        # Extract only this legacy function to avoid unrelated import-time directory writes.
        path = Path(__file__).resolve().parents[1] / "scripts/evaluation/restore_and_evaluate.py"
        source = ast.parse(path.read_text(encoding="utf-8"))
        function = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "compute_niqe")
        namespace = {"np": np}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        with patch.dict("sys.modules", {"piq": None}):
            value, reason = namespace["compute_niqe"](np.zeros((32, 32, 3), dtype=np.uint8))
        self.assertIsNone(value)
        self.assertIn("NIQE unavailable", reason)

    def test_sdxl_lora_share_exact_mask_seed_and_parameters(self):
        calls = []
        class FakePipeline:
            def __init__(self, **kwargs):
                self.lora = kwargs["lora_path"]
            def load_sdxl(self):
                pass
            def cleanup(self):
                pass
            def detect_preview(self, image, **kwargs):
                return Image.new("L", image.size, 255)
            def run(self, image, **kwargs):
                calls.append(kwargs)
                return {"final": image.copy()}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / "real"
            image_dir.mkdir()
            Image.new("RGB", (60, 25), "red").save(image_dir / "portrait.png")
            args = Namespace(manifest=None, real_dir=str(image_dir), split="all", dataset_class="all",
                sample_ids=None, allow_assistant_visual=False, limit=1, methods="sdxl,lora", output_dir=str(root / "results"),
                lora_path=str(root), base_model="fake", swinir_weights="must-not-load", device="cpu", seed=817,
                strength=0.4, guidance_scale=6.0, num_inference_steps=20, target_size=256,
                blend_factor=0.7, detection_sensitivity=0.4)
            fake = SimpleNamespace(TwoStageRestorationPipeline=FakePipeline)
            with patch.dict("sys.modules", {"photo_revival.two_stage_restoration": fake}):
                run_benchmark(args)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["external_mask"].tobytes(), calls[1]["external_mask"].tobytes())
        for key in ("seed", "guidance_scale", "num_inference_steps", "stage1_strength", "blend_factor"):
            self.assertEqual(calls[0][key], calls[1][key])
        self.assertEqual(calls[0]["stage2_strength"], 0)
        self.assertFalse(calls[0]["use_swinir"])


if __name__ == "__main__":
    unittest.main()
