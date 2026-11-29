"""Leakage, supervision, and held-out split safety tests (no models or GPU)."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from photo_revival.training.config import TrainingConfig
from photo_revival.training.manifest import REQUIRED_COLUMNS, load_manifest
from photo_revival.training.preprocessing import preprocessing_cache_key
from scripts.training.train_lora import prepare_manifest_splits, build_config, parse_args


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.rows = []
        for index, split in enumerate(("train", "validation", "test")):
            clean = np.full((32, 40, 3), 40 + index * 40, dtype=np.uint8)
            degraded = clean.copy()
            degraded[5:9, 4:20] = 255
            mask = np.zeros((32, 40), dtype=np.uint8)
            mask[5:9, 4:20] = 255
            for name, image in (("clean", clean), ("degraded", degraded), ("mask", mask)):
                Image.fromarray(image).save(self.root / f"{index}_{name}.png")
            self.rows.append(dict(sample_id=f"sample_{index}", source_id=f"source_{index}",
                content_group=f"group_{index}", split=split, degraded_path=f"{index}_degraded.png",
                clean_path=f"{index}_clean.png", mask_path=f"{index}_mask.png",
                task_kind="local_restoration", seed="42", metadata_path="", review_status="human_reviewed"))

    def tearDown(self):
        self.directory.cleanup()

    def manifest(self):
        path = self.root / "manifest.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted(REQUIRED_COLUMNS))
            writer.writeheader()
            writer.writerows(self.rows)
        return path

    def test_explicit_splits_and_relative_paths(self):
        splits = load_manifest(self.manifest())
        self.assertEqual([len(splits[key]) for key in ("train", "validation", "test")], [1, 1, 1])
        self.assertTrue(splits["train"][0].clean_path.is_absolute())
        self.assertAlmostEqual(splits["train"][0].mask_coverage, 64 / 1280)

    def test_source_or_group_leakage_rejected(self):
        for field in ("source_id", "content_group"):
            with self.subTest(field=field):
                old = self.rows[1][field]
                self.rows[1][field] = self.rows[0][field]
                with self.assertRaisesRegex(ValueError, "Cross-split leakage"):
                    load_manifest(self.manifest())
                self.rows[1][field] = old

    def test_same_decoded_pixels_cannot_cross_splits_under_different_names(self):
        with Image.open(self.root / "0_clean.png") as image:
            image.save(self.root / "1_clean.png", compress_level=0)
        with self.assertRaisesRegex(ValueError, "decoded_image_sha256"):
            load_manifest(self.manifest())

    def test_dimension_mismatch_rejected(self):
        Image.new("RGB", (41, 32), "red").save(self.root / "0_degraded.png")
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            load_manifest(self.manifest())

    def test_mask_is_required_binary_nonempty_local_and_aligned(self):
        for size, value, expected in (((40, 32), 0, "nonempty"), ((40, 32), 255, "full white"),
                                       ((40, 32), 127, "binary"), ((41, 32), 255, "dimensions")):
            with self.subTest(size=size, value=value):
                Image.new("L", size, value).save(self.root / "0_mask.png")
                with self.assertRaisesRegex(ValueError, expected):
                    load_manifest(self.manifest())

    def test_unreviewed_rejected_and_assistant_review_requires_smoke(self):
        self.rows[0]["review_status"] = "unreviewed"
        with self.assertRaisesRegex(ValueError, "review_status"):
            load_manifest(self.manifest(), allow_assistant_visual=True)
        self.rows[0]["review_status"] = "assistant_visual"
        with self.assertRaisesRegex(ValueError, "smoke"):
            load_manifest(self.manifest())
        self.assertEqual(len(load_manifest(self.manifest(), allow_assistant_visual=True)["train"]), 1)

    def test_test_split_is_never_preprocessed_for_training(self):
        config = TrainingConfig(manifest=str(self.manifest()), preprocessor="none", mask_mode="external")
        observed = []
        def fake_prepare(pairs, *args):
            observed.extend(pair[2] for pair in pairs)
            return pairs.copy()
        with patch("photo_revival.training.preprocessing.prepare_condition_images", fake_prepare):
            train, validation, splits = prepare_manifest_splits(config)
        self.assertEqual(observed, ["sample_0", "sample_1"])
        self.assertEqual(train[0][3], "sample_0")
        self.assertEqual(validation[0][3], "sample_1")
        self.assertEqual(splits["test"][0].sample_id, "sample_2")

    def test_cli_smoke_enforces_external_masks_and_bounded_defaults(self):
        with patch("sys.argv", ["train_lora", "--manifest", str(self.manifest()), "--smoke"]):
            config = build_config(parse_args())
        self.assertEqual((config.mask_mode, config.preprocessor, config.max_train_steps, config.resolution),
                         ("external", "none", 2, 256))
        self.assertFalse(config.use_ema)

    def test_explicit_assistant_visual_pilot_opt_in_is_recorded(self):
        with patch("sys.argv", [
            "train_lora", "--manifest", str(self.manifest()),
            "--allow-assistant-visual", "--max-train-steps", "100",
        ]):
            config = build_config(parse_args())
        self.assertTrue(config.allow_assistant_visual)
        self.assertFalse(config.smoke)
        self.assertEqual(config.max_train_steps, 100)
        self.assertEqual(config.mask_mode, "external")

    def test_optimizer_step_checkpoints_are_explicit_and_bounded(self):
        with patch("sys.argv", [
            "train_lora", "--manifest", str(self.manifest()), "--smoke",
            "--max-train-steps", "3", "--checkpoint-steps", "1", "2",
        ]):
            config = build_config(parse_args())
        self.assertEqual(config.checkpoint_steps, [1, 2])
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            TrainingConfig(max_train_steps=2, checkpoint_steps=[3]).validate()

    def test_spatial_lora_cli_is_explicit_and_uses_manifest_mask(self):
        with patch("sys.argv", [
            "train_lora", "--manifest", str(self.manifest()), "--smoke", "--spatial-lora",
        ]):
            config = build_config(parse_args())
        self.assertTrue(config.spatial_lora)
        self.assertEqual(config.mask_mode, "external")

    def test_local_loss_and_parameter_matched_targets_are_explicit(self):
        with patch("sys.argv", [
            "train_lora", "--manifest", str(self.manifest()), "--smoke",
            "--mask-normalized-loss", "--mask-context-weight", "0.05",
            "--lora-targets", "q_out",
        ]):
            config = build_config(parse_args())
        self.assertTrue(config.mask_normalized_loss)
        self.assertEqual(config.mask_context_weight, 0.05)
        self.assertEqual(config.lora_targets, "q_out")

    def test_assistant_visual_pilot_opt_in_loads_without_relabelling(self):
        self.rows[0]["review_status"] = "assistant_visual"
        config = TrainingConfig(
            manifest=str(self.manifest()),
            preprocessor="none",
            mask_mode="external",
            allow_assistant_visual=True,
        )
        with patch(
            "photo_revival.training.preprocessing.prepare_condition_images",
            side_effect=lambda pairs, *args: pairs.copy(),
        ):
            train, _, _ = prepare_manifest_splits(config)
        self.assertEqual(train[0][3], "sample_0")

    def test_cache_key_changes_for_input_weights_and_resolution(self):
        weights = self.root / "weights.pth"
        weights.write_bytes(b"first fake test weights")
        image = self.root / "0_degraded.png"
        first = preprocessing_cache_key(image, {"resolution": 256}, weights)
        self.assertEqual(first, preprocessing_cache_key(image, {"resolution": 256}, weights))
        self.assertNotEqual(first, preprocessing_cache_key(image, {"resolution": 512}, weights))
        weights.write_bytes(b"second and different fake test weights")
        self.assertNotEqual(first, preprocessing_cache_key(image, {"resolution": 256}, weights))
        changed_weights = preprocessing_cache_key(image, {"resolution": 256}, weights)
        Image.new("RGB", (40, 32), "blue").save(image)
        self.assertNotEqual(changed_weights, preprocessing_cache_key(image, {"resolution": 256}, weights))


if __name__ == "__main__":
    unittest.main()
