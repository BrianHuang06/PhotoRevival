"""Dataset boundary, approval, split and synthetic-mask contract tests."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from photo_revival.datasets import (
    DAMAGE_LABELS, REVIEW_FIELDS, assert_group_splits, load_marked_dataset,
    read_csv, read_target_reviews, resolve_relative_path, sha256, write_csv,
)
from scripts.data.generate_restoration_pairs import (
    audit_pair, fit_target, generate_release, local_degradation, sample_seed,
    texture_local_degradation, texture_sample_seed,
)
from scripts.data.prepare_marked_dataset import prepare


class MarkedDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "MarkedImages"
        self.root.mkdir()
        self.work = self.base / "work"
        self.index = []
        self.damage = []
        self.fixture_specs = [
            ("clean_near_000583", "source_a", "train"),
            ("clean_near_000585", "source_b", "train"),
            ("clean_near_000100", "source_c", "validation"),
            ("clean_near_000101", "source_d", "test"),
        ]
        for number, (dataset_id, source_id, split) in enumerate(self.fixture_specs):
            filename = f"dataset_images/clean_near/{dataset_id}.png"
            path = self.root / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            values = np.zeros((90, 120, 3), dtype=np.uint8)
            values[:, :, 0] = np.arange(120, dtype=np.uint8)[None, :]
            values[:, :, 1] = np.arange(90, dtype=np.uint8)[:, None]
            values[:, :, 2] = 90 + number * 20
            Image.fromarray(values).save(path)
            labels = {f"damage_{label}": "0" for label in DAMAGE_LABELS}
            self.index.append({
                "dataset_id": dataset_id, "source_id": source_id, "split": split,
                "dataset_class": "clean_near", "export_path": filename, "width": "120", "height": "90",
                "color_mode": "RGB", "quality_label": "existing_damage", "dataset_kind": "real_damaged",
                "provider": "fixture collection", "content_type": "single_portrait", **labels,
            })
            self.damage.append({"source_id": source_id, "color_mode": "black_white", "damage_label_method": "algorithm_fixture", **labels})
        self.write_package_csvs()
        self.reviews = self.base / "reviews.csv"
        self.write_reviews(approved=False)

    def write_package_csvs(self):
        write_csv(self.root / "indexes/dataset_index.csv", self.index, list(self.index[0]))
        write_csv(self.root / "labels/damage_labels.csv", self.damage, list(self.damage[0]))

    def write_reviews(self, approved=True):
        rows = [{"dataset_id": row["dataset_id"], "target_approved": "1" if approved else "", "reviewer": "test assistant" if approved else "", "review_method": "assistant_visual" if approved else "", "notes": "fixture only"} for row in self.index]
        write_csv(self.reviews, rows, REVIEW_FIELDS)

    def test_package_path_rejects_escape_and_absolute_paths(self):
        for value in ("../outside.png", "a/../../outside.png", "..\\outside.png", "/tmp/image.png", "C:/outside.png", "C:relative.png", "\\\\server\\share\\image.png", "", "."):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_relative_path(self.root, value, must_exist=False)
        path = resolve_relative_path(self.root, self.index[0]["export_path"])
        self.assertTrue(path.is_file())

    def test_package_path_rejects_symlink_escape_when_supported(self):
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "file.txt").write_text("outside")
        try:
            (self.root / "linked").symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("Creating symlinks requires privileges on this Windows host")
        with self.assertRaises(ValueError):
            resolve_relative_path(self.root, "linked/file.txt")

    def test_adapter_preserves_annotations_color_semantics_and_groups(self):
        samples = load_marked_dataset(self.root)
        by_id = {sample.dataset_id: sample for sample in samples}
        self.assertEqual(by_id["clean_near_000100"].split, "validation")
        self.assertEqual(by_id["clean_near_000101"].split, "test")
        self.assertEqual(samples[0].index_record["color_mode"], "RGB")
        self.assertEqual(samples[0].damage_record["color_mode"], "black_white")
        self.assertEqual(samples[0].index_record["quality_label"], "existing_damage")
        self.assertEqual(by_id["clean_near_000583"].content_group, by_id["clean_near_000585"].content_group)
        assert_group_splits(samples)

    def test_mismatched_damage_annotations_are_rejected(self):
        self.damage[0]["damage_scratch"] = "1"
        self.write_package_csvs()
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            load_marked_dataset(self.root)

    def test_duplicate_group_cannot_cross_splits(self):
        self.index[1]["split"] = "validation"
        self.write_package_csvs()
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            assert_group_splits(load_marked_dataset(self.root))

    def test_all_zero_labels_do_not_approve_clean_targets(self):
        samples = load_marked_dataset(self.root)
        self.assertEqual(read_target_reviews(self.reviews, samples), {})
        release = self.work / "unapproved"
        with self.assertRaisesRegex(ValueError, "No explicitly approved"):
            generate_release(self.root, self.reviews, release, resolution=64)
        self.assertFalse(release.exists())
        self.assertFalse(release.with_name(release.name + ".incomplete").exists())

    def test_approval_requires_review_identity_and_method(self):
        self.write_reviews()
        rows = read_csv(self.reviews)
        rows[0]["reviewer"] = ""
        write_csv(self.reviews, rows, REVIEW_FIELDS)
        with self.assertRaisesRegex(ValueError, "reviewer"):
            read_target_reviews(self.reviews, load_marked_dataset(self.root))

    def test_preparation_preserves_existing_reviews(self):
        prepare(self.root, self.work)
        rows = read_csv(self.work / "reviews.csv")
        rows[0].update(target_approved="0", reviewer="test person", review_method="human_visual", notes="keep this decision")
        write_csv(self.work / "reviews.csv", rows, REVIEW_FIELDS)
        before = (self.work / "reviews.csv").read_bytes()
        prepare(self.root, self.work)
        self.assertEqual((self.work / "reviews.csv").read_bytes(), before)
        self.assertNotIn("test", {row["split"] for row in read_csv(self.work / "candidates.csv")})
        adapter = read_csv(self.work / "manifest.csv")
        self.assertEqual(json.loads(adapter[0]["original_index_json"]), self.index[0])
        self.assertEqual(json.loads(adapter[0]["original_damage_json"]), self.damage[0])

    def test_candidate_expansion_appends_without_losing_review_decisions(self):
        prepare(self.root, self.work, train_candidates=0, validation_candidates=1)
        rows = read_csv(self.work / "reviews.csv")
        self.assertEqual(len(rows), 1)
        rows[0].update(
            target_approved="1", reviewer="test person",
            review_method="human_visual", notes="preserve during expansion",
        )
        write_csv(self.work / "reviews.csv", rows, REVIEW_FIELDS)
        prepare(
            self.root, self.work,
            train_candidates=2, validation_candidates=1,
            expand_candidates=True, page_size=1,
        )
        expanded = read_csv(self.work / "reviews.csv")
        self.assertEqual(len(expanded), 2)  # one duplicate train content group is skipped
        preserved = next(row for row in expanded if row["dataset_id"] == rows[0]["dataset_id"])
        self.assertEqual(preserved["target_approved"], "1")
        self.assertEqual(preserved["notes"], "preserve during expansion")
        self.assertNotIn("test", {row["split"] for row in read_csv(self.work / "candidates.csv")})

    def test_local_alpha_mask_and_seed_reproduction(self):
        with Image.open(self.root / self.index[0]["export_path"]) as original:
            target, _ = fit_target(original, 64)
        for level in ("light", "medium", "heavy"):
            seed = sample_seed(123, self.index[0]["dataset_id"], level)
            first = local_degradation(target, seed, level)
            second = local_degradation(target, seed, level)
            for a, b in zip(first[:3], second[:3]):
                self.assertEqual(a.tobytes(), b.tobytes())
            self.assertEqual(first[3], second[3])
            degraded, mask, alpha, params = first
            self.assertEqual(set(np.unique(np.asarray(mask))), {0, 255})
            self.assertTrue(np.array_equal(np.asarray(mask) > 0, np.asarray(alpha) > 0))
            outside = np.asarray(mask) == 0
            self.assertTrue(np.array_equal(np.asarray(target)[outside], np.asarray(degraded)[outside]))
            self.assertGreaterEqual(params["mask_coverage"], .01)
            self.assertLessEqual(params["mask_coverage"], .35)

    def test_texture_damage_is_reproducible_local_and_release_does_not_copy_sources(self):
        texture_dir = self.base / "textures"
        texture_dir.mkdir()
        texture_values = np.zeros((180, 200), dtype=np.uint8)
        texture_values[15:165:7, :] = 150
        texture_values[:, 20:180:19] = 235
        texture_values[60:115, 80:145] = 90
        texture_path = texture_dir / "grunge.png"
        Image.fromarray(texture_values).save(texture_path)
        (texture_dir / "License.txt").write_text("fixture license\n", encoding="utf-8")
        with Image.open(self.root / self.index[0]["export_path"]) as original:
            target, _ = fit_target(original, 64)
        for level in ("light", "medium", "heavy"):
            seed = texture_sample_seed(123, self.index[0]["dataset_id"], level, 0)
            first = texture_local_degradation(target, texture_path, seed, level)
            second = texture_local_degradation(target, texture_path, seed, level)
            for a, b in zip(first[:3], second[:3]):
                self.assertEqual(a.tobytes(), b.tobytes())
            self.assertEqual(first[3], second[3])
            degraded, mask, alpha, params = first
            outside = np.asarray(mask) == 0
            self.assertTrue(np.array_equal(np.asarray(target)[outside], np.asarray(degraded)[outside]))
            self.assertTrue(np.array_equal(np.asarray(mask) > 0, np.asarray(alpha) > 0))
            self.assertEqual(params["texture"]["filename"], "grunge.png")

        self.write_reviews()
        first_release_seed = texture_sample_seed(20260906, "clean_near_000583", "light", 0)
        blank_name = "0_blank.png" if first_release_seed % 2 == 0 else "z_blank.png"
        blank_path = texture_dir / blank_name
        Image.fromarray(np.zeros((180, 200), dtype=np.uint8)).save(blank_path)
        output = self.work / "texture_release"
        audit = generate_release(
            self.root, self.reviews, output, resolution=64,
            degradation_mode="texture", texture_dir=texture_dir, variants_per_level=2,
        )
        self.assertEqual(audit["pair_count"], 12)
        self.assertEqual(audit["degradation_mode"], "texture")
        self.assertGreater(audit["texture_source"]["low_contrast_attempts_skipped"], 0)
        self.assertFalse(audit["texture_source"]["raw_textures_copied_to_release"])
        self.assertFalse(any(path.name == texture_path.name for path in output.rglob("*")))
        self.assertFalse(any(path.name == blank_path.name for path in output.rglob("*")))
        rows = read_csv(output / "manifest.csv")
        self.assertEqual(len({row["sample_id"] for row in rows}), 12)
        metadata = json.loads((output / rows[0]["metadata_path"]).read_text(encoding="utf-8"))
        self.assertEqual(metadata["degradation"]["texture"]["sha256"], sha256(texture_path))

    def test_release_preserves_split_and_protects_sources(self):
        self.write_reviews()
        original_hashes = {str(path): sha256(path) for path in self.root.rglob("*") if path.is_file()}
        output = self.work / "release_one"
        audit = generate_release(self.root, self.reviews, output, resolution=64)
        self.assertEqual(audit["source_photo_count"], 2)
        self.assertEqual(audit["pair_count"], 6)
        self.assertEqual(audit["split_counts"], {"train": 3, "validation": 3})
        self.assertEqual(audit["skipped_duplicate_group_dataset_ids"], ["clean_near_000585"])
        rows = read_csv(output / "manifest.csv")
        self.assertEqual({row["review_status"] for row in rows}, {"assistant_visual"})
        self.assertNotIn("test", {row["split"] for row in rows})
        for row in rows:
            metadata = json.loads((output / row["metadata_path"]).read_text(encoding="utf-8"))
            check = audit_pair(output / row["clean_path"], output / row["degraded_path"], output / row["mask_path"], output / metadata["local_alpha_path"])
            self.assertEqual(check["outside_mask_changed_pixels"], 0)
        with self.assertRaises(FileExistsError):
            generate_release(self.root, self.reviews, output, resolution=64)
        self.assertEqual(original_hashes, {str(path): sha256(path) for path in self.root.rglob("*") if path.is_file()})

    def test_repeat_release_is_pixel_and_parameter_reproducible(self):
        self.write_reviews()
        first, second = self.work / "first", self.work / "second"
        for output in (first, second):
            generate_release(self.root, self.reviews, output, resolution=64, limit=1, split="validation", base_seed=567)
        first_hashes = {path.relative_to(first).as_posix(): sha256(path) for path in first.rglob("*") if path.is_file()}
        second_hashes = {path.relative_to(second).as_posix(): sha256(path) for path in second.rglob("*") if path.is_file()}
        self.assertEqual(first_hashes, second_hashes)

    def test_generation_cannot_write_into_original_package(self):
        self.write_reviews()
        with self.assertRaisesRegex(ValueError, "outside"):
            generate_release(self.root, self.reviews, self.root / "release", resolution=64)

    def test_fit_preserves_aspect_and_aligns_geometry(self):
        with Image.open(self.root / self.index[0]["export_path"]) as original:
            cropped, crop_meta = fit_target(original, 64, "crop")
            padded, pad_meta = fit_target(original, 64, "pad")
        self.assertEqual(cropped.size, (64, 64))
        self.assertEqual(padded.size, (64, 64))
        self.assertEqual(crop_meta["crop_box"], [15, 0, 105, 90])
        self.assertEqual(pad_meta["resize"], [64, 48])
        self.assertEqual(pad_meta["padding_left_top"], [0, 8])


if __name__ == "__main__":
    unittest.main()
