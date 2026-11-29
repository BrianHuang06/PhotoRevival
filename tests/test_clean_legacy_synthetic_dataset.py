"""Safety and reproducibility checks for the legacy paired-data cleaner."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.data.clean_legacy_synthetic_dataset import clean_dataset


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LegacySyntheticCleaningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.clean = self.source / "Train_GT_Clean"
        self.degraded = self.source / "Train_Input_Degraded"
        self.clean.mkdir(parents=True)
        self.degraded.mkdir(parents=True)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def pair(self, name: str, size: tuple[int, int], clean_color: tuple[int, int, int], *, degraded_size=None) -> None:
        Image.new("RGB", size, clean_color).save(self.clean / name)
        degraded_size = degraded_size or size
        degraded_color = tuple(min(255, value + 7) for value in clean_color)
        Image.new("RGB", degraded_size, degraded_color).save(self.degraded / name)

    def read_rows(self, path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_filters_bad_pairs_deduplicates_and_preserves_source(self) -> None:
        self.pair("lrp_img2.png", (300, 300), (10, 20, 30))
        self.pair("lrp_img10.png", (300, 300), (10, 20, 30))  # decoded duplicate
        self.pair("lrp_img3.png", (200, 300), (30, 40, 50))  # too small
        self.pair("lrp_img4.png", (300, 300), (40, 50, 60))  # manual rejection
        self.pair("lrp_img5.png", (320, 300), (50, 60, 70))
        self.pair("lrp_img6.png", (300, 330), (60, 70, 80))
        self.pair("lrp_img7.png", (310, 300), (70, 80, 90), degraded_size=(311, 300))
        Image.new("RGB", (300, 300), (80, 90, 100)).save(self.clean / "lrp_img8.png")
        source_hashes = {path.relative_to(self.source): file_hash(path) for path in self.source.rglob("*.png")}

        output = self.root / "release"
        report = clean_dataset(
            self.source,
            output,
            manual_rejections={"lrp_img4.png": ("visible_watermark",)},
            manual_flags={"lrp_img6.png": ("existing_damage",)},
        )

        self.assertEqual(report["accepted_count"], 3)
        self.assertEqual(report["rejected_count"], 5)
        self.assertEqual(report["split_counts"], {"train": 1, "validation": 1, "test": 1})
        self.assertTrue(all(value is True or value == 0 for value in report["verification"].values()))
        rows = self.read_rows(output / "manifest.csv")
        self.assertEqual({row["sample_id"] for row in rows}, {"lrp_img2", "lrp_img5", "lrp_img6"})
        self.assertEqual({row["split"] for row in rows}, {"train", "validation", "test"})
        self.assertTrue(all(row["mask_path"] == "" for row in rows))
        self.assertIn(
            "existing_damage",
            next(row for row in rows if row["sample_id"] == "lrp_img6")["quality_flags"].split(";"),
        )
        rejected = {row["filename"]: row["rejection_reasons"] for row in self.read_rows(output / "rejected.csv")}
        self.assertIn("exact_clean_duplicate_of:lrp_img2.png", rejected["lrp_img10.png"])
        self.assertIn("short_side_below_256", rejected["lrp_img3.png"])
        self.assertIn("visible_watermark", rejected["lrp_img4.png"])
        self.assertIn("pair_dimension_mismatch", rejected["lrp_img7.png"])
        self.assertIn("missing_degraded_pair", rejected["lrp_img8.png"])
        self.assertFalse(any("mask" in path.name.lower() for path in output.rglob("*") if path.is_file()))
        self.assertEqual(source_hashes, {path.relative_to(self.source): file_hash(path) for path in self.source.rglob("*.png")})

    def test_split_is_deterministic_and_existing_output_is_refused(self) -> None:
        for number in range(12):
            self.pair(f"sample_{number}.png", (300 + number, 300), (number, number + 1, number + 2))
        first = self.root / "first"
        second = self.root / "second"
        clean_dataset(self.source, first, manual_rejections={}, manual_flags={})
        clean_dataset(self.source, second, manual_rejections={}, manual_flags={})
        first_splits = {row["sample_id"]: row["split"] for row in self.read_rows(first / "manifest.csv")}
        second_splits = {row["sample_id"]: row["split"] for row in self.read_rows(second / "manifest.csv")}
        self.assertEqual(first_splits, second_splits)
        with self.assertRaisesRegex(FileExistsError, "already exists|non-empty"):
            clean_dataset(self.source, first, manual_rejections={}, manual_flags={})
        hashes = json.loads((first / "files_sha256.json").read_text(encoding="utf-8"))
        self.assertIn("manifest.csv", hashes)
        self.assertNotIn("files_sha256.json", hashes)


if __name__ == "__main__":
    unittest.main()
