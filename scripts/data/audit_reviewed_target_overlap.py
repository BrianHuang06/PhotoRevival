"""Find likely train/validation image overlap among approved clean targets."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from photo_revival.datasets import load_marked_dataset, read_target_reviews
from photo_revival.paths import PROJECT_ROOT


def perceptual_hash(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    coefficients = cv2.dct(np.asarray(image, dtype=np.float32))[:8, :8]
    median = np.median(coefficients.reshape(-1)[1:])
    bits = coefficients > median
    bits[0, 0] = False
    return bits.reshape(-1)


def make_sheet(pairs: list[dict], paths: dict[str, Path], output: Path) -> None:
    shown = pairs[:24]
    width, cell_height = 960, 300
    canvas = Image.new("RGB", (width, max(1, len(shown)) * cell_height), "white")
    draw = ImageDraw.Draw(canvas)
    for row_index, pair in enumerate(shown):
        y = row_index * cell_height
        for column, key in enumerate(("train_id", "validation_id")):
            with Image.open(paths[pair[key]]) as opened:
                preview = ImageOps.contain(
                    ImageOps.exif_transpose(opened).convert("RGB"), (450, 245), Image.Resampling.LANCZOS,
                )
            x = column * 480 + (480 - preview.width) // 2
            canvas.paste(preview, (x, y))
            draw.text((column * 480 + 8, y + 250), pair[key], fill="black")
        draw.text((8, y + 270), f"pHash distance: {pair['phash_distance']}", fill="#8a3b00")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=92)


def audit(dataset_root: Path, reviews_path: Path, output_dir: Path, threshold: int) -> dict[str, int]:
    samples = load_marked_dataset(dataset_root)
    approvals = read_target_reviews(reviews_path, samples)
    approved = [sample for sample in samples if sample.dataset_id in approvals]
    paths = {sample.dataset_id: sample.image_path for sample in approved}
    hashes = {sample.dataset_id: perceptual_hash(sample.image_path) for sample in approved}
    train = [sample for sample in approved if sample.split == "train"]
    validation = [sample for sample in approved if sample.split == "validation"]

    pairs = []
    for train_sample in train:
        for validation_sample in validation:
            distance = int(np.count_nonzero(hashes[train_sample.dataset_id] != hashes[validation_sample.dataset_id]))
            if distance <= threshold:
                train_sha = train_sample.index_record.get("export_sha256", "")
                validation_sha = validation_sample.index_record.get("export_sha256", "")
                pairs.append({
                    "train_id": train_sample.dataset_id,
                    "validation_id": validation_sample.dataset_id,
                    "phash_distance": distance,
                    "same_export_sha256": int(bool(train_sha) and train_sha == validation_sha),
                })
    pairs.sort(key=lambda row: (row["phash_distance"], row["train_id"], row["validation_id"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "cross_split_candidates.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["train_id", "validation_id", "phash_distance", "same_export_sha256"],
        )
        writer.writeheader()
        writer.writerows(pairs)
    make_sheet(pairs, paths, output_dir / "cross_split_candidates.jpg")
    report = {
        "phash_hamming_threshold": threshold,
        "approved_train": len(train),
        "approved_validation": len(validation),
        "candidate_pairs": len(pairs),
        "exact_hash_pairs": sum(row["same_export_sha256"] for row in pairs),
    }
    (output_dir / "audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "MarkedImages")
    parser.add_argument(
        "--reviews", type=Path, default=PROJECT_ROOT / "data/work/markedimages_v1/reviews.csv",
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "data/work/markedimages_v1/overlap_audit",
    )
    parser.add_argument("--threshold", type=int, default=8)
    args = parser.parse_args()
    print(audit(args.dataset_root, args.reviews, args.output, args.threshold))


if __name__ == "__main__":
    main()
