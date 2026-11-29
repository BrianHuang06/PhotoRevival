"""Create a separate MarkedImages adapter manifest and visual-review candidates."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from photo_revival.datasets import (
    KNOWN_CONTENT_GROUPS, REVIEW_FIELDS, MarkedImage, load_marked_dataset,
    read_csv, require_separate_output, write_csv,
)
from photo_revival.paths import PROJECT_ROOT


ADAPTER_FIELDS = [
    "dataset_id", "source_id", "content_group", "split", "dataset_class", "export_path",
    "damage_label_list", "pixel_mode", "visual_color_label", "original_index_json",
    "original_damage_json",
]
CANDIDATE_FIELDS = ["dataset_id", "source_id", "content_group", "split", "export_path", "provider", "content_type"]


def candidate_sheet(samples: list[MarkedImage], output: Path, *, cell_size: int = 320) -> None:
    """A readable overview; final target approval should inspect full-resolution images."""
    columns = 4
    cell_height = cell_size + 70
    canvas = Image.new("RGB", (columns * cell_size, max(1, (len(samples) + columns - 1) // columns) * cell_height), "white")
    draw = ImageDraw.Draw(canvas)
    for number, sample in enumerate(samples):
        x, y = (number % columns) * cell_size, (number // columns) * cell_height
        with Image.open(sample.image_path) as original:
            preview = ImageOps.contain(ImageOps.exif_transpose(original).convert("RGB"), (cell_size - 14, cell_size - 14))
        canvas.paste(preview, (x + (cell_size - preview.width) // 2, y + (cell_size - preview.height) // 2))
        draw.text((x + 8, y + cell_size), sample.dataset_id, fill="black")
        draw.text((x + 8, y + cell_size + 18), f"{sample.split} | {sample.index_record.get('content_type', '')}", fill="black")
        draw.text((x + 8, y + cell_size + 36), "CANDIDATE - review required", fill="#9a5200")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def choose_candidates(
    samples: list[MarkedImage],
    seed: int = 20260906,
    *,
    train_count: int = 16,
    validation_count: int = 8,
) -> list[MarkedImage]:
    """Select a diverse train/validation review pool without using test photos."""
    if train_count < 0 or validation_count < 0:
        raise ValueError("Candidate counts cannot be negative")
    selected = []
    for split, count in (("train", train_count), ("validation", validation_count)):
        pool = [s for s in samples if s.split == split and s.dataset_class == "clean_near"]
        # Prefer larger candidates, but never equate dimensions or class with quality approval.
        pool = [s for s in pool if min(int(s.index_record["width"]), int(s.index_record["height"])) >= 768] or pool
        random.Random(f"{seed}:{split}").shuffle(pool)
        providers, contents, groups = Counter(), Counter(), set()
        for _ in range(min(count, len(pool))):
            available = [s for s in pool if s.content_group not in groups]
            if not available:
                break
            sample = min(available, key=lambda s: (
                providers[s.index_record.get("provider", "")], contents[s.index_record.get("content_type", "")],
            ))
            selected.append(sample)
            groups.add(sample.content_group)
            providers[sample.index_record.get("provider", "")] += 1
            contents[sample.index_record.get("content_type", "")] += 1
            pool.remove(sample)
    return selected


def write_candidate_pages(
    samples: list[MarkedImage],
    directory: Path,
    prefix: str,
    *,
    page_size: int,
) -> list[str]:
    if page_size < 1 or page_size > 64:
        raise ValueError("page_size must be between 1 and 64")
    outputs = []
    for start in range(0, len(samples), page_size):
        output = directory / f"{prefix}_{start // page_size + 1:03d}.jpg"
        candidate_sheet(samples[start:start + page_size], output)
        outputs.append(output.name)
    return outputs


def prepare(
    dataset_root: Path,
    work_dir: Path,
    audit_path: Path | None = None,
    *,
    train_candidates: int = 16,
    validation_candidates: int = 8,
    expand_candidates: bool = False,
    page_size: int = 16,
) -> dict:
    require_separate_output(dataset_root, work_dir)
    samples = load_marked_dataset(dataset_root)
    work_dir.mkdir(parents=True, exist_ok=True)
    records = [{
        "dataset_id": s.dataset_id, "source_id": s.source_id, "content_group": s.content_group,
        "split": s.split, "dataset_class": s.dataset_class, "export_path": s.index_record["export_path"],
        "damage_label_list": "|".join(s.damage_labels), "pixel_mode": s.index_record.get("color_mode", ""),
        "visual_color_label": s.damage_record.get("color_mode", ""),
        "original_index_json": json.dumps(s.index_record, ensure_ascii=False, sort_keys=True),
        "original_damage_json": json.dumps(s.damage_record, ensure_ascii=False, sort_keys=True),
    } for s in samples]
    write_csv(work_dir / "manifest.csv", records, ADAPTER_FIELDS)
    candidates_path = work_dir / "candidates.csv"
    if candidates_path.exists():
        existing = read_csv(candidates_path)
        by_id = {s.dataset_id: s for s in samples}
        candidates = [by_id[row["dataset_id"]] for row in existing]
        if any(s.split == "test" or s.dataset_class != "clean_near" for s in candidates):
            raise ValueError("Existing candidates must be clean_near from train/validation")
        if expand_candidates:
            desired = choose_candidates(
                samples,
                train_count=train_candidates,
                validation_count=validation_candidates,
            )
            existing_ids = {sample.dataset_id for sample in candidates}
            candidates.extend(sample for sample in desired if sample.dataset_id not in existing_ids)
            write_csv(candidates_path, [{
                "dataset_id": s.dataset_id, "source_id": s.source_id, "content_group": s.content_group,
                "split": s.split, "export_path": s.index_record["export_path"],
                "provider": s.index_record.get("provider", ""), "content_type": s.index_record.get("content_type", ""),
            } for s in candidates], CANDIDATE_FIELDS)
    else:
        candidates = choose_candidates(
            samples,
            train_count=train_candidates,
            validation_count=validation_candidates,
        )
        write_csv(candidates_path, [{
            "dataset_id": s.dataset_id, "source_id": s.source_id, "content_group": s.content_group,
            "split": s.split, "export_path": s.index_record["export_path"],
            "provider": s.index_record.get("provider", ""), "content_type": s.index_record.get("content_type", ""),
        } for s in candidates], CANDIDATE_FIELDS)
    # A repeat preparation may refresh derived reports, but never overwrites a person's decisions.
    reviews_path = work_dir / "reviews.csv"
    if not reviews_path.exists():
        write_csv(work_dir / "reviews.csv", [{
            "dataset_id": s.dataset_id, "target_approved": "", "reviewer": "", "review_method": "", "notes": "",
        } for s in candidates], REVIEW_FIELDS)
    elif expand_candidates:
        existing_reviews = read_csv(reviews_path)
        review_ids = {row["dataset_id"] for row in existing_reviews}
        additions = [{
            "dataset_id": s.dataset_id, "target_approved": "", "reviewer": "", "review_method": "", "notes": "",
        } for s in candidates if s.dataset_id not in review_ids]
        if additions:
            write_csv(reviews_path, existing_reviews + additions, REVIEW_FIELDS)
    write_csv(work_dir / "content_groups.csv", [{
        "dataset_id": s.dataset_id, "source_id": s.source_id, "content_group": s.content_group,
        "split": s.split, "group_method": "assistant_visual_near_duplicate" if s.dataset_id in KNOWN_CONTENT_GROUPS else "source_id",
    } for s in samples], ["dataset_id", "source_id", "content_group", "split", "group_method"])
    issues = {
        "package_unchanged": True, "class_is_not_target_approval": True,
        "pixel_mode_and_visual_color_are_separate": True,
        "original_annotations_preserved_in": ["original_index_json", "original_damage_json"],
        "known_near_duplicate_groups": KNOWN_CONTENT_GROUPS,
        "candidate_count": len(candidates), "candidate_split_counts": dict(Counter(s.split for s in candidates)),
        "review_decisions_preserved": True,
        "target_review_warning": "Do not use clean_near or assistant_visual review as human gold ground truth. Review full images; source metadata and content quality remain distinct issues.",
    }
    if audit_path and audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        issues["prior_metadata_audit"] = {key: audit[key] for key in (
            "provenance", "color_semantic_conflict", "cross_table_consistency", "source_paths", "image_metadata",
        ) if key in audit}
    (work_dir / "metadata_issues.json").write_text(json.dumps(issues, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    page_files = {}
    for split in ("train", "validation"):
        subset = [s for s in candidates if s.split == split]
        page_files[split] = write_candidate_pages(
            subset, work_dir / "contact_sheets", f"candidates_{split}", page_size=page_size,
        )
    if len(candidates) <= 64:
        candidate_sheet(candidates, work_dir / "contact_sheets" / "candidates_all.jpg")
    issues["candidate_contact_sheets"] = page_files
    (work_dir / "metadata_issues.json").write_text(json.dumps(issues, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "MarkedImages")
    parser.add_argument("--work-dir", type=Path, default=PROJECT_ROOT / "data/work/markedimages_v1")
    parser.add_argument("--audit-path", type=Path, default=PROJECT_ROOT / "artifacts/reports/markedimages_review/metadata_review.json")
    parser.add_argument("--train-candidates", type=int, default=16)
    parser.add_argument("--validation-candidates", type=int, default=8)
    parser.add_argument("--expand-candidates", action="store_true")
    parser.add_argument("--page-size", type=int, default=16)
    args = parser.parse_args()
    report = prepare(
        args.dataset_root, args.work_dir, args.audit_path,
        train_candidates=args.train_candidates,
        validation_candidates=args.validation_candidates,
        expand_candidates=args.expand_candidates,
        page_size=args.page_size,
    )
    print(json.dumps({"work_dir": str(args.work_dir), "candidate_count": report["candidate_count"], "split_counts": report["candidate_split_counts"], "reviews_preserved": True}))


if __name__ == "__main__":
    main()
