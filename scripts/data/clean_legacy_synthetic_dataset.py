"""Build a reviewed, non-destructive release of the legacy paired dataset.

The source package has no provenance metadata and its cached BOPBTL masks are
model predictions rather than ground truth.  This cleaner therefore copies
only accepted clean/degraded pairs, records deterministic splits, and excludes
all masks.  It never edits or deletes files in the source directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from photo_revival.paths import DATASETS_DIR, PROJECT_ROOT


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DEFAULT_SOURCE = DATASETS_DIR / "archive" / "03_Synthetic_Dataset"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "work" / "legacy_synthetic_clean_v1"
SPLIT_SEED = "photo-revival-legacy-synthetic-clean-v1"
RELEASE_VERSION = "legacy_synthetic_clean_v1"

# These decisions come from a full pair-aligned visual review on 2026-09-07.
# Multiple automatic reasons can be added to the same sample at run time.
MANUAL_REJECTIONS: dict[str, tuple[str, ...]] = {
    "lrp_img61.jpg": ("collage",),
    "lrp_img112.jpg": ("visible_stock_watermark",),
    "lrp_img123.jpg": ("severe_target_blur",),
    "lrp_img124.jpg": ("severe_pixelation_or_upscaling",),
    "lrp_img147.jpg": ("severe_target_blur",),
    "lrp_img156.jpg": ("severe_target_blur",),
    "lrp_img169.jpg": ("photo_of_photo_and_low_effective_resolution",),
    "lrp_img170.jpg": ("large_photo_border_and_low_effective_resolution",),
    "lrp_img171.jpg": ("handwritten_date_and_large_photo_border",),
    "lrp_img172.jpg": ("mounted_photo_with_large_frame",),
    "lrp_img175.jpg": ("subject_obscured",),
    "lrp_img176.jpg": ("photo_of_photo",),
    "lrp_img177.jpg": ("photo_of_photo",),
}

MANUAL_FLAGS: dict[str, tuple[str, ...]] = {
    "lrp_img166.jpg": ("original_photo_border", "pre_existing_scratches"),
    "lrp_img174.jpg": ("original_photo_border", "pre_existing_scratches"),
}

MANIFEST_FIELDS = [
    "sample_id", "source_id", "content_group", "split", "task_kind",
    "clean_path", "degraded_path", "mask_path", "width", "height",
    "short_side", "clean_file_sha256", "degraded_file_sha256",
    "clean_decoded_sha256", "degraded_decoded_sha256", "mae", "psnr_db",
    "mean_color_shift", "review_status", "review_method", "quality_flags",
    "rights_status", "source_clean_path", "source_degraded_path",
]

REJECTED_FIELDS = [
    "filename", "source_clean_path", "source_degraded_path", "width", "height",
    "short_side", "clean_file_sha256", "degraded_file_sha256",
    "clean_decoded_sha256", "content_group", "rejection_reasons", "quality_flags",
    "review_method", "rights_status", "error",
]


@dataclass
class PairRecord:
    filename: str
    clean_path: Path | None
    degraded_path: Path | None
    clean_file_sha256: str = ""
    degraded_file_sha256: str = ""
    clean_decoded_sha256: str = ""
    degraded_decoded_sha256: str = ""
    width: int = 0
    height: int = 0
    mae: float | None = None
    psnr_db: float | None = None
    mean_color_shift: float | None = None
    reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    error: str = ""
    split: str = ""

    @property
    def short_side(self) -> int:
        return min(self.width, self.height) if self.width and self.height else 0


def natural_key(value: str) -> tuple:
    return tuple(int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value))


def image_files(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: natural_key(path.name),
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decoded_image(path: Path) -> tuple[np.ndarray, str]:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.load()
    values = np.asarray(image).copy()
    digest = hashlib.sha256()
    digest.update(f"{image.width}x{image.height}:RGB:".encode("ascii"))
    digest.update(values.tobytes())
    return values, digest.hexdigest()


def add_unique(target: list[str], *values: str) -> None:
    for value in values:
        if value and value not in target:
            target.append(value)


def inspect_pairs(
    source_root: Path,
    *,
    min_short_side: int,
    manual_rejections: dict[str, tuple[str, ...]],
    manual_flags: dict[str, tuple[str, ...]],
) -> tuple[list[PairRecord], dict[str, str]]:
    clean_dir = source_root / "Train_GT_Clean"
    degraded_dir = source_root / "Train_Input_Degraded"
    for directory in (clean_dir, degraded_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Required dataset directory not found: {directory}")

    clean = {path.name: path for path in image_files(clean_dir)}
    degraded = {path.name: path for path in image_files(degraded_dir)}
    names = sorted(set(clean) | set(degraded), key=natural_key)
    records: list[PairRecord] = []
    initial_hashes: dict[str, str] = {}

    for name in names:
        record = PairRecord(name, clean.get(name), degraded.get(name))
        records.append(record)
        if record.clean_path is None:
            add_unique(record.reasons, "missing_clean_pair")
        if record.degraded_path is None:
            add_unique(record.reasons, "missing_degraded_pair")

        for kind, path in (("clean", record.clean_path), ("degraded", record.degraded_path)):
            if path is None:
                continue
            try:
                file_digest = sha256(path)
                initial_hashes[path.relative_to(source_root).as_posix()] = file_digest
                setattr(record, f"{kind}_file_sha256", file_digest)
                pixels, decoded_digest = decoded_image(path)
                setattr(record, f"{kind}_decoded_sha256", decoded_digest)
                if kind == "clean":
                    record.width, record.height = pixels.shape[1], pixels.shape[0]
                    clean_pixels = pixels
                else:
                    degraded_pixels = pixels
            except Exception as exc:
                add_unique(record.reasons, f"{kind}_decode_error")
                record.error = f"{kind}: {type(exc).__name__}: {exc}"

        if record.clean_decoded_sha256 and record.degraded_decoded_sha256:
            if clean_pixels.shape != degraded_pixels.shape:
                add_unique(record.reasons, "pair_dimension_mismatch")
            else:
                difference = clean_pixels.astype(np.float32) - degraded_pixels.astype(np.float32)
                mse = float(np.mean(difference**2))
                record.mae = float(np.mean(np.abs(difference)))
                record.psnr_db = 99.0 if mse == 0 else float(20 * np.log10(255.0 / math.sqrt(mse)))
                record.mean_color_shift = float(
                    np.mean(np.abs(clean_pixels.mean(axis=(0, 1)) - degraded_pixels.mean(axis=(0, 1))))
                )

        if record.short_side and record.short_side < min_short_side:
            add_unique(record.reasons, f"short_side_below_{min_short_side}")
        elif record.short_side and record.short_side < 512:
            add_unique(record.flags, "short_side_below_512")
        add_unique(record.reasons, *manual_rejections.get(name, ()))
        add_unique(record.flags, *manual_flags.get(name, ()))

    # Keep one eligible canonical target per decoded image.  A low-quality copy
    # never causes its otherwise eligible duplicate to be discarded.
    groups: dict[str, list[PairRecord]] = defaultdict(list)
    for record in records:
        if record.clean_decoded_sha256:
            groups[record.clean_decoded_sha256].append(record)
    for group in groups.values():
        eligible = sorted((record for record in group if not record.reasons), key=lambda item: natural_key(item.filename))
        if len(eligible) > 1:
            canonical = eligible[0]
            for duplicate in eligible[1:]:
                add_unique(duplicate.reasons, f"exact_clean_duplicate_of:{canonical.filename}")

    return records, initial_hashes


def assign_splits(records: list[PairRecord], seed: str = SPLIT_SEED) -> dict[str, int]:
    accepted = [record for record in records if not record.reasons]
    ordered = sorted(
        accepted,
        key=lambda record: (
            hashlib.sha256(f"{seed}:{record.clean_decoded_sha256}".encode("utf-8")).hexdigest(),
            natural_key(record.filename),
        ),
    )
    count = len(ordered)
    if count >= 3:
        validation_count = max(1, round(count * 0.10))
        test_count = max(1, round(count * 0.10))
    else:
        validation_count = 0
        test_count = 0
    train_count = count - validation_count - test_count
    for index, record in enumerate(ordered):
        if index < train_count:
            record.split = "train"
        elif index < train_count + validation_count:
            record.split = "validation"
        else:
            record.split = "test"
    return dict(Counter(record.split for record in accepted))


def relative_source(path: Path | None, source_root: Path) -> str:
    return path.relative_to(source_root).as_posix() if path else ""


def rounded(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def fit_image(path: Path | None, size: tuple[int, int]) -> Image.Image:
    canvas = Image.new("RGB", size, "white")
    if path is None:
        return canvas
    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail(size, Image.Resampling.LANCZOS)
        canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    except Exception:
        pass
    return canvas


def save_review_sheets(records: list[PairRecord], output_dir: Path, prefix: str) -> list[str]:
    page_size = 24
    cell_width, cell_height, label_height = 260, 190, 34
    font = ImageFont.load_default()
    paths = []
    for page_start in range(0, len(records), page_size):
        page = records[page_start:page_start + page_size]
        sheet = Image.new("RGB", (cell_width * 2, (cell_height + label_height) * len(page) + 28), "#eeeeee")
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 8), "Clean target", fill="black", font=font)
        draw.text((cell_width + 8, 8), "Degraded input", fill="black", font=font)
        for row_index, record in enumerate(page):
            y = 28 + row_index * (cell_height + label_height)
            sheet.paste(fit_image(record.clean_path, (cell_width, cell_height)), (0, y))
            sheet.paste(fit_image(record.degraded_path, (cell_width, cell_height)), (cell_width, y))
            detail = record.split if not record.reasons else ";".join(record.reasons)
            label = f"{record.filename} | {record.width}x{record.height} | {detail}"
            draw.text((8, y + cell_height + 7), label[:92], fill="black", font=font)
        relative = Path("review") / f"{prefix}_{page_start // page_size + 1:02d}.jpg"
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(destination, quality=90)
        paths.append(relative.as_posix())
    return paths


def dataset_card(report: dict) -> str:
    counts = report["split_counts"]
    return f"""# Legacy Synthetic Dataset — cleaned v1

这是一份从旧版配对数据集中非破坏性筛选出的内部实验数据。原始目录没有来源、作者或授权记录，因此本版本**不能公开发布，也不能作为论文可追溯数据集**。

## 内容

- 原始配对：{report['source_pair_count']} 对
- 接受：{report['accepted_count']} 对（train {counts.get('train', 0)} / validation {counts.get('validation', 0)} / test {counts.get('test', 0)}）
- 剔除：{report['rejected_count']} 对
- 最低短边：{report['min_short_side']} 像素
- 任务语义：`global_restoration`

每个划分下有 `Train_GT_Clean` 和 `Train_Input_Degraded` 两个同名配对目录。`manifest.csv` 是清洗与划分记录。

## 限制

1. 所有样本的 `rights_status` 都是 `unknown`，只可用于内部验证旧基线。
2. 旧的 BOPBTL 掩码是模型预测结果，覆盖面积普遍过小，未复制到本版本；`mask_path` 留空。
3. 这批输入包含全局噪声、偏色和模糊，不能直接作为“可信局部掩码修复”数据。
4. `manifest.csv` 不是当前 `train_lora --manifest` 所需的局部掩码清单，不能直接传给该参数。
5. 短边 256–511 的样本被保留并标记，适合 256 像素旧基线；不应宣称为 512 像素高质量数据。

## 可复现性

- 清洗版本：`{report['release_version']}`
- 固定划分种子：`{report['split_seed']}`
- 自动规则：解码、同名配对、尺寸一致、短边至少 {report['min_short_side']}、目标像素完全去重
- 人工规则：全量配对拼图视觉检查；水印、严重模糊/像素化、拼图、主体遮挡、明显翻拍相框被剔除
- `files_sha256.json` 保存发布目录内所有文件（自身除外）的 SHA-256
- `cleaning_report.json` 保存规则、计数和完整验收结果

生成下一份不可覆盖的版本（发布目录已存在时清洗器会拒绝覆盖）：

```powershell
.\\.venv\\Scripts\\python.exe -m scripts.data.clean_legacy_synthetic_dataset `
  --output-root data/work/legacy_synthetic_clean_v2
```
"""


def clean_dataset(
    source_root: str | Path = DEFAULT_SOURCE,
    output_root: str | Path = DEFAULT_OUTPUT,
    *,
    min_short_side: int = 256,
    split_seed: str = SPLIT_SEED,
    manual_rejections: dict[str, tuple[str, ...]] | None = None,
    manual_flags: dict[str, tuple[str, ...]] | None = None,
) -> dict:
    source_root = Path(source_root).resolve()
    output_root = Path(output_root).resolve()
    if min_short_side < 1:
        raise ValueError("min_short_side must be positive")
    if output_root == source_root or output_root.is_relative_to(source_root):
        raise ValueError("Output must be outside the source dataset")
    if output_root.exists():
        state = "non-empty" if output_root.is_dir() and any(output_root.iterdir()) else "already exists"
        raise FileExistsError(f"Output {state}; choose a new release directory: {output_root}")
    staging = output_root.parent / f".{output_root.name}.staging"
    if staging.exists():
        raise FileExistsError(f"Staging directory already exists; inspect it before retrying: {staging}")

    records, source_hashes_before = inspect_pairs(
        source_root,
        min_short_side=min_short_side,
        manual_rejections=MANUAL_REJECTIONS if manual_rejections is None else manual_rejections,
        manual_flags=MANUAL_FLAGS if manual_flags is None else manual_flags,
    )
    split_counts = assign_splits(records, split_seed)
    accepted = sorted((record for record in records if not record.reasons), key=lambda item: natural_key(item.filename))
    rejected = sorted((record for record in records if record.reasons), key=lambda item: natural_key(item.filename))
    if not accepted:
        raise ValueError("Cleaning rejected every source pair; no release was created")

    staging.mkdir(parents=True)
    manifest_rows = []
    copy_checks = []
    for record in accepted:
        clean_relative = Path(record.split) / "Train_GT_Clean" / record.filename
        degraded_relative = Path(record.split) / "Train_Input_Degraded" / record.filename
        clean_destination = staging / clean_relative
        degraded_destination = staging / degraded_relative
        clean_destination.parent.mkdir(parents=True, exist_ok=True)
        degraded_destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(record.clean_path, clean_destination)
        shutil.copy2(record.degraded_path, degraded_destination)
        copy_checks.extend([
            (clean_destination, record.clean_file_sha256, record.width, record.height),
            (degraded_destination, record.degraded_file_sha256, record.width, record.height),
        ])
        manifest_rows.append({
            "sample_id": Path(record.filename).stem,
            "source_id": Path(record.filename).stem,
            "content_group": record.clean_decoded_sha256,
            "split": record.split,
            "task_kind": "global_restoration",
            "clean_path": clean_relative.as_posix(),
            "degraded_path": degraded_relative.as_posix(),
            "mask_path": "",
            "width": record.width,
            "height": record.height,
            "short_side": record.short_side,
            "clean_file_sha256": record.clean_file_sha256,
            "degraded_file_sha256": record.degraded_file_sha256,
            "clean_decoded_sha256": record.clean_decoded_sha256,
            "degraded_decoded_sha256": record.degraded_decoded_sha256,
            "mae": rounded(record.mae),
            "psnr_db": rounded(record.psnr_db),
            "mean_color_shift": rounded(record.mean_color_shift),
            "review_status": "assistant_visual",
            "review_method": "full_pair_contact_sheet_2026-09-07",
            "quality_flags": ";".join(record.flags),
            "rights_status": "unknown",
            "source_clean_path": relative_source(record.clean_path, source_root),
            "source_degraded_path": relative_source(record.degraded_path, source_root),
        })

    rejected_rows = [{
        "filename": record.filename,
        "source_clean_path": relative_source(record.clean_path, source_root),
        "source_degraded_path": relative_source(record.degraded_path, source_root),
        "width": record.width or "",
        "height": record.height or "",
        "short_side": record.short_side or "",
        "clean_file_sha256": record.clean_file_sha256,
        "degraded_file_sha256": record.degraded_file_sha256,
        "clean_decoded_sha256": record.clean_decoded_sha256,
        "content_group": record.clean_decoded_sha256,
        "rejection_reasons": ";".join(record.reasons),
        "quality_flags": ";".join(record.flags),
        "review_method": "automatic_and_full_pair_contact_sheet_2026-09-07",
        "rights_status": "unknown",
        "error": record.error,
    } for record in rejected]
    write_csv(staging / "manifest.csv", manifest_rows, MANIFEST_FIELDS)
    write_csv(staging / "rejected.csv", rejected_rows, REJECTED_FIELDS)

    accepted_sheets = save_review_sheets(accepted, staging, "accepted_pairs")
    rejected_sheets = save_review_sheets(rejected, staging, "rejected_pairs")

    source_hashes_after = {
        relative: sha256(source_root / relative)
        for relative in sorted(source_hashes_before)
    }
    source_unchanged = source_hashes_before == source_hashes_after
    copy_hashes_match = all(sha256(path) == expected for path, expected, _, _ in copy_checks)
    copied_images_decode = True
    copied_dimensions_match = True
    for path, _, expected_width, expected_height in copy_checks:
        try:
            values, _ = decoded_image(path)
            copied_dimensions_match &= (values.shape[1], values.shape[0]) == (expected_width, expected_height)
        except Exception:
            copied_images_decode = False

    reason_counts = Counter(reason.split(":", 1)[0] for record in rejected for reason in record.reasons)
    flag_counts = Counter(flag for record in accepted for flag in record.flags)
    report = {
        "release_version": RELEASE_VERSION,
        "source_root": str(source_root),
        "output_root": str(output_root),
        "source_clean_count": sum(record.clean_path is not None for record in records),
        "source_degraded_count": sum(record.degraded_path is not None for record in records),
        "source_pair_count": sum(record.clean_path is not None and record.degraded_path is not None for record in records),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "split_counts": split_counts,
        "min_short_side": min_short_side,
        "split_seed": split_seed,
        "task_kind": "global_restoration",
        "mask_policy": "excluded_untrusted_predicted_masks",
        "rights_status": "unknown",
        "publishable": False,
        "rejection_reason_counts": dict(sorted(reason_counts.items())),
        "accepted_flag_counts": dict(sorted(flag_counts.items())),
        "manual_rejection_names": sorted((MANUAL_REJECTIONS if manual_rejections is None else manual_rejections), key=natural_key),
        "manual_flag_names": sorted((MANUAL_FLAGS if manual_flags is None else manual_flags), key=natural_key),
        "review_sheets": {"accepted": accepted_sheets, "rejected": rejected_sheets},
        "verification": {
            "source_unchanged": source_unchanged,
            "copied_file_hashes_match_sources": copy_hashes_match,
            "all_copied_images_decode": copied_images_decode,
            "all_copied_pair_dimensions_match": copied_dimensions_match,
            "accepted_clean_decoded_hashes_unique": len({record.clean_decoded_sha256 for record in accepted}) == len(accepted),
            "all_accepted_meet_min_short_side": all(record.short_side >= min_short_side for record in accepted),
            "masks_copied": 0,
        },
    }
    if not all(value is True or (key == "masks_copied" and value == 0) for key, value in report["verification"].items()):
        raise RuntimeError(f"Release verification failed; staging kept for inspection: {staging}")

    (staging / "cleaning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (staging / "DATASET_CARD.md").write_text(dataset_card(report), encoding="utf-8")
    release_hashes = {
        path.relative_to(staging).as_posix(): sha256(path)
        for path in sorted(staging.rglob("*"))
        if path.is_file() and path.name != "files_sha256.json"
    }
    (staging / "files_sha256.json").write_text(
        json.dumps(release_hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    staging.replace(output_root)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-short-side", type=int, default=256)
    parser.add_argument("--split-seed", default=SPLIT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = clean_dataset(
        args.source_root,
        args.output_root,
        min_short_side=args.min_short_side,
        split_seed=args.split_seed,
    )
    print(json.dumps({
        "output_root": report["output_root"],
        "accepted_count": report["accepted_count"],
        "rejected_count": report["rejected_count"],
        "split_counts": report["split_counts"],
        "verification": report["verification"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
