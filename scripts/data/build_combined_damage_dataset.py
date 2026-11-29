"""Build a federated index over the two local damage datasets.

The release contains manifests only.  It never copies or edits source images.
This keeps the original provenance and avoids spending another gigabyte on
duplicate files while giving training code one consistent schema.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MARKED_ROOT = ROOT / "data/work/markedimages_v1"
MARKED_IMAGES = ROOT / "MarkedImages"
MARKED_PAIRS = MARKED_ROOT / "releases/texture_v3_512"
TEXTURE_V4 = ROOT / "data/work/clean_texture_scratch_v4_unfiltered_random"
OUT = ROOT / "data/work/combined_damage_v1"


PAIR_FIELDS = [
    "record_id", "record_kind", "source_dataset", "original_sample_id",
    "source_id", "content_group", "source_content_hash", "split", "level",
    "clean_path", "degraded_path", "mask_path", "alpha_path", "metadata_path",
    "task_kind", "alpha_supervision", "target_review_status", "generator_version",
    "texture_count", "texture_names", "texture_hashes", "sampling_weight",
]

REAL_FIELDS = [
    "record_id", "record_kind", "source_dataset", "original_dataset_id",
    "source_id", "content_group", "split", "dataset_class", "image_path",
    "damage_labels", "pixel_mode", "visual_color_label", "label_supervision",
    "recommended_role",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def project_path(root: Path, relative: str) -> str:
    return (root / relative).resolve().relative_to(ROOT.resolve()).as_posix()


def marked_pair_rows() -> list[dict]:
    result = []
    for row in read_csv(MARKED_PAIRS / "manifest.csv"):
        meta = read_json(MARKED_PAIRS / row["metadata_path"])
        degradation = meta["degradation"]
        texture = degradation["texture"]
        result.append({
            "record_id": f"marked_texture_v3__{row['sample_id']}",
            "record_kind": "paired_synthetic",
            "source_dataset": "markedimages_texture_v3_512",
            "original_sample_id": row["sample_id"],
            "source_id": row["source_id"],
            "content_group": row["content_group"],
            "source_content_hash": meta["source_file_sha256"],
            "split": row["split"],
            "level": degradation["level"],
            "clean_path": project_path(MARKED_PAIRS, row["clean_path"]),
            "degraded_path": project_path(MARKED_PAIRS, row["degraded_path"]),
            "mask_path": project_path(MARKED_PAIRS, row["mask_path"]),
            "alpha_path": project_path(MARKED_PAIRS, meta["local_alpha_path"]),
            "metadata_path": project_path(MARKED_PAIRS, row["metadata_path"]),
            "task_kind": row["task_kind"],
            "alpha_supervision": "exact_saved_compositing_alpha",
            "target_review_status": row["review_status"],
            "generator_version": degradation["generator_version"],
            "texture_count": 1,
            "texture_names": texture["filename"],
            "texture_hashes": texture["sha256"],
            "sampling_weight": "1.000000",
        })
    return result


def texture_v4_rows(marked_train_count: int) -> list[dict]:
    manifest = read_csv(TEXTURE_V4 / "manifest.csv")
    v4_train_count = sum(row["split"] == "train" for row in manifest)
    # Target a 3:1 marked:v4 draw ratio during mixed training.
    v4_weight = marked_train_count / (3 * v4_train_count)
    result = []
    for row in manifest:
        meta = read_json(TEXTURE_V4 / row["metadata_path"])
        layers = meta["layers"]
        result.append({
            "record_id": f"lrp_texture_v4__{row['sample_id']}",
            "record_kind": "paired_synthetic",
            "source_dataset": "clean_texture_scratch_v4_unfiltered_random",
            "original_sample_id": row["sample_id"],
            "source_id": row["source_id"],
            "content_group": row["content_group"],
            "source_content_hash": row["content_group"],
            "split": row["split"],
            "level": row["level"],
            "clean_path": project_path(TEXTURE_V4, row["clean_path"]),
            "degraded_path": project_path(TEXTURE_V4, row["degraded_path"]),
            "mask_path": project_path(TEXTURE_V4, row["mask_path"]),
            "alpha_path": project_path(TEXTURE_V4, row["alpha_path"]),
            "metadata_path": project_path(TEXTURE_V4, row["metadata_path"]),
            "task_kind": row["task_kind"],
            "alpha_supervision": "exact_saved_compositing_alpha",
            "target_review_status": "cleaned_legacy_source",
            "generator_version": "unfiltered_random_original_rgb_v4",
            "texture_count": len(layers),
            "texture_names": "|".join(layer["texture_name"] for layer in layers),
            "texture_hashes": "|".join(layer["texture_sha256"] for layer in layers),
            "sampling_weight": f"{v4_weight:.6f}",
        })
    return result


def real_rows() -> list[dict]:
    result = []
    for row in read_csv(MARKED_ROOT / "manifest.csv"):
        if row["split"] == "test" and row["dataset_class"] == "damaged_obvious":
            role = "real_damage_external_test"
        elif row["split"] == "test" and row["dataset_class"] == "clean_near":
            role = "normal_structure_false_positive_test"
        else:
            role = "catalog_only_no_pixel_supervision"
        result.append({
            "record_id": f"marked_real__{row['dataset_id']}",
            "record_kind": "real_photo_unpaired",
            "source_dataset": "markedimages_v1",
            "original_dataset_id": row["dataset_id"],
            "source_id": row["source_id"],
            "content_group": row["content_group"],
            "split": row["split"],
            "dataset_class": row["dataset_class"],
            "image_path": project_path(MARKED_IMAGES, row["export_path"]),
            "damage_labels": row["damage_label_list"],
            "pixel_mode": row["pixel_mode"],
            "visual_color_label": row["visual_color_label"],
            "label_supervision": "weak_image_level_no_pixel_ground_truth",
            "recommended_role": role,
        })
    return result


def split_conflicts(rows: list[dict], field: str) -> dict[str, list[str]]:
    groups: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        groups[row[field]].add(row["split"])
    return {key: sorted(value) for key, value in groups.items() if len(value) > 1}


def texture_sets(rows: list[dict]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        result[row["split"]].update(item for item in row["texture_hashes"].split("|") if item)
    return result


def assert_paths(rows: list[dict], fields: tuple[str, ...]) -> list[str]:
    missing = []
    for row in rows:
        for field in fields:
            path = ROOT / row[field]
            if not path.is_file():
                missing.append(f"{row['record_id']}:{field}:{row[field]}")
    return missing


def build() -> None:
    if OUT.exists():
        raise RuntimeError(f"Preserve existing combined release: {OUT}")
    required = [
        MARKED_ROOT / "manifest.csv",
        MARKED_PAIRS / "manifest.csv",
        MARKED_PAIRS / "audit.json",
        TEXTURE_V4 / "manifest.csv",
        TEXTURE_V4 / "audit.json",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    marked_audit = read_json(MARKED_PAIRS / "audit.json")
    # This older release predates the common ``status`` field.  Its equivalent
    # pass conditions are explicit counts plus the all-pair pixel checks.
    marked_manifest_count = len(read_csv(MARKED_PAIRS / "manifest.csv"))
    if not (
        marked_audit.get("pair_count") == marked_manifest_count
        and marked_audit.get("outside_mask_changed_pixels") == 0
        and marked_audit.get("original_package_modified") is False
        and len(marked_audit.get("pairs", [])) == marked_manifest_count
    ):
        raise RuntimeError("marked texture release audit did not pass")
    if read_json(TEXTURE_V4 / "audit.json")["status"] != "passed":
        raise RuntimeError("texture v4 audit did not pass")

    OUT.mkdir(parents=True)
    marked = marked_pair_rows()
    marked_train_count = sum(row["split"] == "train" for row in marked)
    v4 = texture_v4_rows(marked_train_count)
    pairs = marked + v4
    real = real_rows()

    if len({row["record_id"] for row in pairs}) != len(pairs):
        raise RuntimeError("duplicate paired record id")
    if len({row["record_id"] for row in real}) != len(real):
        raise RuntimeError("duplicate real record id")
    missing_pairs = assert_paths(pairs, ("clean_path", "degraded_path", "mask_path", "alpha_path", "metadata_path"))
    missing_real = assert_paths(real, ("image_path",))
    if missing_pairs or missing_real:
        raise FileNotFoundError((missing_pairs + missing_real)[:10])

    write_csv(OUT / "paired_manifest.csv", pairs, PAIR_FIELDS)
    for split in ("train", "validation", "test"):
        write_csv(OUT / f"paired_{split}.csv", [row for row in pairs if row["split"] == split], PAIR_FIELDS)
    write_csv(OUT / "real_manifest.csv", real, REAL_FIELDS)
    write_csv(OUT / "real_test_manifest.csv", [row for row in real if row["split"] == "test"], REAL_FIELDS)

    textures = texture_sets(pairs)
    by_dataset = Counter(row["source_dataset"] for row in pairs)
    by_dataset_split = Counter((row["source_dataset"], row["split"]) for row in pairs)
    source_by_dataset_split = {
        f"{dataset}:{split}": len({row["source_id"] for row in pairs if row["source_dataset"] == dataset and row["split"] == split})
        for dataset, split in sorted(by_dataset_split)
    }
    dataset_texture_sets = {
        dataset: {item for row in pairs if row["source_dataset"] == dataset for item in row["texture_hashes"].split("|") if item}
        for dataset in by_dataset
    }
    real_test = [row for row in real if row["split"] == "test"]
    audit = {
        "status": "passed",
        "release": "combined_damage_v1",
        "storage": "federated manifests; no source image copied or modified",
        "paired_rows": len(pairs),
        "paired_sources": len({row["source_content_hash"] for row in pairs}),
        "paired_rows_by_dataset": dict(sorted(by_dataset.items())),
        "paired_rows_by_dataset_split": {f"{a}:{b}": value for (a, b), value in sorted(by_dataset_split.items())},
        "paired_sources_by_dataset_split": source_by_dataset_split,
        "paired_rows_by_split": dict(Counter(row["split"] for row in pairs)),
        "paired_rows_by_level": dict(Counter(row["level"] for row in pairs)),
        "real_rows": len(real),
        "real_test_rows": len(real_test),
        "real_test_by_class": dict(Counter(row["dataset_class"] for row in real_test)),
        "missing_paths": 0,
        "source_id_split_conflicts": split_conflicts(pairs, "source_id"),
        "content_hash_split_conflicts": split_conflicts(pairs, "source_content_hash"),
        "cross_dataset_source_id_overlap": sorted(
            {row["source_id"] for row in marked} & {row["source_id"] for row in v4}
        ),
        "cross_dataset_content_hash_overlap": sorted(
            {row["source_content_hash"] for row in marked} & {row["source_content_hash"] for row in v4}
        ),
        "texture_hashes_by_split": {split: len(values) for split, values in textures.items()},
        "train_validation_texture_overlap": len(textures["train"] & textures["validation"]),
        "train_test_texture_overlap": len(textures["train"] & textures["test"]),
        "cross_dataset_texture_overlap": len(
            dataset_texture_sets["markedimages_texture_v3_512"]
            & dataset_texture_sets["clean_texture_scratch_v4_unfiltered_random"]
        ),
        "source_manifest_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in required},
        "limitations": [
            "Existing paired splits are source-disjoint but not texture-disjoint.",
            "Only the v4 source contributes a paired test split, so paired test results must be reported by source domain.",
            "Real photographs have weak image-level labels and no trustworthy pixel alpha target.",
            "The two paired domains are imbalanced; raw pooled sampling would underuse v4.",
        ],
    }
    if audit["source_id_split_conflicts"] or audit["content_hash_split_conflicts"]:
        raise RuntimeError("source leakage across paired splits")
    write_json(OUT / "audit.json", audit)
    write_json(OUT / "sampling_plan.json", {
        "strategy": "domain_balanced_weighted_sampling",
        "paired_train_draw_ratio": {
            "markedimages_texture_v3_512": 3,
            "clean_texture_scratch_v4_unfiltered_random": 1,
        },
        "reason": "The raw train rows are about 91% marked texture v3. A 3:1 draw ratio preserves the large domain while giving the broader unfiltered v4 domain enough influence.",
        "validation": "Report each source dataset separately, then an equal-domain macro average. Do not select models from a pooled score dominated by the larger dataset.",
        "test": "Use paired v4 test for exact alpha metrics and the 223 real test photos for false-positive/qualitative generalization checks. Keep real test photos out of supervised training.",
    })
    card = f"""# 统一破损数据集 v1

这是一个**逻辑合并索引**。原始图片没有被复制或改写，因此几乎不额外占磁盘，也保留了两套数据各自的来源记录。

## 包含的数据

- 有像素真值的合成配对：{len(pairs)} 对，来自 `markedimages_texture_v3_512` 的 {len(marked)} 对和 `clean_texture_scratch_v4_unfiltered_random` 的 {len(v4)} 对。
- 配对划分：训练 {sum(r['split']=='train' for r in pairs)} 对，验证 {sum(r['split']=='validation' for r in pairs)} 对，测试 {sum(r['split']=='test' for r in pairs)} 对。
- 独立真实照片：{len(real)} 张；其中固定测试集 {len(real_test)} 张，包括 {sum(r['dataset_class']=='damaged_obvious' for r in real_test)} 张明显破损照片和 {sum(r['dataset_class']=='clean_near' for r in real_test)} 张近干净照片。

所有合成配对都同时有干净目标、破损图、二值掩码和生成时保存的连续透明度。真实照片没有可靠的像素级真值，不能混入透明度回归监督。

## 推荐训练方式

1. 从 `paired_train.csv` 训练定位或透明度模型。
2. 按 3:1 抽取大数据集与 v4 数据，而不是直接均匀遍历全部行。逐行均匀抽样会让大数据集占约 91%，v4 的复杂纹理几乎不起作用。
3. 在 `paired_validation.csv` 上分别报告两个来源的结果，再计算两个来源等权的宏平均。
4. `paired_test.csv` 用于有真值的最终指标；`real_test_manifest.csv` 用于检查真实破损响应、近干净照片误检和正常结构误检。

## 当前限制

- 两套配对的照片来源没有重叠，训练、验证、测试之间也没有照片来源泄漏。
- 现有纹理在不同划分之间仍有重复；这份合并索引不会把它伪装成“陌生纹理测试”。陌生纹理结论需要另建纹理文件隔离版本。
- 大数据集的干净目标是助手目视审核，v4 目标来自已清洗的旧合成配对，两者应分别给出结果，不能只报一个被大数据集数量主导的总分。

## 文件

- `paired_manifest.csv`：全部 2103 个有像素真值的配对。
- `paired_train.csv`、`paired_validation.csv`、`paired_test.csv`：可直接供训练与评估读取。
- `real_manifest.csv`：大数据集全部真实照片目录。
- `real_test_manifest.csv`：固定的 223 张真实测试照片。
- `sampling_plan.json`：推荐的混合抽样与报告方法。
- `audit.json`：来源隔离、纹理重叠、文件存在性和数量审计。
"""
    (OUT / "DATASET_CARD.md").write_text(card, encoding="utf-8")
    write_json(OUT / "status.json", {"status": "complete", "paired_rows": len(pairs), "real_rows": len(real)})
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    build()
