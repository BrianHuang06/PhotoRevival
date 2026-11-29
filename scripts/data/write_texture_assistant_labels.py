"""Write assistant visual labels for the 250 original texture assets.

The source texture files and the existing combined manifest are read-only inputs.
Labels are weak, image-level labels for the dominant visible damage pattern.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/textures/Resource-Boy-Grunge-Textures/Resource Boy - Grunge Textures"
COMBINED = ROOT / "data/work/combined_damage_v1/paired_manifest.csv"
OUT = ROOT / "data/work/texture_damage_labels_assistant_v1"


LABEL_IDS = {
    "scratch_linear": [
        9, 14, 17, 18, 27, 35, 43, 48, 53, 58, 59, 69, 72, 89, 106, 108,
        109, 111, 114, 116, 117, 127, 135, 148, 150, 160, 172, 179, 181,
        185, 226, 236, 240, 242, 246, 248,
    ],
    "stain_smudge": [
        2, 3, 4, 7, 10, 11, 16, 20, 21, 22, 26, 28, 32, 33, 38, 39, 41,
        44, 46, 51, 55, 57, 62, 64, 65, 66, 68, 70, 73, 74, 77, 78, 81,
        83, 90, 91, 94, 95, 96, 97, 98, 99, 101, 103, 104, 105, 110, 112,
        118, 121, 123, 125, 126, 128, 131, 132, 133, 134, 137, 141, 143,
        149, 153, 156, 158, 159, 161, 165, 167, 170, 171, 173, 174, 176,
        178, 182, 184, 186, 190, 192, 193, 195, 197, 200, 201, 205, 206,
        208, 210, 216, 218, 221, 222, 224, 228, 230, 233, 234, 239, 241,
        250,
    ],
    "abrasion_grain": [
        1, 8, 19, 24, 25, 29, 45, 49, 50, 52, 63, 67, 76, 79, 82, 84,
        86, 92, 102, 113, 119, 120, 122, 130, 136, 139, 145, 146, 154,
        157, 162, 164, 166, 168, 180, 187, 189, 191, 202, 211, 212, 214,
        220, 223, 237, 244, 245,
    ],
    "mixed_damage": [
        6, 12, 23, 31, 34, 36, 37, 40, 42, 47, 56, 60, 75, 80, 85, 87,
        88, 93, 107, 115, 124, 138, 140, 142, 147, 151, 155, 175, 177,
        194, 198, 199, 204, 207, 209, 215, 217, 225, 229, 231, 232, 238,
        243,
    ],
    "low_signal_unclear": [
        5, 13, 15, 30, 54, 61, 71, 100, 129, 144, 152, 163, 169, 183,
        188, 196, 203, 213, 219, 227, 235, 247, 249,
    ],
}

HIGH_CONFIDENCE = {
    9, 14, 17, 27, 35, 43, 48, 53, 59, 72, 89, 108, 109, 111, 114,
    116, 117, 135, 181, 185, 221, 226, 233, 236, 242, 246, 248,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(SOURCE.glob("*.jpg"))
    if len(files) != 250:
        raise RuntimeError(f"expected 250 texture files, found {len(files)}")

    id_to_label: dict[int, str] = {}
    for label, ids in LABEL_IDS.items():
        for texture_id in ids:
            if texture_id in id_to_label:
                raise RuntimeError(f"duplicate label for texture {texture_id:03d}")
            id_to_label[texture_id] = label
    expected = set(range(1, 251))
    actual = set(id_to_label)
    if actual != expected:
        raise RuntimeError(
            f"label coverage mismatch; missing={sorted(expected-actual)}, extra={sorted(actual-expected)}"
        )

    source_state_before = {
        path.name: {"size_bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in files
    }
    rows = []
    for path in files:
        texture_id = int(path.stem)
        label = id_to_label[texture_id]
        confidence = (
            "low" if label == "low_signal_unclear"
            else "high" if texture_id in HIGH_CONFIDENCE
            else "medium"
        )
        rows.append({
            "texture_id": f"{texture_id:03d}",
            "filename": path.name,
            "primary_label": label,
            "confidence": confidence,
            "reviewer": "assistant_visual",
            "annotation_version": "assistant_texture_v1",
            "sha256": sha256(path),
        })

    label_csv = OUT / "texture_labels.csv"
    with label_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (OUT / "labels.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)

    by_name = {row["filename"]: row for row in rows}
    mapped_rows = []
    unknown_names = set()
    with COMBINED.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        base_fields = reader.fieldnames or []
        for row in reader:
            names = [name.strip() for name in (row.get("texture_names") or "").split("|") if name.strip()]
            labels = []
            confidences = []
            for name in names:
                item = by_name.get(name)
                if item is None:
                    unknown_names.add(name)
                    continue
                labels.append(item["primary_label"])
                confidences.append(item["confidence"])
            if not labels:
                family = "unlabeled_no_texture"
            elif all(label == "low_signal_unclear" for label in labels):
                family = "low_signal_unclear"
            elif "mixed_damage" in labels or len(set(labels)) > 1:
                family = "mixed_damage"
            else:
                family = labels[0]
            row["texture_primary_labels"] = "|".join(labels)
            row["texture_label_confidences"] = "|".join(confidences)
            row["damage_family"] = family
            row["damage_family_label_source"] = "assistant_visual_texture_v1"
            mapped_rows.append(row)

    if unknown_names:
        raise RuntimeError(f"manifest contains unknown texture names: {sorted(unknown_names)}")
    mapped_csv = OUT / "paired_manifest_with_texture_labels.csv"
    mapped_fields = base_fields + [
        "texture_primary_labels", "texture_label_confidences", "damage_family",
        "damage_family_label_source",
    ]
    with mapped_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=mapped_fields)
        writer.writeheader()
        writer.writerows(mapped_rows)

    source_state_after = {
        path.name: {"size_bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in files
    }
    source_unchanged = source_state_before == source_state_after
    label_counts = Counter(row["primary_label"] for row in rows)
    confidence_counts = Counter(row["confidence"] for row in rows)
    pair_counts = Counter(row["damage_family"] for row in mapped_rows)
    audit = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "annotation_version": "assistant_texture_v1",
        "reviewer": "assistant_visual",
        "not_human_expert_gold": True,
        "texture_source": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "texture_count": len(rows),
        "texture_ids_complete_001_250": actual == expected,
        "label_counts": dict(sorted(label_counts.items())),
        "confidence_counts": dict(sorted(confidence_counts.items())),
        "combined_manifest_input": str(COMBINED.relative_to(ROOT)).replace("\\", "/"),
        "mapped_pair_count": len(mapped_rows),
        "mapped_pair_damage_family_counts": dict(sorted(pair_counts.items())),
        "unknown_texture_names": sorted(unknown_names),
        "source_files_unchanged_during_export": source_unchanged,
        "source_total_bytes": sum(path.stat().st_size for path in files),
    }
    with (OUT / "audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)

    card = f"""# Texture damage labels — assistant annotation v1

## Purpose

This release assigns one dominant visual damage-family label to each of the 250 original texture assets and maps those weak labels into the combined synthetic-pair manifest.

## Label definitions

- `scratch_linear`: line-shaped scratches or narrow streaks dominate.
- `stain_smudge`: stains, broad smears, bands, edge wear, or blotches dominate.
- `abrasion_grain`: dust-like grain, fine speckle, or rough abrasion dominates.
- `mixed_damage`: several damage types are prominent, so a single family would be misleading.
- `low_signal_unclear`: the preview is too faint, dark, sparse, or ambiguous for a reliable family label.

## Provenance and limits

- Reviewer: `assistant_visual`.
- These are assistant visual annotations, not human-expert gold labels.
- Labels describe the source texture as a whole. They are weak image/layer labels, not pixel-level class masks.
- For a synthetic image made from multiple textures, `damage_family` is `mixed_damage` when the layer labels disagree or a mixed texture is present.
- The existing alpha image remains the exact overall compositing support, but it does not identify the damage family of each pixel.
- Normal photo structures such as hair, clothing edges, wrinkles, text, and background lines are not represented by these texture labels. They require a separate clean-photo hard-negative annotation pass.
- The original 250 texture files and the input combined manifest were read only and were not modified.

## Counts

- Textures: {len(rows)}
- Combined paired records mapped: {len(mapped_rows)}
- Texture labels: {json.dumps(dict(sorted(label_counts.items())), ensure_ascii=False)}
- Confidence: {json.dumps(dict(sorted(confidence_counts.items())), ensure_ascii=False)}
- Pair-level families: {json.dumps(dict(sorted(pair_counts.items())), ensure_ascii=False)}

## Files

- `texture_labels.csv`: primary table for experiments.
- `labels.json`: the same texture annotations in JSON.
- `paired_manifest_with_texture_labels.csv`: copy of the combined manifest with weak texture-derived labels appended.
- `audit.json`: completeness, counts, provenance, and source-integrity checks.
- `review_sheets/`: ten contact sheets used for visual review.
"""
    (OUT / "DATASET_CARD.md").write_text(card, encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
