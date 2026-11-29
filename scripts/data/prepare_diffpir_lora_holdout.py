"""Freeze a source-and-texture-disjoint v3 test split without changing images.

The existing validation set remains a development set. Candidate test textures
are taken only from the original training set and must be absent from that
validation set. Rows crossing either held-out axis are embargoed, not relabeled
as training. Selection uses metadata only, never restored-image scores.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/work/markedimages_v1/releases/texture_v3_512/manifest.csv"
OUTPUT = ROOT / "artifacts/evaluations/diffpir_lora_feasibility_20261007"
TEXTURE_COUNT = 55
TEST_GROUP_COUNT = 66
SEED = "PhotoRevival-DiffPIR-LoRA-holdout-20261007-v1"
PATH_FIELDS = ("degraded_path", "clean_path", "mask_path", "metadata_path")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ordered(values: set[str], label: str) -> list[str]:
    return sorted(values, key=lambda value: hashlib.sha256(
        f"{SEED}:{label}:{value}".encode("utf-8")
    ).hexdigest())


def texture_hash(metadata: dict) -> str:
    texture = metadata["degradation"]["texture"]
    if not isinstance(texture, dict) or not texture.get("sha256"):
        raise ValueError("v3 holdout requires exactly one recorded texture per pair")
    return str(texture["sha256"])


def main() -> None:
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    assert len(rows) == 1911 and len({r["sample_id"] for r in rows}) == len(rows)
    assert Counter(r["split"] for r in rows) == {"train": 1713, "validation": 198}

    texture_by_id: dict[str, str] = {}
    for row in rows:
        metadata_path = SOURCE.parent / row["metadata_path"]
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["sample_id"] == row["sample_id"]
        assert metadata["content_group"] == row["content_group"]
        assert metadata["split"] == row["split"]
        texture_by_id[row["sample_id"]] = texture_hash(metadata)

    original_train = [r for r in rows if r["split"] == "train"]
    original_validation = [r for r in rows if r["split"] == "validation"]
    validation_textures = {texture_by_id[r["sample_id"]] for r in original_validation}
    train_textures = {texture_by_id[r["sample_id"]] for r in original_train}
    candidates = train_textures - validation_textures
    if len(candidates) < TEXTURE_COUNT:
        raise ValueError(f"Only {len(candidates)} train-only textures available")
    test_textures = set(ordered(candidates, "texture")[:TEXTURE_COUNT])

    group_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in original_train:
        group_rows[row["content_group"]].append(row)
    eligible_groups = {group for group, members in group_rows.items()
                       if any(texture_by_id[r["sample_id"]] in test_textures for r in members)}
    if len(eligible_groups) < TEST_GROUP_COUNT:
        raise ValueError(f"Only {len(eligible_groups)} test-eligible source groups")
    test_groups = set(ordered(eligible_groups, "group")[:TEST_GROUP_COUNT])

    allocated: dict[str, list[dict[str, str]]] = defaultdict(list)
    embargo = Counter()
    for row in rows:
        if row["split"] == "validation":
            allocated["validation"].append(row)
            continue
        test_group = row["content_group"] in test_groups
        test_texture = texture_by_id[row["sample_id"]] in test_textures
        if test_group and test_texture:
            allocated["test"].append(row)
        elif not test_group and not test_texture:
            allocated["train"].append(row)
        else:
            embargo["source_only" if test_group else "texture_only"] += 1

    split_groups = {name: {r["content_group"] for r in members}
                    for name, members in allocated.items()}
    split_textures = {name: {texture_by_id[r["sample_id"]] for r in members}
                      for name, members in allocated.items()}
    assert len(split_groups["test"]) == TEST_GROUP_COUNT
    assert len(allocated["test"]) >= 60
    assert all(not split_groups[a] & split_groups[b]
               for a, b in (("train", "test"), ("train", "validation"),
                            ("validation", "test")))
    assert not split_textures["test"] & split_textures["train"]
    assert not split_textures["test"] & split_textures["validation"]
    assert len(allocated["train"]) + len(allocated["validation"]) + len(allocated["test"]) + sum(embargo.values()) == len(rows)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = OUTPUT / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for split in ("train", "validation", "test"):
            for original in allocated[split]:
                row = original.copy()
                row["split"] = split
                for key in PATH_FIELDS:
                    if row[key]:
                        row[key] = str((SOURCE.parent / row[key]).resolve())
                writer.writerow(row)

    audit = {
        "protocol": "diffpir_lora_source_texture_holdout_v1",
        "source_manifest": str(SOURCE),
        "source_manifest_sha256": digest(SOURCE),
        "derived_manifest": str(manifest),
        "derived_manifest_sha256": digest(manifest),
        "seed": SEED,
        "selection": {"textures": TEXTURE_COUNT, "source_groups": TEST_GROUP_COUNT,
                      "eligible_texture_pool": len(candidates),
                      "eligible_source_groups": len(eligible_groups)},
        "rows": {name: len(allocated[name]) for name in ("train", "validation", "test")},
        "source_groups": {name: len(split_groups[name]) for name in ("train", "validation", "test")},
        "textures": {name: len(split_textures[name]) for name in ("train", "validation", "test")},
        "damage_levels": {name: dict(sorted(Counter(r["sample_id"].rsplit("_", 1)[-1]
                                             for r in allocated[name]).items()))
                          for name in ("train", "validation", "test")},
        "embargoed_rows": dict(embargo),
        "test_texture_hashes": sorted(test_textures),
        "test_content_groups": sorted(test_groups),
        "caveats": [
            "Original v3 targets are assistant_visual, not human-verified gold labels.",
            "The old 198-pair validation split was previously inspected and remains developmental.",
            "Test selection uses metadata only. Existing image files are never modified.",
            "Unseen source and texture files do not establish real-world or automatic-mask generalization.",
        ],
    }
    (OUTPUT / "split_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: audit[key] for key in ("rows", "source_groups", "textures", "damage_levels", "embargoed_rows")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
