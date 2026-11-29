"""Read the MarkedImages package without changing its annotations or files.

``clean_near`` is an algorithmic candidate label, not approval to use a photo as
a clean restoration target. Target approval lives in a separate review CSV.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath


DAMAGE_LABELS = (
    "scratch", "crack", "fold", "dust", "stain", "mold", "tear",
    "missing_region", "fading", "color_cast", "blur", "noise",
    "jpeg_artifact", "uneven_exposure",
)
SPLITS = {"train", "validation", "test"}
REVIEW_FIELDS = ["dataset_id", "target_approved", "reviewer", "review_method", "notes"]
KNOWN_CONTENT_GROUPS = {
    "clean_near_000583": "near_duplicate_clean_near_000583_000585",
    "clean_near_000585": "near_duplicate_clean_near_000583_000585",
}


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Missing or duplicate CSV headers: {path}")
        rows = list(reader)
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError(f"Malformed CSV row: {path}")
        return rows


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def resolve_relative_path(root: str | Path, value: str, *, must_exist: bool = True) -> Path:
    """Resolve a package path, rejecting absolute paths, traversal and symlink escape."""
    if not value or not value.strip() or "\x00" in value:
        raise ValueError("A nonempty relative path is required")
    normalized = value.replace("\\", "/")
    relative = Path(normalized)
    windows = PureWindowsPath(value)
    if relative.is_absolute() or windows.drive or windows.root or ".." in relative.parts:
        raise ValueError(f"Unsafe relative path: {value!r}")
    base = Path(root).resolve()
    resolved = (base / relative).resolve()
    if not resolved.is_relative_to(base) or resolved == base:
        raise ValueError(f"Path leaves its dataset directory: {value!r}")
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def require_separate_output(dataset_root: Path, output: Path) -> None:
    """Disallow output into the original package, even through a symlink."""
    if output.resolve().is_relative_to(dataset_root.resolve()):
        raise ValueError("Output must be outside the read-only MarkedImages package")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class MarkedImage:
    dataset_id: str
    source_id: str
    content_group: str
    split: str
    image_path: Path
    index_record: dict[str, str]
    damage_record: dict[str, str]

    @property
    def dataset_class(self) -> str:
        return self.index_record["dataset_class"]

    @property
    def damage_labels(self) -> tuple[str, ...]:
        return tuple(label for label in DAMAGE_LABELS if self.damage_record[f"damage_{label}"] == "1")


def _unique(rows: list[dict[str, str]], key: str, table: str) -> dict[str, dict[str, str]]:
    result = {}
    for row in rows:
        value = row.get(key, "")
        if not value or value in result:
            raise ValueError(f"Missing or duplicate {key} in {table}: {value!r}")
        result[value] = row
    return result


def load_marked_dataset(dataset_root: str | Path) -> list[MarkedImage]:
    root = Path(dataset_root).resolve()
    index_path = resolve_relative_path(root, "indexes/dataset_index.csv")
    damage_path = resolve_relative_path(root, "labels/damage_labels.csv")
    index = read_csv(index_path)
    damage = _unique(read_csv(damage_path), "source_id", "damage_labels")
    _unique(index, "dataset_id", "dataset_index")
    sources = _unique(index, "source_id", "dataset_index")
    if set(sources) != set(damage):
        raise ValueError("Index and damage labels contain different source IDs")
    result = []
    for row in index:
        if row.get("split") not in SPLITS:
            raise ValueError(f"Unknown or absent split: {row.get('split')!r}")
        annotation = damage[row["source_id"]]
        for label in DAMAGE_LABELS:
            key = f"damage_{label}"
            if annotation.get(key) not in {"0", "1"} or row.get(key) != annotation[key]:
                raise ValueError(f"Invalid or inconsistent {key}: {row['dataset_id']}")
        result.append(MarkedImage(
            dataset_id=row["dataset_id"], source_id=row["source_id"],
            content_group=KNOWN_CONTENT_GROUPS.get(row["dataset_id"], row["source_id"]),
            split=row["split"], image_path=resolve_relative_path(root, row["export_path"]),
            index_record=row.copy(), damage_record=annotation.copy(),
        ))
    return result


def read_target_reviews(path: str | Path, samples: list[MarkedImage]) -> dict[str, dict[str, str]]:
    """Return explicit approvals; all-zero damage labels never imply approval."""
    rows = read_csv(path)
    if rows and not set(REVIEW_FIELDS).issubset(rows[0]):
        raise ValueError(f"Review CSV requires fields: {REVIEW_FIELDS}")
    unique = _unique(rows, "dataset_id", "reviews")
    known = {sample.dataset_id: sample for sample in samples}
    if unknown := unique.keys() - known.keys():
        raise ValueError(f"Unknown dataset IDs in reviews: {sorted(unknown)}")
    approved = {}
    for dataset_id, row in unique.items():
        decision = row["target_approved"].strip()
        if decision not in {"", "0", "1"}:
            raise ValueError(f"target_approved must be blank, 0 or 1: {dataset_id}")
        if decision != "1":
            continue
        if not row["reviewer"].strip() or not row["review_method"].strip():
            raise ValueError(f"Approved targets need reviewer and review_method: {dataset_id}")
        if row["review_method"] not in {"assistant_visual", "human_visual"}:
            raise ValueError(f"Unknown visual review method: {dataset_id}")
        if known[dataset_id].dataset_class != "clean_near":
            raise ValueError(f"Only reviewed clean_near candidates may be clean targets: {dataset_id}")
        approved[dataset_id] = row.copy()
    return approved


def assert_group_splits(samples: list[MarkedImage]) -> None:
    groups: dict[str, set[str]] = defaultdict(set)
    for sample in samples:
        groups[sample.content_group].add(sample.split)
    conflicts = {key: sorted(splits) for key, splits in groups.items() if len(splits) > 1}
    if conflicts:
        raise ValueError(f"Content groups span multiple splits: {json.dumps(conflicts)}")
