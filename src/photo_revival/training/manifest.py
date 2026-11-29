"""Validated, explicitly split supervision for restoration experiments.

Image-level damage labels are not restoration targets. Each manifest row must
name an aligned clean/degraded pair and a trusted, binary local damage mask.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

REQUIRED_COLUMNS = {
    "sample_id", "source_id", "content_group", "split", "degraded_path",
    "clean_path", "mask_path", "task_kind", "seed", "metadata_path", "review_status",
}
APPROVED_REVIEWS = {"reviewed", "approved", "human_reviewed", "human_approved"}


@dataclass(frozen=True)
class ManifestSample:
    sample_id: str
    source_id: str
    content_group: str
    split: str
    degraded_path: Path
    clean_path: Path
    mask_path: Path
    task_kind: str
    seed: int
    metadata_path: Path | None
    review_status: str
    clean_sha256: str
    width: int
    height: int
    mask_coverage: float


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_details(path: Path) -> tuple[tuple[int, int], str]:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.load()
        digest = hashlib.sha256()
        digest.update(f"{image.width}x{image.height}:RGB:".encode("ascii"))
        digest.update(image.tobytes())
        return image.size, digest.hexdigest()


def load_manifest(
    path: str | Path,
    *,
    allow_assistant_visual: bool = False,
    allowed_task_kinds: set[str] | None = None,
) -> dict[str, list[ManifestSample]]:
    """Validate the entire manifest before returning any split.

    Both compressed-file and decoded-pixel hashes are checked across splits;
    multiple degradations of one source may occur within the same split.
    Near duplicates rely on the upstream content_group annotation.
    """
    path = Path(path).resolve()
    splits: dict[str, list[ManifestSample]] = {"train": [], "validation": [], "test": []}
    task_kinds = allowed_task_kinds or {"local_restoration"}
    seen_ids: set[str] = set()
    memberships: dict[tuple[str, str], str] = {}
    details_cache: dict[Path, tuple[tuple[int, int], str]] = {}
    hash_cache: dict[Path, str] = {}

    def resolve_file(value: str, field: str, row_number: int) -> Path:
        if not value:
            raise ValueError(f"Row {row_number}: missing {field}")
        candidate = Path(value)
        candidate = candidate.resolve() if candidate.is_absolute() else (path.parent / candidate).resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"Row {row_number}: {field} not found: {candidate}")
        return candidate

    def register(kind: str, value: str, split: str, sample_id: str) -> None:
        key = kind, value
        previous = memberships.get(key)
        if previous is not None and previous != split:
            raise ValueError(f"Cross-split leakage for {kind} in {sample_id}: {previous} and {split}")
        memberships[key] = split

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
        for row_number, raw in enumerate(reader, start=2):
            row = {key: (raw.get(key) or "").strip() for key in REQUIRED_COLUMNS}
            sample_id = row["sample_id"]
            if not sample_id or sample_id in seen_ids:
                raise ValueError(f"Row {row_number}: missing or duplicate sample_id: {sample_id}")
            seen_ids.add(sample_id)
            split = row["split"]
            if split not in splits:
                raise ValueError(f"{sample_id}: split must be train, validation, or test")
            for field in ("source_id", "content_group"):
                if not row[field]:
                    raise ValueError(f"{sample_id}: {field} is required to prevent leakage")
                register(field, row[field], split, sample_id)
            review = row["review_status"]
            if review not in APPROVED_REVIEWS and not (review == "assistant_visual" and allow_assistant_visual):
                raise ValueError(
                    f"{sample_id}: review_status={review!r} is not approved; assistant_visual "
                    "requires --smoke or the explicit --allow-assistant-visual pilot opt-in"
                )
            if row["task_kind"] not in task_kinds:
                raise ValueError(f"{sample_id}: unsupported task_kind {row['task_kind']!r}")
            degraded = resolve_file(row["degraded_path"], "degraded_path", row_number)
            clean = resolve_file(row["clean_path"], "clean_path", row_number)
            mask = resolve_file(row["mask_path"], "mask_path", row_number)
            metadata = resolve_file(row["metadata_path"], "metadata_path", row_number) if row["metadata_path"] else None
            for image_path in (clean, degraded):
                if image_path not in details_cache:
                    details_cache[image_path] = _image_details(image_path)
                    hash_cache[image_path] = file_sha256(image_path)
                register("image_sha256", hash_cache[image_path], split, sample_id)
                register("decoded_image_sha256", details_cache[image_path][1], split, sample_id)
            clean_size, clean_hash = details_cache[clean]
            if clean_size != details_cache[degraded][0]:
                raise ValueError(f"{sample_id}: clean/degraded dimensions differ")
            with Image.open(mask) as mask_image:
                mask_image = ImageOps.exif_transpose(mask_image).convert("L")
                if mask_image.size != clean_size:
                    raise ValueError(f"{sample_id}: mask dimensions differ from the image pair")
                mask_values = np.asarray(mask_image)
                if not np.isin(mask_values, [0, 255]).all():
                    raise ValueError(f"{sample_id}: external mask must be binary 0/255 (white = damage)")
                coverage = float(np.mean(mask_values == 255))
                if coverage <= 0 or coverage >= 1:
                    raise ValueError(f"{sample_id}: local damage mask must be nonempty and not full white")
            try:
                seed = int(row["seed"])
            except ValueError as error:
                raise ValueError(f"{sample_id}: seed must be an integer") from error
            splits[split].append(ManifestSample(
                sample_id, row["source_id"], row["content_group"], split,
                degraded, clean, mask, row["task_kind"], seed, metadata, review,
                clean_hash, clean_size[0], clean_size[1], coverage,
            ))
    if not seen_ids:
        raise ValueError("Manifest contains no samples")
    return splits
