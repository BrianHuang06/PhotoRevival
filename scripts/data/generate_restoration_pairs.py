"""Generate reproducible local restoration pairs from explicitly reviewed targets.

The default keeps the original procedural baseline.  ``--degradation-mode
texture`` uses the project's Resource Boy grunge textures while deriving the
training mask directly from the exact alpha composited onto the target.
Original files and annotations are never modified. Existing releases are never
overwritten, and source texture files are referenced by name/hash rather than
copied into a release.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from photo_revival.datasets import (
    assert_group_splits, load_marked_dataset, read_target_reviews,
    require_separate_output, sha256, write_csv,
)
from photo_revival.paths import PROJECT_ROOT, TEXTURES_DIR


MANIFEST_FIELDS = [
    "sample_id", "source_id", "content_group", "split", "degraded_path", "clean_path",
    "mask_path", "task_kind", "seed", "metadata_path", "review_status",
]
LEVELS = ("light", "medium", "heavy")
GENERATOR_VERSION = "procedural_local_v1"
TEXTURE_GENERATOR_VERSION = "resourceboy_texture_local_v3"
DEFAULT_TEXTURE_DIR = (
    TEXTURES_DIR
    / "Resource-Boy-Grunge-Textures"
    / "Resource Boy - Grunge Textures"
)
TEXTURE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
TEXTURE_COVERAGE = {
    "light": (0.012, 0.035),
    "medium": (0.045, 0.090),
    "heavy": (0.100, 0.180),
}


class TextureContrastError(ValueError):
    """The selected texture crop cannot provide meaningful local damage."""


def sample_seed(base_seed: int, dataset_id: str, level: str) -> int:
    value = f"{GENERATOR_VERSION}:{base_seed}:{dataset_id}:{level}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big")


def texture_sample_seed(base_seed: int, dataset_id: str, level: str, variant: int) -> int:
    value = f"{TEXTURE_GENERATOR_VERSION}:{base_seed}:{dataset_id}:{level}:{variant}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big")


def list_texture_paths(texture_dir: str | Path) -> list[Path]:
    texture_dir = Path(texture_dir)
    if not texture_dir.is_dir():
        raise FileNotFoundError(f"Texture directory not found: {texture_dir}")
    paths = sorted(
        path for path in texture_dir.iterdir()
        if path.is_file() and path.suffix.lower() in TEXTURE_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"No supported texture images found in: {texture_dir}")
    return paths


@lru_cache(maxsize=512)
def _cached_file_sha256(path: str, size: int, modified_ns: int) -> str:
    del size, modified_ns
    return sha256(Path(path))


def texture_sha256(path: Path) -> str:
    stat = path.stat()
    return _cached_file_sha256(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def fit_target(image: Image.Image, resolution: int, fit: str = "crop") -> tuple[Image.Image, dict]:
    """Apply one shared geometry transform before constructing the damage layers."""
    if resolution < 32 or resolution > 4096:
        raise ValueError("resolution must be between 32 and 4096")
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    if fit == "crop":
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        box = (left, top, left + side, top + side)
        target = image.crop(box).resize((resolution, resolution), Image.Resampling.LANCZOS)
        geometry = {"mode": "center_crop", "crop_box": list(box), "resize": [resolution, resolution]}
    elif fit == "pad":
        resized = ImageOps.contain(image, (resolution, resolution), Image.Resampling.LANCZOS)
        # Edge extension avoids introducing a solid color border. Record it explicitly.
        left, top = (resolution - resized.width) // 2, (resolution - resized.height) // 2
        values = np.asarray(resized)
        values = np.pad(values, ((top, resolution - resized.height - top), (left, resolution - resized.width - left), (0, 0)), mode="edge")
        target = Image.fromarray(values).convert("RGB")
        geometry = {"mode": "aspect_preserving_resize_edge_pad", "resize": list(resized.size), "padding_left_top": [left, top]}
    else:
        raise ValueError("fit must be crop or pad")
    geometry.update(oriented_original_size=[width, height], output_size=[resolution, resolution], resampling="Pillow LANCZOS")
    return target, geometry


def local_degradation(target: Image.Image, seed: int, level: str) -> tuple[Image.Image, Image.Image, Image.Image, dict]:
    """Composite local layers and derive the binary mask from their actual alpha.

    No detector is used. Every changed pixel must be within alpha > 0; pixels
    outside the exported binary mask are bit-for-bit equal to the clean target.
    """
    if level not in LEVELS:
        raise ValueError(f"Unknown degradation level: {level}")
    rng = random.Random(seed)
    width, height = target.size
    scale = min(width, height)
    index = LEVELS.index(level)
    damaged = target.convert("RGB").copy()
    union_alpha = np.zeros((height, width), dtype=np.uint8)
    operations = []

    def apply(alpha: Image.Image, color: tuple[int, int, int], operation: dict) -> None:
        nonlocal damaged, union_alpha
        damaged = Image.composite(Image.new("RGB", target.size, color), damaged, alpha)
        union_alpha = np.maximum(union_alpha, np.asarray(alpha))
        operations.append({**operation, "color_rgb": list(color)})

    # Discontinuous, slightly irregular fine marks; these are synthetic, not detected scratches.
    for _ in range((3, 6, 10)[index]):
        x, y = rng.randint(scale // 10, width - scale // 10), rng.randint(0, height // 2)
        length = rng.randint(max(4, height // 5), max(5, height * 2 // 3))
        points = [(x, y)]
        for part in range(1, 5):
            points.append((max(0, min(width - 1, x + rng.randint(-scale // 15, scale // 15))), min(height - 1, y + length * part // 4)))
        stroke_width = rng.randint(1, (2, 4, 6)[index]) * max(1, scale // 512)
        opacity = rng.randint((125, 155, 185)[index], 245)
        alpha = Image.new("L", target.size)
        ImageDraw.Draw(alpha).line(points, fill=opacity, width=stroke_width)
        bright = rng.choice((True, True, False))
        tone = rng.randint(212, 250) if bright else rng.randint(15, 50)
        apply(alpha, (tone, tone, max(0, tone - rng.randint(0, 12))), {
            "kind": "scratch", "points": points, "width": stroke_width, "opacity": opacity,
        })

    # Bounded irregular translucent spots; the polygon, opacity and color are reproducible.
    for _ in range((1, 2, 3)[index]):
        radius = scale * rng.uniform((.035, .05, .065)[index], (.05, .075, .10)[index])
        center = (rng.uniform(radius, width - radius), rng.uniform(radius, height - radius))
        points = []
        for part in range(14):
            angle = 2 * math.pi * part / 14
            distance = radius * rng.uniform(.7, 1.15)
            points.append((round(center[0] + math.cos(angle) * distance), round(center[1] + math.sin(angle) * distance)))
        opacity = rng.randint((70, 95, 120)[index], (130, 170, 210)[index])
        alpha = Image.new("L", target.size)
        ImageDraw.Draw(alpha).polygon(points, fill=opacity)
        tone = rng.randint(105, 180)
        apply(alpha, (tone, max(0, tone - 20), max(0, tone - 38)), {
            "kind": "local_stain", "polygon": points, "opacity": opacity,
        })

    if np.count_nonzero(union_alpha) / union_alpha.size < .01:
        radius = max(2, round(scale * .075))
        cx, cy = rng.randint(radius, width - radius), rng.randint(radius, height - radius)
        box = [cx - radius, cy - radius, cx + radius, cy + radius]
        alpha = Image.new("L", target.size)
        ImageDraw.Draw(alpha).ellipse(box, fill=100)
        apply(alpha, (170, 148, 118), {"kind": "coverage_floor_stain", "ellipse": box, "opacity": 100})
    mask_values = np.where(union_alpha > 0, 255, 0).astype(np.uint8)
    coverage = float(np.count_nonzero(mask_values) / mask_values.size)
    if not .01 <= coverage <= .35:
        raise ValueError(f"Generated local mask coverage is outside 1%-35%: {coverage:.4f}")
    mask = Image.fromarray(mask_values).convert("L")
    alpha = Image.fromarray(union_alpha).convert("L")
    clean_values, damaged_values = np.asarray(target.convert("RGB")), np.asarray(damaged)
    if not np.array_equal(clean_values[mask_values == 0], damaged_values[mask_values == 0]):
        raise AssertionError("Local degradation changed pixels outside its alpha-derived mask")
    if np.array_equal(clean_values, damaged_values):
        raise AssertionError("Degradation did not change any pixels")
    return damaged, mask, alpha, {
        "generator_version": GENERATOR_VERSION, "level": level, "seed": seed,
        "operations": operations, "mask_rule": "255 where union of actual local-layer alpha is positive; otherwise 0",
        "alpha_combination": "pixelwise maximum of applied local-layer alpha", "mask_coverage": coverage,
        "task_kind": "local_restoration", "global_degradation_applied": False,
    }


def texture_local_degradation(
    target: Image.Image,
    texture_path: str | Path,
    seed: int,
    level: str,
) -> tuple[Image.Image, Image.Image, Image.Image, dict]:
    """Apply one real texture crop and export its exact compositing support.

    Resource Boy textures are mostly sparse light marks on a dark background,
    but polarity is detected so light-background files are handled as well.
    A deterministic top-intensity support keeps the three severity bands
    comparable without treating JPEG background noise as damage.
    """
    if level not in LEVELS:
        raise ValueError(f"Unknown degradation level: {level}")
    texture_path = Path(texture_path)
    if not texture_path.is_file() or texture_path.suffix.lower() not in TEXTURE_SUFFIXES:
        raise FileNotFoundError(f"Texture image not found or unsupported: {texture_path}")
    rng = random.Random(seed)
    numpy_rng = np.random.default_rng(seed ^ 0x54585452)
    width, height = target.size
    with Image.open(texture_path) as source:
        texture = ImageOps.exif_transpose(source).convert("L")
        original_size = texture.size
    rotation = rng.choice((0, 90, 180, 270))
    if rotation:
        texture = texture.rotate(rotation, expand=True)
    flipped = rng.random() < 0.5
    if flipped:
        texture = ImageOps.mirror(texture)

    # Sample a region at a varied scale, then map that one region to the target.
    texture_width, texture_height = texture.size
    zoom = rng.uniform(0.75, 1.65)
    crop_width = min(texture_width, max(8, round(width * zoom)))
    crop_height = min(texture_height, max(8, round(height * zoom)))
    crop_x = rng.randint(0, texture_width - crop_width) if texture_width > crop_width else 0
    crop_y = rng.randint(0, texture_height - crop_height) if texture_height > crop_height else 0
    crop_box = (crop_x, crop_y, crop_x + crop_width, crop_y + crop_height)
    texture = texture.crop(crop_box).resize((width, height), Image.Resampling.LANCZOS)
    values = np.asarray(texture, dtype=np.float32)
    inverted = float(np.median(values)) > 127.0
    if inverted:
        values = 255.0 - values
    if float(np.percentile(values, 99) - np.percentile(values, 25)) < 3.0:
        raise TextureContrastError(f"Texture has insufficient local contrast: {texture_path.name}")

    coverage_low, coverage_high = TEXTURE_COVERAGE[level]
    requested_coverage = rng.uniform(coverage_low, coverage_high)
    pixel_count = width * height
    selected_count = max(1, min(pixel_count - 1, round(pixel_count * requested_coverage)))
    # Tiny deterministic jitter gives an exact, reproducible selection when a
    # JPEG texture contains many pixels with the same value.
    scores = values.reshape(-1).astype(np.float64)
    scores += numpy_rng.random(pixel_count) * 1e-4
    selected_indices = np.argpartition(scores, -selected_count)[-selected_count:]
    support = np.zeros(pixel_count, dtype=bool)
    support[selected_indices] = True
    support = support.reshape(height, width)
    selected_values = values[support]
    low_value, high_value = float(selected_values.min()), float(selected_values.max())
    normalized = np.zeros_like(values, dtype=np.float32)
    if high_value > low_value:
        normalized[support] = (values[support] - low_value) / (high_value - low_value)
    else:
        normalized[support] = 1.0
    level_index = LEVELS.index(level)
    opacity_floor = (38, 58, 78)[level_index]
    opacity_ceiling = (135, 185, 225)[level_index]
    alpha_values = np.zeros((height, width), dtype=np.uint8)
    alpha_values[support] = np.clip(
        opacity_floor + normalized[support] * (opacity_ceiling - opacity_floor), 1, 255
    ).astype(np.uint8)

    damage_styles = (
        ("light_abrasion", (238, 232, 216)),
        ("dark_emulsion_crack", (28, 24, 22)),
        ("sepia_surface_stain", (128, 91, 58)),
        ("faded_emulsion", (218, 207, 184)),
    )
    style, color = rng.choice(damage_styles)
    alpha = Image.fromarray(alpha_values, mode="L")
    damaged = Image.composite(Image.new("RGB", target.size, color), target.convert("RGB"), alpha)
    mask_values = np.where(alpha_values > 0, 255, 0).astype(np.uint8)
    mask = Image.fromarray(mask_values, mode="L")
    actual_coverage = float(np.count_nonzero(mask_values) / mask_values.size)
    if not coverage_low - 1 / pixel_count <= actual_coverage <= coverage_high + 1 / pixel_count:
        raise AssertionError(f"Texture mask missed its severity band: {actual_coverage:.5f}")
    clean_values, damaged_values = np.asarray(target.convert("RGB")), np.asarray(damaged)
    if not np.array_equal(clean_values[mask_values == 0], damaged_values[mask_values == 0]):
        raise AssertionError("Texture degradation changed pixels outside its alpha-derived mask")
    if np.array_equal(clean_values, damaged_values):
        raise AssertionError("Texture degradation did not change any pixels")
    return damaged, mask, alpha, {
        "generator_version": TEXTURE_GENERATOR_VERSION,
        "level": level,
        "seed": seed,
        "texture": {
            "filename": texture_path.name,
            "sha256": texture_sha256(texture_path),
            "original_size": list(original_size),
            "rotation_degrees": rotation,
            "horizontal_flip": flipped,
            "crop_box_after_rotation": list(crop_box),
            "crop_zoom": zoom,
            "polarity_inverted": inverted,
        },
        "operation": {
            "kind": style,
            "color_rgb": list(color),
            "opacity_floor": opacity_floor,
            "opacity_ceiling": opacity_ceiling,
            "selected_texture_value_range": [low_value, high_value],
        },
        "requested_mask_coverage": requested_coverage,
        "mask_coverage": actual_coverage,
        "mask_rule": "255 exactly where the saved compositing alpha is greater than zero",
        "task_kind": "local_restoration",
        "global_degradation_applied": False,
    }


def audit_pair(clean_path: Path, degraded_path: Path, mask_path: Path, alpha_path: Path) -> dict:
    with Image.open(clean_path) as image:
        clean_mode, clean = image.mode, np.array(image)
    with Image.open(degraded_path) as image:
        degraded_mode, degraded = image.mode, np.array(image)
    with Image.open(mask_path) as image:
        mask_mode, mask = image.mode, np.array(image)
    with Image.open(alpha_path) as image:
        alpha_mode, alpha = image.mode, np.array(image)
    if clean_mode != "RGB" or degraded_mode != "RGB" or mask_mode != "L" or alpha_mode != "L":
        raise ValueError("Saved pair must use RGB target/degraded and L mask/alpha")
    if clean.shape != degraded.shape or clean.shape[:2] != mask.shape or mask.shape != alpha.shape:
        raise ValueError("Saved pair dimensions are not aligned")
    if set(np.unique(mask).tolist()) != {0, 255}:
        raise ValueError("Mask must be binary, nonempty and not all white")
    if not np.array_equal(mask > 0, alpha > 0):
        raise ValueError("Saved mask does not match the actual local alpha support")
    outside_changed = int(np.count_nonzero(np.any(clean != degraded, axis=2) & (mask == 0)))
    if outside_changed:
        raise ValueError("Saved local pair changed pixels outside its mask")
    return {"width": clean.shape[1], "height": clean.shape[0], "mask_coverage": float(np.count_nonzero(mask) / mask.size), "outside_mask_changed_pixels": outside_changed}


def comparison_sheet(rows: list[dict], directory: Path, output: Path) -> None:
    size, row_height = 224, 268
    canvas = Image.new("RGB", (size * 3, row_height * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for number, row in enumerate(rows):
        for column, (field, label) in enumerate((("clean_path", "reviewed target"), ("degraded_path", "synthetic input"), ("mask_path", "alpha-derived mask"))):
            with Image.open(directory / row[field]) as image:
                preview = ImageOps.contain(image.convert("RGB"), (size, size))
            canvas.paste(preview, (column * size, number * row_height))
            draw.text((column * size + 4, number * row_height + size + 2), label, fill="black")
        draw.text((4, number * row_height + size + 20), row["sample_id"], fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def generate_release(
    dataset_root: Path, reviews_path: Path, output_dir: Path, *,
    base_seed: int = 20260906, resolution: int = 512, limit: int | None = None,
    split: str | None = None, fit: str = "crop",
    degradation_mode: str = "procedural", texture_dir: Path = DEFAULT_TEXTURE_DIR,
    variants_per_level: int = 1,
) -> dict:
    require_separate_output(dataset_root, output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Release already exists; choose a new output path: {output_dir}")
    if split not in {None, "train", "validation"}:
        raise ValueError("Only train/validation synthesis is supported; the real test split is reserved")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be a positive number of source photos")
    if resolution < 32 or resolution > 4096 or fit not in {"crop", "pad"}:
        raise ValueError("Invalid resolution or fit")
    if degradation_mode not in {"procedural", "texture"}:
        raise ValueError("degradation_mode must be procedural or texture")
    if not 1 <= variants_per_level <= 20:
        raise ValueError("variants_per_level must be between 1 and 20")
    texture_paths = list_texture_paths(texture_dir) if degradation_mode == "texture" else []
    samples = load_marked_dataset(dataset_root)
    assert_group_splits(samples)
    reviews = read_target_reviews(reviews_path, samples)
    eligible = sorted((s for s in samples if s.dataset_id in reviews and s.split in {"train", "validation"} and (split is None or s.split == split)), key=lambda s: (s.split, s.dataset_id))
    chosen, groups, skipped = [], set(), []
    for sample in eligible:
        if sample.content_group in groups:
            skipped.append(sample.dataset_id)
            continue
        chosen.append(sample)
        groups.add(sample.content_group)
    if limit is not None:
        chosen = chosen[:limit]
    if not chosen:
        raise ValueError("No explicitly approved clean_near targets match this request; fill reviews.csv first")
    for sample in chosen:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sample.dataset_id):
            raise ValueError(f"Unsafe dataset ID for output filenames: {sample.dataset_id!r}")
    staging = output_dir.with_name(output_dir.name + ".incomplete")
    require_separate_output(dataset_root, staging)
    if staging.exists():
        raise FileExistsError(f"An unfinished build exists; inspect it or use a new output path: {staging}")
    staging.mkdir(parents=True)
    for folder in ("target", "degraded", "masks", "alpha", "metadata"):
        (staging / folder).mkdir()
    rows, audits = [], []
    skipped_low_contrast_textures: Counter[str] = Counter()
    for sample in chosen:
        with Image.open(sample.image_path) as source:
            target, geometry = fit_target(source, resolution, fit)
        clean_relative = f"target/{sample.dataset_id}.png"
        target.save(staging / clean_relative)
        review = reviews[sample.dataset_id]
        for level in LEVELS:
            for variant_index in range(variants_per_level):
                if degradation_mode == "texture":
                    seed = texture_sample_seed(base_seed, sample.dataset_id, level, variant_index)
                    for texture_offset in range(len(texture_paths)):
                        texture_path = texture_paths[(seed + texture_offset) % len(texture_paths)]
                        try:
                            degraded, mask, alpha, parameters = texture_local_degradation(
                                target, texture_path, seed, level,
                            )
                        except TextureContrastError:
                            skipped_low_contrast_textures[texture_path.name] += 1
                            continue
                        parameters["texture"]["selection_offset"] = texture_offset
                        break
                    else:
                        raise ValueError("No texture produced a sufficiently contrasted local crop")
                else:
                    seed = (
                        sample_seed(base_seed, sample.dataset_id, level)
                        if variants_per_level == 1
                        else int.from_bytes(hashlib.sha256(
                            f"{GENERATOR_VERSION}:{base_seed}:{sample.dataset_id}:{level}:{variant_index}".encode("utf-8")
                        ).digest()[:8], "big")
                    )
                    degraded, mask, alpha, parameters = local_degradation(target, seed, level)
                variant_suffix = "" if variants_per_level == 1 else f"_v{variant_index + 1:02d}"
                sample_id = f"{sample.dataset_id}_{level}{variant_suffix}"
                degraded_relative, mask_relative = f"degraded/{sample_id}.png", f"masks/{sample_id}.png"
                alpha_relative, metadata_relative = f"alpha/{sample_id}.png", f"metadata/{sample_id}.json"
                degraded.save(staging / degraded_relative)
                mask.save(staging / mask_relative)
                alpha.save(staging / alpha_relative)
                metadata = {
                    "sample_id": sample_id, "dataset_id": sample.dataset_id, "source_id": sample.source_id,
                    "content_group": sample.content_group, "split": sample.split,
                    "source_export_path": sample.index_record["export_path"], "source_file_sha256": sha256(sample.image_path),
                    "base_seed": base_seed, "seed": seed, "variant_index": variant_index,
                    "geometry": geometry, "degradation": parameters,
                    "local_alpha_path": alpha_relative, "path_base": "release manifest directory",
                    "target_review": review, "review_caveat": "assistant_visual is an assistant-reviewed pilot target, not human gold ground truth",
                    "original_index_record": sample.index_record, "original_damage_record": sample.damage_record,
                }
                (staging / metadata_relative).write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                rows.append({
                    "sample_id": sample_id, "source_id": sample.source_id, "content_group": sample.content_group,
                    "split": sample.split, "degraded_path": degraded_relative, "clean_path": clean_relative,
                    "mask_path": mask_relative, "task_kind": "local_restoration", "seed": str(seed),
                    "metadata_path": metadata_relative,
                    "review_status": "human_reviewed" if review["review_method"] == "human_visual" else "assistant_visual",
                })
                audits.append({"sample_id": sample_id, **audit_pair(staging / clean_relative, staging / degraded_relative, staging / mask_relative, staging / alpha_relative)})
    write_csv(staging / "manifest.csv", rows, MANIFEST_FIELDS)
    summary = {
        "generator_version": TEXTURE_GENERATOR_VERSION if degradation_mode == "texture" else GENERATOR_VERSION,
        "degradation_mode": degradation_mode,
        "source_photo_count": len(chosen), "pair_count": len(rows),
        "split_counts": dict(Counter(row["split"] for row in rows)), "review_status_counts": dict(Counter(row["review_status"] for row in rows)),
        "base_seed": base_seed, "resolution": resolution, "fit": fit, "levels": list(LEVELS),
        "variants_per_level": variants_per_level,
        "task_kind": "local_restoration", "real_test_used": False, "original_package_modified": False,
        "source_dataset_ids": [s.dataset_id for s in chosen], "skipped_duplicate_group_dataset_ids": skipped,
        "outside_mask_changed_pixels": sum(row["outside_mask_changed_pixels"] for row in audits),
        "mask_coverage_min": min(row["mask_coverage"] for row in audits), "mask_coverage_max": max(row["mask_coverage"] for row in audits),
        "checks": "Saved PNG modes, dimensions, binary/nonempty masks, alpha agreement and unchanged outside-mask pixels checked for every pair",
        "texture_source": ({
            "directory": str(Path(texture_dir).resolve()),
            "image_count": len(texture_paths),
            "low_contrast_attempts_skipped": sum(skipped_low_contrast_textures.values()),
            "low_contrast_texture_filenames": dict(sorted(skipped_low_contrast_textures.items())),
            "raw_textures_copied_to_release": False,
            "license_file": str((Path(texture_dir) / "License.txt").resolve()) if (Path(texture_dir) / "License.txt").is_file() else None,
            "license_sha256": sha256(Path(texture_dir) / "License.txt") if (Path(texture_dir) / "License.txt").is_file() else None,
            "license_note": "Derivative use permitted; raw texture resale, sublicensing, or redistribution prohibited.",
        } if degradation_mode == "texture" else None),
        "limitations": "Local synthetic damage only; no global degradation or semantic repair ground truth. No unreviewed clean_near targets are used. Assistant review is not human gold. Original source metadata omissions remain in each sample metadata.",
        "pairs": audits,
    }
    (staging / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for start in range(0, len(rows), 6):
        comparison_sheet(rows[start:start + 6], staging, staging / "contact_sheets" / f"comparison_{start // 6 + 1:03d}.jpg")
    hashes = {path.relative_to(staging).as_posix(): sha256(path) for path in sorted(staging.rglob("*")) if path.is_file()}
    (staging / "files_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    # A completed release appears only after every saved pair passed its audit.
    if output_dir.exists():
        raise FileExistsError(f"Output appeared during generation; refusing to overwrite: {output_dir}")
    staging.rename(output_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "MarkedImages")
    parser.add_argument("--work-dir", type=Path, default=PROJECT_ROOT / "data/work/markedimages_v1")
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20260906)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--limit", type=int, help="Maximum number of approved source photographs, before generating three levels")
    parser.add_argument("--split", choices=["train", "validation"])
    parser.add_argument("--fit", choices=["crop", "pad"], default="crop")
    parser.add_argument("--degradation-mode", choices=["procedural", "texture"], default="procedural")
    parser.add_argument("--texture-dir", type=Path, default=DEFAULT_TEXTURE_DIR)
    parser.add_argument("--variants-per-level", type=int, default=1)
    args = parser.parse_args()
    output = args.output or args.work_dir / "releases/local_v1"
    if not output.resolve().is_relative_to(args.work_dir.resolve()):
        parser.error("--output must stay inside --work-dir")
    report = generate_release(args.dataset_root, args.reviews or args.work_dir / "reviews.csv", output,
                              base_seed=args.seed, resolution=args.resolution, limit=args.limit, split=args.split,
                              fit=args.fit, degradation_mode=args.degradation_mode,
                              texture_dir=args.texture_dir, variants_per_level=args.variants_per_level)
    print(json.dumps({"release": str(output), "pair_count": report["pair_count"], "split_counts": report["split_counts"], "outside_mask_changed_pixels": report["outside_mask_changed_pixels"]}))


if __name__ == "__main__":
    main()
