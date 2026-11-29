"""Read-only, CPU-only development-set complementarity diagnostics.

This script never trains, changes model weights, or reads the sealed test set.
The per-pixel oracle reads GT and is NOT an inference algorithm. Blend scores
describe this already-observed development set; they do not select a deployment
setting or constitute an independent validation result.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/pixel_fusion_pilot_20261018"
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)
SEEDS = (42, 817)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_image(path_string: str, digest: str, mode: str) -> np.ndarray:
    path = (ROOT / path_string).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Outside project: {path}")
    if sha(path) != digest:
        raise ValueError(f"Hash mismatch: {path_string}")
    with Image.open(path) as image:
        if image.size != (512, 512):
            raise ValueError(f"Unexpected native geometry: {path_string}")
        return np.asarray(image.convert(mode)).copy()


def erode_disk(support: np.ndarray, radius: int) -> np.ndarray:
    """Exact lattice Euclidean-radius erosion, with out-of-image pixels zero."""
    height, width = support.shape
    padded = np.pad(support, radius, constant_values=False)
    eroded = support.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy * dy + dx * dx <= radius * radius:
                eroded &= padded[radius + dy : radius + dy + height,
                                  radius + dx : radius + dx + width]
    return eroded


def region_metrics(telea_error, c_error, region):
    count = int(region.sum())
    if not count:
        return {"pixels": 0}
    t, c = telea_error[region], c_error[region]
    oracle = np.minimum(t, c)
    return {
        "pixels": count,
        "telea_mse": float(t.mean()),
        "C_mse": float(c.mean()),
        "oracle_mse": float(oracle.mean()),
        "C_strictly_better_pixel_fraction": float((c < t).mean()),
        "tie_pixel_fraction": float((c == t).mean()),
        "oracle_absolute_gain_over_telea": float((t - oracle).mean()),
    }


def mean_metrics(rows):
    keys = sorted(set.intersection(*(set(row) for row in rows)))
    return {key: float(np.mean([row[key] for row in rows])) for key in keys
            if key != "pixels"}


def source_equal(rows, getter):
    by_source = defaultdict(list)
    omitted = 0
    for row in rows:
        value = getter(row)
        if value is not None:
            by_source[row["source_id"]].append(value)
        else:
            omitted += 1
    per_source = {source: mean_metrics(values)
                  for source, values in sorted(by_source.items())}
    return {
        "mean": mean_metrics(list(per_source.values())) if per_source else {},
        "source_count": len(per_source),
        "sample_seed_count": sum(map(len, by_source.values())),
        "omitted_empty_region_sample_seed_count": omitted,
        "per_source": per_source,
    }


def main():
    protocol_path = OUT / "protocol.json"
    records_path = OUT / "evaluation_records.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    records = json.loads(records_path.read_text(encoding="utf-8"))
    samples = [row for row in protocol["samples"] if row["group"] == "dev"]
    if len(samples) != 36 or len({r["source_id"] for r in samples}) != 12:
        raise ValueError("Expected frozen 36-pair / 12-source development subset")
    lookup = {(r["id"], r["method"], r["seed"]): r for r in records}
    if len(lookup) != len(records):
        raise ValueError("Duplicate evaluation identity")
    diagnostics = []
    checked_files = set()
    for sample in samples:
        target = read_image(sample["clean_path"], sample["clean_sha256"], "RGB").astype(np.float64)
        degraded = read_image(sample["degraded_path"], sample["degraded_sha256"], "RGB")
        support = read_image(sample["mask_path"], sample["mask_sha256"], "L") > 0
        checked_files.update(sample[key] for key in ("clean_path", "degraded_path", "mask_path"))
        if not support.any() or not np.array_equal(target[~support], degraded[~support]):
            raise ValueError("Empty mask or changed outside-mask target")
        telea_record = lookup[(sample["id"], "telea", None)]
        telea_output = telea_record["outputs"]["writeback"]
        telea = read_image(telea_output["path"], telea_output["sha256"], "RGB").astype(np.float64)
        checked_files.add(telea_output["path"])
        if not np.array_equal(telea[~support], degraded[~support]):
            raise ValueError("Telea changed pixels outside original mask")
        telea_error = np.square(telea - target).mean(axis=2)
        if abs(telea_error[support].mean() - telea_record["primary_metrics"]["masked_mse"]) > 1e-6:
            raise ValueError("Independent Telea MSE disagrees with frozen evaluation")
        eroded2, eroded5 = erode_disk(support, 2), erode_disk(support, 5)
        luminance = telea @ np.array([0.299, 0.587, 0.114])
        gy, gx = np.gradient(luminance)
        gradient = np.sqrt(gx * gx + gy * gy)
        gradient_threshold = float(np.median(gradient[support]))
        regions = {
            "mask_all": support,
            "distance_to_known_lte_2px": support & ~eroded2,
            "distance_to_known_gt_2_lte_5px": eroded2 & ~eroded5,
            "distance_to_known_gt_5px": eroded5,
            "telea_gradient_lte_image_mask_median": support & (gradient <= gradient_threshold),
            "telea_gradient_gt_image_mask_median": support & (gradient > gradient_threshold),
        }
        for seed in SEEDS:
            c_record = lookup[(sample["id"], "C", seed)]
            c_output = c_record["outputs"]["writeback"]
            prediction = read_image(c_output["path"], c_output["sha256"], "RGB").astype(np.float64)
            checked_files.add(c_output["path"])
            if not np.array_equal(prediction[~support], degraded[~support]):
                raise ValueError("C changed pixels outside original mask")
            c_error = np.square(prediction - target).mean(axis=2)
            if abs(c_error[support].mean() - c_record["primary_metrics"]["masked_mse"]) > 1e-6:
                raise ValueError("Independent C MSE disagrees with frozen evaluation")
            row = {
                "id": sample["id"], "source_id": sample["source_id"],
                "level": sample["level"], "seed": seed,
                "telea_gradient_threshold": gradient_threshold,
                "regions": {name: region_metrics(telea_error, c_error, region)
                            for name, region in regions.items()},
                "blends": {},
            }
            for alpha in ALPHAS:
                blend = (1.0 - alpha) * telea + alpha * prediction
                error = np.square(blend - target).mean(axis=2)
                quantized_error = np.square(np.rint(blend) - target).mean(axis=2)
                row["blends"][str(alpha)] = {
                    "masked_mse_float": float(error[support].mean()),
                    "full_mse_float": float(error.mean()),
                    "masked_mse_uint8_round": float(quantized_error[support].mean()),
                    "full_mse_uint8_round": float(quantized_error.mean()),
                }
            row["patch_oracles"] = {}
            for side in (8, 16, 32):
                shape = (512 // side, side, 512 // side, side)
                total_t = (telea_error * support).reshape(shape).sum(axis=(1, 3))
                total_c = (c_error * support).reshape(shape).sum(axis=(1, 3))
                count = support.reshape(shape).sum(axis=(1, 3))
                total_best = float(np.minimum(total_t, total_c).sum())
                row["patch_oracles"][str(side)] = {
                    "masked_mse": total_best / int(support.sum()),
                    "full_mse": total_best / support.size,
                    "C_selected_mask_pixel_fraction": float(count[total_c < total_t].sum() / support.sum()),
                }
            diagnostics.append(row)
    if len(diagnostics) != 72:
        raise ValueError("Expected 72 sample-seed evaluations")
    for source in {r["source_id"] for r in diagnostics}:
        rows = [r for r in diagnostics if r["source_id"] == source]
        if {(r["level"], r["seed"]) for r in rows} != {
            (level, seed) for level in ("light", "medium", "heavy") for seed in SEEDS
        }:
            raise ValueError("Unbalanced source / severity / seed evaluation")
    region_names = list(diagnostics[0]["regions"])
    regions_summary = {}
    for name in region_names:
        regions_summary[name] = source_equal(diagnostics, lambda row: (
            row["regions"][name] if row["regions"][name]["pixels"] else None
        ))
    blends_summary = {
        str(alpha): source_equal(diagnostics, lambda row, key=str(alpha): row["blends"][key])
        for alpha in ALPHAS
    }
    for alpha, summary in blends_summary.items():
        summary["sources_strictly_better_than_telea_float_masked_mse"] = sum(
            values["masked_mse_float"] < blends_summary["0.0"]["per_source"][source]["masked_mse_float"]
            for source, values in summary["per_source"].items()
        )
    level_summary = {
        level: source_equal([r for r in diagnostics if r["level"] == level],
                            lambda row: row["regions"]["mask_all"])
        for level in ("light", "medium", "heavy")
    }
    result = {
        "status": "completed_development_diagnostic_only",
        "protocol_sha256": sha(protocol_path),
        "evaluation_records_sha256": sha(records_path),
        "script_sha256": sha(Path(__file__).resolve()),
        "warnings": [
            "The pixel oracle uses clean GT and cannot be used at inference or deployed.",
            "Oracle selects an entire RGB pixel from Telea or C using mean RGB squared error, not a separate source per color channel.",
            "Oracle MSE is an ideal discrete-selector lower bound, not a lower bound for every possible reconstruction model.",
            "All results are post-hoc diagnostics on the already-observed development set, not blind validation.",
            "Uniform blend grid is diagnostic only; this script does not select, deploy, or train a blend coefficient.",
            "Twelve source photos are the replication units; severities and seeds are not independent source samples.",
            "Pixel-MSE superiority does not by itself establish perceptual preference or a learnable inference-time gate.",
        ],
        "definitions": {
            "aggregation": "Mean over two seeds within each severity, mean over three severities within each source, equal mean over 12 sources. Complete balanced records make a source's six-row mean equivalent. Empty-region entries are omitted and their counts reported.",
            "error_units": "RGB squared error in uint8 [0,255] units; per-pixel error is mean over three channels.",
            "blend": "(1-alpha)*Telea + alpha*C. Float metrics avoid rounding; additional metrics use numpy.rint to uint8-representable integer values. No output image is saved or deployed.",
            "distance": "Euclidean distance on integer pixel centers to the nearest unmasked pixel; out-of-image pixels treated as unmasked. Disk erosion with squared offsets <= radius squared implements distance thresholds.",
            "gradient": "Gradient magnitude of Telea RGB luminance (0.299R+0.587G+0.114B); per-image median within the original mask separates low/high groups. GT does not define gradient groups.",
        },
        "audit": {
            "dev_pairs": 36, "source_photos": 12, "seeds": list(SEEDS),
            "sample_seed_evaluations": len(diagnostics),
            "unique_image_files_sha256_verified": len(checked_files),
            "sealed_test_images_read": 0, "gpu_used": False, "training_run": False,
            "outside_original_mask_preserved": True,
            "independent_C_and_telea_MSE_match_frozen_records": True,
        },
        "regions": regions_summary,
        "patch_oracles": {str(side): source_equal(diagnostics, lambda row, key=str(side): row["patch_oracles"][key])
                          for side in (8, 16, 32)},
        "patch_oracle_definition": "GT chooses Telea or C for each whole non-overlapping RGB block of side8/16/32, anchored at image origin. Only masked errors matter because outside pixels are identical. Diagnostic ideal discrete selector only; not an inference method or evidence a gate can learn it.",
        "levels": level_summary,
        "uniform_blends": blends_summary,
        "records": diagnostics,
    }
    directory = OUT / "diagnostics"
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / "telea_C_complementarity.json"
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": output_path.relative_to(ROOT).as_posix(),
        "mask_all": regions_summary["mask_all"]["mean"],
        "regions": {name: value["mean"] for name, value in regions_summary.items()},
        "blends": {alpha: {**summary["mean"], "source_wins": summary[
            "sources_strictly_better_than_telea_float_masked_mse"]}
                   for alpha, summary in blends_summary.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
