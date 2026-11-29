"""Combine parameter-matched standard/spatial LoRA benchmark outputs."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from PIL import Image, ImageDraw, ImageOps


METRICS = ("psnr_db", "ssim", "mse", "masked_mse", "outside_mask_mae")
SEVERITIES = ("light", "medium", "heavy")
BOOTSTRAP_SEED = 20260907
BOOTSTRAP_DRAWS = 20_000


def _severity(sample_id: str) -> str:
    for severity in SEVERITIES:
        if sample_id.endswith("_" + severity):
            return severity
    return "unspecified"


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _cluster_bootstrap(per_sample: list[dict]) -> dict:
    """Bootstrap source-level mean paired differences.

    Severity variants and inference seeds from the same source photograph are
    correlated, so each source contributes one averaged paired difference before
    resampling.
    """
    comparisons = {
        "standard_lora_minus_sdxl": ("standard_lora", "sdxl"),
        "spatial_lora_minus_sdxl": ("spatial_lora", "sdxl"),
        "standard_lora_minus_spatial_lora": ("standard_lora", "spatial_lora"),
    }
    result = {
        "unit": "independent source photograph",
        "draws": BOOTSTRAP_DRAWS,
        "seed": BOOTSTRAP_SEED,
        "comparisons": {},
    }
    for comparison_name, (left, right) in comparisons.items():
        per_source: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: {metric: [] for metric in ("psnr_db", "ssim", "masked_mse")}
        )
        for item in per_sample:
            for metric in per_source[item["source_id"]]:
                per_source[item["source_id"]][metric].append(
                    item[left][metric] - item[right][metric]
                )
        source_means = {
            source_id: {metric: fmean(values) for metric, values in metrics.items()}
            for source_id, metrics in sorted(per_source.items())
        }
        comparison_result = {"left": left, "right": right, "metrics": {}}
        for metric in ("psnr_db", "ssim", "masked_mse"):
            cluster_values = [metrics[metric] for metrics in source_means.values()]
            rng = random.Random(f"{BOOTSTRAP_SEED}:{comparison_name}:{metric}")
            bootstrap_means = [
                fmean(rng.choice(cluster_values) for _ in cluster_values)
                for _ in range(BOOTSTRAP_DRAWS)
            ]
            higher_is_better = metric != "masked_mse"
            comparison_result["metrics"][metric] = {
                "mean_difference": fmean(cluster_values),
                "ci95": [
                    _percentile(bootstrap_means, 0.025),
                    _percentile(bootstrap_means, 0.975),
                ],
                "better_direction": "higher" if higher_is_better else "lower",
                "left_better_source_count": sum(
                    value > 0 if higher_is_better else value < 0 for value in cluster_values
                ),
                "source_count": len(cluster_values),
                "per_source_mean_difference": {
                    source_id: metrics[metric] for source_id, metrics in source_means.items()
                },
            }
        result["comparisons"][comparison_name] = comparison_result
    return result


def _load_records(path: Path) -> list[dict]:
    records = json.loads((path / "per_image.json").read_text(encoding="utf-8"))
    if not records or any(row.get("status") != "ok" for row in records):
        raise ValueError(f"Benchmark is empty or contains failures: {path}")
    return records


def _image(path: str) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _make_comparison(rows: dict[str, dict], destination: Path) -> None:
    anchor = rows.get("input", rows["sdxl"])
    panels = [
        ("Input", _image(anchor["input_path"])),
        ("Clean target", _image(anchor["clean_path"])),
        ("Base SDXL", _image(rows["sdxl"]["prediction_path"])),
        ("Standard LoRA", _image(rows["standard_lora"]["prediction_path"])),
        ("Spatial LoRA", _image(rows["spatial_lora"]["prediction_path"])),
    ]
    canvas = Image.new("RGB", (len(panels) * 272 + 16, 306), "#eceff2")
    draw = ImageDraw.Draw(canvas)
    for index, (label, panel) in enumerate(panels):
        x = 16 + index * 272
        draw.text((x, 12), label, fill="#141a22")
        panel = ImageOps.contain(panel, (256, 256), Image.Resampling.LANCZOS)
        canvas.paste(panel, (x + (256 - panel.width) // 2, 38 + (256 - panel.height) // 2))
    canvas.save(destination)


def compare(reference_runs: list[Path], spatial_runs: list[Path], output_dir: Path) -> Path:
    if len(reference_runs) != len(spatial_runs):
        raise ValueError("Reference and spatial run counts must match")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    comparisons = output_dir / "comparisons"
    comparisons.mkdir()

    grouped: dict[tuple[int, str], dict[str, dict]] = defaultdict(dict)
    for reference_run, spatial_run in zip(reference_runs, spatial_runs):
        reference_records = _load_records(reference_run)
        seeds = {row["seed"] for row in reference_records}
        if len(seeds) != 1:
            raise ValueError(f"Reference benchmark must contain one seed: {reference_run}")
        seed = seeds.pop()
        for row in reference_records:
            method = "standard_lora" if row["method"] == "lora" else row["method"]
            grouped[(seed, row["sample_id"])][method] = row
        for row in _load_records(spatial_run):
            if row["method"] != "lora" or row["seed"] != seed:
                raise ValueError("Spatial benchmark must contain only the matching-seed lora method")
            grouped[(seed, row["sample_id"])]["spatial_lora"] = row

    required = {"sdxl", "standard_lora", "spatial_lora"}
    per_sample = []
    for (seed, sample_id), rows in sorted(grouped.items()):
        if not required.issubset(rows) or set(rows) - required - {"input"}:
            raise ValueError(f"{sample_id}: expected methods {sorted(required)}, got {sorted(rows)}")
        identity = {(row["input_path"], row["clean_path"], row["seed"]) for row in rows.values()}
        if len(identity) != 1:
            raise ValueError(f"{sample_id}: runs do not share the same input, target, and seed")
        entry = {
            "sample_id": sample_id,
            "source_id": rows["sdxl"]["source_id"],
            "severity": _severity(sample_id),
            "seed": seed,
        }
        for method in sorted(required):
            entry[method] = {metric: rows[method][metric] for metric in METRICS}
        entry["delta_vs_sdxl"] = {
            method: {
                "psnr_db": rows[method]["psnr_db"] - rows["sdxl"]["psnr_db"],
                "ssim": rows[method]["ssim"] - rows["sdxl"]["ssim"],
                "masked_mse": rows[method]["masked_mse"] - rows["sdxl"]["masked_mse"],
            }
            for method in ("standard_lora", "spatial_lora")
        }
        per_sample.append(entry)
        _make_comparison(rows, comparisons / f"seed{seed}_{sample_id}.png")

    means = {}
    for method in sorted(required):
        means[method] = {
            metric: fmean(item[method][metric] for item in per_sample)
            for metric in METRICS
        }
    deltas = {
        method: {
            metric: means[method][metric] - means["sdxl"][metric]
            for metric in ("psnr_db", "ssim", "masked_mse")
        }
        for method in ("standard_lora", "spatial_lora")
    }
    severity_means = {}
    for severity in (*SEVERITIES, "unspecified"):
        severity_rows = [item for item in per_sample if item["severity"] == severity]
        if not severity_rows:
            continue
        severity_means[severity] = {
            method: {
                metric: fmean(item[method][metric] for item in severity_rows)
                for metric in METRICS
            }
            for method in sorted(required)
        }
    means_by_seed = {}
    for seed in sorted({item["seed"] for item in per_sample}):
        seed_rows = [item for item in per_sample if item["seed"] == seed]
        means_by_seed[str(seed)] = {
            method: {
                metric: fmean(item[method][metric] for item in seed_rows)
                for metric in METRICS
            }
            for method in sorted(required)
        }
    win_counts = {
        method: {
            "higher_psnr": sum(item[method]["psnr_db"] > item["sdxl"]["psnr_db"] for item in per_sample),
            "higher_ssim": sum(item[method]["ssim"] > item["sdxl"]["ssim"] for item in per_sample),
            "lower_masked_mse": sum(
                item[method]["masked_mse"] < item["sdxl"]["masked_mse"] for item in per_sample
            ),
            "lower_outside_mask_mae": sum(
                item[method]["outside_mask_mae"] < item["sdxl"]["outside_mask_mae"]
                for item in per_sample
            ),
        }
        for method in ("standard_lora", "spatial_lora")
    }
    independent_source_count = len({item["source_id"] for item in per_sample})
    summary = {
        "reference_runs": [str(path.resolve()) for path in reference_runs],
        "spatial_runs": [str(path.resolve()) for path in spatial_runs],
        "paired_trial_count": len(per_sample),
        "seed_count": len({item["seed"] for item in per_sample}),
        "independent_source_count": independent_source_count,
        "means": means,
        "means_by_severity": severity_means,
        "means_by_seed": means_by_seed,
        "delta_vs_sdxl": deltas,
        "win_counts_vs_sdxl": win_counts,
        "standard_minus_spatial": {
            metric: means["standard_lora"][metric] - means["spatial_lora"][metric]
            for metric in ("psnr_db", "ssim", "masked_mse")
        },
        "cluster_bootstrap": _cluster_bootstrap(per_sample),
        "limitations": [
            f"Validation contains {independent_source_count} independent source images.",
            "Damage is synthetically composited from held-out clean targets and texture assets.",
            "Assistant-reviewed targets support exploratory comparison, not human-gold claims.",
        ],
    }
    (output_dir / "per_sample.json").write_text(
        json.dumps(per_sample, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "ablation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Ablation comparison saved to {output_dir}", flush=True)
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, action="append", required=True)
    parser.add_argument("--spatial-run", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    compare(args.reference_run, args.spatial_run, args.output_dir)


if __name__ == "__main__":
    main()
