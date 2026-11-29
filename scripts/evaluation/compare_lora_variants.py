"""Compare named LoRA variants against reusable base-SDXL benchmark runs."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean

from PIL import Image, ImageDraw, ImageOps

try:
    from .compare_lora_ablation import (
        BOOTSTRAP_DRAWS,
        BOOTSTRAP_SEED,
        METRICS,
        SEVERITIES,
        _load_records,
        _percentile,
        _severity,
    )
except ImportError:  # Support direct execution from scripts/evaluation.
    from compare_lora_ablation import (
        BOOTSTRAP_DRAWS,
        BOOTSTRAP_SEED,
        METRICS,
        SEVERITIES,
        _load_records,
        _percentile,
        _severity,
    )


def _variant_spec(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("variant must be LABEL=RUN_DIRECTORY")
    label, raw_path = value.split("=", 1)
    if not re.fullmatch(r"[a-z][a-z0-9_]*", label):
        raise argparse.ArgumentTypeError("variant label must use lowercase letters, digits, and underscores")
    return label, Path(raw_path)


def _image(path: str) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _make_comparison(rows: dict[str, dict], labels: list[str], destination: Path) -> None:
    anchor = rows["sdxl"]
    panels = [
        ("Input", _image(anchor["input_path"])),
        ("Clean target", _image(anchor["clean_path"])),
        ("Base SDXL", _image(anchor["prediction_path"])),
    ]
    panels.extend((label.replace("_", " ").upper(), _image(rows[label]["prediction_path"])) for label in labels)
    canvas = Image.new("RGB", (len(panels) * 272 + 16, 306), "#eceff2")
    draw = ImageDraw.Draw(canvas)
    for index, (caption, panel) in enumerate(panels):
        x = 16 + index * 272
        draw.text((x, 12), caption, fill="#141a22")
        panel = ImageOps.contain(panel, (256, 256), Image.Resampling.LANCZOS)
        canvas.paste(panel, (x + (256 - panel.width) // 2, 38 + (256 - panel.height) // 2))
    canvas.save(destination)


def _cluster_bootstrap(per_sample: list[dict], comparisons: dict[str, tuple[str, str]]) -> dict:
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
                per_source[item["source_id"]][metric].append(item[left][metric] - item[right][metric])
        source_means = {
            source_id: {metric: fmean(values) for metric, values in metrics.items()}
            for source_id, metrics in sorted(per_source.items())
        }
        metric_results = {}
        for metric in ("psnr_db", "ssim", "masked_mse"):
            values = [metrics[metric] for metrics in source_means.values()]
            rng = random.Random(f"{BOOTSTRAP_SEED}:{comparison_name}:{metric}")
            bootstrapped = [
                fmean(rng.choice(values) for _ in values) for _ in range(BOOTSTRAP_DRAWS)
            ]
            higher_is_better = metric != "masked_mse"
            metric_results[metric] = {
                "mean_difference": fmean(values),
                "ci95": [_percentile(bootstrapped, 0.025), _percentile(bootstrapped, 0.975)],
                "better_direction": "higher" if higher_is_better else "lower",
                "left_better_source_count": sum(
                    value > 0 if higher_is_better else value < 0 for value in values
                ),
                "source_count": len(values),
                "per_source_mean_difference": {
                    source_id: metrics[metric] for source_id, metrics in source_means.items()
                },
            }
        result["comparisons"][comparison_name] = {
            "left": left,
            "right": right,
            "metrics": metric_results,
        }
    return result


def compare(
    base_runs: list[Path],
    variant_specs: list[tuple[str, Path]],
    output_dir: Path,
    skip_images: bool = False,
) -> Path:
    labels = list(dict.fromkeys(label for label, _ in variant_specs))
    if len(labels) < 2:
        raise ValueError("At least two named LoRA variants are required")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir = output_dir / "comparisons"
    if not skip_images:
        comparison_dir.mkdir()

    grouped: dict[tuple[int, str], dict[str, dict]] = defaultdict(dict)
    base_paths_by_seed = {}
    for path in base_runs:
        records = _load_records(path)
        seeds = {row["seed"] for row in records}
        if len(seeds) != 1:
            raise ValueError(f"Base benchmark must contain one seed: {path}")
        seed = seeds.pop()
        if seed in base_paths_by_seed:
            raise ValueError(f"Duplicate base benchmark seed: {seed}")
        base_paths_by_seed[seed] = path
        for row in records:
            if row["method"] in {"input", "sdxl"}:
                grouped[(seed, row["sample_id"])][row["method"]] = row

    variant_paths: dict[str, list[str]] = defaultdict(list)
    for label, path in variant_specs:
        variant_paths[label].append(str(path.resolve()))
        records = _load_records(path)
        for row in records:
            if row["method"] != "lora":
                raise ValueError(f"Variant run must contain only lora rows: {path}")
            key = (row["seed"], row["sample_id"])
            if label in grouped[key]:
                raise ValueError(f"Duplicate {label} result for seed/sample {key}")
            grouped[key][label] = row

    required = {"sdxl", *labels}
    per_sample = []
    for (seed, sample_id), rows in sorted(grouped.items()):
        if not required.issubset(rows):
            raise ValueError(f"{sample_id} seed {seed}: expected {sorted(required)}, got {sorted(rows)}")
        identity = {(row["input_path"], row["clean_path"], row["seed"]) for row in rows.values()}
        if len(identity) != 1:
            raise ValueError(f"{sample_id} seed {seed}: inputs, targets, or seeds do not match")
        entry = {
            "sample_id": sample_id,
            "source_id": rows["sdxl"]["source_id"],
            "severity": _severity(sample_id),
            "seed": seed,
        }
        for method in sorted(required):
            entry[method] = {metric: rows[method][metric] for metric in METRICS}
        per_sample.append(entry)
        if not skip_images:
            _make_comparison(rows, labels, comparison_dir / f"seed{seed}_{sample_id}.png")

    methods = ["sdxl", *labels]
    means = {
        method: {metric: fmean(item[method][metric] for item in per_sample) for metric in METRICS}
        for method in methods
    }
    means_by_severity = {}
    for severity in (*SEVERITIES, "unspecified"):
        rows = [item for item in per_sample if item["severity"] == severity]
        if rows:
            means_by_severity[severity] = {
                method: {metric: fmean(item[method][metric] for item in rows) for metric in METRICS}
                for method in methods
            }
    means_by_seed = {}
    for seed in sorted({item["seed"] for item in per_sample}):
        rows = [item for item in per_sample if item["seed"] == seed]
        means_by_seed[str(seed)] = {
            method: {metric: fmean(item[method][metric] for item in rows) for metric in METRICS}
            for method in methods
        }
    delta_vs_sdxl = {
        label: {
            metric: means[label][metric] - means["sdxl"][metric]
            for metric in ("psnr_db", "ssim", "masked_mse")
        }
        for label in labels
    }
    win_counts = {
        label: {
            "higher_psnr": sum(item[label]["psnr_db"] > item["sdxl"]["psnr_db"] for item in per_sample),
            "higher_ssim": sum(item[label]["ssim"] > item["sdxl"]["ssim"] for item in per_sample),
            "lower_masked_mse": sum(item[label]["masked_mse"] < item["sdxl"]["masked_mse"] for item in per_sample),
        }
        for label in labels
    }
    paired_comparisons = {
        f"{label}_minus_sdxl": (label, "sdxl") for label in labels
    }
    paired_comparisons.update({
        f"{left}_minus_{right}": (left, right) for left, right in combinations(labels, 2)
    })
    source_count = len({item["source_id"] for item in per_sample})
    summary = {
        "base_runs": {str(seed): str(path.resolve()) for seed, path in sorted(base_paths_by_seed.items())},
        "variant_runs": dict(variant_paths),
        "variant_labels": labels,
        "paired_trial_count": len(per_sample),
        "seed_count": len({item["seed"] for item in per_sample}),
        "independent_source_count": source_count,
        "means": means,
        "means_by_severity": means_by_severity,
        "means_by_seed": means_by_seed,
        "delta_vs_sdxl": delta_vs_sdxl,
        "win_counts_vs_sdxl": win_counts,
        "pairwise_mean_differences": {
            name: {
                metric: means[left][metric] - means[right][metric]
                for metric in ("psnr_db", "ssim", "masked_mse")
            }
            for name, (left, right) in paired_comparisons.items()
        },
        "cluster_bootstrap": _cluster_bootstrap(per_sample, paired_comparisons),
        "limitations": [
            f"Validation contains {source_count} independent source images.",
            "Damage is synthetically composited from held-out clean targets and texture assets.",
            "Assistant-reviewed targets support exploratory comparison, not human-gold claims.",
        ],
    }
    (output_dir / "per_sample.json").write_text(
        json.dumps(per_sample, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "variant_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"LoRA variant comparison saved to {output_dir}", flush=True)
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, action="append", required=True)
    parser.add_argument("--variant", type=_variant_spec, action="append", required=True,
                        help="Named LoRA-only benchmark as LABEL=RUN_DIRECTORY; repeat per seed")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-images", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    compare(args.base_run, args.variant, args.output_dir, args.skip_images)


if __name__ == "__main__":
    main()
