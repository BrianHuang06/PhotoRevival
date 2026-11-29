"""Freeze the legacy SDXL LoRA reconstruction-loss pilot before training.

All training pairs come from the old v3 release. Development evaluation is the
exact previously observed 36-pair list; this is not a new test set. No original
images are changed, no new degradation is made, and no sealed test is opened.
Only the full pixel audit can produce a frozen protocol.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/work/markedimages_v1/releases/texture_v3_512"
OUT = ROOT / "artifacts/evaluations/reconstruction_lora_pilot_20261017"
OLD_EVALUATION = ROOT / "artifacts/evaluations/qkvout_full_epoch_step429_seed42"
OLD_CHECKPOINT = ROOT / "models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909/final"
BASE = ROOT / "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1"
EXPECTED_MANIFEST_SHA256 = "5d992a17b79a1c911118df21cc18269cea293668be37a781dc031e0a7560e863"
LEVELS = ("light", "medium", "heavy")
PROMPT = "restored old photo, clear, sharp, natural colors, high quality"
INFERENCE_PROMPT = "restored old photo, repaired, clean, no scratches"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def data_path(value):
    path = (DATA / value).resolve()
    path.relative_to(DATA.resolve())
    return path


def metadata():
    manifest_path = DATA / "manifest.csv"
    if sha(manifest_path) != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError("Legacy manifest changed; this pilot must use the old release")
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        original = list(csv.DictReader(handle))
    by_id = {row["sample_id"]: row for row in original}
    if len(by_id) != len(original):
        raise RuntimeError("Duplicate original sample IDs")
    by_source, by_content = defaultdict(list), defaultdict(list)
    for row in original:
        for field in ("sample_id", "source_id", "content_group", "split", "degraded_path", "clean_path", "mask_path"):
            if not row.get(field):
                raise RuntimeError(f"Missing metadata {field}")
        by_source[row["source_id"]].append(row)
        by_content[row["content_group"]].append(row)
    for groups in (by_source, by_content):
        for key, rows in groups.items():
            if len({row["split"] for row in rows}) != 1:
                raise RuntimeError(f"Source/content group crosses release splits: {key}")
            if len({row["source_id"] for row in rows}) != 1 or len({row["content_group"] for row in rows}) != 1:
                raise RuntimeError(f"Source/content group is not one-to-one: {key}")
            if Counter(row["sample_id"].rsplit("_", 1)[-1] for row in rows) != Counter(LEVELS):
                raise RuntimeError(f"Expected all three severity levels: {key}")
            if len({row["clean_path"] for row in rows}) != 1:
                raise RuntimeError(f"Multiple clean targets for one source: {key}")
    original_counts = Counter(row["split"] for row in original)
    if original_counts != Counter(train=1713, validation=198):
        raise RuntimeError(f"Unexpected original counts: {original_counts}")
    source_counts = Counter(rows[0]["split"] for rows in by_source.values())
    if source_counts != Counter(train=571, validation=66):
        raise RuntimeError(f"Unexpected source counts: {source_counts}")

    old_samples = read(OLD_EVALUATION / "samples.json")
    old_summary = read(OLD_EVALUATION / "summary.json")
    old_ids = {row["sample_id"] for row in old_samples}
    if len(old_ids) != 36 or len(old_samples) != 36 or len({row["source_id"] for row in old_samples}) != 12:
        raise RuntimeError("The fixed old development list must contain 36 pairs / 12 sources")
    if old_summary["config"]["manifest_sha256"] != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError("Old evaluation was not bound to this manifest")
    for row in old_samples:
        current = by_id[row["sample_id"]]
        if current["split"] != "validation" or current["source_id"] != row["source_id"]:
            raise RuntimeError("Historical development identity differs from release")
        for old_key, new_key in (("image_path", "degraded_path"), ("clean_path", "clean_path"), ("mask_path", "mask_path")):
            if Path(row[old_key]).resolve() != data_path(current[new_key]):
                raise RuntimeError(f"Historical {old_key} path differs: {row['sample_id']}")
    selected = []
    old_by_id = {row["sample_id"]: row for row in old_samples}
    for old in original:
        if old["split"] != "train" and old["sample_id"] not in old_ids:
            continue  # Unselected validation and sealed test images are never opened.
        group = "train" if old["split"] == "train" else "dev"
        row = {
            "id": old["sample_id"], "source_id": old["source_id"],
            "content_group": old["content_group"], "group": group,
            "original_split": old["split"], "level": old["sample_id"].rsplit("_", 1)[-1],
            "task_kind": old["task_kind"], "review_status": old["review_status"],
        }
        for key in ("clean_path", "degraded_path", "mask_path"):
            row[key] = relative(data_path(old[key]))
        if group == "dev":
            row["historical_degraded_sha256"] = old_by_id[row["id"]]["input_sha256"]
        selected.append(row)
    selected.sort(key=lambda row: (0 if row["group"] == "train" else 1, row["id"]))
    for group in ("train", "dev"):
        grouped = defaultdict(list)
        for row in selected:
            if row["group"] == group:
                grouped[row["source_id"]].append(row)
        if any(Counter(row["level"] for row in values) != Counter(LEVELS) for values in grouped.values()):
            raise RuntimeError(f"Partial source selected into {group}")
    counts = {
        group: {"rows": sum(row["group"] == group for row in selected),
                "sources": len({row["source_id"] for row in selected if row["group"] == group}),
                "levels": dict(Counter(row["level"] for row in selected if row["group"] == group))}
        for group in ("train", "dev")
    }
    return selected, counts, {"rows": dict(original_counts), "sources": dict(source_counts)}


def audit_pixels(rows):
    import numpy as np
    from PIL import Image, ImageOps

    catalog = read(DATA / "files_sha256.json")
    file_cache, image_cache = {}, {}
    encoded_clean_groups, decoded_clean_groups = defaultdict(set), defaultdict(set)
    audit = {"selected_files_hashed": 0, "selected_pairs_decoded": 0,
             "release_catalog_mismatches": 0, "historical_degraded_hash_mismatches": 0,
             "nonbinary_masks": 0, "empty_masks": 0, "native_outside_changed_pixels": 0,
             "train_dev_source_overlap": 0, "train_dev_content_group_overlap": 0,
             "train_dev_clean_encoded_overlap": 0, "train_dev_clean_decoded_overlap": 0,
             "sealed_test_image_files_opened": 0, "unselected_validation_image_files_opened": 0}
    result = []
    for source in rows:
        row = dict(source)
        arrays = {}
        for role in ("clean", "degraded", "mask"):
            path = ROOT / row[f"{role}_path"]
            if path not in file_cache:
                digest = sha(path)
                if digest != catalog.get(path.relative_to(DATA).as_posix()):
                    raise RuntimeError(f"Selected file does not match release catalog: {path}")
                file_cache[path] = digest
            row[f"{role}_sha256"] = file_cache[path]
            if role == "clean" and path in image_cache:
                array, size, decoded_sha = image_cache[path]
            else:
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image).convert("L" if role == "mask" else "RGB")
                    size = list(image.size)
                    array = np.array(image)
                decoded_sha = hashlib.sha256(array.tobytes()).hexdigest()
                if role == "clean":
                    image_cache[path] = (array, size, decoded_sha)
            arrays[role] = array
            if role == "clean":
                row["original_size"] = size
                row["clean_decoded_sha256"] = decoded_sha
                encoded_clean_groups[file_cache[path]].add(row["group"])
                decoded_clean_groups[decoded_sha].add(row["group"])
            elif size != row["original_size"]:
                raise RuntimeError(f"Pair dimensions differ: {row['id']}")
        if row.get("historical_degraded_sha256", row["degraded_sha256"]) != row["degraded_sha256"]:
            raise RuntimeError(f"Degraded input changed since old evaluation: {row['id']}")
        clean, degraded, mask = arrays["clean"], arrays["degraded"], arrays["mask"]
        if not np.isin(mask, [0, 255]).all():
            raise RuntimeError(f"Nonbinary support mask: {row['id']}")
        support = mask > 0
        if not support.any():
            raise RuntimeError(f"Empty support mask: {row['id']}")
        outside_changes = int(np.count_nonzero(np.any(clean != degraded, axis=2) & ~support))
        if outside_changes:
            raise RuntimeError(f"Input differs from reference outside saved support: {row['id']}")
        row["native_support_pixels"] = int(support.sum())
        row["native_support_coverage"] = float(support.mean())
        work_mask = np.asarray(Image.fromarray(mask).resize((256, 256), Image.Resampling.NEAREST)) > 0
        if not work_mask.any():
            raise RuntimeError(f"Support disappeared at training resolution: {row['id']}")
        row["working_support_pixels"] = int(work_mask.sum())
        row["working_latent_maxpool_pixels"] = int(work_mask.reshape(32, 8, 32, 8).max(axis=(1, 3)).sum())
        result.append(row)
    for field in ("source_id", "content_group"):
        sets = {group: {row[field] for row in result if row["group"] == group} for group in ("train", "dev")}
        if sets["train"] & sets["dev"]:
            raise RuntimeError(f"Training and development {field} overlap")
    for kind, groups in (("encoded", encoded_clean_groups), ("decoded", decoded_clean_groups)):
        if any(len(group) > 1 for group in groups.values()):
            raise RuntimeError(f"Identical {kind} clean images cross training and development")
    audit["selected_files_hashed"] = len(file_cache)
    audit["selected_pairs_decoded"] = len(result)
    audit["unique_clean_files_decoded"] = len(image_cache)
    audit["status"] = "passed"
    return result, audit


def make_protocol(rows, counts, original_counts, audit):
    assets = [DATA / "manifest.csv", DATA / "files_sha256.json", OLD_EVALUATION / "samples.json",
              OLD_EVALUATION / "summary.json", OLD_CHECKPOINT.parent / "config.json",
              OLD_CHECKPOINT / "adapter_config.json", OLD_CHECKPOINT / "adapter_model.safetensors",
              OLD_CHECKPOINT / "photo_revival_adapter.json"]
    sources = [Path(__file__), ROOT / "src/photo_revival/training/lora_trainer.py",
               ROOT / "src/photo_revival/restoration_inputs.py", ROOT / "src/photo_revival/spatial_lora.py",
               ROOT / "src/photo_revival/two_stage_restoration.py"]
    selected_sources = sorted({row["source_id"] for row in rows if row["group"] == "dev"})[:3]
    visual = [{"id": row["id"], "source_id": row["source_id"], "level": row["level"], "seed": 42}
              for row in rows if row["group"] == "dev" and row["source_id"] in selected_sources and row["level"] == "medium"]
    visual.sort(key=lambda row: row["source_id"])
    return {
        "schema_version": 1, "name": "reconstruction_lora_pilot_20261017", "status": "frozen_before_training",
        "samples": rows, "counts": counts, "original_release_counts": original_counts, "data_audit": audit,
        "source_assets": {relative(path): {"sha256": sha(path), "bytes": path.stat().st_size} for path in assets},
        "preparation_source_sha256": {relative(path): sha(path) for path in sources},
        "training": {
            "initial_checkpoint": relative(OLD_CHECKPOINT), "base_model": relative(BASE),
            "optimizer_state": "cold_restart_for_both_arms", "resolution": 256,
            "preprocessing_version": "legacy_square_maxpool_v0",
            "geometry": "EXIF transpose; RGB images square-stretched to256x256 with LANCZOS; mask NEAREST; matched random horizontal flip after resizing",
            "unet_mask_downsample": "max_pool", "loss_mask_downsample": "max_pool",
            "condition": "VAE(degraded_normalized * (support < 0.5)); original support; no expansion",
            "target": "VAE(clean_reference)", "image_range": [-1, 1],
            "sdxl_time_ids": [256, 256, 0, 0, 256, 256],
            "arms": {"noise": "original mask-normalized min-SNR noise loss",
                     "reconstruction": "same noise loss plus 0.1 * area-normalized damaged-region image L1 when timestep<=399"},
            "lora_r": 4, "lora_alpha": 4, "lora_dropout": 0.05,
            "lora_targets": ["to_q", "to_k", "to_v", "to_out.0"], "spatial_lora": False,
            "learning_rate": 2e-5, "weight_decay": 0.01, "optimizer": "AdamW",
            "gradient_accumulation": 4, "optimizer_updates": 150, "microsteps": 600,
            "scheduler": "cosine", "warmup_steps": 15, "noise_offset": 0.1, "snr_gamma": 5.0,
            "mask_normalized_loss": True, "mask_context_weight": 0.05, "mse_weight": 1.0,
            "lpips_weight": 0.0, "ssim_weight": 0.0, "use_ema": False, "gradient_checkpointing": True,
            "gradient_clip_norm": 1.0, "seed": 42, "prompt": PROMPT,
            "reconstruction_loss": {
                "weight": 0.1, "metric": "L1", "maximum_timestep_inclusive": 399,
                "high_timestep_value": 0.0, "normalization": "sum(abs(predicted-target)*original_working_support)/(3*support_pixels)",
                "predicted_clean_latent": "(noisy_latent-sqrt(1-alpha_cumprod[t])*predicted_epsilon)/sqrt(alpha_cumprod[t])",
                "predicted_image": "(VAE.decode(predicted_clean_latent/scaling_factor)+1)/2; raw decoded values not clamped",
                "target_image": "(clean_normalized+1)/2", "vae_weights": "frozen; gradient flows through decode to UNet LoRA",
                "computed_before_writeback": True, "normal_region_image_loss": False,
            },
            "pairing": "same saved initial adapter, data order, flips, VAE sampling noise, diffusion noise/offset, timesteps and dropout seeds; verify actual tensor hashes",
            "checkpoint_policy": "final150 only; no intermediate selection, early stopping, extra epochs or automatic retry with changed hyperparameters",
        },
        "evaluation": {
            "group": "dev", "selection": "exact previous qkvout_full_epoch_step429_seed42/samples.json list",
            "status_of_dataset": "previously observed development set, not an independent final test",
            "methods": ["old", "noise", "reconstruction"], "references": ["input", "telea"],
            "seeds": [42, 817], "target_size": 256, "strength": 0.4,
            "num_inference_steps": 10, "actual_denoising_steps": 4, "guidance_scale": 7.5, "prompt": INFERENCE_PROMPT,
            "negative_prompt": "not explicitly passed; pipeline default",
            "pipeline_contract": "current TwoStageRestorationPipeline used for old/noise/reconstruction; all three rerun, no historical-score splice",
            "geometry": "aspect-preserving LANCZOS long-side256 fit with right/bottom edge padding to64; mask NEAREST and zero padding; Diffusers nearest latent UNet mask",
            "training_inference_geometry_mismatch": "legacy square/maxpool training vs aspect-fit/nearest inference intentionally held fixed across all methods; this trial does not solve alignment",
            "use_swinir": False, "stage2_strength": 0.0, "blend_factor": 1.0,
            "generation_mask_expansion": 0,
            "primary_output": "native original-support writeback", "raw_output": "also saved and reported separately",
            "telea_radius": 3, "primary_metric": "native damaged-region MSE in uint8 units",
            "secondary_metrics": ["full_image_MSE", "full_image_PSNR", "SSIM", "raw_outside_support_MAE"],
            "aggregation": "mean the three levels and two inference seeds within each source; then give each of12sources equal weight; deterministic references averaged over3levels per source",
            "repeated_seeds_are_independent_sources": False, "inference_count": 216, "reference_count": 72,
            "failure_policy": "no silent skipped cases, no success-only aggregate; incomplete results invalidate gates",
        },
        "decision_gates": {
            "purpose": "engineering screening thresholds, not significance tests or evidence of broad superiority",
            "algorithm_improvement": {"comparisons": ["reconstruction_vs_noise", "reconstruction_vs_old"],
                "required_masked_mse_relative_reduction_each": 0.05, "required_source_wins_each": 8,
                "total_sources": 12, "win_definition": "strictly lower per-source mean native masked MSE"},
            "practical_quality": {"comparators": ["input", "telea"],
                "required": "reconstruction source-balanced mean masked MSE and full MSE no worse than each comparator"},
            "all_required": ["complete_valid_results", "algorithm_improvement", "practical_quality"],
            "if_failed": "do not expand training automatically; retain all failures and report the unmet clauses",
        },
        "preselected_visual_review": {"rule": "first three dev source_ids in ascending lexical order, medium severity, seed42",
                                      "samples": visual, "selection_before_training": True},
        "limitations": [
            "Only one training seed; inference seeds do not establish training-seed robustness.",
            "Existing synthetic v3 local restoration pairs; no claim about arbitrary real-photo damage.",
            "The old adapter and these development examples have been inspected before; no new holdout claim.",
            "Original-support writeback guarantees unchanged outside pixels by composition, not learned protection.",
            "A single timestep decoded prediction is not the full multistep restoration; decisions use complete inference.",
            "Legacy square/maxpool training and current aspect-fit/nearest inference are deliberately retained; geometry/mask alignment is not a claimed improvement.",
            "No image-level loss on normal content, structural loss, mask changes or resolution changes in this first comparison.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true", help="Check counts and historical selection without opening pixel files; does not freeze a protocol")
    args = parser.parse_args()
    rows, counts, original_counts = metadata()
    if args.metadata_only:
        print(json.dumps({"status": "metadata_passed_not_frozen", "counts": counts,
                          "original_release_counts": original_counts}, ensure_ascii=False))
        return
    rows, audit = audit_pixels(rows)
    value = make_protocol(rows, counts, original_counts, audit)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path = OUT / "protocol.json"
    OUT.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise RuntimeError("Refusing to replace a different frozen protocol")
    if not path.exists():
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    digest = sha(path)
    digest_path = OUT / "protocol.sha256"
    if digest_path.exists() and digest_path.read_text(encoding="ascii").strip() != digest:
        raise RuntimeError("Existing protocol.sha256 differs")
    digest_path.write_text(digest + "\n", encoding="ascii")
    print(json.dumps({"status": "frozen", "protocol": relative(path), "sha256": digest,
                      "counts": counts, "data_audit": audit,
                      "preselected_visual_review": value["preselected_visual_review"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
