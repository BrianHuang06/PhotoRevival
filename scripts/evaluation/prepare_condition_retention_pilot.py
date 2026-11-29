"""Freeze and audit existing v4 train/dev sources for a two-arm SDXL pilot.

Never opens original test images, creates damage, or modifies source data.
--metadata-only uses the standard library; the full audit needs NumPy/Pillow.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import traceback

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/work/clean_texture_scratch_v4_unfiltered_random"
OUT = ROOT / "artifacts/evaluations/condition_retention_pilot_20261017"
SOURCE_RECORDS = DATA / "records.json"
SOURCE_RECORDS_SHA = "a37fe8fc4b02d26b782428aa0848605471331329d7ea66dfef35ff72f123711a"
SPLIT_SEED = "cond-retention-20261017-v1"
LEVELS = ("light", "medium", "heavy")
GROUP_ORDER = {"train": 0, "pilot_holdout": 1, "historical_dev": 2}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value, frozen=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if frozen and path.exists():
        if read(path) != value:
            raise RuntimeError(f"Refusing to replace a different frozen declaration: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def relative(path):
    return path.resolve().relative_to(ROOT).as_posix()


def data_path(value):
    path = (DATA / value).resolve()
    path.relative_to(DATA.resolve())
    return path


def split_metadata():
    if sha(SOURCE_RECORDS) != SOURCE_RECORDS_SHA:
        raise RuntimeError("The existing v4 records.json changed; recheck source counts before preparing a pilot")
    records = read(SOURCE_RECORDS)
    if len({r["sample_id"] for r in records}) != len(records):
        raise RuntimeError("Duplicate sample_id in source metadata")
    by_source, by_content = defaultdict(list), defaultdict(list)
    for row in records:
        for key in ("sample_id", "source_id", "content_group", "split", "level", "clean_path", "degraded_path", "mask_path"):
            if not row.get(key):
                raise RuntimeError(f"Missing metadata key {key}")
        by_source[row["source_id"]].append(row)
        by_content[row["content_group"]].append(row)
    for name, groups in (("source_id", by_source), ("content_group", by_content)):
        for key, rows in groups.items():
            if len({r["split"] for r in rows}) != 1:
                raise RuntimeError(f"{name} crosses original splits: {key}")
            if len({r["source_id"] for r in rows}) != 1:
                raise RuntimeError(f"Content group contains multiple source IDs; reported counts need review: {key}")
            if Counter(r["level"] for r in rows) != Counter(LEVELS):
                raise RuntimeError(f"Expected exactly three severity levels for {name}: {key}")
            if len({r["clean_path"] for r in rows}) != 1 or len({r["content_group"] for r in rows}) != 1:
                raise RuntimeError(f"One source has inconsistent clean target/content group: {key}")
    source_counts = Counter(rows[0]["split"] for rows in by_source.values())
    content_counts = Counter(rows[0]["split"] for rows in by_content.values())
    expected = Counter(train=54, validation=5, test=5)
    if source_counts != expected or content_counts != expected or len(records) != 192:
        raise RuntimeError(f"Source counts differ from planned split: sources={source_counts}, content={content_counts}, rows={len(records)}")
    candidates = [key for key, rows in by_content.items() if rows[0]["split"] == "train"]
    rank = lambda key: hashlib.sha256((SPLIT_SEED + "|" + key).encode("utf-8")).hexdigest()
    ranked = sorted(candidates, key=lambda key: (rank(key), key))
    holdout = set(ranked[:12])
    rows = []
    for old in records:
        if old["split"] == "test":
            continue  # Do not resolve, stat, hash, or open any original test image.
        group = "historical_dev" if old["split"] == "validation" else "pilot_holdout" if old["content_group"] in holdout else "train"
        row = dict(id=old["sample_id"], source_id=old["source_id"], content_group=old["content_group"],
                   group=group, split=group, original_split=old["split"], level=old["level"],
                   selection_sha256=rank(old["content_group"]) if old["split"] == "train" else None,
                   task_kind=old.get("task_kind"), source_support_coverage=old.get("support_coverage"))
        for key in ("clean_path", "degraded_path", "mask_path"):
            row[key] = relative(data_path(old[key]))
        if old.get("metadata_path"):
            row["metadata_path"] = relative(data_path(old["metadata_path"]))
        rows.append(row)
    rows.sort(key=lambda r: (GROUP_ORDER[r["group"]], r["source_id"], LEVELS.index(r["level"])))
    counts = {}
    for group in GROUP_ORDER:
        selected = [r for r in rows if r["group"] == group]
        counts[group] = {"rows": len(selected), "sources": len({r["source_id"] for r in selected}),
                         "content_groups": len({r["content_group"] for r in selected}),
                         "levels": dict(Counter(r["level"] for r in selected))}
    declaration = dict(name="condition_retention_pilot_20261017", split_seed=SPLIT_SEED,
                       source_records_path=relative(SOURCE_RECORDS), source_records_sha256=SOURCE_RECORDS_SHA,
                       original_metadata_counts={"rows": len(records), "source_counts": dict(source_counts),
                                                 "content_group_counts": dict(content_counts)},
                       selection_rule="SHA256(seed + '|' + content_group); first12 original-train content groups become pilot_holdout; all3 severities follow their source.",
                       ranked_original_train_content_groups=[dict(content_group=key, rank_sha256=rank(key),
                            source_id=by_content[key][0]["source_id"], selected_for_holdout=key in holdout) for key in ranked],
                       counts=counts, original_test_pixel_files_opened=0,
                       original_test_policy="Metadata counts/group overlap only. Original test images and metrics are excluded from selection, loading and decisions.",
                       isolation_claim="Source/content-group isolation for this training pilot only; not claimed never previously seen or an independent final test.",
                       rows=rows)
    return declaration


def audit_pixels(declaration):
    import numpy as np
    from PIL import Image, ImageOps
    rows, audits = [], []
    input_sha = {}
    decoded_targets = {}
    catalog_path = DATA / "files_sha256.json"
    catalog = read(catalog_path)
    for source in declaration["rows"]:
        row = dict(source)
        images, modes = {}, {}
        for key in ("clean_path", "degraded_path", "mask_path"):
            path = ROOT / row[key]
            digest = sha(path)
            if digest != catalog.get(path.relative_to(DATA).as_posix()):
                raise RuntimeError(f"Image differs from the existing v4 release SHA catalog: {path}")
            input_sha[row[key]] = digest
            row[key.replace("_path", "_sha256")] = digest
            with Image.open(path) as im:
                modes[key] = im.mode
                if key != "mask_path" and im.mode != "RGB":
                    raise RuntimeError(f"Expected RGB source, got {im.mode}: {path}")
                oriented = ImageOps.exif_transpose(im)
                images[key] = oriented.convert("L" if key == "mask_path" else "RGB")
        clean, degraded, mask_image = [images[key] for key in ("clean_path", "degraded_path", "mask_path")]
        if clean.size != degraded.size or clean.size != mask_image.size:
            raise RuntimeError(f"Native pair dimensions disagree: {row['id']}")
        c, d, mask_values = np.asarray(clean), np.asarray(degraded), np.asarray(mask_image)
        if not np.isin(mask_values, [0, 255]).all():
            raise RuntimeError(f"Nonbinary support mask: {row['id']}")
        support = mask_values > 0
        if not support.any():
            raise RuntimeError(f"Empty support: {row['id']}")
        difference = d.astype(np.int16) - c.astype(np.int16)
        outside_changed = int(np.count_nonzero(np.any(difference != 0, axis=2) & ~support))
        if outside_changed:
            raise RuntimeError(f"Native degraded/reference differ outside saved mask: {row['id']} ({outside_changed} pixels)")
        coverage = float(support.mean())
        if row["source_support_coverage"] is not None and abs(coverage - row["source_support_coverage"]) > 1e-12:
            raise RuntimeError(f"Native support coverage differs from metadata: {row['id']}")
        row["original_size"] = list(clean.size)
        decoded_hash = hashlib.sha256(c.tobytes()).hexdigest()
        previous = decoded_targets.get(decoded_hash)
        if previous and previous["group"] != row["group"]:
            raise RuntimeError(f"Identical decoded clean target crosses pilot splits: {previous['id']} vs {row['id']}")
        decoded_targets[decoded_hash] = row
        # Reproduce aspect_pad_v1 geometry independently, without saving images.
        scale = 256 / max(clean.size)
        fitted = tuple(max(1, round(x * scale)) for x in clean.size)
        cw = np.asarray(clean.resize(fitted, Image.Resampling.LANCZOS))
        dw = np.asarray(degraded.resize(fitted, Image.Resampling.LANCZOS))
        wm = np.asarray(mask_image.resize(fitted, Image.Resampling.NEAREST)) > 0
        pad_h, pad_w = -fitted[1] % 64, -fitted[0] % 64
        padded_mask = np.pad(wm, ((0, pad_h), (0, pad_w)), mode="constant")
        latent = padded_mask[::8, ::8]
        effective = np.repeat(np.repeat(latent, 8, axis=0), 8, axis=1)
        padded_support_pixels = int(padded_mask.sum())
        row["geometry"] = dict(version="aspect_pad_v1", long_side=256, fitted_size=list(fitted),
                               working_size=[fitted[0] + pad_w, fitted[1] + pad_h],
                               image_resample="Lanczos", mask_resample="nearest", pad="edge_images_zero_mask_valid_content",
                               generation_mask_expansion=False, unet_mask_downsample="nearest", crop=None)
        working_delta = dw.astype(np.int16) - cw.astype(np.int16)
        audits.append(dict(id=row["id"], source_id=row["source_id"], group=row["group"], level=row["level"],
                           original_size=row["original_size"], original_modes=modes, clean_decoded_rgb_sha256=decoded_hash,
                           native_support_fraction=coverage, native_outside_changed_pixels=outside_changed,
                           native_outside_pixels=int((~support).sum()), native_outside_change_mae=0.0 if (~support).any() else None,
                           native_input_masked_mse=float(np.square(difference[support].astype(np.float64)).mean()),
                           native_input_full_mse=float(np.square(difference.astype(np.float64)).mean()),
                           working_outside_changed_pixels=int(np.count_nonzero(np.any(working_delta != 0, axis=2) & ~wm)),
                           working_outside_change_mae=float(np.abs(working_delta[~wm]).mean()) if (~wm).any() else None,
                           working_support_fraction=float(wm.mean()), latent_mask_fraction=float(latent.mean()),
                           working_support_lost_by_nearest_latent_fraction=float(np.count_nonzero(padded_mask & ~effective) / padded_support_pixels) if padded_support_pixels else None,
                           geometry=row["geometry"]))
        if "metadata_path" in row:
            row["metadata_sha256"] = sha(ROOT / row["metadata_path"])
        rows.append(row)
    audit = dict(status="passed", rows=len(rows), unique_sources=len({r["source_id"] for r in rows}),
                 original_test_pixel_files_opened=0, pixel_input_files_sha256=input_sha,
                 reference_catalog_sha256=sha(catalog_path), same_source_three_levels_kept_together=True,
                 native_outside_mask_changed_pixels_total=sum(r["native_outside_changed_pixels"] for r in audits),
                 split_content_groups_disjoint=True, inspected_pilot_clean_pixels_disjoint=True,
                 geometry_note="Lanczos interpolation can introduce differences just outside a nearest-resized mask. These are recorded, not concealed or repaired; both arms share identical geometry.",
                 no_manual_quality_review_performed=True, no_images_modified_or_generated=True, records=audits)
    return rows, audit


def build_protocol(declaration, rows):
    provenance_names = ("records.json", "files_sha256.json", "protocol.json", "cleaning_records.json",
                        "visual_review.json", "final_manifest.json", "DATASET_CARD.md")
    provenance = {relative(DATA / name): sha(DATA / name) for name in provenance_names}
    return dict(
        name="condition_retention_pilot_20261017", schema_version=1, date_local="2026-10-17", timezone="Asia/Shanghai",
        status="frozen_before_training", purpose="Single-seed 150-step SDXL LoRA mechanism pilot: compare erasing versus retaining observed degraded evidence inside known damage support.",
        data_source={"records_path": relative(SOURCE_RECORDS), "records_sha256": SOURCE_RECORDS_SHA,
                     "release": "clean_texture_scratch_v4_unfiltered_random", "provenance_file_sha256": provenance,
                     "label_provenance": "Existing synthetic texture-aging composites and exact synthetic support masks; clean means the saved photo before this synthetic overlay. Existing cleaning/visual review was performed by an assistant; this pilot performs no new manual review and makes no human-gold claim.",
                     "reference_limitations": "References may retain native blur, grain or old-photo defects. Broad texture aging is not a scratch-only dataset."},
        split_selection={k: v for k, v in declaration.items() if k not in ("rows", "name")},
        samples=rows,
        hypotheses={
            "H1": "For broad, partly transparent synthetic aging, retaining degraded observations in the image-conditioning channels may reduce heldout restoration error versus zeroing those observations.",
            "null": "Retaining observations provides no consistent heldout advantage at this fixed budget, or copying degradation offsets its benefit.",
            "mechanism_limit": "A/B difference can support the usefulness of this conditioning change in this setup; it cannot establish that conditioning loss is the sole cause of earlier model failures."},
        arms={
            "A": {"name": "masked", "trained_evaluation_method": "lora_masked", "untrained_control_method": "base_masked", "image_condition": "Encode normalized degraded image multiplied by (1 - working binary damage mask); preserve mask as separate input channel."},
            "B": {"name": "retained", "trained_evaluation_method": "lora_retained", "untrained_control_method": "base_retained", "image_condition": "Encode the full normalized degraded image, including known damaged pixels; preserve the identical mask as separate input channel."}},
        fixed={"training_seed": 42, "optimizer_steps_per_arm": 150, "training_seeds": [42],
               "same_base_checkpoint": "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1",
               "initialization": "Same pretrained checkpoint and identical initial LoRA weights for A/B; no previous trained adapter.",
               "training_order": "Same train-only sample order and random draws in both arms; holdout/dev never enter updates.",
               "train_batch_size": 1, "gradient_accumulation": 4, "microsteps_per_arm": 600,
               "epoch_policy": "Continue accumulation across epoch boundaries; do not discard incomplete epoch tails.",
               "lora": {"rank": 4, "alpha": 4, "dropout": 0.05, "targets": ["to_q", "to_k", "to_v", "to_out.0"]},
               "optimizer": {"learning_rate": 2e-5, "weight_decay": 0.01, "gradient_clip_norm": 1.0,
                             "scheduler": "cosine", "warmup_steps": 15, "grad_scaler_initial_scale": 1024.0},
               "loss": {"noise_offset": 0.1, "snr_gamma": 5.0, "mask_normalized_loss": True,
                        "mask_context_weight": 0.05, "mse_weight": 1.0, "lpips_weight": 0.0, "ssim_weight": 0.0},
               "use_ema": False, "gradient_checkpointing": True,
               "prompt": "restored old photo, clear, sharp, natural colors, high quality",
               "sdxl_time_ids": ["working_height", "working_width", 0, 0, "working_height", "working_width"],
               "geometry": "aspect_pad_v1", "long_edge": 256, "pad_multiple": 64,
               "image_resize": "Lanczos", "mask_resize": "nearest", "mask_latent_resize": "nearest",
               "generation_mask_expansion": False, "mask_information": "Oracle synthetic support is supplied to both arms; not a damage detector experiment.",
               "target": "Saved clean reference latent; same denoising loss, masks/weights and optimizer settings in both arms.",
               "other_training_parameters": "Freeze complete numerical training/inference configuration and asset hashes in run_config.json before either optimizer starts; do not tune on pilot_holdout.",
               "checkpoint_policy": "Use terminal step150 for the decision, not the best holdout checkpoint; keep failures instead of changing samples.",
               "training_expansion": "No automatic expansion beyond150 steps per arm; apply declared gates before proposing a larger run."},
        evaluation={
            "primary_split": "pilot_holdout", "secondary_split": "historical_dev",
            "primary_output": "Original binary support writeback at native image dimensions",
            "primary_metric": "RGB masked MSE of original-support writeback; first mean the2 inference seeds and3 severities for each source, then equal-weight the12 heldout sources.",
            "inference_seeds": [42, 817], "inference_repetitions_per_source": 6,
            "paired_evaluation_rows": 51, "trained_and_untrained_predictions": 408,
            "metrics": ["full_mse", "full_psnr_db", "masked_mse", "masked_psnr_db", "full_ssim", "outside_change_mae", "outside_reference_mae", "mask_fraction"],
            "required_methods": ["input", "base_masked", "base_retained", "lora_masked", "lora_retained"],
            "output_separation": "Report raw whole-image outputs and exact-mask-writeback outputs separately. Writeback preservation is enforced, not learned. Never select the best version per image.",
            "paired_unit": "source_id/content_group; severities are repeated conditions, not independent samples",
            "historical_dev_role": "Previously used validation sources, reported separately, not used to pick hyperparameters/checkpoints or rescue a failed primary gate.",
            "original_test_policy": "Excluded entirely from pixel reads, evaluation, model selection and training decisions.",
            "uncertainty": "One training seed; source-level paired differences and wins are descriptive mechanism evidence, not training-seed robustness or final benchmark proof."},
        expansion_gate={
            "all_required": [
                "B=lora_retained has lower source-averaged heldout primary masked MSE than A=lora_masked at terminal step150.",
                "At least7 of12 heldout sources have lower mean-over-two-seeds-and-three-levels primary masked MSE for B than A.",
                "B source-averaged heldout masked MSE and full MSE are both no worse than the unchanged degraded input.",
                "No invalid, missing, nonfinite, mixed-configuration, overlapping-source or altered-input results.",
                "Raw and writeback results remain separately identifiable; no post-hoc best-per-image selection."],
            "when_failed": "Do not assume longer training will work. Report which gate failed; any changed task, loss or geometry is a separate experiment.",
            "when_passed": "Evidence warrants considering a broader multi-seed/source validation, not claiming final superiority or guaranteed success."},
        audit_path=relative(OUT / "data_audit.json"), preparation_script_sha256=sha(Path(__file__)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    try:
        selection = split_metadata()
        write(OUT / "split_selection.json", selection, frozen=True)
        print(json.dumps({"metadata_status": "passed", "counts": selection["counts"],
                          "holdout_sources": [r["source_id"] for r in selection["ranked_original_train_content_groups"] if r["selected_for_holdout"]]}, ensure_ascii=False), flush=True)
        if args.metadata_only:
            return
        rows, audit = audit_pixels(selection)
        protocol = build_protocol(selection, rows)
        write(OUT / "protocol.json", protocol, frozen=True)
        write(OUT / "data_audit.json", audit)
        (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json") + "\n", encoding="ascii")
        print(json.dumps({"status": "passed", "rows": len(rows), "protocol_sha256": sha(OUT / "protocol.json"),
                          "native_outside_changed_pixels": audit["native_outside_mask_changed_pixels_total"],
                          "test_pixel_files_opened": 0}, ensure_ascii=False), flush=True)
    except Exception as exc:
        write(OUT / "preparation_failure.json", dict(error=repr(exc), traceback=traceback.format_exc(),
                                                    original_test_pixel_files_opened=0, source_data_mutated=False))
        raise


if __name__ == "__main__":
    main()
