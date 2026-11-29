"""Freeze selected data and controls for an input-guided SDXL feature head pilot.

Selects only the existing v3 training release and previously observed dev list.
Does not modify original pixels, run GPU models, inspect sealed tests, or choose
examples/checkpoints by model outcomes. Full pixel audit is required to freeze.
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
OUT = ROOT / "artifacts/evaluations/pixel_fusion_pilot_20261018"
OLD_EVAL = ROOT / "artifacts/evaluations/qkvout_full_epoch_step429_seed42"
OLD = ROOT / "models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909/final"
BASE = ROOT / "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1"
MANIFEST_SHA = "5d992a17b79a1c911118df21cc18269cea293668be37a781dc031e0a7560e863"
SELECTION_SEED = "pixel-fusion-20261018-v1"
LEVELS = ("light", "medium", "heavy")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def data_path(value):
    path = (DATA / value).resolve()
    path.relative_to(DATA.resolve())
    return path


def rank(source_id):
    return hashlib.sha256((SELECTION_SEED + "|" + source_id).encode("utf-8")).hexdigest()


def require(condition, text):
    if not condition:
        raise ValueError(text)


def metadata():
    require(sha(DATA / "manifest.csv") == MANIFEST_SHA, "Existing release manifest changed")
    with (DATA / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        original = list(csv.DictReader(stream))
    require(Counter(row["split"] for row in original) == Counter(train=1713, validation=198), "Unexpected release counts")
    by_id = {row["sample_id"]: row for row in original}
    require(len(by_id) == len(original), "Duplicate release sample IDs")
    grouped = defaultdict(list)
    content_groups = defaultdict(list)
    for row in original:
        grouped[row["source_id"]].append(row)
        content_groups[row["content_group"]].append(row)
    for groups in (grouped, content_groups):
        for source_id, rows in groups.items():
            require(len({row["split"] for row in rows}) == 1, f"Release source crosses splits: {source_id}")
            require(len({row["source_id"] for row in rows}) == len({row["content_group"] for row in rows}) == 1,
                    f"Source/content mapping is not one-to-one: {source_id}")
            require(Counter(row["sample_id"].rsplit("_", 1)[-1] for row in rows) == Counter(LEVELS),
                    f"Release source does not have exactly three severity levels: {source_id}")
            require(len({row["clean_path"] for row in rows}) == 1, f"Source has multiple clean targets: {source_id}")
    train_sources = {row["source_id"] for row in original if row["split"] == "train"}
    require(len(train_sources) == 571, "Expected 571 original training sources")
    ranked_sources = sorted(train_sources, key=lambda source_id: (rank(source_id), source_id))
    chosen_sources = ranked_sources[:64]
    old_rows = read(OLD_EVAL / "samples.json")
    old_by_id = {row["sample_id"]: row for row in old_rows}
    require(len(old_rows) == len(old_by_id) == 36 and len({row["source_id"] for row in old_rows}) == 12,
            "Fixed observed development list differs")
    old_split = read(OLD.parent / "split_sample_ids.json")
    require(not (set(old_by_id) & set(old_split["train"])), "Development image was in old adapter training")
    require(set(old_split["train"]) == {row["sample_id"] for row in original if row["split"] == "train"},
            "Old adapter training split differs from release train")
    for sample_id, old in old_by_id.items():
        row = by_id[sample_id]
        require(row["split"] == "validation" and row["source_id"] == old["source_id"], "Old development identity differs")
        for prior, current in (("image_path", "degraded_path"), ("clean_path", "clean_path"), ("mask_path", "mask_path")):
            require(Path(old[prior]).resolve() == data_path(row[current]), "Old development paths differ")
    rows = []
    for old in original:
        if old["source_id"] not in chosen_sources and old["sample_id"] not in old_by_id:
            continue
        group = "train" if old["split"] == "train" else "dev"
        row = {"id": old["sample_id"], "source_id": old["source_id"], "content_group": old["content_group"],
               "group": group, "original_split": old["split"], "level": old["sample_id"].rsplit("_", 1)[-1],
               "task_kind": old["task_kind"], "review_status": old["review_status"]}
        for key in ("clean_path", "degraded_path", "mask_path"):
            row[key] = relative(data_path(old[key]))
        if group == "train":
            row["selection_rank"] = ranked_sources.index(row["source_id"]) + 1
            row["selection_sha256"] = rank(row["source_id"])
        else:
            row["historical_degraded_sha256"] = old_by_id[row["id"]]["input_sha256"]
        rows.append(row)
    rows.sort(key=lambda row: (0 if row["group"] == "train" else 1, row["id"]))
    require(Counter(row["group"] for row in rows) == Counter(train=192, dev=36), "Selected row counts differ")
    fit_ids = [next(row["id"] for row in rows if row["source_id"] == source_id and row["level"] == "medium")
               for source_id in chosen_sources[:8]]
    selected = {group: [row for row in rows if row["group"] == group] for group in ("train", "dev")}
    for field in ("source_id", "content_group"):
        require(not ({row[field] for row in selected["train"]} & {row[field] for row in selected["dev"]}),
                f"Selected training/development {field} overlap")
    counts = {group: {"rows": len(group_rows), "sources": len({row["source_id"] for row in group_rows}),
                      "levels": dict(Counter(row["level"] for row in group_rows))} for group, group_rows in selected.items()}
    selection = {"seed": SELECTION_SEED, "rule": "ascending SHA256(seed + '|' + source_id), tie-break source_id; first64 original-train sources, all3 severity levels",
                 "original_training_sources": 571, "selected_training_sources": chosen_sources,
                 "ranked_original_training_sources": [{"source_id": source, "sha256": rank(source), "selected": source in chosen_sources}
                                                     for source in ranked_sources],
                 "development_rule": "exact old qkvout_full_epoch_step429_seed42/samples.json list; observed development, not a fresh test",
                 "fit_rule": "medium severity of first8 selected training sources in the same hash order",
                 "original_release_counts": {"train_rows": 1713, "train_sources": 571, "validation_rows": 198, "validation_sources": 66}}
    return rows, counts, selection, fit_ids


def pixel_audit(rows):
    import numpy as np
    from PIL import Image, ImageOps
    catalog = read(DATA / "files_sha256.json")
    sha_cache, clean_cache = {}, {}
    clean_encoded, clean_decoded = defaultdict(set), defaultdict(set)
    audited = []
    for old in rows:
        row = dict(old)
        arrays = {}
        for role in ("clean", "degraded", "mask"):
            path = ROOT / row[role + "_path"]
            if path not in sha_cache:
                sha_cache[path] = sha(path)
            digest = sha_cache[path]
            require(catalog[path.relative_to(DATA).as_posix()] == digest, f"Selected file differs from release: {path}")
            row[role + "_sha256"] = digest
            if role == "clean" and path in clean_cache:
                array, decoded_hash = clean_cache[path]
            else:
                with Image.open(path) as image:
                    require(image.size == (512, 512), f"Expected native512x512: {path}")
                    oriented = ImageOps.exif_transpose(image)
                    require(oriented.size == image.size and oriented.tobytes() == image.tobytes(), "Legacy cache and target orientation differ")
                    array = np.array(image.convert("L" if role == "mask" else "RGB"))
                decoded_hash = hashlib.sha256(array.tobytes()).hexdigest()
                if role == "clean":
                    clean_cache[path] = array, decoded_hash
            arrays[role] = array
            if role == "clean":
                row["clean_decoded_sha256"] = decoded_hash
                clean_encoded[digest].add(row["group"])
                clean_decoded[decoded_hash].add(row["group"])
        require(row.get("historical_degraded_sha256", row["degraded_sha256"]) == row["degraded_sha256"], "Old development input changed")
        mask = arrays["mask"]
        require(np.isin(mask, [0, 255]).all() and (mask > 0).any(), f"Nonbinary/empty support: {row['id']}")
        support = mask > 0
        require(not np.any(np.any(arrays["clean"] != arrays["degraded"], axis=-1) & ~support), "Reference differs outside support")
        row.update(original_size=[512, 512], native_support_pixels=int(support.sum()), native_support_coverage=float(support.mean()))
        audited.append(row)
    require(not any(len(groups) > 1 for groups in clean_encoded.values()), "Identical encoded clean target crosses selected splits")
    require(not any(len(groups) > 1 for groups in clean_decoded.values()), "Identical decoded clean target crosses selected splits")
    return audited, {"status": "passed", "selected_pairs_decoded": len(rows), "unique_clean_images": len(clean_cache),
                     "files_hashed": len(sha_cache), "native_size": [512, 512], "nonbinary_or_empty_masks": 0,
                     "outside_support_pixel_changes": 0, "train_dev_source_overlap": 0, "train_dev_content_overlap": 0,
                     "train_dev_identical_clean_overlap": 0, "sealed_test_image_files_opened": 0,
                     "unselected_original_images_opened": 0, "original_pixels_modified": 0}


def make_protocol(rows, counts, selection, fit_ids, audit):
    asset_paths = [DATA / "manifest.csv", DATA / "files_sha256.json", OLD_EVAL / "samples.json",
                   OLD_EVAL / "summary.json", OLD.parent / "config.json", OLD.parent / "split_sample_ids.json",
                   OLD / "adapter_model.safetensors", OLD / "adapter_config.json", OLD / "photo_revival_adapter.json"]
    visual_sources = sorted({row["source_id"] for row in rows if row["group"] == "dev"})[:3]
    return {
        "schema_version": 1, "name": "pixel_fusion_pilot_20261018", "status": "frozen_before_caching_and_training",
        "samples": rows, "counts": counts, "selection": selection, "fit_sample_ids": fit_ids,
        "data_audit": audit, "source_assets": {relative(path): {"sha256": sha(path), "bytes": path.stat().st_size} for path in asset_paths},
        "preparation_source_sha256": {relative(Path(__file__)): sha(Path(__file__))},
        "cache": {
            "methods": ["base", "lora"], "base_model": relative(BASE), "lora_checkpoint": relative(OLD),
            "lora_frozen": True, "base_frozen": True, "source": "actual completed SDXL inpainting inference",
            "train_seeds": [42], "dev_seeds": [42, 817], "expected_train_entries": 384, "expected_dev_entries": 144,
            "expected_total_entries": 528, "target_size": 256, "strength": 0.4, "num_inference_steps": 10,
            "actual_denoising_steps": 4, "guidance_scale": 7.5, "prompt": "restored old photo, repaired, clean, no scratches",
            "negative_prompt": "pipeline default; not explicitly supplied", "use_swinir": False, "stage2_strength": 0.0,
            "blend_factor": 1.0, "generation_mask_expansion": 0,
            "rgb": "3-channel raw decoded SD image before either writeback, projected to native512; RGB head feature is scaled to[-1,1]",
            "latent": "4-channel scaled representation obtained from the actual final VAE.decode input converted toFP32 and multiplied by VAE scaling_factor; FP16 division rounding means it is not claimed bitwise equal to the scheduler's pre-division final latent; not epsilon or a clean-target latent",
            "latent_geometry": "bilinear interpolate latent grid to padded working-image H,W (align_corners=False), crop exact fitted image extent, bilinear resize to native H,W (align_corners=False)",
            "image_geometry": "same current project pipeline: aspect-preserving LANCZOS long-side256 fit, right/bottom edge pad64, raw RGB crop fitted extent then LANCZOS to native",
            "legacy_writeback": "also save original pipeline work-mask composite then native-mask composite; oldLoRA reference comes from matching lora cache",
            "paired_controls": "same input/mask/prompt/seed/timesteps/initial diffusion latent for base and lora; verify recorded actual input hashes",
            "latent_normalization": {"statistic": "shared per-channel population mean/std", "population": "ALL base and lora native-mapped latent feature pixels of192trainingpairs atseed42, each cache entry equally weighted",
                                      "channels": 4, "epsilon": 1e-6, "denominator": "max(population_std,1e-6)",
                                      "dev_used": False, "separate_arm_statistics": False},
            "no_clean_target_as_feature": True,
        },
        "head": {
            "architecture": "small UNet", "channels": [24, 48, 96], "input_channels": 11,
            "input_order": ["degraded_RGB3_in_minus1_plus1", "original_support1_in_0_1", "SD_raw_RGB3_in_minus1_plus1", "normalized_SD_final_latent4"],
            "activation": "SiLU", "normalization": "none", "dropout": 0.0, "output_channels": 3,
            "output_activation": "sigmoid", "prediction": "direct RGB in[0,1], not residual or RGB blend",
            "training_image_size": [512, 512], "evaluation_image_size": [512, 512], "random_crops": False,
            "arms": {"A": "degradedRGB+support+seven exact zero SD channels AFTER feature normalization",
                     "B": "degradedRGB+support+base SD rawRGB/final-latent7",
                     "C": "degradedRGB+support+old LoRA SD rawRGB/final-latent7"},
            "all_arms_same_initial_tensors": True, "all_arms_same_architecture": True,
            "writeback": "predictedRGB on original binary support; exact degraded input pixels outside",
            "trainable_weights": "only reconstruction head; base SD and old LoRA remain frozen",
        },
        "training": {
            "seed": 42, "optimizer": "AdamW", "learning_rate": 2e-4, "weight_decay": 1e-4,
            "optimizer_updates": 1500, "logical_batch_size": 4, "physical_batch_size": 1, "gradient_accumulation": 4,
            "microsteps": 6000, "scheduler": "linear_warmup_then_cosine", "warmup_steps": 50, "minimum_learning_rate": 0.0,
            "loss": "each image original-support-normalized RGB MSE in[0,1], then equal mean over logical batch4",
            "loss_formula": "sum((prediction-clean)^2 * support) / (3*sum(support)); each microstep loss divided by4 before backward",
            "other_losses": [], "augmentation": "paired random horizontal flip only, applied identically to clean/input/support/all7features",
            "sampling": "same epoch-shuffled order and per-microstep augmentation choices for A/B/C; all192trainingpairs eligible",
            "checkpoint_policy": "exact final1500updates only; no dev checkpoint/hyperparameter selection",
            "initialization": "same original saved random initialization for all formal heads; NEVER resume the fit head",
            "failure_policy": "stop on nonfinite or skipped updates; do not silently change precision/budget or extend until passing",
        },
        "fit_check": {
            "arm": "C", "sample_ids": fit_ids, "sample_count": 8, "training_sources": 8,
            "selection": "first8 selected train sources in hash order, all medium", "optimizer_updates": 300,
            "logical_batch_size": 4, "physical_batch_size": 1, "gradient_accumulation": 4, "microsteps": 1200,
            "augmentation": "none", "initialization": "same saved random head initialization; isolated optimizer/model/output",
            "optimizer": "AdamW", "learning_rate": 2e-4, "weight_decay": 1e-4,
            "scheduler": "same formal1500-update warmup/cosine trajectory for first300updates", "warmup_steps": 50,
            "latent_normalization": {"population": "only8fit training pairs:8base+8lora cache entries, common per-channel population mean/std over native-mapped latent pixels",
                                      "epsilon": 1e-6, "denominator": "max(population_std,1e-6)",
                                      "isolated_from_formal": True, "formal_recomputes_on_all384training_cache_entries": True,
                                      "dev_used": False},
            "assessment": "all8same training examples before update1 and after final300; maskedMSE in native original support",
            "gate": {"final_mean_mse_at_most_fraction_of_initial": 0.30, "final_mean_mse_strictly_below_input": True,
                     "source_wins_vs_initial_at_least": 7, "total_sources": 8, "finite_outputs_losses_and_gradients": True,
                     "weights_changed": True, "SD_input_first_conv_gradient_nonzero": True},
            "purpose": "engineering fit/gradient check only; training examples do not demonstrate generalization",
            "if_failed": "stop before formal A/B/C; diagnose implementation only; no automatic architecture, threshold or data changes",
        },
        "evaluation": {
            "group": "dev", "status_of_dataset": "previously observed development examples, not a new blind test",
            "methods": ["A", "B", "C"], "diagnostic_methods": ["C_zero_sd"], "seeds": [42, 817],
            "references": ["input", "telea", "old_lora"], "telea_radius": 3,
            "C_zero_sd": "same trained C weights with7SDchannels zero after normalization; no retraining, not selected to improve C",
            "input_only_seed_policy": "A and C_zero_sd are deterministic for fixed image; duplicated inference seeds must produce identical pixels and are never counted as independent sources",
            "primary_output": "native512 original-support writeback", "raw_head_output": "saved/reported separately where available",
            "primary_metric": "native original-support masked MSE in uint8 image units", "secondary_metrics": ["full_MSE", "PSNR", "SSIM", "outside_support_change"],
            "aggregation": "average three levels and two inference seeds within each photo source; equal mean across12sources; deterministic input/Telea averaged over3levels",
            "source_count": 12, "pair_count": 36, "expected_primary_head_outputs": 216, "expected_diagnostic_head_outputs": 72,
            "expected_reference_outputs": 144, "inference_seeds_are_training_replicates": False,
            "failure_policy": "all required samples/methods/seeds must exist; no success-only aggregation or cherry-picked gallery",
        },
        "decision_gates": {
            "purpose": "predeclared engineering screening thresholds, not statistical significance or evidence of universal superiority",
            "contribution": {"candidate": "C", "comparators": ["A", "B"],
                             "minimum_masked_mse_reduction_each": 0.05, "minimum_source_wins_each": 8, "total_sources": 12},
            "practical_quality": {"candidate": "C", "comparators": ["input", "telea", "old_lora"],
                                  "required": "source-balanced mean maskedMSE AND fullMSE no worse than every comparator"},
            "all_required": ["fit_check_passed", "complete_valid_formal_training_and_evaluation", "contribution", "practical_quality"],
            "C_zero_sd": "report dependence on SD features; diagnostic only, no new threshold chosen after results",
            "if_failed": "do not automatically expand training, claim SD/LoRA contribution, or promote a replacement baseline",
        },
        "preselected_visual_review": {
            "rule": "first3dev source_ids in lexical order, medium, seed42; show all methods and failures",
            "samples": [{"id": row["id"], "source_id": row["source_id"], "level": "medium", "seed": 42}
                        for row in sorted(rows, key=lambda x: x["source_id"]) if row["group"] == "dev" and row["source_id"] in visual_sources and row["level"] == "medium"],
            "selection_before_training": True,
        },
        "limitations": [
            "Head-only training around a frozen, previously trained SDXL+LoRA feature provider; this is not new LoRA training.",
            "A controls for a plain image-to-image head; B controls for pretrained SD features without LoRA; only C>A and C>B support the proposed feature contribution.",
            "Only64training sources and one head initialization/training seed; failure under this bounded budget does not prove all larger variants impossible.",
            "Synthetic local texture damage with known support; no real-photo or blind-test generalization claim.",
            "Perfect outside-mask preservation comes from hard composition, not a learned preservation result.",
            "SD cache retains the old256working inference setting; this trial changes the reconstruction head, not diffusion architecture or inference quality.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true", help="Validate selection without opening original pixel files or freezing")
    args = parser.parse_args()
    rows, counts, selection, fit_ids = metadata()
    if args.metadata_only:
        print(json.dumps({"status": "metadata_passed_not_frozen", "counts": counts, "fit_sample_ids": fit_ids,
                          "selection_seed": SELECTION_SEED}, ensure_ascii=False))
        return
    rows, audit = pixel_audit(rows)
    protocol = make_protocol(rows, counts, selection, fit_ids, audit)
    text = json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "protocol.json"
    if path.exists():
        require(path.read_text(encoding="utf-8") == text, "Refusing to overwrite a different frozen protocol")
    else:
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    digest = sha(path)
    sidecar = OUT / "protocol.sha256"
    if sidecar.exists():
        require(sidecar.read_text(encoding="ascii").strip() == digest, "Existing protocol hash differs")
    sidecar.write_text(digest + "\n", encoding="ascii")
    print(json.dumps({"status": "frozen", "path": relative(path), "sha256": digest, "counts": counts,
                      "fit_sample_ids": fit_ids, "data_audit": audit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
