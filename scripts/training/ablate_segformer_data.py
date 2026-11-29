"""Matched original / native-conflict ignore / native-appearance SegFormer data ablation.

The original arm reuses the exactly matched, completed20epoch zoo run. Both new
arms start at its original ImageNet+random-head initialization, not its best model.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import math
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import cv2
import numpy as np
from PIL import Image
from scripts.training import compare_detector_zoo as parent
from scripts.data.audit_detector_training_negatives import OUT, AUDIT

SEED, EPOCHS = parent.SEED, parent.EPOCHS
ARMS = ("original", "conflict_ignore", "real_appearance")
NEW_ARMS = ARMS[1:]
STYLE_GROUPS = ("native_bright", "native_dark", "dense_bright", "dense_dark")
read, write, sha, rgb, gray = parent.read, parent.write, parent.sha, parent.rgb, parent.gray
models, configure = parent.models, parent.configure
_TEMPLATES = {}


def seed_for(text):
    return int.from_bytes(hashlib.sha256(f"2026102402:{text}".encode()).digest()[:8], "little")


def load_templates(partition):
    if partition not in _TEMPLATES:
        rows = read(AUDIT / "frozen_audit.json")["templates"]
        arrays = []
        for row in rows:
            if row["partition"] == partition:
                assert sha(row["path"]) == row["sha256"]
                with np.load(row["path"]) as z:
                    residual, support = z["residual"].copy(), z["support"].copy()
                # Broad trace corridors retain surrounding paper grain. Restrict
                # that residual to a smooth native-width path rather than copy
                # a rectangular swatch of high-frequency paper texture.
                center = np.zeros(support.shape, np.uint8)
                points = np.asarray(row["points"], np.int32) - np.asarray(row["box"][:2], np.int32)
                cv2.polylines(center, [points], False, 255, 1)
                distance = cv2.distanceTransform((center == 0).astype(np.uint8), cv2.DIST_L2, 5)
                taper = np.exp(-.5 * (distance / 1.15) ** 2).astype(np.float32)
                support = support & (distance <= 2.2)
                residual = np.where(support[..., None], residual * taper[..., None], 0).astype(np.float32)
                assert support.any()
                arrays.append((row, residual, support))
        _TEMPLATES[partition] = arrays
    return _TEMPLATES[partition]


def style_pair(clean, seed, partition="train", group=None, details=False):
    """Add only finite local residual patches; exact labels follow final rounding.

    Patch rotation/reflection preserves native template width. Source photographs
    are never resized, denoised, blurred, recolored, or globally degraded.
    """
    rng = np.random.default_rng(seed)
    dense = group.startswith("dense_") if group else rng.random() < .4
    polarity = group.split("_")[-1] if group else None
    templates = [v for v in load_templates(partition) if polarity is None or v[0]["polarity"] == polarity]
    assert templates
    delta = np.zeros_like(clean, dtype=np.float32)
    support = np.zeros(clean.shape[:2], bool)
    placements = []
    for _ in range(int(rng.integers(32, 65) if dense else rng.integers(8, 25))):
        row, patch, patch_support = templates[int(rng.integers(len(templates)))]
        rotation, flip = int(rng.integers(4)), bool(rng.integers(2))
        patch = np.rot90(patch, rotation)
        patch_support = np.rot90(patch_support, rotation)
        if flip:
            patch, patch_support = np.fliplr(patch), np.fliplr(patch_support)
        ph, pw = patch_support.shape
        x, y = int(rng.integers(0, clean.shape[1] - pw + 1)), int(rng.integers(0, clean.shape[0] - ph + 1))
        gain = float(rng.uniform(.6, 2.4))
        delta[y:y + ph, x:x + pw] += np.clip(patch * gain, -90, 90)
        support[y:y + ph, x:x + pw] |= patch_support
        placements.append({"template_id": row["id"], "source_id": row["source_id"], "rotate": rotation,
                           "flip": flip, "x": x, "y": y, "gain": gain})
    damaged = np.rint(clean.astype(np.float32) + delta).clip(0, 255).astype(np.uint8)
    difference = np.max(np.abs(damaged.astype(np.int16) - clean.astype(np.int16)), axis=2)
    truth, ignore = support & (difference >= 3), support & (difference < 3)
    assert truth.any() and np.array_equal(truth, difference >= 3)
    assert np.array_equal(damaged[~support], clean[~support])
    result = (damaged, truth, ignore)
    return (*result, {"dense": bool(dense), "placements": placements}) if details else result


def uses_style(job):
    return not job["control"] and job["group"] != "legacy_lines" and seed_for(f'style:{job["epoch"]}:{job["source_id"]}') % 2 == 0


def pair(clean, job, arm, native_ignore=None):
    if arm == "real_appearance" and uses_style(job):
        source = np.rot90(clean, job["rotate"])
        if job["flip"]:
            source = np.fliplr(source)
        damaged, truth, ignore = style_pair(source.copy(), job["seed"])
    else:
        damaged, truth, ignore = parent.training_pair(clean, job)
    if arm != "original" and native_ignore is not None:
        native = np.rot90(native_ignore, job["rotate"])
        if job["flip"]:
            native = np.fliplr(native)
        # Exact visible injected positives remain valid even on a native-ignore
        # pixel. Otherwise suspect native damage is not supervised as normal.
        ignore = ignore | (native & ~truth)
    return damaged, truth, ignore


def checkpoint_path(arm):
    return parent.OUT / "segformer_b0/best.pt" if arm == "original" else OUT / arm / "best.pt"


def load_model(path, device="cuda"):
    import torch
    model = models.build("segformer_b0", pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    return model.to(device).float().eval()


def check():
    p = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    assert sha(__file__) == p["training_script_sha256"]
    assert sha(AUDIT / "frozen_audit.json") == p["audit_sha256"]
    assert sha(p["parent_protocol"]) == p["parent_protocol_sha256"]
    assert sha(p["initialization"]["path"]) == p["initialization"]["sha256"]
    assert sha(models.__file__) == p["model_implementation_sha256"] and sha(models.lines.__file__) == p["line_models_sha256"]
    parent.check()
    for row in read(AUDIT / "frozen_audit.json")["decisions"]:
        assert sha(row["ignore_path"]) == row["ignore_sha256"]
    return p


def prepare():
    import torch
    configure()
    assert not (OUT / "protocol.json").exists(), "Preserve frozen protocol"
    old = parent.check()
    audit = read(AUDIT / "frozen_audit.json")
    assert sha(AUDIT / "frozen_audit.json") == (AUDIT / "frozen_audit.sha256").read_text().strip()
    assert {r["source_id"] for r in audit["decisions"]} <= {r["source_id"] for r in old["train"]}
    common = old["initializations"]["segformer_b0"]
    masks = {r["source_id"]: gray(r["ignore_path"]) > 0 for r in audit["decisions"]}
    source_sets = [{r["source_id"] for r in old["train"]}] + [{r["source_id"] for r in old["evaluation"][k]} for k in ("development", "confirmation")]
    assert all(not source_sets[i] & source_sets[j] for i in range(3) for j in range(i + 1, 3))
    original_logs = read(parent.OUT / "segformer_b0/training_log.json")
    scheduled = [job for epoch in range(1, EPOCHS + 1) for row, job in parent.schedule(epoch, old["train"])]
    assert len(original_logs) == len(scheduled) == 11420
    for actual, expected in zip(original_logs, scheduled):
        assert all(actual[k] == v for k, v in expected.items())
    images = {r["source_id"]: rgb(r["clean_path"]) for r in old["train"]}
    jobs = list(parent.schedule(1, old["train"]))[:4]
    preflight = {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        model = models.training_mode(load_model(common["path"]))
        optimizer = models.optimizer(model)
        scaler = torch.amp.GradScaler("cuda", init_scale=256.)
        losses = []
        for row, job in jobs:
            image, truth, ignore = pair(images[row["source_id"]], job, arm, masks.get(row["source_id"]))
            x = models.tensor(image, "cuda")
            y = torch.from_numpy(truth.astype(np.float32))[None, None].cuda()
            valid = torch.from_numpy((~ignore).astype(np.float32))[None, None].cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            loss = parent.loss_value(logits, y, valid, job["control"])
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad], 1., error_if_nonfinite=True)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            assert scaler.get_scale() >= before
            losses.append(float(loss.detach()))
        preflight[arm] = {"four_discarded_update_losses": losses, "initialization_sha256": common["sha256"]}
        if arm == "original":
            differences = [abs(a - b["loss"]) for a, b in zip(losses, original_logs[:4])]
            assert max(differences) <= 1e-5, ("Baseline replay mismatch", differences)
            preflight[arm]["maximum_baseline_loss_replay_difference"] = max(differences)
            preflight[arm]["loss_replay_absolute_tolerance"] = 1e-5
            preflight[arm]["replay_scope"] = "Matching recipe and initialization; FP16 update replay is numerical, not a bitwise trajectory guarantee"
        del model, optimizer, scaler, logits, loss, x, y, valid
        gc.collect()
        torch.cuda.empty_cache()
    write(OUT / "preflight.json", preflight)
    examples = []
    for row, job in scheduled_with_rows(old["train"]):
        if uses_style(job):
            clean = images[row["source_id"]]
            a = pair(clean, job, "original")
            c = pair(clean, job, "real_appearance", masks.get(row["source_id"]))
            folder = OUT / "training_examples" / f'{len(examples):02d}'
            folder.mkdir(parents=True, exist_ok=True)
            augmented = np.rot90(clean, job["rotate"])
            if job["flip"]:
                augmented = np.fliplr(augmented)
            for name, array in (("reference", augmented), ("old_input", a[0]), ("new_input", c[0]),
                                ("truth", c[1].astype(np.uint8) * 255), ("ignore", c[2].astype(np.uint8) * 255)):
                Image.fromarray(array).save(folder / f"{name}.png")
            examples.append({"job": job, "folder": str(folder), "new_positive_pixels": int(c[1].sum())})
            if len(examples) == 8:
                break
    write(OUT / "training_examples/manifest.json", examples)
    # A new challenge is supplemental only: the20epoch/checkpoint/threshold
    # selection remains on the same historical156development inputs for all arms.
    challenge = []
    sources = {r["source_id"]: r for r in old["evaluation"]["confirmation"] if r["control"]}
    for sid, row in sources.items():
        for group in STYLE_GROUPS:
            seed = seed_for(f"challenge:{sid}:{group}")
            damaged, truth, ignore, detail = style_pair(rgb(row["clean_path"]), seed, "challenge", group, True)
            folder = OUT / "style_challenge/inputs" / f'{sid}_{group}'
            folder.mkdir(parents=True, exist_ok=True)
            files = {}
            for name, array in (("input", damaged), ("truth", truth.astype(np.uint8) * 255), ("ignore", ignore.astype(np.uint8) * 255)):
                path = folder / f"{name}.png"
                Image.fromarray(array).save(path)
                files[name] = {"path": str(path), "sha256": sha(path)}
            challenge.append({"id": f'{sid}_{group}', "source_id": sid, "content_group": row["content_group"], "group": group,
                              "clean_path": row["clean_path"], "clean_sha256": row["clean_sha256"], "control": False,
                              "seed": seed, "files": files, "synthesis": detail})
    write(OUT / "style_challenge/manifest.json", challenge)
    # Copy only small metadata for A. Existing scores and repairs remain referenced
    # at their original locations; no result is presented as a newly trained run.
    folder = OUT / "original"
    folder.mkdir(exist_ok=True)
    for name in ("selection.json", "precision95_selection.json", "runtime.json", "learning_curve.json"):
        shutil.copyfile(parent.OUT / "segformer_b0" / name, folder / name)
    p = {"schema": "native512_segformer_data_ablation_v1", "arms": list(ARMS), "seed": SEED, "epochs": EPOCHS,
         "parent_protocol": str(parent.OUT / "protocol.json"), "parent_protocol_sha256": sha(parent.OUT / "protocol.json"),
         "audit_sha256": sha(AUDIT / "frozen_audit.json"), "initialization": common,
         "model_implementation_sha256": sha(models.__file__), "line_models_sha256": sha(models.lines.__file__),
         "training_script_sha256": sha(__file__), "preflight_sha256": sha(OUT / "preflight.json"),
         "train": old["train"], "evaluation": old["evaluation"], "real_cohort": old["real_cohort"],
         "style_challenge_manifest_sha256": sha(OUT / "style_challenge/manifest.json"),
         "appearance_extraction": "Native median9 residual inside sparse traced corridors; Gaussian perpendicular taper sigma1.15px, support within2.2px of trace; template rotations/reflections only, gains0.6..2.4; no photo resizing/global noise",
         "arm_definitions": {"original": "Reuse completed zoo SegFormer20epochs; identical initialization/schedule/data/optimizer verified with4loss replay",
                             "conflict_ignore": "Same exact images/injections as original; remove only audited native suspected damage from negative loss",
                             "real_appearance": "Same audited-ignore rule; replace half fragment jobs (~quarter positive jobs) with native residual-template composites"},
         "training": old["training"] | {"initialization": "All three same ImageNet encoder + exact same random head state; new arms do not warm-start from trained scratch weights",
                                          "data": "Same571sources, transforms, source schedule, control jobs and11420updates; only ignore supervision and Csubset appearance differ"},
         "selection": old["selection"], "product_default_changed": False,
         "rules": {"comparisons": [["conflict_ignore", "original"], ["real_appearance", "conflict_ignore"], ["real_appearance", "original"]],
                   "confirmation_fragment_precision_floor": .90, "confirmation_legacy_precision_floor": .95,
                   "normal_fpr_budget": .002, "control_area_budget": .001, "fragment_source_recall_gain": .03,
                   "legacy_source_recall_drop_limit": .01, "whole_and_normal_Telea_mse_no_worse": True,
                   "style_challenge": "Supplemental descriptive P/R/repair only; no checkpoint/threshold selection or post-hoc retuning"},
         "limitations": ["Historical571/12/54source split already observed; not a new blind test",
                         "571overview and76native reviews are a targeted audit; remaining weak negatives are not certified clean",
                         "Ignore decisions and sparse residual traces are assistant judgments, not independent real ground truth",
                         "Ctraining has8residual templates from5training sources; supplemental4templates from3othertraining sources. Template sources disjoint, but their backgrounds were historically trained",
                         "Synthetic injected change labels are exact; references can contain native damage and remain weak normal/repair targets",
                         "Historical evaluation targets not relabeled: detecting unannotated native defects can count as apparent FP",
                         "One seed and fixed20epochs do not establish convergence or general architecture superiority",
                         "Original arm reused prior completed run; first4AMPupdate losses replay within1e-5, not a bitwise trajectory guarantee",
                         "Real7photos are qualitative only and excluded from training/selection; no real accuracy claimed"]}
    write(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    shutil.copyfile(__file__, OUT / "training_script_snapshot.py")
    write(OUT / "status.json", {"status": "prepared", "confirmation_opened": False, "baseline_reused": True, "new_training_arms": list(NEW_ARMS)})
    print("Frozen571train /12dev /54confirmation,20epochs11420updates per arm; A reused, B/Cnew. Style challenge216.", flush=True)


def scheduled_with_rows(sources):
    for epoch in range(1, EPOCHS + 1):
        yield from parent.schedule(epoch, sources)


def train():
    import torch
    import psutil
    configure()
    p = check()
    audit = read(AUDIT / "frozen_audit.json")
    masks = {r["source_id"]: gray(r["ignore_path"]) > 0 for r in audit["decisions"]}
    images = {}
    for row in p["train"]:
        assert sha(row["clean_path"]) == row["clean_sha256"]
        images[row["source_id"]] = rgb(row["clean_path"])
    for arm in NEW_ARMS:
        folder = OUT / arm
        folder.mkdir(exist_ok=True)
        if (folder / "runtime.json").exists():
            assert sha(checkpoint_path(arm)) == read(folder / "runtime.json")["checkpoint_sha256"]
            continue
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        model = models.training_mode(load_model(p["initialization"]["path"]))
        frozen_norm = parent.base.frozen_digest(model)
        encoder_before = next(v for n, v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad).detach().cpu().clone()
        optimizer = models.optimizer(model)
        scaler = torch.amp.GradScaler("cuda", init_scale=256.)
        logs, history, first, best_rank, best_epoch = [], [], 1, (-1., -1., -1., -1.), 0
        if (folder / "last.pt").exists():
            saved = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
            assert saved["data_arm"] == arm and saved["protocol_sha256"] == sha(OUT / "protocol.json")
            model.load_state_dict(saved["state_dict"])
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            logs, history, first = saved["logs"], saved["history"], saved["epoch"] + 1
            best_rank, best_epoch = tuple(saved["best_rank"]), saved["best_epoch"]
            torch.set_rng_state(saved["rng_state"])
            torch.cuda.set_rng_state(saved["cuda_rng_state"])
        torch.cuda.reset_peak_memory_stats()
        session_start = time.perf_counter()
        for epoch in range(first, EPOCHS + 1):
            models.training_mode(model)
            started, losses = time.perf_counter(), []
            factor = .1 + .9 * (1 + math.cos(math.pi * (epoch - 1) / (EPOCHS - 1))) / 2
            for group, initial_lr in zip(optimizer.param_groups, (3e-5, 3e-4)):
                group["lr"] = initial_lr * factor
            for index, (row, job) in enumerate(parent.schedule(epoch, p["train"]), 1):
                damaged, truth, ignore = pair(images[row["source_id"]], job, arm, masks.get(row["source_id"]))
                x = models.tensor(damaged, "cuda")
                y = torch.from_numpy(truth.astype(np.float32))[None, None].cuda()
                valid = torch.from_numpy((~ignore).astype(np.float32))[None, None].cuda()
                assert valid.sum() > 0
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                loss = parent.loss_value(logits, y, valid, job["control"])
                assert torch.isfinite(loss)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad], 1., error_if_nonfinite=True)
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                assert scaler.get_scale() >= before, "AMP skipped an update"
                losses.append(float(loss.detach()))
                logs.append({**job, "index": index, "loss": losses[-1], "grad_norm": float(norm),
                             "style_job": arm == "real_appearance" and uses_style(job), "valid_pixels": int(valid.sum()),
                             "positive_pixels": int(truth.sum()), "native_ignore_pixels": int(masks.get(row["source_id"], np.zeros((1, 1), bool)).sum())})
                if index == 1 or index % 150 == 0:
                    write(OUT / "status.json", {"status": "training", "arm": arm, "epoch": epoch, "index": index, "per_epoch": 571, "epochs": EPOCHS, "best_epoch": best_epoch})
                    print(arm, epoch, index, "loss", round(losses[-1], 4), flush=True)
                assert torch.cuda.max_memory_reserved() < 6.5 * 2**30 and psutil.virtual_memory().available > 3 * 2**30
            records = parent.evaluate(model, p["evaluation"]["development"])
            choice = parent.select(records)
            current_rank = parent.rank(choice)
            if current_rank > best_rank:
                best_rank, best_epoch = current_rank, epoch
                stored = parent.evaluate(model, p["evaluation"]["development"], score_dir=folder / "development/scores")
                assert parent.select(stored) == choice
                write(folder / "development/records.json", stored)
                write(folder / "selection.json", {"epoch": epoch, **choice})
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "arm": "segformer_b0", "data_arm": arm,
                            "epoch": epoch, "protocol_sha256": sha(OUT / "protocol.json")}, folder / "best.pt")
            history.append({"epoch": epoch, "loss": float(np.mean(losses)), "threshold": choice["threshold"], "eligible": choice["eligible"],
                            "metrics": choice["metrics"], "rank": list(current_rank), "best_epoch": best_epoch, "seconds": time.perf_counter() - started})
            write(folder / "learning_curve.json", history)
            write(folder / "training_log.json", logs)
            temporary = folder / "last.tmp.pt"
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": epoch, "arm": "segformer_b0", "data_arm": arm, "protocol_sha256": sha(OUT / "protocol.json"), "logs": logs,
                        "history": history, "best_rank": list(best_rank), "best_epoch": best_epoch,
                        "rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state()}, temporary)
            temporary.replace(folder / "last.pt")
            m = choice["metrics"]
            print(arm, "EPOCH", epoch, "fragment P/R", round(m["fragments"]["rates"]["precision"], 4), round(m["fragments"]["source_macro_recall"], 4),
                  "legacy R", round(m["legacy"]["source_macro_recall"], 4), "threshold", choice["threshold"], "best", best_epoch, flush=True)
        assert parent.base.frozen_digest(model) == frozen_norm
        assert not torch.equal(encoder_before, next(v for n, v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad).detach().cpu())
        write(folder / "runtime.json", {"status": "trained", "epochs": EPOCHS, "updates": len(logs), "parameters": sum(v.numel() for v in model.parameters()),
                                       "best_epoch": best_epoch, "checkpoint_sha256": sha(folder / "best.pt"), "session_seconds": time.perf_counter() - session_start,
                                       "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30, "encoder_updated": True,
                                       "frozen_BN_unchanged": True, "style_jobs": sum(r["style_job"] for r in logs), "stop": "fixed_budget_not_convergence"})
        del model, optimizer, scaler, logits, loss, x, y, valid, encoder_before
        gc.collect()
        torch.cuda.empty_cache()
    frozen = {}
    for arm in ARMS:
        folder = OUT / arm
        if arm != "original":
            write(folder / "precision95_selection.json", parent.select(read(folder / "development/records.json"), .95))
        choice, secondary = read(folder / "selection.json"), read(folder / "precision95_selection.json")
        frozen[arm] = {"checkpoint_path": str(checkpoint_path(arm)), "checkpoint_sha256": sha(checkpoint_path(arm)),
                       "selection_sha256": sha(folder / "selection.json"), "threshold": choice["threshold"],
                       "precision95_threshold": secondary["threshold"], "precision95_eligible": secondary["eligible"],
                       "precision95_selection_sha256": sha(folder / "precision95_selection.json"), "baseline_reused": arm == "original"}
    write(OUT / "frozen_selections.json", frozen)
    write(OUT / "status.json", {"status": "trained", "confirmation_opened": False, "product_default_changed": False})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare", "train"))
    args = ap.parse_args()
    prepare() if args.stage == "prepare" else train()
