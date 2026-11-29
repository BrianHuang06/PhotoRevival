"""Matched continuation of the fixed SegFormer on native512 scratch fragments.

Only the injected scratch distribution differs between continuation arms.
Historical 12/54 source split is preserved; no real labels or test tuning.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import inspect
import math
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.training import compare_segformer_scratch_lines as base
from photo_revival import line_method_models as models

OUT = ROOT / "artifacts/evaluations/segformer_fragment_refinement_20261023"
PARENT = base.OUT
SEED, EPOCHS = 2026102302, 8
ARMS = ("continued_lines", "mixed_fragments")
ALL_ARMS = ("frozen_v1",) + ARMS
NEW_GROUPS = tuple(f"{kind}_{polarity}" for kind in ("short", "broken", "faint") for polarity in ("bright", "dark"))
GROUPS = base.GROUPS + NEW_GROUPS
THRESHOLDS = base.THRESHOLDS
read, write, sha, rgb, gray = base.read, base.write, base.sha, base.rgb, base.gray


def seed_for(key):
    return int.from_bytes(hashlib.sha256(f"{SEED}:{key}".encode()).digest()[:8], "little")


def fragment_pair(clean, seed, group):
    """Short jagged, interrupted, or faint lines with locally varying opacity.

    Draw opacity fields, never resize source pixels. Blur has finite support;
    visible truth is computed after compositing and rounding, including overlaps.
    """
    rng = np.random.default_rng(seed)
    kind, polarity = group.split("_")
    h, w = clean.shape[:2]
    alpha_im = Image.new("L", (w, h))
    draw = ImageDraw.Draw(alpha_im)
    if kind == "short":
        count, lengths, opacity = int(rng.integers(18, 43)), (7, 65), (.25, .95)
    elif kind == "broken":
        count, lengths, opacity = int(rng.integers(9, 20)), (45, 240), (.18, .90)
    elif kind == "faint":
        count, lengths, opacity = int(rng.integers(18, 39)), (8, 115), (.045, .23)
    else:
        raise ValueError(kind)
    common_angle = rng.uniform(0, np.pi)
    for _ in range(count):
        center = rng.uniform(.03, .97, 2) * [w, h]
        angle = common_angle + rng.normal(0, .17) if rng.random() < .35 else rng.uniform(0, np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        cross = np.array([-direction[1], direction[0]])
        length = rng.uniform(*lengths)
        n = max(3, int(length / 4))
        t = np.linspace(-.5, .5, n)
        drift = np.cumsum(rng.normal(0, .45, n))
        drift -= drift.mean()
        points = center + t[:, None] * length * direction + drift[:, None] * cross
        width = int(rng.choice([1, 1, 1, 2, 2, 3] if kind == "broken" else [1, 1, 1, 2]))
        strength = rng.uniform(*opacity)
        for j in range(n - 1):
            if kind == "broken" and rng.random() < .38:
                continue
            local = strength * rng.uniform(.55, 1.)
            draw.line([tuple(points[j]), tuple(points[j + 1])], fill=max(1, round(local * 255)), width=width)
    alpha = np.asarray(alpha_im).astype(np.float32) / 255
    # Finite 3x3 feathering plus grain avoid uniform, perfectly sharp strokes.
    if rng.random() < .6:
        alpha = .65 * alpha + .35 * cv2.GaussianBlur(alpha, (3, 3), .55)
    alpha *= rng.uniform(.65, 1., (h, w)).astype(np.float32)
    target = float(rng.uniform(220, 256) if polarity == "bright" else rng.uniform(0, 36))
    damaged = np.rint(clean.astype(np.float32) * (1 - alpha[..., None]) + target * alpha[..., None]).clip(0, 255).astype(np.uint8)
    difference = np.max(np.abs(damaged.astype(np.int16) - clean.astype(np.int16)), axis=2)
    support = alpha > 0
    truth, ignore = support & (difference >= 3), support & (difference < 3)
    assert np.array_equal(damaged[~support], clean[~support]) and truth.any()
    return damaged, truth, ignore


def configure():
    import torch
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def prepare():
    import torch
    configure()
    assert not (OUT / "protocol.json").exists(), "Preserve frozen experiment"
    parent = base.check()
    start = PARENT / "segformer_b0/best.pt"
    assert sha(start) == read(PARENT / "frozen_selections.json")["segformer_b0"]["checkpoint_sha256"]
    evaluation = {}
    for section in ("development", "confirmation"):
        # Reuse exact previous six groups and controls; add six fixed challenges.
        rows = [dict(r) for r in parent["evaluation"][section]]
        sources = {r["source_id"]: r for r in rows if r["control"]}
        for source in sources.values():
            clean = rgb(source["clean_path"])
            for group in NEW_GROUPS:
                sid = f'{source["source_id"]}_{group}'
                seed = seed_for(f"eval:{section}:{sid}")
                damaged, truth, ignore = fragment_pair(clean, seed, group)
                folder = OUT / "inputs" / section / sid
                folder.mkdir(parents=True, exist_ok=True)
                files = {}
                for name, arr in (("input", damaged), ("truth", truth.astype(np.uint8) * 255), ("ignore", ignore.astype(np.uint8) * 255)):
                    path = folder / f"{name}.png"
                    Image.fromarray(arr).save(path)
                    files[name] = {"path": str(path), "sha256": sha(path)}
                rows.append({k: source[k] for k in ("source_id", "content_group", "clean_path", "clean_sha256")}
                            | {"id": sid, "group": group, "seed": seed, "control": False, "files": files})
        evaluation[section] = rows
        print("Prepared", section, len(sources), "sources", len(rows), "inputs", flush=True)
    for key in ("source_id", "content_group", "clean_sha256"):
        values = [{r[key] for r in rows} for rows in (parent["train"], evaluation["development"], evaluation["confirmation"])]
        assert not values[0] & values[1] and not values[0] & values[2] and not values[1] & values[2]
    model = models.build("segformer_b0", pretrained=False)
    model.load_state_dict(torch.load(start, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    parameters = sum(v.numel() for v in model.parameters())
    assert parameters == 3449569
    assert torch.cuda.is_available()
    model = model.cuda().train()
    sample = evaluation["development"][-1]
    sample_x = models.tensor(rgb(sample["files"]["input"]["path"]), "cuda")
    target = torch.from_numpy((gray(sample["files"]["truth"]["path"]) > 0).astype(np.float32))[None, None].cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(sample_x)
    assert logits.shape == (1, 1, 512, 512)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), target)
    (loss * 256.).backward()
    assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
    write(OUT / "preflight.json", {"status": "passed", "parameters": parameters,
                                  "native512_forward_backward": True, "scaled_gradients_finite": True,
                                  "preflight_update_used_for_training": False})
    del model, logits, loss, sample_x, target
    gc.collect()
    torch.cuda.empty_cache()
    protocol = {
        "schema": "segformer_fragment_refinement_v1", "seed": SEED, "epochs": EPOCHS,
        "parent_protocol": str(PARENT / "protocol.json"), "parent_protocol_sha256": sha(PARENT / "protocol.json"),
        "initial_checkpoint": str(start), "initial_checkpoint_sha256": sha(start),
        "model_implementation_sha256": sha(models.__file__), "parameters_each_arm": parameters,
        "training_script_sha256": sha(__file__), "generator_sha256": hashlib.sha256(inspect.getsource(fragment_pair).encode()).hexdigest(),
        "train": parent["train"], "evaluation": evaluation,
        "arms": {"frozen_v1": "No parameter updates; threshold reselected on this development cohort",
                 "continued_lines": "Continue old line generator for same fixed update budget",
                 "mixed_fragments": "Same controls, order, augmentation and optimization; half positive jobs replace old lines with short/broken/faint lines"},
        "training": {"batch": 1, "native_resolution": 512, "updates_per_arm": len(parent["train"]) * EPOCHS,
                     "controls": "Same once-in-four source schedule in both arms; reference may contain native damage",
                     "loss": "BCE pos_weight3 + 0.5 Dice on damage, BCE only on controls, ignore invisible support",
                     "optimizer": "Reset AdamW wd1e-4; encoder1e-5 head1e-4; cosine from1.0 to0.1 over8 epochs",
                     "precision": "AMP FP16 forward/FP32 loss; GradScaler256, clip1; strict FP32 development, both TF32 switches off",
                     "selection": "Exact best development rank; fixed8epochs, no claim of convergence",
                     "no_real_supervision": True},
        "selection": {"thresholds": list(THRESHOLDS), "precision_floor": .95,
                      "normal_fp_budget": .002, "control_area_budget": .001,
                      "objective": "Equal mean of old-line and new-fragment source-macro recall at eligible threshold; tie F1 then higher threshold",
                      "fallback": "Best F1 diagnostic only if no eligible threshold"},
        "confirmation_gate": {"fragment_source_recall_gain_over_continuation": .03,
                              "legacy_recall_drop_limit": .01, "precision_floor": .95,
                              "normal_fp_budget": .002, "control_area_budget": .001,
                              "whole_and_normal_Telea_MSE_no_worse_than_continuation": True},
        "real_cohort": read(PARENT / "real_review_protocol.json")["cohort"],
        "real_review": "Same7historical images, frozen synthetic choices, native512/stride384; no real pixel truth; qualitative only",
        "limits": ["Historical source backgrounds already inspected; not a new blind test",
                   "Exact labels describe injected changes, not preexisting native damage",
                   "New challenge uses the training generator with independent seeds/backgrounds; not independent real validation",
                   "Single training seed and fixed8epoch budget; all methods retain detect->mask->Telea radius3",
                   "Synthetic gate only selects research candidates; production default unchanged"]}
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    shutil.copyfile(__file__, OUT / "training_script_snapshot.py")
    audit()
    write(OUT / "status.json", {"status": "prepared", "confirmation_scores_opened": False})


def check():
    p = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    assert sha(__file__) == p["training_script_sha256"]
    assert sha(models.__file__) == p["model_implementation_sha256"]
    assert sha(p["initial_checkpoint"]) == p["initial_checkpoint_sha256"]
    assert sha(p["parent_protocol"]) == p["parent_protocol_sha256"]
    return p


def audit():
    p = check()
    n, ignored = 0, 0
    for section, rows in p["evaluation"].items():
        for row in rows:
            assert sha(row["clean_path"]) == row["clean_sha256"]
            for asset in row["files"].values():
                assert sha(asset["path"]) == asset["sha256"]
            if row["control"]:
                continue
            clean, damaged = rgb(row["clean_path"]), rgb(row["files"]["input"]["path"])
            truth, ignore = gray(row["files"]["truth"]["path"]) > 0, gray(row["files"]["ignore"]["path"]) > 0
            diff = np.max(np.abs(clean.astype(np.int16) - damaged.astype(np.int16)), axis=2)
            assert np.array_equal(truth, diff >= 3) and not np.any(truth & ignore)
            assert not np.any(diff[~truth & ~ignore])
            if row["group"] in NEW_GROUPS:
                replay = fragment_pair(clean, row["seed"], row["group"])
                assert all(np.array_equal(a, b) for a, b in zip(replay, (damaged, truth, ignore)))
            n += 1
            ignored += int(ignore.sum())
    write(OUT / "data_audit.json", {"status": "passed", "exact_pairs": n, "ignored_pixels": ignored,
                                   "native_resolution": True, "source_separation": True})
    examples = [r for r in p["evaluation"]["development"] if r["group"] in NEW_GROUPS][:6]
    board = Image.new("RGB", (1024, 6 * 540), (18, 27, 35))
    draw, font = ImageDraw.Draw(board), ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    for i, row in enumerate(examples):
        im = rgb(row["files"]["input"]["path"])
        mask = gray(row["files"]["truth"]["path"]) > 0
        marked = im.copy()
        marked[mask] = (.4 * marked[mask] + .6 * np.array([35, 255, 100])).astype(np.uint8)
        draw.text((6, i * 540 + 3), row["group"], font=font, fill="white")
        board.paste(Image.fromarray(im), (0, i * 540 + 28))
        board.paste(Image.fromarray(marked), (512, i * 540 + 28))
    board.save(OUT / "development_fragment_examples.png")
    print("Audited", n, "exact injected masks", flush=True)


def aggregate(records, threshold):
    key = str(threshold)
    damaged, controls = [r for r in records if not r["control"]], [r for r in records if r["control"]]
    def macro(items):
        return float(np.mean([base.rates(base.summed([r["curve"][key] for r in items if r["source_id"] == sid]))["recall"] for sid in sorted({r["source_id"] for r in items})]))
    total = base.summed([r["curve"][key] for r in damaged])
    legacy = macro([r for r in damaged if r["group"] in base.GROUPS])
    fragment = macro([r for r in damaged if r["group"] in NEW_GROUPS])
    return {"rates": base.rates(total), "counts": total, "legacy_source_recall": legacy,
            "fragment_source_recall": fragment, "balanced_recall": (legacy + fragment) / 2,
            "source_macro_recall": macro(damaged),
            "group_rates": {g: base.rates(base.summed([r["curve"][key] for r in damaged if r["group"] == g])) for g in GROUPS},
            "control_area": sum(r["selected"][key] for r in controls) / sum(r["pixels"] for r in controls)}


def select(records):
    curve = []
    for threshold in THRESHOLDS:
        m = aggregate(records, threshold)
        eligible = m["rates"]["precision"] >= .95 and m["rates"]["normal_fpr"] <= .002 and m["control_area"] <= .001
        curve.append({"threshold": threshold, "eligible": eligible, **m})
    valid = [r for r in curve if r["eligible"]]
    winner = max(valid, key=lambda r: (r["balanced_recall"], r["rates"]["f1"], r["threshold"])) if valid else max(curve, key=lambda r: (r["rates"]["f1"], r["threshold"]))
    return {"threshold": winner["threshold"], "eligible": bool(valid), "metrics": winner, "curve": curve}


def load_checkpoint(path, device="cuda"):
    import torch
    model = models.build("segformer_b0", pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    return model.to(device).float().eval()


def schedule(epoch, sources):
    rng = np.random.default_rng(seed_for(f"schedule:{epoch}"))
    for source_index in rng.permutation(len(sources)):
        row = sources[int(source_index)]
        yield row, {"epoch": epoch, "source_index": int(source_index), "source_id": row["source_id"],
                    "rotate": int(rng.integers(4)), "flip": bool(rng.integers(2)),
                    "control": (int(source_index) + epoch) % 4 == 0,
                    "seed": seed_for(f'train:{epoch}:{row["source_id"]}')}


def train():
    import torch
    import psutil
    from torch.nn import functional as F
    configure()
    p = check()
    assert torch.cuda.is_available() and psutil.virtual_memory().available > 5 * 2**30
    train_images = {}
    for row in p["train"]:
        assert sha(row["clean_path"]) == row["clean_sha256"]
        train_images[row["source_id"]] = rgb(row["clean_path"])
    baseline_folder = OUT / "frozen_v1"
    baseline_folder.mkdir(exist_ok=True)
    if not (baseline_folder / "selection.json").exists():
        shutil.copyfile(p["initial_checkpoint"], baseline_folder / "best.pt")
        model = load_checkpoint(p["initial_checkpoint"])
        records = base.evaluate(model, p["evaluation"]["development"], score_dir=baseline_folder / "development/scores")
        write(baseline_folder / "development/records.json", records)
        write(baseline_folder / "selection.json", {"epoch": 0, **select(records)})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    for arm in ARMS:
        folder = OUT / arm
        folder.mkdir(exist_ok=True)
        if (folder / "runtime.json").exists():
            continue
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        model = load_checkpoint(p["initial_checkpoint"])
        model.requires_grad_(True)
        encoder = [v for name, v in model.named_parameters() if name.startswith("encoder.")]
        head = [v for name, v in model.named_parameters() if not name.startswith("encoder.")]
        opt = torch.optim.AdamW([{"params": encoder, "lr": 1e-5}, {"params": head, "lr": 1e-4}], weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", init_scale=256.)
        history, logs, first_epoch, best_rank = [], [], 1, (-1., -1., -1.)
        best_epoch = 0
        if (folder / "last.pt").exists():
            saved = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
            assert saved["protocol_sha256"] == sha(OUT / "protocol.json") and saved["experiment_arm"] == arm
            model.load_state_dict(saved["state_dict"])
            opt.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            history, logs, first_epoch = saved["history"], saved["logs"], saved["epoch"] + 1
            best_rank, best_epoch = tuple(saved["best_rank"]), saved["best_epoch"]
            torch.set_rng_state(saved["rng_state"])
            torch.cuda.set_rng_state(saved["cuda_rng_state"])
            print("Resumed", arm, first_epoch, flush=True)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for epoch in range(first_epoch, EPOCHS + 1):
            model.train()
            epoch_started, losses = time.perf_counter(), []
            factor = .1 + .9 * (1 + math.cos(math.pi * (epoch - 1) / (EPOCHS - 1))) / 2
            for group, initial in zip(opt.param_groups, (1e-5, 1e-4)):
                group["lr"] = initial * factor
            for index, (row, job) in enumerate(schedule(epoch, p["train"]), 1):
                clean = np.rot90(train_images[row["source_id"]], job["rotate"])
                if job["flip"]:
                    clean = np.fliplr(clean)
                clean = clean.copy()
                group_name = "control"
                if job["control"]:
                    damaged, truth, ignore = clean, np.zeros((512, 512), bool), np.zeros((512, 512), bool)
                elif arm == "mixed_fragments" and seed_for(f'kind:{epoch}:{row["source_id"]}') % 2 == 0:
                    group_name = NEW_GROUPS[seed_for(f'group:{epoch}:{row["source_id"]}') % len(NEW_GROUPS)]
                    damaged, truth, ignore = fragment_pair(clean, job["seed"], group_name)
                else:
                    group_name = "legacy_lines"
                    damaged, truth, ignore = base.line_pair(clean, job["seed"])
                x = models.tensor(damaged, "cuda")
                y = torch.from_numpy(truth.astype(np.float32))[None, None].cuda()
                valid = torch.from_numpy((~ignore).astype(np.float32))[None, None].cuda()
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                logits = logits.float()
                bce = (F.binary_cross_entropy_with_logits(logits, y, pos_weight=logits.new_tensor(3.), reduction="none") * valid).sum() / valid.sum().clamp_min(1)
                probability = logits.sigmoid()
                dice = 1 - (2 * (probability * y * valid).sum() + 1) / ((probability * valid).sum() + (y * valid).sum() + 1)
                loss = bce if job["control"] else bce + .5 * dice
                assert torch.isfinite(loss)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                assert scaler.get_scale() >= scale, "Skipped optimizer update"
                value = float(loss.detach())
                losses.append(value)
                logs.append({**job, "index": index, "group": group_name, "loss": value, "grad_norm": float(norm)})
                if index == 1 or index % 150 == 0:
                    write(OUT / "status.json", {"status": "training", "arm": arm, "epoch": epoch, "index": index, "per_epoch": len(p["train"]), "best_epoch": best_epoch})
                    print(arm, "epoch", epoch, "step", index, "loss", round(value, 4), flush=True)
                assert torch.cuda.max_memory_reserved() < 6.5 * 2**30 and psutil.virtual_memory().available > 3 * 2**30
            records = base.evaluate(model, p["evaluation"]["development"])
            choice = select(records)
            rank = (choice["metrics"]["balanced_recall"] if choice["eligible"] else -1., choice["metrics"]["rates"]["f1"], choice["threshold"])
            if rank > best_rank:
                best_rank, best_epoch = rank, epoch
                records = base.evaluate(model, p["evaluation"]["development"], score_dir=folder / "development/scores")
                assert select(records) == choice
                write(folder / "development/records.json", records)
                write(folder / "selection.json", {"epoch": epoch, **choice})
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "arm": "segformer_b0", "experiment_arm": arm, "epoch": epoch, "protocol_sha256": sha(OUT / "protocol.json")}, folder / "best.pt")
            history.append({"epoch": epoch, "loss": float(np.mean(losses)), "threshold": choice["threshold"], "eligible": choice["eligible"], "metrics": choice["metrics"], "best_epoch": best_epoch, "seconds": time.perf_counter() - epoch_started, "rank": list(rank)})
            write(folder / "learning_curve.json", history)
            write(folder / "training_log.json", logs)
            temporary = folder / "last.tmp.pt"
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "experiment_arm": arm, "protocol_sha256": sha(OUT / "protocol.json"), "best_rank": list(best_rank), "best_epoch": best_epoch, "history": history, "logs": logs, "rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state()}, temporary)
            temporary.replace(folder / "last.pt")
            print(arm, "EPOCH", epoch, "threshold", choice["threshold"], "balanced recall", round(choice["metrics"]["balanced_recall"], 4), "P", round(choice["metrics"]["rates"]["precision"], 4), "best", best_epoch, flush=True)
        write(folder / "runtime.json", {"status": "trained", "epochs": EPOCHS, "updates": len(logs), "best_epoch": best_epoch, "parameters": sum(v.numel() for v in model.parameters()), "checkpoint_sha256": sha(folder / "best.pt"), "session_seconds": time.perf_counter() - started, "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30, "stop": "fixed_budget_not_convergence"})
        del model, opt, scaler, encoder, head
        gc.collect()
        torch.cuda.empty_cache()
    frozen = {arm: {"checkpoint_sha256": sha(OUT / arm / "best.pt"), "selection_sha256": sha(OUT / arm / "selection.json"), "threshold": read(OUT / arm / "selection.json")["threshold"]} for arm in ALL_ARMS}
    write(OUT / "frozen_selections.json", frozen)
    write(OUT / "status.json", {"status": "trained", "confirmation_scores_opened": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "audit"))
    {"prepare": prepare, "train": train, "audit": audit}[parser.parse_args().action]()
