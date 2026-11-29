"""Four native512 detectors, matched ImageNet starts and mixed scratch budget."""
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
from PIL import Image
from scripts.training import refine_segformer_fragments as data
from scripts.training import compare_segformer_scratch_lines as base
from photo_revival import detector_zoo_models as models

OUT = ROOT / "artifacts/evaluations/detector_zoo_20261023"
SEED, EPOCHS = 2026102303, 20
ARMS = models.ARMS
GROUPS, NEW_GROUPS = data.GROUPS, data.NEW_GROUPS
THRESHOLDS = tuple([round(i / 100, 2) for i in range(1, 100)] + [.995, .999, .9995, .9999])
read, write, sha, rgb, gray = base.read, base.write, base.sha, base.rgb, base.gray
configure = data.configure


def seed_for(key):
    return int.from_bytes(hashlib.sha256(f"{SEED}:{key}".encode()).digest()[:8], "little")


def schedule(epoch, sources):
    rng = np.random.default_rng(seed_for(f"schedule:{epoch}"))
    for source_index in rng.permutation(len(sources)):
        row = sources[int(source_index)]
        control = (int(source_index) + epoch) % 4 == 0
        fragment = not control and seed_for(f'kind:{epoch}:{row["source_id"]}') % 2 == 0
        group = "control" if control else NEW_GROUPS[seed_for(f'group:{epoch}:{row["source_id"]}') % len(NEW_GROUPS)] if fragment else "legacy_lines"
        yield row, {"epoch": epoch, "source_index": int(source_index), "source_id": row["source_id"],
                    "rotate": int(rng.integers(4)), "flip": bool(rng.integers(2)), "control": control,
                    "seed": seed_for(f'train:{epoch}:{row["source_id"]}'), "group": group}


def training_pair(clean, job):
    image = np.rot90(clean, job["rotate"])
    if job["flip"]:
        image = np.fliplr(image)
    image = image.copy()
    if job["control"]:
        return image, np.zeros(image.shape[:2], bool), np.zeros(image.shape[:2], bool)
    if job["group"] == "legacy_lines":
        return base.line_pair(image, job["seed"])
    return data.fragment_pair(image, job["seed"], job["group"])


def curve_counts(score, truth=None, ignore=None, thresholds=THRESHOLDS):
    """Exact >=float32 threshold counts using two sorts instead of103 image scans."""
    ts = np.asarray(thresholds, dtype=np.float32)
    if truth is None:
        ordered = np.sort(score.ravel())
        return {str(t): int(ordered.size - i) for t, i in zip(thresholds, np.searchsorted(ordered, ts, side="left"))}
    positive = np.sort(score[truth & ~ignore])
    negative = np.sort(score[~truth & ~ignore])
    tp = positive.size - np.searchsorted(positive, ts, side="left")
    fp = negative.size - np.searchsorted(negative, ts, side="left")
    return {str(t): {"tp": int(a), "fp": int(b), "fn": int(positive.size - a), "tn": int(negative.size - b)} for t, a, b in zip(thresholds, tp, fp)}


def aggregate(records, threshold):
    key = str(threshold)
    damaged, controls = [r for r in records if not r["control"]], [r for r in records if r["control"]]
    def family(groups):
        rows = [r for r in damaged if r["group"] in groups]
        total = base.summed([r["curve"][key] for r in rows])
        recall = [base.rates(base.summed([r["curve"][key] for r in rows if r["source_id"] == sid]))["recall"] for sid in sorted({r["source_id"] for r in rows})]
        return {"rates": base.rates(total), "counts": total, "source_macro_recall": float(np.mean(recall))}
    old, new = family(base.GROUPS), family(NEW_GROUPS)
    total = base.summed([r["curve"][key] for r in damaged])
    return {"rates": base.rates(total), "counts": total, "legacy": old, "fragments": new,
            "balanced_recall": .5 * (old["source_macro_recall"] + new["source_macro_recall"]),
            "control_area": sum(r["selected"][key] for r in controls) / sum(r["pixels"] for r in controls),
            "group_rates": {g: base.rates(base.summed([r["curve"][key] for r in damaged if r["group"] == g])) for g in GROUPS}}


def select(records, fragment_precision=.90):
    curve = []
    for threshold in THRESHOLDS:
        m = aggregate(records, threshold)
        eligible = m["legacy"]["rates"]["precision"] >= .95 and m["fragments"]["rates"]["precision"] >= fragment_precision and m["rates"]["normal_fpr"] <= .002 and m["control_area"] <= .001
        curve.append({"threshold": threshold, "eligible": eligible, **m})
    valid = [r for r in curve if r["eligible"]]
    winner = max(valid, key=lambda r: (r["balanced_recall"], r["rates"]["f1"], r["threshold"])) if valid else max(curve, key=lambda r: (r["rates"]["f1"], r["threshold"]))
    return {"threshold": winner["threshold"], "eligible": bool(valid), "fragment_precision_floor": fragment_precision, "metrics": winner, "curve": curve}


def rank(choice):
    return (int(choice["eligible"]), choice["metrics"]["balanced_recall"] if choice["eligible"] else choice["metrics"]["rates"]["f1"], choice["metrics"]["rates"]["f1"], choice["threshold"])


def evaluate(model, rows, score_dir=None, thresholds=THRESHOLDS):
    import torch
    model.eval()
    records = []
    with torch.inference_mode():
        for row in rows:
            score = model(models.tensor(rgb(row["files"]["input"]["path"]), "cuda")).sigmoid()[0, 0].cpu().numpy()
            assert score.shape == (512, 512) and np.isfinite(score).all()
            record = {k: row[k] for k in ("id", "source_id", "group", "control")}
            if row["control"]:
                record.update(pixels=int(score.size), selected=curve_counts(score, thresholds=thresholds))
            else:
                record["curve"] = curve_counts(score, gray(row["files"]["truth"]["path"]) > 0, gray(row["files"]["ignore"]["path"]) > 0, thresholds)
            if score_dir:
                score_dir.mkdir(parents=True, exist_ok=True)
                path = score_dir / f'{row["id"]}.npz'
                np.savez_compressed(path, score=score)
                record["score_sha256"] = sha(path)
            records.append(record)
    return records


def loss_value(logits, target, valid, control):
    import torch.nn.functional as F
    logits = logits.float()
    bce = (F.binary_cross_entropy_with_logits(logits, target, pos_weight=logits.new_tensor(3.), reduction="none") * valid).sum() / valid.sum().clamp_min(1)
    probability = logits.sigmoid()
    dice = 1 - (2 * (probability * target * valid).sum() + 1) / ((probability * valid).sum() + (target * valid).sum() + 1)
    return bce if control else bce + .5 * dice


def prepare():
    import torch
    configure()
    assert not (OUT / "protocol.json").exists(), "Preserve frozen protocol"
    parent = data.check()
    assert read(data.OUT / "verification.json")["status"] == "passed"
    OUT.mkdir(parents=True, exist_ok=True)
    sample = parent["evaluation"]["development"][-1]
    image = rgb(sample["files"]["input"]["path"])
    target = gray(sample["files"]["truth"]["path"]) > 0
    ignore = gray(sample["files"]["ignore"]["path"]) > 0
    # Test boundary equality and invisible-support handling independently of a model.
    rng = np.random.default_rng(SEED)
    score = rng.random((512, 512), dtype=np.float32)
    score[:103, 0] = np.asarray(THRESHOLDS, np.float32)
    counted = curve_counts(score, target, ignore)
    assert all(counted[str(t)] == base.counts(score >= t, target, ignore) for t in THRESHOLDS)
    preflight, initializations = {}, {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        folder = OUT / arm
        folder.mkdir(exist_ok=True)
        model = models.training_mode(models.build(arm, pretrained=True)).cuda()
        initial = folder / "initial.pt"
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "arm": arm, "seed": SEED, "source": "ImageNet encoder + random segmentation head; no scratch weights"}, initial)
        initializations[arm] = {"path": str(initial), "sha256": sha(initial)}
        opt = models.optimizer(model)
        scaler = torch.amp.GradScaler("cuda", init_scale=256.)
        x = models.tensor(image, "cuda")
        y = torch.from_numpy(target.astype(np.float32))[None, None].cuda()
        valid = torch.from_numpy((~ignore).astype(np.float32))[None, None].cuda()
        frozen = base.frozen_digest(model)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            assert logits.shape == (1, 1, 512, 512)
            loss = loss_value(logits, y, valid, False)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
            enc_grad = sum(float(v.grad.square().sum()) for n, v in model.named_parameters() if n.startswith("encoder.") and v.grad is not None) ** .5
            assert torch.isfinite(loss) and enc_grad > 0
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            assert scaler.get_scale() >= old_scale
        torch.cuda.synchronize()
        assert base.frozen_digest(model) == frozen
        preflight[arm] = {"parameters": sum(v.numel() for v in model.parameters()), "trainable_parameters": sum(v.numel() for v in model.parameters() if v.requires_grad),
                          "native_input_output": [512, 512], "encoder_gradient_nonzero": enc_grad,
                          "normalization_frozen": True, "seconds_per_training_step_with_startup": (time.perf_counter() - started) / 4,
                          "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30, "updates_discarded": True}
        print("Preflight", arm, preflight[arm], flush=True)
        write(OUT / "preflight.json", {"status": "running", "arms": preflight})
        del model, opt, scaler, logits, loss, x, y, valid
        gc.collect()
        torch.cuda.empty_cache()
    assert all(r["peak_reserved_GiB"] < 6.5 for r in preflight.values())
    write(OUT / "preflight.json", {"status": "passed", "arms": preflight, "histogram_threshold_equality_verified": True})
    for section, rows in parent["evaluation"].items():
        for row in rows:
            assert sha(row["clean_path"]) == row["clean_sha256"]
            for asset in row["files"].values():
                assert sha(asset["path"]) == asset["sha256"]
    p = {"schema": "native512_detector_zoo_v1", "seed": SEED, "epochs": EPOCHS, "arms": list(ARMS),
         "parent_protocol": str(data.OUT / "protocol.json"), "parent_protocol_sha256": sha(data.OUT / "protocol.json"),
         "train": parent["train"], "evaluation": parent["evaluation"], "real_cohort": parent["real_cohort"],
         "initializations": initializations, "model_implementation_sha256": sha(models.__file__), "line_models_sha256": sha(models.lines.__file__),
         "training_script_sha256": sha(__file__), "preflight_sha256": sha(OUT / "preflight.json"),
         "generator_implementations_sha256": {"lines": sha(base.__file__), "fragments": sha(data.__file__)},
         "encoder_weights_sha256": {a: sha(models.WEIGHT_PATHS[a]) for a in ARMS},
         "training": {"native_size": 512, "RGB": True, "batch": 1, "updates_each_arm": EPOCHS * len(parent["train"]),
                      "initialization": "All start from their ImageNet encoder and random scratch head; no historical scratch weights",
                      "data": "Shared source permutation/rotation/reflection/seed; 25% weak reference controls, half positive jobs new fragments",
                      "optimizer": "AdamW wd1e-4; encoder3e-5 head3e-4; cosine multiplier1.0->0.1 across20epochs",
                      "loss": "BCE(pos3)+0.5Dice on damage, BCE only on controls, invisible support ignored",
                      "normalization": "All RGB ImageNet normalization; freeze all BatchNorm affine/stats at batch1; other parameters trainable",
                      "precision": "AMP float16 forward/FP32loss; GradScaler256, clip1; strict FP32 evaluation; both TF32 disabled",
                      "stop": "fixed20epochs; no convergence claim; choose exact best development rank"},
         "selection": {"thresholds": list(THRESHOLDS), "primary_legacy_precision_floor": .95, "primary_fragment_precision_floor": .90,
                       "normal_fpr_budget": .002, "control_area_budget": .001,
                       "objective": "Maximum equal mean of legacy/fragment source-macro recall; then all-type F1 then higher threshold",
                       "fallback": "If no threshold meets all constraints, highest F1 is diagnostic only",
                       "supplementary": "At selected checkpoint, freeze a second threshold requiring both families P>=95% before confirmation"},
         "comparison": "Full method comparison; encoder pretraining recipes/head/normalization types differ, not pure architecture causality",
         "model_adaptations": {"unetpp": "ResNet18 features + nested dense decoder; GroupNorm/GELU, final head only, native RGB detail branch; no deep supervision",
                               "deeplab": "MobileNetV3-Large output_stride16 + compact64channel ASPP rates6/12/18 + low-level decoder and native RGB detail branch",
                               "hrnet": "HRNet W18 small_v2 multiresolution fusion + native RGB detail branch",
                               "segformer": "Same MiT-B0 + native detail architecture as previous comparison, trained afresh"},
         "sources": ["https://arxiv.org/abs/1807.10165", "https://arxiv.org/abs/1802.02611", "https://github.com/HRNet/HRNet-Image-Classification"],
         "limitations": ["Historical571/12/54source split already observed; not fresh blind validation", "Synthetic exact injected labels do not label native damage in reference photos",
                         "Same generators across training/development/confirmation; synthetic score alone does not establish real transfer",
                         "One training seed, equal update budget is not equal compute nor proof all methods converge", "Real7images are qualitative only, no real pixel truth, not used for selection",
                         "Adapters are local adaptations rather than official model reproductions; frozen BatchNorm with batch1 may affect CNN adaptation",
                         "Both method/threshold selection uncertainty and upstream pretrained dataset overlap remain unknown"],
         "product_default_changed": False}
    write(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    shutil.copyfile(__file__, OUT / "training_script_snapshot.py")
    write(OUT / "status.json", {"status": "prepared", "confirmation_opened": False})
    print("Frozen four models,20epochs each; dev156 and confirmation702 inputs.", flush=True)


def check():
    p = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    assert sha(__file__) == p["training_script_sha256"] and sha(models.__file__) == p["model_implementation_sha256"]
    assert sha(models.lines.__file__) == p["line_models_sha256"]
    assert sha(base.__file__) == p["generator_implementations_sha256"]["lines"] and sha(data.__file__) == p["generator_implementations_sha256"]["fragments"]
    assert sha(p["parent_protocol"]) == p["parent_protocol_sha256"]
    for arm in ARMS:
        assert sha(models.WEIGHT_PATHS[arm]) == p["encoder_weights_sha256"][arm]
        assert sha(p["initializations"][arm]["path"]) == p["initializations"][arm]["sha256"]
    return p


def load(arm, path, device="cuda"):
    import torch
    model = models.build(arm, pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    return model.to(device).float().eval()


def train():
    import torch
    import psutil
    configure()
    p = check()
    assert torch.cuda.is_available() and psutil.virtual_memory().available > 5 * 2**30
    images = {}
    for r in p["train"]:
        assert sha(r["clean_path"]) == r["clean_sha256"]
        images[r["source_id"]] = rgb(r["clean_path"])
    for arm in ARMS:
        folder = OUT / arm
        if (folder / "runtime.json").exists():
            assert sha(folder / "best.pt") == read(folder / "runtime.json")["checkpoint_sha256"]
            continue
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        model = models.training_mode(load(arm, p["initializations"][arm]["path"]))
        initial_encoder = next(v for n, v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad).detach().cpu().clone()
        norm_digest = base.frozen_digest(model)
        opt = models.optimizer(model)
        scaler = torch.amp.GradScaler("cuda", init_scale=256.)
        logs, history, first, best_rank, best_epoch = [], [], 1, (-1., -1., -1., -1.), 0
        if (folder / "last.pt").exists():
            saved = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
            assert saved["arm"] == arm and saved["protocol_sha256"] == sha(OUT / "protocol.json")
            model.load_state_dict(saved["state_dict"])
            opt.load_state_dict(saved["optimizer"])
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
            for group, initial_lr in zip(opt.param_groups, (3e-5, 3e-4)):
                group["lr"] = initial_lr * factor
            for index, (row, job) in enumerate(schedule(epoch, p["train"]), 1):
                damaged, truth, ignore = training_pair(images[row["source_id"]], job)
                x = models.tensor(damaged, "cuda")
                y = torch.from_numpy(truth.astype(np.float32))[None, None].cuda()
                valid = torch.from_numpy((~ignore).astype(np.float32))[None, None].cuda()
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                loss = loss_value(logits, y, valid, job["control"])
                assert torch.isfinite(loss)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad], 1., error_if_nonfinite=True)
                scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                assert scaler.get_scale() >= scale, "AMP skipped update"
                losses.append(float(loss.detach()))
                logs.append({**job, "index": index, "loss": losses[-1], "grad_norm": float(norm)})
                if index == 1 or index % 150 == 0:
                    write(OUT / "status.json", {"status": "training", "arm": arm, "epoch": epoch, "index": index, "per_epoch": len(p["train"]), "epochs": EPOCHS, "best_epoch": best_epoch})
                    print(arm, epoch, index, "loss", round(losses[-1], 4), flush=True)
                assert torch.cuda.max_memory_reserved() < 6.5 * 2**30 and psutil.virtual_memory().available > 3 * 2**30
            records = evaluate(model, p["evaluation"]["development"])
            choice = select(records)
            current_rank = rank(choice)
            if current_rank > best_rank:
                best_rank, best_epoch = current_rank, epoch
                stored = evaluate(model, p["evaluation"]["development"], score_dir=folder / "development/scores")
                assert select(stored) == choice
                write(folder / "development/records.json", stored)
                write(folder / "selection.json", {"epoch": epoch, **choice})
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "arm": arm, "epoch": epoch, "protocol_sha256": sha(OUT / "protocol.json")}, folder / "best.pt")
            history.append({"epoch": epoch, "loss": float(np.mean(losses)), "threshold": choice["threshold"], "eligible": choice["eligible"], "metrics": choice["metrics"], "rank": list(current_rank), "best_epoch": best_epoch, "seconds": time.perf_counter() - started})
            write(folder / "learning_curve.json", history)
            write(folder / "training_log.json", logs)
            temporary = folder / "last.tmp.pt"
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "arm": arm, "protocol_sha256": sha(OUT / "protocol.json"), "logs": logs, "history": history, "best_rank": list(best_rank), "best_epoch": best_epoch, "rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state()}, temporary)
            temporary.replace(folder / "last.pt")
            m = choice["metrics"]
            print(arm, "EPOCH", epoch, "new P/R", round(m["fragments"]["rates"]["precision"], 4), round(m["fragments"]["source_macro_recall"], 4), "old R", round(m["legacy"]["source_macro_recall"], 4), "threshold", choice["threshold"], "best", best_epoch, flush=True)
        assert base.frozen_digest(model) == norm_digest
        assert not torch.equal(initial_encoder, next(v for n, v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad).detach().cpu())
        write(folder / "runtime.json", {"status": "trained", "epochs": EPOCHS, "updates": len(logs), "parameters": sum(v.numel() for v in model.parameters()), "best_epoch": best_epoch,
                                       "checkpoint_sha256": sha(folder / "best.pt"), "session_seconds": time.perf_counter() - session_start, "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
                                       "encoder_updated": True, "frozen_BN_unchanged": True, "stop": "fixed_budget_not_convergence"})
        del model, opt, scaler, logits, loss, x, y, valid, initial_encoder
        gc.collect()
        torch.cuda.empty_cache()
    frozen = {}
    for arm in ARMS:
        records = read(OUT / arm / "development/records.json")
        precision95 = select(records, .95)
        write(OUT / arm / "precision95_selection.json", precision95)
        choice = read(OUT / arm / "selection.json")
        frozen[arm] = {"checkpoint_sha256": sha(OUT / arm / "best.pt"), "selection_sha256": sha(OUT / arm / "selection.json"), "threshold": choice["threshold"],
                       "precision95_selection_sha256": sha(OUT / arm / "precision95_selection.json"), "precision95_threshold": precision95["threshold"], "precision95_eligible": precision95["eligible"]}
    write(OUT / "frozen_selections.json", frozen)
    write(OUT / "status.json", {"status": "trained", "confirmation_opened": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    {"prepare": prepare, "train": train}[parser.parse_args().action]()
