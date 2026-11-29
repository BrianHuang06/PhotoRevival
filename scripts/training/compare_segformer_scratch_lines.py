"""Source-separated native512 RGB U-Net / SegFormer synthetic-line comparison.

prepare -> train -> confirm -> report -> verify. Development curves control
training and thresholds; confirmation is opened only after both selections freeze.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import html
import inspect
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from photo_revival import line_method_models as models
from photo_revival.learned_scratch_detection import CHECKPOINT as UNET_WEIGHTS

OUT = ROOT / "artifacts/evaluations/segformer_line_comparison_20261023"
PARENT = ROOT / "artifacts/evaluations/native512_finetune_20261019/protocol.json"
SEED = 20261023
GROUPS = ("thin_bright", "thin_dark", "thick_bright", "thick_dark", "weak_bright", "weak_dark")
THRESHOLDS = tuple([round(i / 100, 2) for i in range(2, 100, 2)] + [.99, .995, .999])
MIN_EPOCHS, MAX_EPOCHS, PATIENCE = 6, 20, 4
FP_BUDGET, CONTROL_BUDGET = .002, .001


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(path):
    return models.sha(path)


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).copy()


def gray(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L")).copy()


def seed_for(text):
    return int.from_bytes(hashlib.sha256(f"{SEED}:{text}".encode()).digest()[:8], "little")


def line_pair(clean, seed, group=None):
    """Exact visible RGB stroke support; no resizing or changes outside support."""
    rng = np.random.default_rng(seed)
    h, w, channels = clean.shape
    assert channels == 3
    damaged = clean.astype(np.float32).copy()
    support = np.zeros((h, w), bool)
    count = 3 if group else int(rng.integers(3, 9))
    for index in range(count):
        if group:
            width_class, polarity = group.split("_")
            bright = polarity == "bright"
            widths = [4, 6] if width_class == "thick" else [1, 2]
            opacity = rng.uniform(.08, .35) if width_class == "weak" else rng.uniform(.55, .95)
        else:
            bright = bool(index % 2)
            widths = [1, 2, 3, 4, 6]
            opacity = rng.uniform(.08, .35) if rng.random() < .35 else rng.uniform(.35, .95)
        center = rng.uniform(.15, .85, 2) * [w, h]
        angle = rng.uniform(0, np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        cross = np.array([-direction[1], direction[0]])
        length = rng.uniform(.55, .95) * min(h, w) if group else rng.uniform(.15, .95) * min(h, w)
        bend = 0 if index % 3 == 0 else rng.uniform(-.1, .1) * min(h, w)
        points = [tuple(center + t * length * direction + bend * np.sin((t + .5) * np.pi) * cross)
                  for t in np.linspace(-.5, .5, 41)]
        layer = Image.new("L", (w, h))
        ImageDraw.Draw(layer).line(points, fill=255, width=int(rng.choice(widths)), joint="curve")
        selected = np.asarray(layer) > 0
        support |= selected
        alpha = selected.astype(np.float32) * opacity
        color = int(rng.integers(220, 251) if bright else rng.integers(5, 36))
        damaged = damaged * (1 - alpha[:, :, None]) + color * alpha[:, :, None]
    damaged = np.rint(damaged).clip(0, 255).astype(np.uint8)
    visible = np.max(np.abs(damaged.astype(np.int16) - clean.astype(np.int16)), axis=2) >= 3
    truth, ignore = support & visible, support & ~visible
    assert np.array_equal(damaged[~support], clean[~support])
    return damaged, truth, ignore


def source_rows(rows):
    chosen = {}
    for row in rows:
        chosen.setdefault(row["source_id"], row)
    result = []
    for sid, row in sorted(chosen.items()):
        path = ROOT / row["clean_path"]
        assert rgb(path).shape == (512, 512, 3)
        result.append({"source_id": sid, "content_group": row["content_group"],
                       "clean_path": str(path), "clean_sha256": sha(path)})
    return result


def prepare():
    assert not (OUT / "protocol.json").exists(), "Preserve frozen protocol"
    preflight = read(OUT / "preparation/preflight.json")
    assert preflight["status"] == "passed" and preflight["implementation_sha256"] == sha(models.__file__)
    parent = read(PARENT)
    train, dev, confirmation = (source_rows(parent[k]) for k in ("train", "dev", "confirmation"))
    assert (len(train), len(dev), len(confirmation)) == (571, 12, 54)
    for key in ("source_id", "content_group", "clean_sha256"):
        sets = [{r[key] for r in rows} for rows in (train, dev, confirmation)]
        assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2], key
    evaluation = {}
    for section, sources in (("development", dev), ("confirmation", confirmation)):
        cases = []
        for row in sources:
            clean = rgb(row["clean_path"])
            for group in GROUPS:
                sid = f'{row["source_id"]}_{group}'
                seed = seed_for(f"evaluation:{section}:{sid}")
                damaged, truth, ignore = line_pair(clean, seed, group)
                directory = OUT / "inputs" / section / sid
                directory.mkdir(parents=True, exist_ok=True)
                files = {}
                for name, array in (("input", damaged), ("truth", truth.astype(np.uint8) * 255),
                                    ("ignore", ignore.astype(np.uint8) * 255)):
                    path = directory / f"{name}.png"
                    Image.fromarray(array).save(path)
                    files[name] = {"path": str(path), "sha256": sha(path)}
                cases.append({**row, "id": sid, "group": group, "seed": seed, "control": False, "files": files})
            cases.append({**row, "id": f'{row["source_id"]}_control', "group": "control", "control": True,
                          "files": {"input": {"path": row["clean_path"], "sha256": row["clean_sha256"]}}})
        evaluation[section] = cases
        print("Frozen", section, len(sources), "sources", len(cases), "images", flush=True)
    protocol = {"schema": "segformer_native512_synthetic_lines_v1", "seed": SEED,
                "train": train, "evaluation": evaluation,
                "parent_protocol_sha256": sha(PARENT), "model_implementation_sha256": sha(models.__file__),
                "line_generator_sha256": hashlib.sha256(inspect.getsource(line_pair).encode()).hexdigest(),
                "preflight_sha256": sha(OUT / "preparation/preflight.json"),
                "unet_weights_sha256": sha(UNET_WEIGHTS),
                "segformer_weights_sha256": sha(models.WEIGHTS / "pytorch_model.bin"),
                "segformer_provenance_sha256": sha(models.WEIGHTS / "provenance.json"),
                "training": {"arms": list(models.ARMS), "native_size": 512, "batch_size": 1,
                             "steps_per_epoch": len(train), "minimum_epochs": MIN_EPOCHS,
                             "maximum_epochs": MAX_EPOCHS, "patience_epochs": PATIENCE,
                             "minimum_score_gain": .002, "precision": "CUDA AMP float16; FP32 loss and weights",
                             "controls": "Each source is an unmodified control once in four epochs; remaining jobs receive new exact strokes",
                             "schedule": "Deterministic per-epoch source permutation, rotation, reflection and synthesis seed shared by arms",
                             "positive_loss": "BCE(pos_weight=3) + 0.5 soft Dice; ignore invisible injected support",
                             "negative_loss": "BCE against zero on weak source controls",
                             "normalization": "Same RGB pixels; U-Net [-1,1] with luminance-expanded first convolution; SegFormer ImageNet normalization",
                             "optimizer": "AdamW weight_decay=1e-4; U-Net 3e-5; MiT encoder 3e-5, new detail decoder 3e-4",
                             "learning_rate": "ReduceLROnPlateau(mode=max,factor=0.5,patience=2,threshold=0.002,threshold_mode=abs)",
                             "normalization_state": "Freeze U-Net BatchNorm affine/statistics; train all other parameters; SegFormer LayerNorm trainable",
                             "stop": "After minimum epochs, stop after four epochs without >=0.002 development recall gain; select best eligible checkpoint, not final epoch",
                             "convergence_limit": "At maximum epoch with recent progress, report budget exhausted, not convergence"},
                "thresholds": list(THRESHOLDS),
                "selection": {"normal_pixel_fp_budget": FP_BUDGET, "reference_control_area_budget": CONTROL_BUDGET,
                              "objective": "Maximum source-macro recall among thresholds satisfying both pooled area budgets; then pooled F1 then higher threshold",
                              "fallback": "If none meets budget, highest pooled F1 is diagnostic only",
                              "confirmation_gate": "SegFormer passes both fixed area budgets, source-macro recall >= U-Net + 0.05, pooled F1 >= U-Net, each group recall >= U-Net - 0.02, full/normal Telea MSE <= U-Net; both select on development only"},
                "limitations": ["Historical development/confirmation backgrounds have been viewed before; this is not a fresh blind real-photo test",
                                "The injected visible RGB support is exact; source controls and pixels outside injected support can contain native damage",
                                "Model-specific pretraining and normalization differ; this is a method comparison, not a pure architecture-only causal ablation",
                                "A win on simulated lines cannot establish real-photo repair quality",
                                "Original pretrained dataset overlap is unknown"]}
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    (OUT / "experiment_script_snapshot.py").write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    write(OUT / "status.json", {"status": "prepared"})


def check(section=None):
    p = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    assert sha(models.__file__) == p["model_implementation_sha256"]
    assert hashlib.sha256(inspect.getsource(line_pair).encode()).hexdigest() == p["line_generator_sha256"]
    assert sha(UNET_WEIGHTS) == p["unet_weights_sha256"]
    assert sha(models.WEIGHTS / "pytorch_model.bin") == p["segformer_weights_sha256"]
    assert sha(models.WEIGHTS / "provenance.json") == p["segformer_provenance_sha256"]
    if section:
        for row in p["evaluation"][section]:
            assert sha(row["clean_path"]) == row["clean_sha256"]
            for asset in row["files"].values():
                assert sha(asset["path"]) == asset["sha256"]
    return p


def counts(pred, truth, ignore):
    valid = ~ignore
    return {"tp": int((pred & truth & valid).sum()), "fp": int((pred & ~truth & valid).sum()),
            "fn": int((~pred & truth & valid).sum()), "tn": int((~pred & ~truth & valid).sum())}


def summed(rows):
    return {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn")}


def rates(c):
    tp, fp, fn, tn = (c[k] for k in ("tp", "fp", "fn", "tn"))
    return {"precision": tp / (tp + fp) if tp + fp else 0., "recall": tp / (tp + fn) if tp + fn else 0.,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
            "normal_fpr": fp / (fp + tn) if fp + tn else 0.}


def aggregate(cases, threshold):
    key = str(threshold)
    damaged, controls = [r for r in cases if not r["control"]], [r for r in cases if r["control"]]
    total = summed([r["curve"][key] for r in damaged])
    source_values = []
    for sid in sorted({r["source_id"] for r in damaged}):
        source_values.append(rates(summed([r["curve"][key] for r in damaged if r["source_id"] == sid])))
    by_group = {g: rates(summed([r["curve"][key] for r in damaged if r["group"] == g])) for g in GROUPS}
    control = sum(r["selected"][key] for r in controls) / sum(r["pixels"] for r in controls)
    return {"counts": total, "rates": rates(total), "source_macro_recall": float(np.mean([r["recall"] for r in source_values])),
            "source_macro_f1": float(np.mean([r["f1"] for r in source_values])),
            "group_rates": by_group, "control_area": control}


def select(cases):
    curve = []
    for threshold in THRESHOLDS:
        item = aggregate(cases, threshold)
        eligible = item["rates"]["normal_fpr"] <= FP_BUDGET and item["control_area"] <= CONTROL_BUDGET
        curve.append({"threshold": threshold, "eligible": eligible, **item})
    valid = [r for r in curve if r["eligible"]]
    winner = max(valid, key=lambda x: (x["source_macro_recall"], x["rates"]["f1"], x["threshold"])) if valid else max(curve, key=lambda x: x["rates"]["f1"])
    return {"threshold": winner["threshold"], "eligible": bool(valid),
            "objective_score": winner["source_macro_recall"] if valid else -1.,
            "metrics": winner, "curve": curve}


def evaluate(model, rows, device="cuda", score_dir=None):
    import torch
    model.eval()
    records = []
    with torch.inference_mode():
        for row in rows:
            x = models.tensor(rgb(row["files"]["input"]["path"]), device)
            # Float32 evaluation avoids threshold decisions on half precision.
            score = model(x).float().sigmoid()[0, 0].cpu().numpy()
            assert score.shape == (512, 512) and np.isfinite(score).all()
            record = {"id": row["id"], "source_id": row["source_id"], "group": row["group"], "control": row["control"]}
            if row["control"]:
                record.update(pixels=int(score.size), selected={str(t): int((score >= t).sum()) for t in THRESHOLDS})
            else:
                truth, ignore = gray(row["files"]["truth"]["path"]) > 0, gray(row["files"]["ignore"]["path"]) > 0
                record["curve"] = {str(t): counts(score >= t, truth, ignore) for t in THRESHOLDS}
            if score_dir:
                score_dir.mkdir(parents=True, exist_ok=True)
                path = score_dir / f'{row["id"]}.npz'
                np.savez_compressed(path, score=score)
                record["score_sha256"] = sha(path)
            records.append(record)
    return records


def frozen_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if "running_" in name or "num_batches_tracked" in name:
            digest.update(name.encode())
            digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def train():
    import psutil
    import torch
    from torch.nn import functional as F
    p = check("development")
    assert torch.cuda.is_available() and psutil.virtual_memory().available > 5 * 2**30
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    for row in p["train"]:
        assert sha(row["clean_path"]) == row["clean_sha256"]
    train_images = {r["source_id"]: rgb(r["clean_path"]) for r in p["train"]}
    for arm in models.ARMS:
        folder = OUT / arm
        folder.mkdir(exist_ok=True)
        if (folder / "runtime.json").exists():
            assert sha(folder / "best.pt") == read(folder / "runtime.json")["best_checkpoint_sha256"]
            continue
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        model = models.training_mode(models.build(arm)).cuda()
        opt = models.optimizer(model, arm)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=.5, patience=2,
                      threshold=.002, threshold_mode="abs", min_lr=1e-7)
        # Dense native512 Dice gradients can overflow the default 65536 scale
        # before the first optimizer update. Use the same conservative scale in
        # both arms; the optimizer still sees unscaled, clipped FP32 gradients.
        scaler = torch.amp.GradScaler("cuda", init_scale=256.)
        history, logs = [], []
        best_score, progress_score, best_epoch, stagnant, first_epoch = -2., -2., 0, 0, 1
        best_rank = (-2., -2., -2.)
        initial_encoder = next(v for n, v in model.named_parameters() if n.startswith("encoder.") or n.startswith("network.down_path.")).detach().cpu().clone()
        frozen = frozen_digest(model)
        started = time.perf_counter()
        resume = folder / "last.pt"
        if resume.exists():
            saved = torch.load(resume, map_location="cpu", weights_only=True)
            assert saved["protocol_sha256"] == sha(OUT / "protocol.json") and saved["arm"] == arm
            model.load_state_dict(saved["state_dict"], strict=True)
            opt.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            history, logs = saved["history"], saved["logs"]
            best_score, best_epoch, stagnant = saved["best_score"], saved["best_epoch"], saved["stagnant"]
            progress_score = saved.get("progress_score", saved["best_score"])
            if (folder / "selection.json").exists():
                prior_choice = read(folder / "selection.json")
                best_rank = (prior_choice["objective_score"], prior_choice["metrics"]["rates"]["f1"], prior_choice["threshold"])
            first_epoch = saved["epoch"] + 1
            torch.set_rng_state(saved["rng_state"])
            torch.cuda.set_rng_state(saved["cuda_rng_state"])
            print("Resumed", arm, "after epoch", saved["epoch"], flush=True)
            # Recover a better latest checkpoint omitted by the old conflation
            # of early-stopping min_delta with exact checkpoint selection.
            recorded_best = max(history, key=lambda h: (h["recall_at_budget"], h["f1"], h["choice"]))
            recorded_rank = (recorded_best["recall_at_budget"], recorded_best["f1"], recorded_best["choice"])
            if recorded_rank > best_rank:
                assert recorded_best["epoch"] == saved["epoch"], "Required historical checkpoint unavailable"
                cases = evaluate(model, p["evaluation"]["development"], score_dir=folder / "development/scores")
                recovered = select(cases)
                assert abs(recovered["objective_score"] - recorded_best["recall_at_budget"]) < 1e-9
                best_score, best_epoch, best_rank = recovered["objective_score"], saved["epoch"], recorded_rank
                write(folder / "development/records.json", cases)
                write(folder / "selection.json", {"arm": arm, "epoch": best_epoch,
                                                    "protocol_sha256": sha(OUT / "protocol.json"), **recovered})
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "arm": arm, "epoch": best_epoch, "protocol_sha256": sha(OUT / "protocol.json")}, folder / "best.pt")
                print("Recovered exact best development checkpoint", arm, best_epoch, flush=True)
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(first_epoch, MAX_EPOCHS + 1):
            models.training_mode(model)
            rng = np.random.default_rng(seed_for(f"schedule:{epoch}"))
            order = rng.permutation(len(p["train"]))
            epoch_losses, epoch_started = [], time.perf_counter()
            for index, source_index in enumerate(order, 1):
                row = p["train"][int(source_index)]
                clean = train_images[row["source_id"]]
                rotate, flip = int(rng.integers(4)), bool(rng.integers(2))
                clean = np.rot90(clean, rotate)
                if flip:
                    clean = np.fliplr(clean)
                clean = clean.copy()
                control = (int(source_index) + epoch) % 4 == 0
                data_seed = seed_for(f"train:{epoch}:{row['source_id']}")
                if control:
                    damaged = clean
                    truth, ignore = np.zeros((512, 512), bool), np.zeros((512, 512), bool)
                else:
                    damaged, truth, ignore = line_pair(clean, data_seed)
                x = models.tensor(damaged, "cuda")
                y = torch.from_numpy(truth.astype(np.float32))[None, None].cuda()
                valid = torch.from_numpy((~ignore).astype(np.float32))[None, None].cuda()
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                logits = logits.float()
                pixel_bce = F.binary_cross_entropy_with_logits(logits, y,
                              pos_weight=logits.new_tensor(3.), reduction="none")
                bce = (pixel_bce * valid).sum() / valid.sum().clamp_min(1)
                probability = logits.sigmoid()
                dice = 1 - (2 * (probability * y * valid).sum() + 1) / ((probability * valid).sum() + (y * valid).sum() + 1)
                loss = bce if control else bce + .5 * dice
                assert torch.isfinite(loss), "Nonfinite loss"
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad], 1., error_if_nonfinite=True)
                old_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                assert scaler.get_scale() >= old_scale, "Skipped AMP update"
                value = float(loss.detach())
                epoch_losses.append(value)
                logs.append({"epoch": epoch, "index": index, "source_id": row["source_id"],
                             "control": control, "seed": data_seed, "rotate": rotate, "flip": flip,
                             "loss": value, "grad_norm": float(norm)})
                if index == 1 or index % 100 == 0:
                    write(OUT / "status.json", {"status": "training", "arm": arm, "epoch": epoch,
                                                "index": index, "per_epoch": len(order),
                                                "best_epoch": best_epoch, "best_score": best_score})
                    print(arm, "epoch", epoch, "step", index, "/", len(order), "loss", round(value, 4), flush=True)
                assert torch.cuda.max_memory_reserved() < 6.5 * 2**30 and psutil.virtual_memory().available > 3 * 2**30, "Resource guard"
            dev_cases = evaluate(model, p["evaluation"]["development"])
            choice = select(dev_cases)
            score = choice["objective_score"]
            rank = (score, choice["metrics"]["rates"]["f1"], choice["threshold"])
            checkpoint_improved = rank > best_rank
            progress_improved = score >= progress_score + .002
            if progress_improved:
                progress_score, stagnant = score, 0
            else:
                stagnant += 1
            if checkpoint_improved:
                best_score, best_epoch, best_rank = score, epoch, rank
                # Re-evaluate the selected checkpoint to preserve float32 scores.
                dev_cases = evaluate(model, p["evaluation"]["development"], score_dir=folder / "development/scores")
                assert select(dev_cases) == choice
                write(folder / "development/records.json", dev_cases)
                write(folder / "selection.json", {"arm": arm, "epoch": epoch,
                                                    "protocol_sha256": sha(OUT / "protocol.json"), **choice})
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "arm": arm, "epoch": epoch, "protocol_sha256": sha(OUT / "protocol.json")}, folder / "best.pt")
            scheduler.step(score)
            history.append({"epoch": epoch, "mean_training_loss": float(np.mean(epoch_losses)),
                            "choice": choice["threshold"], "eligible": choice["eligible"],
                            "recall_at_budget": score, "precision": choice["metrics"]["rates"]["precision"],
                            "f1": choice["metrics"]["rates"]["f1"],
                            "normal_fpr": choice["metrics"]["rates"]["normal_fpr"],
                            "control_area": choice["metrics"]["control_area"],
                            "best_epoch": best_epoch, "stagnant": stagnant,
                            "learning_rates": [g["lr"] for g in opt.param_groups],
                            "epoch_seconds": time.perf_counter() - epoch_started})
            write(folder / "learning_curve.json", history)
            write(folder / "training_log.json", logs)
            temporary = folder / "last.tmp.pt"
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                        "history": history, "logs": logs, "best_score": best_score, "best_epoch": best_epoch,
                        "progress_score": progress_score, "best_rank": best_rank,
                        "stagnant": stagnant, "epoch": epoch, "arm": arm,
                        "rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state(),
                        "protocol_sha256": sha(OUT / "protocol.json")}, temporary)
            temporary.replace(resume)
            print(arm, "EPOCH", epoch, "R@budget", round(score, 4), "P", round(choice["metrics"]["rates"]["precision"], 4),
                  "threshold", choice["threshold"], "best", best_epoch, "stagnant", stagnant, flush=True)
            if epoch >= MIN_EPOCHS and stagnant >= PATIENCE:
                break
        final_encoder = next(v for n, v in model.named_parameters() if n.startswith("encoder.") or n.startswith("network.down_path.")).detach().cpu()
        assert not torch.equal(final_encoder, initial_encoder), "Encoder was not updated"
        assert frozen_digest(model) == frozen, "Normalization statistics changed"
        runtime = {"status": "trained", "epochs": history[-1]["epoch"], "updates": len(logs),
                   "best_epoch": best_epoch, "best_checkpoint_sha256": sha(folder / "best.pt"),
                   "selection_sha256": sha(folder / "selection.json"),
                   "learning_curve_sha256": sha(folder / "learning_curve.json"),
                   "training_log_sha256": sha(folder / "training_log.json"),
                   "stop": "development_plateau" if stagnant >= PATIENCE else "maximum_budget",
                   "converged_by_predefined_plateau": stagnant >= PATIENCE,
                   "encoder_updated": True, "frozen_normalization_unchanged": True,
                   "current_session_seconds": time.perf_counter() - started,
                   "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30}
        write(folder / "runtime.json", runtime)
        del model, opt, scaler, scheduler, initial_encoder, final_encoder
        gc.collect()
        torch.cuda.empty_cache()
    write(OUT / "frozen_selections.json", {arm: {"checkpoint_sha256": sha(OUT / arm / "best.pt"),
                                                "selection_sha256": sha(OUT / arm / "selection.json"),
                                                "threshold": read(OUT / arm / "selection.json")["threshold"]}
                                            for arm in models.ARMS})
    write(OUT / "status.json", {"status": "trained", "confirmation_opened": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    {"prepare": prepare, "train": train}[parser.parse_args().action]()
