"""Matched synthetic-only continuation, targeted by development diagnosis.

Only short/broken -> faint sampling differs between updated arms. Four fixed
epochs; no real positive labels, no architecture/loss change, no test tuning.
"""
from __future__ import annotations
import argparse
from collections import Counter
import gc
import hashlib
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from scripts.training import compare_original_pixel_crops as base
from scripts.diagnostics import diagnose_synthetic_scratch_failures as diagnosis

OUT = ROOT / "artifacts/evaluations/segformer_synthetic_faint_sampling_20261025"
ARMS = ("frozen", "continued", "faint_sampling")
SEED, EPOCHS = 2026102502, 4
read, write, sha, rgb, gray = base.read, base.write, base.sha, base.rgb, base.gray
models, configure = base.models, base.configure


def seed_for(key):
    return int.from_bytes(hashlib.sha256(f"{SEED}:{key}".encode()).digest()[:8], "little")


def schedule(epoch, sources, arm):
    for row, common in base.parent.schedule(epoch + 20, sources):
        job = dict(common, trial_epoch=epoch, original_group=common["group"])
        if arm == "faint_sampling" and common["group"].startswith(("short_", "broken_")) and seed_for(f'replace:{epoch}:{row["source_id"]}') % 2 == 0:
            job["group"] = "faint_" + common["group"].split("_")[1]
        job["replaced"] = job["group"] != job["original_group"]
        yield row, job


def prepare():
    import torch
    configure()
    assert not (OUT / "protocol.json").exists(), "Preserve experiment"
    parent = base.check()
    diagnostic = diagnosis.check()
    assert read(diagnosis.OUT / "verification.json")["status"] == "passed"
    initial = Path(diagnostic["checkpoint"])
    assert sha(initial) == diagnostic["checkpoint_sha256"]
    summary = {}
    for arm in ARMS[1:]:
        jobs = [j for e in range(1, EPOCHS + 1) for _, j in schedule(e, parent["train"], arm)]
        summary[arm] = {"updates": len(jobs), "groups": dict(Counter(j["group"] for j in jobs)), "replaced": sum(j["replaced"] for j in jobs)}
        assert len(jobs) == 2284 and sum(j["control"] for j in jobs) == 571
    by_split = [parent["train"], parent["evaluation"]["development"], parent["evaluation"]["confirmation"]]
    for key in ("source_id", "content_group", "clean_sha256"):
        values = [{r[key] for r in rows} for rows in by_split]
        assert all(not values[i] & values[j] for i in range(3) for j in range(i))
    p = {"schema": "synthetic_faint_sampling_v1", "date": "2026-10-25", "script_sha256": sha(__file__),
         "parent_protocol": str(base.OUT / "protocol.json"), "parent_protocol_sha256": sha(base.OUT / "protocol.json"),
         "diagnosis_protocol_sha256": sha(diagnosis.OUT / "protocol.json"), "diagnosis_results_sha256": sha(diagnosis.OUT / "existing.json"),
         "initialization": {"path": str(initial), "sha256": sha(initial)}, "seed": SEED, "epochs": EPOCHS,
         "train": parent["train"], "evaluation": parent["evaluation"], "parameters": 3449569,
         "model_implementation_sha256": sha(models.__file__), "line_models_sha256": sha(models.lines.__file__),
         "arms": {"frozen": "original pixel epoch20 unchanged", "continued": "unchanged synthetic sampling, epochs21-24",
                  "faint_sampling": "same controls and long-line slots; replace half short/broken slots with faint of same polarity via frozen source hash"},
         "planned_jobs": summary,
         "training": {"updates_each": 2284, "control_updates_each": 571, "batch": 1, "input": "native512RGB, no resize",
                      "loss": "unchanged BCE(pos3)+0.5Dice on positive jobs; BCE on reference controls; inherited ignore regions unchanged",
                      "optimizer": "reset AdamW wd1e-4, encoder5e-6/head5e-5; four epoch cosine1->0.1",
                      "checkpoint": "fixed epoch4 endpoint, no checkpoint selection", "precision": "AMPforward, FP32loss, scaler256, clip1, frozenBN; strictFP32 evaluation TF32off",
                      "new_real_annotations": False, "real_sparse_positive_training": False},
         "selection": {"rule": "same original native development rule", "legacy_precision_min": .95, "fragment_precision_min": .90,
                       "normal_fpr_max": .002, "control_area_max": .001, "objective": "maximum equal average of legacy/fragment source macro recall",
                       "fallback": "highest F1 diagnostic only when no feasible point", "thresholds": list(base.parent.THRESHOLDS),
                       "fixed_threshold_supplement": .39, "fixed_threshold_supplement_has_repair_outputs": False},
         "comparison": {"main": "faint_sampling vs matched continued; also report both vs frozen",
                        "retain_partial_gains": True, "complete_upgrade_requires": "faint and all-fragment recall increase, fragment precision>=90%, legacy precision>=95%, normalFPR<=0.2%, controlarea<=0.1%, legacy recall drop<=1pp, whole/weak-normal TeleaMSE no increase vs both references",
                        "no_claim_of_real_generalization": True},
         "supplementary_probe": {"role": "not used to train, select epochs or thresholds; descriptive cross-rendering check",
                                  "generator_script_sha256": sha(diagnosis.__file__), "source_split": "54 historical confirmation sources",
                                  "settings": [[1, 9, True, "bright"], [1, 9, True, "dark"], [2, 18, False, "bright"], [2, 18, False, "dark"]],
                                  "cases": 216, "note": "additiveRGB probe used diagnostically on development at6/12/24; confirmation9/18 combinations are not in training. Historical sources are not blind."},
         "visual_examples": "first confirmation source in frozen manifest, all12groups; highest-truth256quadrant, ties top-left; no prediction-based selection",
         "limits": ["one training seed, fixed budget", "54 historical confirmation sources, not blind", "exact labels describe visible injection only; reference may contain native damage", "existing frozen ignore masks retained; no new real labeling"],
         "product_default_changed": False}
    write(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    model = base.previous.load_model(initial, device="cpu")
    assert sum(v.numel() for v in model.parameters()) == p["parameters"]
    (OUT / "frozen").mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "arm": "segformer_b0", "epoch": 20, "protocol_sha256": sha(OUT / "protocol.json")}, OUT / "frozen/endpoint.pt")
    write(OUT / "frozen/runtime.json", {"updates": 0, "parameters": p["parameters"], "checkpoint_sha256": sha(OUT / "frozen/endpoint.pt")})
    write(OUT / "status.json", {"status": "prepared", "confirmation_opened": False})
    print("Prepared", summary, flush=True)


def check():
    p = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    assert sha(__file__) == p["script_sha256"] and sha(models.__file__) == p["model_implementation_sha256"]
    assert sha(models.lines.__file__) == p["line_models_sha256"]
    assert sha(p["initialization"]["path"]) == p["initialization"]["sha256"]
    assert sha(p["parent_protocol"]) == p["parent_protocol_sha256"]
    assert sha(diagnosis.__file__) == p["supplementary_probe"]["generator_script_sha256"]
    return p


def cache(p):
    images, ignores = {}, {}
    for row in p["train"]:
        assert sha(row["clean_path"]) == row["clean_sha256"] and sha(row["ignore_path"]) == row["ignore_sha256"]
        images[row["source_id"]] = rgb(row["clean_path"])
        ignores[row["source_id"]] = gray(row["ignore_path"]) > 0
    return images, ignores


def train(arm):
    import torch
    import psutil
    configure(); p = check()
    assert arm in ARMS[1:]
    folder = OUT / arm; folder.mkdir(exist_ok=True)
    assert not (folder / "runtime.json").exists(), "Preserve trained endpoint"
    images, ignores = cache(p)
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    model = models.training_mode(base.previous.load_model(p["initialization"]["path"]))
    bn = base.parent.base.frozen_digest(model)
    encoder_before = next(v for n, v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad).detach().cpu().clone()
    opt = models.optimizer(model); scaler = torch.amp.GradScaler("cuda", init_scale=256.)
    logs, history, first = [], [], 1
    if (folder / "last.pt").exists():
        saved = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        assert saved["protocol_sha256"] == sha(OUT / "protocol.json")
        model.load_state_dict(saved["state_dict"]); opt.load_state_dict(saved["optimizer"]); scaler.load_state_dict(saved["scaler"])
        logs, history, first = saved["logs"], saved["history"], saved["epoch"] + 1
        torch.set_rng_state(saved["rng_state"]); torch.cuda.set_rng_state(saved["cuda_rng_state"])
    tick = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    for epoch in range(first, EPOCHS + 1):
        models.training_mode(model); losses = []
        factor = .1 + .9 * (1 + math.cos(math.pi * (epoch - 1) / (EPOCHS - 1))) / 2
        for group, initial_lr in zip(opt.param_groups, (5e-6, 5e-5)):
            group["lr"] = initial_lr * factor
        for index, (row, job) in enumerate(schedule(epoch, p["train"], arm), 1):
            image, truth, ignore = base.pair(images[row["source_id"]], job, ignores[row["source_id"]])
            opt.zero_grad(set_to_none=True)
            target = torch.from_numpy(truth.astype(np.float32))[None, None].cuda()
            valid = torch.from_numpy((~ignore).astype(np.float32))[None, None].cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(models.tensor(image, "cuda"))
            loss = base.parent.loss_value(logits, target, valid, job["control"])
            assert torch.isfinite(loss)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            before = scaler.get_scale(); scaler.step(opt); scaler.update()
            assert scaler.get_scale() >= before, "Skipped AMP update"
            losses.append(float(loss.detach()))
            logs.append({**job, "index": index, "loss": losses[-1], "grad_norm": float(norm),
                         "image_digest": base.digest(image), "truth_digest": base.digest(truth), "ignore_digest": base.digest(ignore),
                         "positive_pixels": int(truth.sum())})
            if index == 1 or index % 150 == 0:
                write(OUT / "status.json", {"status": "training", "arm": arm, "epoch": epoch, "index": index, "confirmation_opened": False})
                print(arm, epoch, index, "loss", round(losses[-1], 5), flush=True)
            assert torch.cuda.max_memory_reserved() < 6.5 * 2**30 and psutil.virtual_memory().available > 2 * 2**30
        history.append({"epoch": epoch, "mean_loss": float(np.mean(losses))})
        write(folder / "training_log.json", logs); write(folder / "history.json", history)
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                    "logs": logs, "history": history, "epoch": epoch, "rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state(),
                    "protocol_sha256": sha(OUT / "protocol.json")}, folder / "last.pt")
    assert len(logs) == 2284 and base.parent.base.frozen_digest(model) == bn
    assert not torch.equal(encoder_before, next(v for n, v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad).detach().cpu())
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "arm": "segformer_b0", "epoch": EPOCHS,
                "protocol_sha256": sha(OUT / "protocol.json")}, folder / "endpoint.pt")
    write(folder / "runtime.json", {"updates": len(logs), "epochs": EPOCHS, "seconds": time.perf_counter() - tick,
          "parameters": sum(v.numel() for v in model.parameters()), "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
          "checkpoint_sha256": sha(folder / "endpoint.pt"), "encoder_updated": True, "frozen_BN_unchanged": True, "skipped_updates": 0})
    print(arm, "completed2284updates", flush=True)


def select():
    import torch
    configure(); p = check()
    assert not (OUT / "frozen_selections.json").exists()
    selections = {}
    for arm in ARMS:
        runtime = read(OUT / arm / "runtime.json")
        assert sha(OUT / arm / "endpoint.pt") == runtime["checkpoint_sha256"]
        model = base.previous.load_model(OUT / arm / "endpoint.pt").eval().requires_grad_(False)
        records = base.parent.evaluate(model, p["evaluation"]["development"], score_dir=OUT / arm / "development/scores")
        choice = base.parent.select(records)
        write(OUT / arm / "development/records.json", records); write(OUT / arm / "selection.json", choice)
        selections[arm] = {"threshold": choice["threshold"], "eligible": choice["eligible"], "checkpoint_sha256": runtime["checkpoint_sha256"],
                           "selection_sha256": sha(OUT / arm / "selection.json"), "records_sha256": sha(OUT / arm / "development/records.json")}
        config = {"schema": "native512_detector_zoo_research_v1", "arm": "segformer_b0", "threshold": choice["threshold"],
                  "checkpoint": str(OUT / arm / "endpoint.pt"), "checkpoint_sha256": runtime["checkpoint_sha256"],
                  "protocol": str(OUT / "protocol.json"), "protocol_sha256": sha(OUT / "protocol.json"),
                  "model_implementation_sha256": p["model_implementation_sha256"], "line_models_sha256": p["line_models_sha256"],
                  "resize": False, "tile_size": 512, "stride": 384, "research_only": True}
        write(OUT / f"{arm}_research_detector.json", config)
        print(arm, "devT", choice["threshold"], "short P/R", choice["metrics"]["fragments"]["rates"]["precision"], choice["metrics"]["fragments"]["source_macro_recall"], "eligible", choice["eligible"], flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
    assert selections["frozen"]["threshold"] == .39
    write(OUT / "frozen_selections.json", selections)
    write(OUT / "status.json", {"status": "selected", "confirmation_opened": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=("prepare", "train", "select")); parser.add_argument("--arm", choices=ARMS[1:])
    args = parser.parse_args()
    {"prepare": prepare, "train": lambda: train(args.arm), "select": select}[args.stage]()
