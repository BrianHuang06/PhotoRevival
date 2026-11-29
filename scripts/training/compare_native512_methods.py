"""Frozen matched-budget detector pilot; existing data, image-only inference."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.training import finetune_native512_detector as old
from photo_revival import native_damage_models as models

OUT = ROOT / "artifacts/evaluations/native512_method_comparison_20261020"
CURRENT = ROOT / "artifacts/evaluations/native512_threshold_refinement_20261020"
ARMS = models.ARMS
GRID = (.02, .05, .1, .2, .3, .4, .5, .6, .65, .7, .74, .78, .8, .85, .9, .95, .98)
read, write, sha, rel, require = old.read, old.write, old.sha, old.relative, old.require


def name(arm, threshold):
    return f"{arm}_t{threshold:.2f}"


def prepare():
    require(not (OUT / "protocol.json").exists(), "Protocol already frozen")
    parent = old.check(inputs=True)
    preflight = read(OUT / "preparation/preflight.json")
    require(preflight["status"] == "passed" and preflight["implementation_sha256"] == sha(Path(models.__file__)), "Preflight mismatch")
    require(read(OUT / "preparation/label_audit.json")["status"] == "passed", "Label audit required")
    provenance = read(models.WEIGHTS.parent / "provenance.json")
    require(provenance["files_sha256"]["model.safetensors"] == sha(models.WEIGHTS), "Invalid pretrained weight")
    current = read(CURRENT / "selection.json")
    require(current["threshold"] == .74, "Wrong baseline")
    files = [Path(__file__), Path(models.__file__), Path(old.__file__),
             ROOT / "scripts/evaluation/verify_native512_methods.py",
             ROOT / "scripts/evaluation/verify_native512_finetune_v2.py",
             ROOT / "scripts/training/prepare_native_damage_methods.py",
             old.OUT / "protocol.json", models.WEIGHTS, models.WEIGHTS.parent / "provenance.json",
             CURRENT / "protocol.json", CURRENT / "selection.json", CURRENT / "summary.json",
             CURRENT / "selected_detector.json", old.OUT / "paired_structure/final.pt"]
    files += sorted((OUT / "preparation").glob("*.json"))
    files += sorted((OUT / "preparation").glob("*.png"))
    for phase in ("development", "confirmation"):
        audit = read(CURRENT / phase / "verification.json")
        require(audit["status"] == "passed" and audit["records_sha256"] == sha(CURRENT / phase / "records.json"), "Unverified baseline")
        files += [CURRENT / phase / f for f in ("records.json", "assets.json", "verification.json")]
        files += [old.OUT / phase / "assets.json"]
    p = dict(name=OUT.name, at=old.prior.base.stamp(), seed=old.SEED,
             parent_protocol_sha256=sha(old.OUT / "protocol.json"),
             train=parent["train"], schedule=parent["schedule"], structure_masks=parent["structure_masks"],
             train_input_sha256=parent["train_input_sha256"], eval_input_sha256=parent["eval_input_sha256"],
             dev=parent["dev"], confirmation=parent["confirmation"], visual_sources=parent["visual_sources"],
             dependencies={**parent["dependencies"], **{rel(f): sha(f) for f in files}},
             runtime=parent["runtime"], extra_versions=preflight["versions"],
             baseline=dict(method="paired_structure", threshold=.74,
                           checkpoint=rel(old.OUT / "paired_structure/final.pt")),
             training=dict(arms=list(ARMS), steps=900, batch_size=1, size=512, resize=False,
                           precision="float32", positive_and_paired_negative_jobs="Exact parent schedule and transformations",
                           seed=old.SEED, losses=parent["training"]["positive_loss"] + "; " + parent["training"]["paired_structure_loss"],
                           trainable="All non-BatchNorm parameters; BatchNorm affine and statistics frozen",
                           unet_lr=3e-5, hrnet_backbone_lr=3e-5, hrnet_new_head_lr=3e-4,
                           weight_decay=1e-4, gradient_clip=1., checkpoint="final900 only",
                           cuda_determinism="warn_only: upstream reflection padding backward is nondeterministic",
                           limits=dict(start_ram_GiB=6, during_ram_GiB=4, reserved_vram_GiB=6.5)),
             thresholds=list(GRID),
             selection=dict(
                 data="12 historically used development sources:36 damaged +12 reference controls",
                 budget="Pixel precision >= current0.74; normal MSE and reference-control MSE <= current0.74",
                 improvement="Recall >=1.25*current; whole MSE <=0.95*current and <input; masked MSE <current; >=8/12 source wins",
                 objective="Among fully eligible candidates: maximum source-macro recall, then lower whole MSE, then higher threshold",
                 diagnostic="If no eligible candidate per arm, maximize recall among budget-passing candidates; else maximize macroF1",
                 primary="Best fully eligible candidate across both arms, using the same objective; arm name breaks exact ties",
                 none="Stop before confirmation; retain current0.74 without relaxing gates"),
             confirmation_gate="Same budget and improvement inequalities, with >=36/54 source wins; primary and both thresholds frozen on development",
             limitations=parent["limitations"] + [
                 "Method comparison includes different RGB/grayscale inputs, pretraining and head initialization; not a pure architecture ablation.",
                 "900 matched updates are a bounded pilot, not proof of HRNet convergence or architecture ceiling.",
                 "Current0.74 and the validation sources were adaptively reused; this is not a fresh blind test.",
                 "Signed change bins are contrast diagnostics, not semantic scratch-type labels.",
                 "No production default is changed by this experiment."])
    write(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json") + "\n", encoding="ascii")
    print(json.dumps(dict(status="prepared", protocol_sha256=sha(OUT / "protocol.json"))), flush=True)


def check(inputs=False):
    import importlib.metadata
    p = read(OUT / "protocol.json")
    require(sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip(), "Protocol changed")
    require(old.prior.base.versions() == p["runtime"], "Runtime changed")
    require(all(importlib.metadata.version(k) == v for k, v in p["extra_versions"].items()), "Model runtime changed")
    hashes = dict(p["dependencies"])
    if inputs:
        hashes.update(p["train_input_sha256"])
        hashes.update(p["eval_input_sha256"])
        hashes.update({v["path"]: v["sha256"] for v in p["structure_masks"].values()})
    for path, digest in hashes.items():
        require(sha(ROOT / path) == digest, "Changed frozen asset: " + path)
    return p


def train():
    import numpy as np
    import psutil
    import torch
    p = check(inputs=True)
    require(torch.cuda.is_available(), "CUDA required")
    rows = {r["record_id"]: r for r in p["train"]}
    for arm in ARMS:
        folder = OUT / arm
        if (folder / "runtime.json").exists():
            require(sha(folder / "final.pt") == read(folder / "runtime.json")["checkpoint_sha256"], "Checkpoint changed")
            continue
        require(not folder.exists(), "Partial training preserved; recovery must be explicit")
        require(psutil.virtual_memory().available >= 6 * 2**30, "Low available RAM")
        folder.mkdir()
        old.setup(cuda=True)
        model = models.trainable(models.build(arm))
        names = sorted(n for n, v in model.named_parameters() if v.requires_grad)
        initial = {n: v.detach().clone() for n, v in model.named_parameters() if v.requires_grad}
        frozen_before = old.frozen_digest(model, names)
        model.cuda()
        opt = models.optimizer(model, arm)
        parameters = [v for v in model.parameters() if v.requires_grad]
        logs, peak_rss, min_ram = [], 0, psutil.virtual_memory().available
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for job in p["schedule"]:
            row = rows[job["record_id"]]
            opt.zero_grad(set_to_none=True)
            values = []
            for negative in (False, True):
                rgb = old.transform(old.native(ROOT / row["clean_path" if negative else "degraded_path"], rgb=True), job)
                logits = model(models.tensor(rgb, arm, "cuda"))
                require(tuple(logits.shape) == (1, 1, 512, 512), "Wrong output size")
                if negative:
                    mask = old.transform(old.native(ROOT / p["structure_masks"][row["source_id"]]["path"]) > 0, job)
                    loss = models.losses(logits, structure=torch.from_numpy(mask)[None, None].cuda())
                else:
                    truth = old.transform(old.native(ROOT / row["mask_path"]) > 0, job)
                    loss = models.losses(logits, truth=torch.from_numpy(truth).float()[None, None].cuda())
                require(bool(torch.isfinite(loss)), "Nonfinite loss")
                loss.backward()
                values.append(float(loss.detach()))
                del loss, logits
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            opt.step()
            min_ram = min(min_ram, psutil.virtual_memory().available)
            peak_rss = max(peak_rss, psutil.Process().memory_info().rss)
            logs.append(dict(step=job["step"], id=job["record_id"], source_id=row["source_id"], level=row["level"],
                             positive_loss=values[0], negative_loss=values[1], grad_norm=float(norm),
                             seconds=time.perf_counter() - started))
            if job["step"] == 1 or job["step"] % 50 == 0:
                require(all(bool(torch.isfinite(v).all()) for v in parameters), "Nonfinite parameter")
                write(folder / "training_log.json", logs)
                write(OUT / "status.json", dict(status="training", arm=arm, step=job["step"]))
                print(json.dumps(dict(arm=arm, step=job["step"], losses=values,
                                      seconds=round(time.perf_counter() - started, 1),
                                      reserved_GiB=round(torch.cuda.max_memory_reserved() / 2**30, 2))), flush=True)
            require(min_ram >= 4 * 2**30 and torch.cuda.max_memory_reserved() <= 6.5 * 2**30, "Resource guard reached")
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        model.cpu()
        after = old.frozen_digest(model, names)
        require(after == frozen_before, "Frozen normalization changed")
        params = dict(model.named_parameters())
        deltas = {n: float((params[n].detach() - initial[n]).square().sum()) for n in names}
        encoder_prefix = "down_path." if arm == "unet_full" else "backbone."
        encoder_delta = sum(v for n, v in deltas.items() if n.startswith(encoder_prefix)) ** .5
        require(encoder_delta > 0, "Encoder/backbone did not change")
        torch.save(dict(state_dict=model.state_dict(), arm=arm, steps=900, native_size=512,
                        protocol_sha256=sha(OUT / "protocol.json")), folder / "final.pt")
        write(folder / "training_log.json", logs)
        write(folder / "runtime.json", dict(status="trained", seconds=elapsed, steps=900,
              positive_updates=900, negative_updates=900, frozen_state_before=frozen_before, frozen_state_after=after,
              trainable_names=names, parameter_delta_l2=sum(deltas.values()) ** .5, encoder_delta_l2=encoder_delta,
              checkpoint_sha256=sha(folder / "final.pt"), training_log_sha256=sha(folder / "training_log.json"),
              peak_gpu_allocated_GiB=allocated / 2**30, peak_gpu_reserved_GiB=reserved / 2**30,
              peak_rss_GiB=peak_rss / 2**30, min_available_ram_GiB=min_ram / 2**30))
        del model, opt, parameters, params, initial
        gc.collect()
        torch.cuda.empty_cache()
    write(OUT / "status.json", dict(status="trained"))


def load(arm):
    import torch
    require(sha(OUT / arm / "final.pt") == read(OUT / arm / "runtime.json")["checkpoint_sha256"], "Checkpoint changed")
    ck = torch.load(OUT / arm / "final.pt", map_location="cpu", weights_only=True)
    require(ck["protocol_sha256"] == sha(OUT / "protocol.json") and ck["arm"] == arm, "Checkpoint binding")
    model = models.build(arm, pretrained=False)
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.eval().requires_grad_(False)


def gates(candidate, baseline, inp, wins):
    c, b, i = (v["damaged"]["means"] for v in (candidate, baseline, inp))
    lookup = {r["source_id"]: r for r in candidate["damaged"]["source_metrics"]}
    count = sum(lookup[r["source_id"]]["full_mse"] < r["full_mse"] for r in baseline["damaged"]["source_metrics"])
    precision = candidate["damaged"]["pixel_precision"]
    clauses = dict(recall_gain_at_least25pct=c["recall"] >= 1.25 * b["recall"],
                   pixel_precision_no_worse=precision is not None and precision >= baseline["damaged"]["pixel_precision"],
                   normal_mse_no_worse=c["normal_mse"] <= b["normal_mse"],
                   clean_control_mse_no_worse=candidate["controls"]["means"]["full_mse"] <= baseline["controls"]["means"]["full_mse"],
                   full_mse_below_baseline=c["full_mse"] < b["full_mse"],
                   full_mse_below_input=c["full_mse"] < i["full_mse"],
                   masked_mse_below_baseline=c["masked_mse"] < b["masked_mse"],
                   source_wins=count >= wins, full_mse_reduction_at_least5pct=c["full_mse"] <= .95 * b["full_mse"])
    budget = all(clauses[k] for k in ("pixel_precision_no_worse", "normal_mse_no_worse", "clean_control_mse_no_worse"))
    return dict(eligible=all(clauses.values()), clauses=clauses, source_wins_vs_baseline=count, budget_passed=budget)


def brief(g):
    m = g["damaged"]["means"]
    return dict(recall=m["recall"], precision=g["damaged"]["pixel_precision"], full_mse=m["full_mse"],
                masked_mse=m["masked_mse"], normal_mse=m["normal_mse"], control_mse=g["controls"]["means"]["full_mse"])


def contrast(row, control, predicted):
    import numpy as np
    if control:
        return {}
    truth = old.native(ROOT / row["mask_path"]) > 0
    delta = old.native(ROOT / row["degraded_path"]).astype(np.int16) - old.native(ROOT / row["clean_path"]).astype(np.int16)
    bins = dict(dark=truth & (delta <= -3), bright=truth & (delta >= 3), weak=truth & (np.abs(delta) < 3))
    return {k: dict(pixels=int(v.sum()), detected=int((v & predicted).sum())) for k, v in bins.items()}


def responses(p, phase):
    """Finish image-only prediction of an entire phase before scoring labels."""
    import numpy as np
    old.setup()
    folder = OUT / phase
    require(not (folder / "prediction_complete.json").exists(), "Prediction phase already complete")
    rows = old.input_rows(p, phase)
    assets, entries = {}, []
    historical = read(old.OUT / phase / "assets.json")
    for arm in ("baseline",) + ARMS:
        model = None if arm == "baseline" else load(arm)
        for index, (row, control) in enumerate(rows, 1):
            sid = row["source_id"] + "_control" if control else row["id"]
            if arm == "baseline":
                path = old.OUT / phase / "responses/paired_structure" / (sid + ".npy")
                require(sha(path) == historical[rel(path)], "Baseline response changed")
            else:
                path = folder / "responses" / arm / (sid + ".npy")
                require(not path.exists(), "Partial prediction requires explicit recovery")
                rgb = old.native(ROOT / row["clean_path" if control else "degraded_path"], rgb=True)
                prob = models.predict(model, rgb, arm)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, prob, allow_pickle=False)
            assets[rel(path)] = sha(path)
            entries.append(dict(id=sid, source_id=row["source_id"], control=control, arm=arm, response_path=rel(path)))
            if index % 12 == 0:
                print(json.dumps(dict(phase=phase + "_inference", arm=arm, done=index, total=len(rows))), flush=True)
        del model
        gc.collect()
    write(folder / "response_manifest.json", entries)
    write(folder / "assets.json", assets)
    write(folder / "prediction_complete.json", dict(at=old.prior.base.stamp(),
          protocol_sha256=sha(OUT / "protocol.json"),
          selection_sha256=sha(OUT / "selection.json") if phase == "confirmation" else None,
          manifest_sha256=sha(folder / "response_manifest.json"), assets_sha256=sha(folder / "assets.json"),
          truth_read_for_inference=False))


def score_phase(p, phase, selection=None):
    import numpy as np
    from PIL import Image
    manifest = {(r["id"], r["arm"]): r for r in read(OUT / phase / "response_manifest.json")}
    records, predictions, output_assets = [], [], {}
    for index, (row, control) in enumerate(old.input_rows(p, phase), 1):
        sid = row["source_id"] + "_control" if control else row["id"]
        item, mask, _ = old.score_row(row, control, "input")
        item["contrast"] = contrast(row, control, mask)
        records.append(item)
        for arm in ("baseline",) + ARMS:
            path = ROOT / manifest[(sid, arm)]["response_path"]
            prob = np.load(path, allow_pickle=False)
            require(prob.dtype == np.float32 and prob.shape == (512, 512) and np.isfinite(prob).all(), "Invalid response")
            grid = [.74] if arm == "baseline" else p["thresholds"] if phase == "development" else [selection["arms"][arm]["threshold"]]
            for threshold in grid:
                method = name(arm, threshold) if phase == "development" and arm != "baseline" else arm
                item, mask, repaired = old.score_row(row, control, method, prob, threshold, path)
                item["contrast"] = contrast(row, control, mask)
                records.append(item)
                if phase == "confirmation":
                    directory = OUT / phase / "predictions" / arm / sid
                    directory.mkdir(parents=True, exist_ok=True)
                    mp, rp = directory / "mask.png", directory / "telea.png"
                    Image.fromarray(mask.astype(np.uint8) * 255).save(mp)
                    Image.fromarray(repaired).save(rp)
                    output_assets.update({rel(f): sha(f) for f in (mp, rp)})
                    predictions.append(dict(id=sid, method=arm, mask_path=rel(mp), telea_path=rel(rp)))
        if index % 12 == 0:
            print(json.dumps(dict(phase=phase + "_scoring", done=index, total=len(old.input_rows(p, phase)))), flush=True)
    write(OUT / phase / "records.json", records)
    if phase == "confirmation":
        write(OUT / phase / "prediction_records.json", predictions)
        write(OUT / phase / "output_assets.json", output_assets)
    return records


def rank(candidates, key, metric="recall"):
    c = candidates[key]
    return (-(c["damaged"]["means"][metric] or 0.), c["damaged"]["means"]["full_mse"], -c["threshold"], key)


def develop():
    p = check(inputs=True)
    require(not (OUT / "selection.json").exists(), "Selection frozen")
    responses(p, "development")
    records = score_phase(p, "development")
    groups = old.groups(records)
    candidates, arms = {}, {}
    for arm in ARMS:
        for threshold in p["thresholds"]:
            key = name(arm, threshold)
            g = groups[key]
            candidates[key] = dict(arm=arm, threshold=threshold, **g, **gates(g, groups["baseline"], groups["input"], 8))
        keys = [k for k, v in candidates.items() if v["arm"] == arm]
        eligible = [k for k in keys if candidates[k]["eligible"]]
        budget = [k for k in keys if candidates[k]["budget_passed"]]
        chosen = min(eligible or budget or keys, key=lambda k: rank(candidates, k, "recall" if eligible or budget else "f1"))
        arms[arm] = dict(candidate=chosen, threshold=candidates[chosen]["threshold"],
                         eligible=bool(eligible), budget_passed=candidates[chosen]["budget_passed"], diagnostic_only=not bool(eligible))
    eligible = [k for k, v in candidates.items() if v["eligible"]]
    selected = min(eligible, key=lambda k: rank(candidates, k)) if eligible else None
    s = dict(status="selected" if selected else "no_eligible_candidate", at=old.prior.base.stamp(),
             selected=selected, selected_arm=candidates[selected]["arm"] if selected else None,
             arms=arms, candidates=candidates, baseline=groups["baseline"], input=groups["input"],
             protocol_sha256=sha(OUT / "protocol.json"), records_sha256=sha(OUT / "development/records.json"),
             assets_sha256=sha(OUT / "development/assets.json"), confirmation_predictions_started=False,
             checkpoint_sha256={arm: sha(OUT / arm / "final.pt") for arm in ARMS})
    write(OUT / "selection.json", s)
    (OUT / "selection.sha256").write_text(sha(OUT / "selection.json") + "\n", encoding="ascii")
    if not selected:
        summarize(p, s, records, "development")
    print(json.dumps(dict(status=s["status"], selected=selected, arms=arms,
                          baseline=brief(groups["baseline"]),
                          candidates={k: dict(**brief(v), eligible=v["eligible"], budget_passed=v["budget_passed"],
                                              failed=[n for n, ok in v["clauses"].items() if not ok]) for k, v in candidates.items()})), flush=True)


def summarize(p, selection, records, phase):
    import numpy as np
    if phase == "development":
        methodmap = {v["candidate"]: a for a, v in selection["arms"].items()} | {"input": "input", "baseline": "baseline"}
        chosen_records = [dict(r, method=methodmap[r["method"]]) for r in records if r["method"] in methodmap]
    else:
        chosen_records = records
    groups = old.groups(chosen_records)
    count = 8 if phase == "development" else 36
    arms = {a: gates(groups[a], groups["baseline"], groups["input"], count) for a in ARMS}
    selected_arm = selection["selected_arm"]
    accepted = phase == "confirmation" and selected_arm is not None and arms[selected_arm]["eligible"]
    lookup = {(r["id"], r["method"]): r for r in chosen_records}
    failures, contrast_stats, gains = [], {}, {}
    rows = p["dev" if phase == "development" else "confirmation"]
    for a in ARMS:
        for r in rows:
            c, b = lookup[(r["id"], a)], lookup[(r["id"], "baseline")]
            if c["full_mse"] > b["full_mse"] or c["masked_mse"] > b["masked_mse"]:
                failures.append(dict(arm=a, id=r["id"], source_id=r["source_id"], level=r["level"],
                                     full_mse_delta=c["full_mse"] - b["full_mse"], masked_mse_delta=c["masked_mse"] - b["masked_mse"]))
        b = np.array([r["full_mse"] for r in groups["baseline"]["damaged"]["source_metrics"]])
        c = np.array([r["full_mse"] for r in groups[a]["damaged"]["source_metrics"]])
        draws = np.random.default_rng(p["seed"]).integers(0, len(b), size=(10000, len(b)))
        gains[a] = dict(full_mse_reduction_percent=100 * (1 - c.mean() / b.mean()),
                        conditional_source_bootstrap95_percent=np.quantile(100 * (1 - c[draws].mean(1) / b[draws].mean(1)), [.025, .975]).tolist())
    for method in ("baseline",) + ARMS:
        subset = [r for r in chosen_records if r["method"] == method and not r["control"]]
        contrast_stats[method] = {}
        for bin_name in ("dark", "bright", "weak"):
            total = sum(r["contrast"][bin_name]["pixels"] for r in subset)
            found = sum(r["contrast"][bin_name]["detected"] for r in subset)
            contrast_stats[method][bin_name] = dict(pixels=total, detected=found, pixel_recall=found / total if total else None)
    summary = dict(status="complete", phase=phase, accepted=accepted, selected_arm=selected_arm,
                   primary_frozen_before_confirmation=True, confirmation_run=phase == "confirmation",
                   groups=groups, arms=arms, gains=gains, contrast=contrast_stats, failures=failures,
                   by_level={level: old.groups([r for r in chosen_records if r["level"] in (level, "control")]) for level in old.LEVELS},
                   thresholds={a: v["threshold"] for a, v in selection["arms"].items()},
                   protocol_sha256=sha(OUT / "protocol.json"), selection_sha256=sha(OUT / "selection.json"),
                   records_sha256=sha(OUT / phase / "records.json"), limitations=p["limitations"])
    write(OUT / "summary.json", summary)
    write(OUT / "status.json", dict(status="complete", phase=phase, accepted=accepted))
    print(json.dumps(dict(status="complete", phase=phase, accepted=accepted, primary=selected_arm,
                          groups={k: brief(v) for k, v in groups.items()}, gates=arms)), flush=True)


def confirm():
    p = check(inputs=True)
    s = read(OUT / "selection.json")
    require(sha(OUT / "selection.json") == (OUT / "selection.sha256").read_text().strip(), "Selection changed")
    require(s["selected"] is not None, "Protocol stops before54 when no development candidate passes")
    audit = read(OUT / "development/verification.json")
    require(audit["status"] == "passed" and audit["selection_sha256"] == sha(OUT / "selection.json"), "Independent dev audit required")
    responses(p, "confirmation")
    summarize(p, s, score_phase(p, "confirmation", s), "confirmation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "train", "develop", "confirm"))
    globals()[parser.parse_args().action]()
