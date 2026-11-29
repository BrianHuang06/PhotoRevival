"""Bounded weak-damage pair separation diagnostic; image -> mask -> Telea."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.diagnostics import scratch_color_ablation as color

base = color.base
read, write, sha, rel, require = base.read, base.write, base.sha, base.rel, base.require
OUT = ROOT / "artifacts/evaluations/scratch_single_pair_20261021"
ARMS = ("paired_structure", "paired_support")
SINGLE = "fit_weak_04"
CHECKS = (0, 50, 100, 200, 400, 800, 1200)


def prepare():
    import numpy as np
    import psutil
    import torch
    require(not OUT.exists(), "Preserve existing experiment")
    prior, full = color.check()
    audit = read(color.OUT / "audit/numeric_audit.json")
    candidates = [r for r in audit["records"] if r["category"] == "weak" and r["group"] == "fit"]
    # Favor visible RGB changes, independent of model response or previous scores.
    eligible = [r for r in candidates if r["rgb_identical"] == 0]
    chosen = sorted(eligible, key=lambda r: (-r["median_max_rgb"], r["id"]))[0]
    require(chosen["id"] == SINGLE, "Selection changed")
    samples = [r for r in full["samples"] if r["category"] == "weak"]
    d = dict(samples=samples, forbidden_eval_sources_sorted=full["forbidden_eval_sources_sorted"])
    d["assets"] = {p: full["assets"][p] for r in samples for p in r["paths"].values()}
    paths = {r["row"][k] for r in samples for k in ("clean_path", "degraded_path", "mask_path", "alpha_path", "metadata_path")}
    d["input_sha256"] = {p: sha(ROOT / p) for p in sorted(paths)}
    require(len(samples) == 6 and len({r["row"]["source_id"] for r in samples}) == 6, "Weak cohort changed")
    arrays = base.load_samples(d)
    for row in samples:
        a = arrays[row["id"]]
        mask = a["truth"] > 0
        require(np.array_equal(a["reference"][~mask], a["damaged"][~mask]), "Unlabelled change")
        require(a["damaged"].shape == (256, 256, 3), "Native 256 crop required")
    require(psutil.virtual_memory().available >= 6*2**30 and torch.cuda.is_available(), "Resources unavailable")
    base.setup()
    net = color.model().cuda()
    initial = color.state_hash(net)
    frozen = base.frozen_hash(net)
    require(initial == prior["expanded_initial_state_sha256"], "Different common initialization")
    # Exercise both losses, but do not take an optimizer step.
    for arm in ARMS:
        net.zero_grad(set_to_none=True)
        positive, negative = backward_pair(net, arrays[SINGLE], arm)
        require(all(v.grad is None or bool(torch.isfinite(v.grad).all()) for v in net.parameters()), "Bad gradients")
        require(color.state_hash(net) == initial and base.frozen_hash(net) == frozen, "Preflight mutated state")
    del net
    gc.collect()
    torch.cuda.empty_cache()
    OUT.mkdir()
    write(OUT / "dataset.json", d)
    write(OUT / "selection.json", dict(
        selected=SINGLE, candidates=candidates, selected_audit=chosen,
        rule="Among the four prior fit weak crops, require zero RGB-identical support pixels, then highest median max-channel RGB change; ties by ID. No prediction-based selection.",
        favorable_case=True, unchanged_labels=True, selected_sheet=rel(color.OUT / "audit/fit_weak_04.png"),
        visual_review="Reviewed native reference/damaged/support/differences: faint colored abrasion and speckles over sky/building; synthetic support, not human semantic scratch gold.",
    ))
    deps = dict(prior["dependencies"])
    for path in (color.OUT / "protocol.json", OUT / "dataset.json", OUT / "selection.json",
                 Path(__file__), ROOT / "scripts/diagnostics/verify_scratch_single_pair.py"):
        deps[rel(path)] = sha(path)
    fit_ids = [r["id"] for r in samples if r["group"] == "fit"]
    single_schedule = [SINGLE] * 1200
    four_schedule = []
    rng = np.random.default_rng(base.SEED)
    for _ in range(600):
        four_schedule.extend(rng.permutation(fit_ids).tolist())
    p = dict(name=OUT.name, seed=base.SEED, dependencies=deps,
        initial_checkpoint=prior["initial_checkpoint"], initial_sha256=prior["initial_sha256"],
        initial_state_sha256=initial, frozen_state_sha256=frozen,
        first_conv_coefficients=prior["first_conv_coefficients"],
        arms=list(ARMS), single_id=SINGLE, single_schedule=single_schedule,
        single_checks=list(CHECKS), single_decision_steps=[800, 1200],
        four_ids=fit_ids, four_schedule=four_schedule, four_checks=[0, 200, 400, 800, 1600, 2400],
        four_decision_steps=[1600, 2400],
        expansion_rule="Run both single-pair arms to step 1200. If an arm passes every fit criterion at both 800 and 1200, expand once to the four prior fit weak pairs, from the SAME COMMON INITIALIZATION, for 2400 total updates (600/pair). Prefer paired_structure if both pass. If neither passes, do not expand. No threshold/checkpoint selection.",
        primary_threshold=.5, thresholds=[.5, .78],
        criteria=dict(precision_min=.9, recall_min=.9, f1_min=.9, normal_fpr_max=.005,
                      reference_coverage_max=.001, reference_at_support_max=.01),
        training=dict(lr=1e-4, weight_decay=0., grad_clip=1., precision="FP32", batch_size=1,
                      trainable="all non-BatchNorm parameters", batch_norm="affine/statistics frozen; eval mode",
                      input="unchanged RGB, native 256x256, [-1,1]", augmentation="none"),
        loss=dict(paired_structure="Existing positive BCE(pos_weight=3)+0.5 softDice, plus 0.25*(0.75 structure-weighted negative BCE +0.25 top1pct structure negative BCE)",
                  paired_support="paired_structure + 0.5 mean(softplus(-damaged_logits[truth])) + 0.5 mean(softplus(reference_logits[truth])); increased positive AND same-position negative weighting", support_weight=.5),
        repair="Image-only detector -> fixed-threshold predicted mask -> Telea radius3 -> hard writeback inside prediction only",
        limits=dict(min_ram_GiB=4., max_reserved_vram_GiB=6.5),
        limitations=["Favorable single synthetic training crop; fit does not establish generalization or causally identify the root cause",
                     "Other five weak crops are descriptive observation only; all belong to initial model historical training pool",
                     "Synthetic alpha support includes abrasion/speckles; references are preserve-content targets, not human clean gold",
                     "Four-pair expansion has fewer exposures per pair (600) than single-pair (1200); bounded failure cannot establish incapacity",
                     "Single seed; reflection-padding CUDA backward is not bit-exact deterministic",
                     "No 12/54 development/confirmation sources used; no label changes, new damage generation or production export"],
        device=torch.cuda.get_device_name(), torch_version=str(torch.__version__))
    write(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    print(dict(status="frozen", selected=SINGLE, protocol_sha256=sha(OUT / "protocol.json")), flush=True)


def check():
    p, d = read(OUT / "protocol.json"), read(OUT / "dataset.json")
    require(sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(), "Changed protocol")
    for path, digest in {**p["dependencies"], **d["assets"], **d["input_sha256"]}.items():
        require(sha(ROOT / path) == digest, "Changed dependency: " + path)
    return p, d


def backward_pair(net, data, arm):
    import torch
    import torch.nn.functional as F
    from photo_revival.native_damage_models import losses
    mask = torch.from_numpy(data["truth"] > 0)[None, None].cuda()
    logits = net(color.tensor(data["damaged"], "rgb", "cuda"))
    positive = losses(logits, truth=mask.float())
    if arm == "paired_support":
        positive = positive + .5*F.softplus(-logits[mask]).mean()
    require(bool(torch.isfinite(positive)), "Nonfinite positive loss")
    positive.backward()
    pos = float(positive.detach())
    del positive, logits
    st = torch.from_numpy(data["structure"] > 0)[None, None].cuda()
    logits = net(color.tensor(data["reference"], "rgb", "cuda"))
    negative = losses(logits, structure=st)
    if arm == "paired_support":
        negative = negative + .5*F.softplus(logits[mask]).mean()
    require(bool(torch.isfinite(negative)), "Nonfinite negative loss")
    negative.backward()
    return pos, float(negative.detach())


def passed(record, p):
    return all(record[k.removesuffix("_min")] >= v if k.endswith("_min") else
               record[k.removesuffix("_max")] <= v for k, v in p["criteria"].items())


def assess(net, folder, d, arrays, p, step, fit_ids):
    import numpy as np
    import torch
    folder.mkdir()
    responses = {}
    with torch.inference_mode():
        for row in d["samples"]:
            for kind in ("damaged", "reference"):
                response = net(color.tensor(arrays[row["id"]][kind], "rgb", "cuda")).sigmoid()[0, 0].cpu().numpy()
                require(response.shape == (256, 256) and np.isfinite(response).all(), "Bad image response")
                responses[row["id"]+"__"+kind] = response.copy()
    # Save image-only inference before consulting truth to score.
    np.savez_compressed(folder / "responses.npz", **responses)
    records = []
    for row in d["samples"]:
        sid = row["id"]
        mask = arrays[sid]["truth"] > 0
        a, b = responses[sid+"__damaged"], responses[sid+"__reference"]
        for threshold in p["thresholds"]:
            pred, ref = a >= threshold, b >= threshold
            item = dict(id=sid, threshold=threshold, role="fit" if sid in fit_ids else "observation",
                **base.binary_metrics(pred, mask), reference_coverage=float(ref.mean()),
                reference_at_support=float(ref[mask].mean()),
                separated_support=float((pred & ~ref)[mask].mean()),
                damaged_support_probability=float(a[mask].mean()), reference_support_probability=float(b[mask].mean()),
                support_probability_gap=float((a[mask]-b[mask]).mean()),
                support_rank_fraction=float((a[mask] > b[mask]).mean()),
                prediction_pair_disagreement=float((pred != ref).mean()))
            item["criteria_passed"] = passed(item, p)
            records.append(item)
    result = dict(step=step, fit_ids=fit_ids, records=records,
        fit_passed=all(r["criteria_passed"] for r in records if r["role"] == "fit" and r["threshold"] == .5),
        responses_sha256=sha(folder / "responses.npz"), protocol_sha256=sha(OUT / "protocol.json"), inference_uses_truth=False)
    write(folder / "scores.json", result)
    print(dict(assessment=step, fit=[r for r in records if r["role"] == "fit" and r["threshold"] == .5]), flush=True)


def run(name, arm, schedule, checks, fit_ids, p, d, arrays):
    import psutil
    import torch
    folder = OUT / name
    if (folder / "runtime.json").exists():
        require(sha(folder / "final.pt") == read(folder / "runtime.json")["checkpoint_sha256"], "Changed checkpoint")
        return
    require(not folder.exists(), "Partial run exists; inspect before resuming")
    folder.mkdir()
    base.setup()
    net = color.model()
    require(color.state_hash(net) == p["initial_state_sha256"], "Wrong initial state")
    before = {n: v.detach().clone() for n, v in net.named_parameters() if v.requires_grad}
    net.cuda()
    params = [v for v in net.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=p["training"]["lr"], weight_decay=0.)
    assess(net, folder / "step_0000", d, arrays, p, 0, fit_ids)
    torch.cuda.reset_peak_memory_stats()
    started, logs = time.perf_counter(), []
    min_ram = psutil.virtual_memory().available
    for step, sid in enumerate(schedule, 1):
        optimizer.zero_grad(set_to_none=True)
        pos, neg = backward_pair(net, arrays[sid], arm)
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        logs.append(dict(step=step, id=sid, positive_loss=pos, negative_loss=neg,
                         grad_norm=float(norm), seconds=time.perf_counter()-started))
        min_ram = min(min_ram, psutil.virtual_memory().available)
        require(min_ram >= p["limits"]["min_ram_GiB"]*2**30 and
                torch.cuda.max_memory_reserved() <= p["limits"]["max_reserved_vram_GiB"]*2**30, "Resource guard")
        if step == 1 or step % 50 == 0:
            write(folder / "training_log.json", logs)
            status = dict(status="training", run=name, step=step, total=len(schedule),
                          seconds=round(time.perf_counter()-started, 1), positive_loss=pos, negative_loss=neg)
            write(OUT / "status.json", status)
            print(status, flush=True)
        if step in checks:
            assess(net, folder / f"step_{step:04d}", d, arrays, p, step, fit_ids)
            if step in (checks[-2], checks[-1]):
                torch.save(dict(state_dict={n: v.detach().cpu().clone() for n, v in net.state_dict().items()},
                    step=step, arm=arm, run=name, protocol_sha256=sha(OUT / "protocol.json")), folder / f"step_{step:04d}.pt")
    net.cpu()
    require(base.frozen_hash(net) == p["frozen_state_sha256"], "Frozen parameters changed")
    deltas = {n: float((v.detach()-before[n]).square().sum()) for n, v in net.named_parameters() if n in before}
    require(sum(v for n, v in deltas.items() if n.startswith("down_path.")) > 0, "Encoder not trained")
    # Final checkpoint is a byte-identical copy of the already saved decision checkpoint.
    import shutil
    shutil.copyfile(folder / f"step_{len(schedule):04d}.pt", folder / "final.pt")
    write(folder / "training_log.json", logs)
    write(folder / "runtime.json", dict(run=name, arm=arm, status="trained", steps=len(logs), fit_ids=fit_ids,
        initial_state_sha256=p["initial_state_sha256"], frozen_after=base.frozen_hash(net),
        parameter_delta_squared=deltas, trainable_names=sorted(before),
        checkpoint_sha256=sha(folder / "final.pt"), training_log_sha256=sha(folder / "training_log.json"),
        decision_checkpoints={str(s): sha(folder / f"step_{s:04d}.pt") for s in checks[-2:]},
        min_available_ram_GiB=min_ram/2**30, peak_gpu_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        seconds=time.perf_counter()-started))
    del net, optimizer, params, before
    gc.collect()
    torch.cuda.empty_cache()


def decision(p):
    gates = {arm: all(read(OUT / arm / f"step_{s:04d}/scores.json")["fit_passed"]
                      for s in p["single_decision_steps"]) for arm in p["arms"]}
    chosen = next((a for a in p["arms"] if gates[a]), None)
    return dict(single_passed=gates, expansion_arm=chosen, expanded=chosen is not None)


def train():
    p, d = check()
    arrays = base.load_samples(d)
    for arm in p["arms"]:
        run(arm, arm, p["single_schedule"], p["single_checks"], [p["single_id"]], p, d, arrays)
    result = decision(p)
    write(OUT / "expansion_decision.json", result)
    if result["expanded"]:
        run("four_pairs", result["expansion_arm"], p["four_schedule"], p["four_checks"], p["four_ids"], p, d, arrays)
    write(OUT / "status.json", dict(status="trained", **result))


def evaluate():
    import cv2
    import numpy as np
    from PIL import Image
    p, d = check()
    arrays = base.load_samples(d)
    result = decision(p)
    require(result == read(OUT / "expansion_decision.json"), "Decision changed")
    runs = list(p["arms"]) + (["four_pairs"] if result["expanded"] else [])
    records, assets, endpoints = [], {}, {}
    for name in runs:
        last = len(p["four_schedule"] if name == "four_pairs" else p["single_schedule"])
        for step in (0, last):
            method = f"{name}_{step:04d}"
            folder = OUT / name / f"step_{step:04d}"
            scores = read(folder / "scores.json")
            endpoints[method] = scores
            with np.load(folder / "responses.npz") as probs:
                for row in d["samples"]:
                    data = arrays[row["id"]]
                    truth = data["truth"] > 0
                    for th in p["thresholds"]:
                        for kind in ("damaged", "reference"):
                            mask = probs[row["id"]+"__"+kind] >= th
                            source = data[kind]
                            image = source.copy()
                            if mask.any():
                                filled = cv2.inpaint(source, mask.astype(np.uint8)*255, 3., cv2.INPAINT_TELEA)
                                image[mask] = filled[mask]
                            require(np.array_equal(image[~mask], source[~mask]), "Changed outside prediction")
                            err = (image.astype(np.int32)-data["reference"].astype(np.int32))**2
                            item = dict(method=method, id=row["id"], threshold=th, kind=kind,
                                full_mse=float(err.mean()), masked_mse=float(err[truth].mean()), normal_mse=float(err[~truth].mean()),
                                input_mse=float(((source.astype(np.int32)-data["reference"].astype(np.int32))**2).mean()))
                            for suffix, value in (("mask", mask.astype(np.uint8)*255), ("telea", image)):
                                path = OUT / "repair" / method / row["id"] / f"{kind}_{th:.2f}_{suffix}.png"
                                path.parent.mkdir(parents=True, exist_ok=True)
                                Image.fromarray(value).save(path)
                                item[suffix+"_path"] = rel(path)
                                assets[rel(path)] = sha(path)
                            records.append(item)
    result["four_passed"] = (all(read(OUT / "four_pairs" / f"step_{s:04d}/scores.json")["fit_passed"]
                                  for s in p["four_decision_steps"]) if result["expanded"] else None)
    write(OUT / "repair_records.json", records)
    write(OUT / "repair_assets.json", assets)
    write(OUT / "summary.json", dict(status="evaluated", protocol_sha256=sha(OUT / "protocol.json"),
          decision=result, endpoints=endpoints, diagnostic_only=True, production_changed=False,
          labels_changed=False, new_blind_test=False))
    print(dict(status="evaluated", **result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "train", "evaluate"))
    globals()[parser.parse_args().action]()
