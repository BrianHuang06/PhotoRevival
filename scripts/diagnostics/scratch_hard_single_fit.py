"""Two preselected difficult crops, separately fitted with unchanged boundary loss."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.diagnostics import scratch_boundary_ablation as prior

base, color = prior.base, prior.color
read, write, sha, rel, require = prior.read, prior.write, prior.sha, prior.rel, prior.require
OUT = ROOT / "artifacts/evaluations/scratch_hard_single_fit_20261021"
TARGETS = ("fit_weak_01", "fit_weak_03")
CHECKS = (0, 100, 200, 400, 600, 800, 1200)


def prepare():
    import numpy as np
    import psutil
    import torch
    require(not OUT.exists(), "Preserve existing experiment")
    old, d = prior.check()
    verified = read(prior.OUT / "verification.json")
    require(verified["status"] == "passed" and verified["summary_sha256"] == sha(prior.OUT / "summary.json"), "Unverified baseline")
    require(psutil.virtual_memory().available >= 6*2**30 and torch.cuda.is_available(), "Resources unavailable")
    require(shutil.disk_usage(ROOT).free >= 4*2**30, "Less than 4 GiB free storage")
    arrays = base.load_samples(d)
    base.setup()
    net = color.model().cuda()
    require(color.state_hash(net) == old["initial_state_sha256"], "Different initialization")
    audit = []
    for sid in TARGETS:
        data = arrays[sid]
        truth = data["truth"] > 0
        change = abs(data["damaged"].astype(np.int16)-data["reference"].astype(np.int16)).max(2)
        ring, _ = prior.masks(truth)
        net.zero_grad(set_to_none=True)
        prior.backward_pair(net, data, ring, old["boundary_weight"])
        require(all(v.grad is None or bool(torch.isfinite(v.grad).all()) for v in net.parameters()), "Nonfinite preflight gradients")
        require(color.state_hash(net) == old["initial_state_sha256"], "Preflight changed weights")
        audit.append(dict(id=sid, support=int(truth.sum()), rgb_unchanged=int(((change == 0)&truth).sum()),
            max_channel_change_median=float(np.median(change[truth])), native_shape=list(data["damaged"].shape)))
    del net
    gc.collect()
    torch.cuda.empty_cache()
    OUT.mkdir()
    write(OUT / "dataset.json", d)
    write(OUT / "selection.json", dict(targets=list(TARGETS), rule="The two prior four-crop cases still below 90% precision; explicitly authorized follow-up. Prediction-selected difficult cases, not an unbiased sample.", audit=audit))
    deps = dict(old["dependencies"])
    for path in (prior.OUT / "protocol.json", prior.OUT / "summary.json", prior.OUT / "verification.json",
                 prior.OUT / "boundary/runtime.json", prior.OUT / "boundary/step_2400.pt",
                 prior.OUT / "boundary/step_0000/responses.npz", prior.OUT / "boundary/step_2400/responses.npz",
                 prior.OUT / "boundary/step_2400/scores.json", OUT / "dataset.json", OUT / "selection.json",
                 Path(__file__), ROOT / "scripts/diagnostics/verify_scratch_hard_single_fit.py"):
        deps[rel(path)] = sha(path)
    p = dict(name=OUT.name, targets=list(TARGETS), steps=1200, checks=list(CHECKS), checkpoint_steps=[600, 800, 1200],
        decision_steps=[800, 1200], exposure_comparison_step=600, primary_threshold=.5, thresholds=old["thresholds"],
        dependencies=deps, baseline_folder=rel(prior.OUT / "boundary"), baseline_step=2400,
        baseline_exposures_per_case=600, baseline_reused=True,
        initial_checkpoint=old["initial_checkpoint"], initial_sha256=old["initial_sha256"],
        initial_state_sha256=old["initial_state_sha256"], frozen_state_sha256=old["frozen_state_sha256"],
        seed=old["seed"], first_conv_coefficients=old["first_conv_coefficients"], training=old["training"],
        boundary_weight=old["boundary_weight"], boundary_radius=old["boundary_radius"], loss=old["loss"],
        criteria=old["criteria"], repair=old["repair"], limits=old["limits"],
        decision="For each separately trained crop, all original high-fit criteria must hold at BOTH step800 and step1200, fixed threshold0.50. Both must pass to call this two-case diagnostic successful. No conditional expansion or model replacement.",
        repair_decision="Report end-to-end error independently of detection fitting. For each target, compare full-image and normal-region MSE to the archived joint model; additionally report full-image MSE against input. Do not conflate detection fit with repair success.",
        visibility_bins=["rgb_zero", "rgb_one", "rgb_two_to_four", "rgb_five_plus"],
        visibility_role="Descriptive original-support recall by max absolute RGB channel change. No label editing, sample weighting, threshold selection or training input.",
        limitations=["Two deliberately selected difficult synthetic training crops; native 256x256, not whole-image evaluation",
            "Unchanged boundary loss weight0.5; this tests isolated fitting under this loss, not all possible methods",
            "At600 target exposures match archived joint training, but total optimizer updates/context differ (600 versus2400); descriptive comparison cannot isolate sample interference causally",
            "At1200 each target receives twice the prior exposures; finite-budget failure cannot prove inability or convergence",
            "Other five images are observations for each specialist; all six were in the initial model historical training pool, not new blind tests",
            "One seed; CUDA reflection-pad backward not bit-exact deterministic; archive baseline not rerun",
            "Synthetic alpha support includes abrasion/speckles; references are not pristine gold; RGB-identical support labels retained",
            "No 12/54 validation image reads, no generated damage, no production replacement"],
        device=torch.cuda.get_device_name(), torch_version=str(torch.__version__))
    write(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    print(dict(status="frozen", protocol_sha256=sha(OUT / "protocol.json"), audit=audit), flush=True)


def check():
    p, d = read(OUT / "protocol.json"), read(OUT / "dataset.json")
    require(sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(), "Changed protocol")
    for path, digest in {**p["dependencies"], **d["assets"], **d["input_sha256"]}.items():
        require(sha(ROOT / path) == digest, "Changed dependency: "+path)
    return p, d


def response_path(name, step, p):
    folder = ROOT / p["baseline_folder"] if name == "joint" else OUT / name
    return folder / f"step_{step:04d}/responses.npz"


def score(name, step, p, d, arrays):
    import numpy as np
    path = response_path(name, step, p)
    records = []
    with np.load(path) as probs:
        for row in d["samples"]:
            sid, data = row["id"], arrays[row["id"]]
            truth = data["truth"] > 0
            ring, inner = prior.masks(truth)
            change = abs(data["damaged"].astype(np.int16)-data["reference"].astype(np.int16)).max(2)
            bins = dict(rgb_zero=change == 0, rgb_one=change == 1, rgb_two_to_four=(change >= 2)&(change <= 4), rgb_five_plus=change >= 5)
            a, b = probs[sid+"__damaged"], probs[sid+"__reference"]
            for th in p["thresholds"]:
                pred, ref = a >= th, b >= th
                visibility = {}
                for label, group in bins.items():
                    n, tp = int((group&truth).sum()), int((group&truth&pred).sum())
                    visibility[label] = dict(pixels=n, detected=tp, missed=n-tp, recall=tp/n if n else None)
                r = dict(id=sid, threshold=th, role=("fit" if sid == name else "archived_fit" if name == "joint" and row["group"] == "fit" else "observation"),
                    **base.binary_metrics(pred, truth), reference_coverage=float(ref.mean()), reference_at_support=float(ref[truth].mean()),
                    band_fp=int((pred&ring).sum()), band_pixels=int(ring.sum()), inner_recall=float(pred[inner].mean()),
                    inner_pixels=int(inner.sum()), visibility=visibility)
                r["criteria_passed"] = prior.prior.passed(r, p)
                records.append(r)
    result = dict(run=name, step=step, fit_ids=[name] if name != "joint" else [r["id"] for r in d["samples"] if r["group"] == "fit"],
        records=records, responses_path=rel(path), responses_sha256=sha(path), protocol_sha256=sha(OUT / "protocol.json"),
        inference_uses_truth=False, fit_passed=all(r["criteria_passed"] for r in records if r["role"] in ("fit", "archived_fit") and r["threshold"] == .5))
    write(OUT / name / f"step_{step:04d}/scores.json", result)
    return result


def assess(net, name, step, p, d, arrays):
    import numpy as np
    import torch
    path = response_path(name, step, p)
    path.parent.mkdir()
    responses = {}
    with torch.inference_mode():
        for sid, data in arrays.items():
            for kind in ("damaged", "reference"):
                a = net(color.tensor(data[kind], "rgb", "cuda")).sigmoid()[0, 0].cpu().numpy()
                require(a.shape == (256, 256) and np.isfinite(a).all(), "Invalid inference")
                responses[sid+"__"+kind] = a.copy()
    np.savez_compressed(path, **responses)
    if step == 0:
        with np.load(ROOT / p["baseline_folder"] / "step_0000/responses.npz") as old:
            require(all(np.array_equal(a, old[k]) for k, a in responses.items()), "Initial inference differs")
    scores = score(name, step, p, d, arrays)
    print(dict(run=name, assessment=step, fit=[r for r in scores["records"] if r["role"] == "fit" and r["threshold"] == .5]), flush=True)


def run(name, p, d, arrays):
    import psutil
    import torch
    folder = OUT / name
    require(not folder.exists(), "Preserve partial/completed run")
    folder.mkdir()
    base.setup()
    net = color.model()
    require(color.state_hash(net) == p["initial_state_sha256"], "Different initial state")
    before = {n: v.detach().clone() for n, v in net.named_parameters() if v.requires_grad}
    net.cuda()
    params = [v for v in net.parameters() if v.requires_grad]
    opt = torch.optim.AdamW(params, lr=p["training"]["lr"], weight_decay=p["training"]["weight_decay"])
    data = arrays[name]
    ring, _ = prior.masks(data["truth"] > 0)
    assess(net, name, 0, p, d, arrays)
    torch.cuda.reset_peak_memory_stats()
    started, logs = time.perf_counter(), []
    min_ram = psutil.virtual_memory().available
    for step in range(1, p["steps"]+1):
        opt.zero_grad(set_to_none=True)
        pos, boundary, neg = prior.backward_pair(net, data, ring, p["boundary_weight"])
        norm = torch.nn.utils.clip_grad_norm_(params, p["training"]["grad_clip"], error_if_nonfinite=True)
        opt.step()
        logs.append(dict(step=step, id=name, positive_original_loss=pos, boundary_loss=boundary, negative_loss=neg,
                         grad_norm=float(norm), seconds=time.perf_counter()-started))
        min_ram = min(min_ram, psutil.virtual_memory().available)
        require(min_ram >= p["limits"]["min_ram_GiB"]*2**30 and torch.cuda.max_memory_reserved() <= p["limits"]["max_reserved_vram_GiB"]*2**30, "Resource limit")
        if step == 1 or step % 50 == 0:
            write(folder / "training_log.json", logs)
            status = dict(status="training", run=name, step=step, total=p["steps"], seconds=time.perf_counter()-started)
            write(OUT / "status.json", status)
            print(status, flush=True)
        if step in p["checks"]:
            assess(net, name, step, p, d, arrays)
            if step in p["checkpoint_steps"]:
                torch.save(dict(state_dict={n: v.detach().cpu().clone() for n, v in net.state_dict().items()},
                    run=name, step=step, protocol_sha256=sha(OUT / "protocol.json")), folder / f"step_{step:04d}.pt")
    net.cpu()
    require(base.frozen_hash(net) == p["frozen_state_sha256"], "Frozen state changed")
    deltas = {n: float((v.detach()-before[n]).square().sum()) for n, v in net.named_parameters() if n in before}
    require(sum(v for n, v in deltas.items() if n.startswith("down_path.")) > 0, "Encoder unchanged")
    write(folder / "runtime.json", dict(status="trained", run=name, steps=len(logs), initial_state_sha256=p["initial_state_sha256"],
        frozen_after=base.frozen_hash(net), parameter_delta_squared=deltas, trainable_names=sorted(before),
        training_log_sha256=sha(folder / "training_log.json"), checkpoints={str(step): sha(folder / f"step_{step:04d}.pt") for step in p["checkpoint_steps"]},
        seconds=time.perf_counter()-started, min_available_ram_GiB=min_ram/2**30, peak_gpu_reserved_GiB=torch.cuda.max_memory_reserved()/2**30))
    del net, opt, params, before
    gc.collect()
    torch.cuda.empty_cache()


def train():
    p, d = check()
    arrays = base.load_samples(d)
    score("joint", p["baseline_step"], p, d, arrays)
    for name in p["targets"]:
        run(name, p, d, arrays)
    write(OUT / "status.json", dict(status="trained"))


def evaluate():
    import cv2
    import numpy as np
    from PIL import Image
    p, d = check()
    arrays = base.load_samples(d)
    methods = [("joint", 2400)] + [(name, step) for name in p["targets"] for step in (600, 1200)]
    endpoints, repairs, assets = {}, [], {}
    for name, step in methods:
        method = f"{name}_{step:04d}"
        endpoints[method] = read(OUT / name / f"step_{step:04d}/scores.json")
        with np.load(response_path(name, step, p)) as probs:
            for sid, data in arrays.items():
                truth = data["truth"] > 0
                for th in p["thresholds"]:
                    for kind in ("damaged", "reference"):
                        pred = probs[sid+"__"+kind] >= th
                        source, result = data[kind], data[kind].copy()
                        if pred.any():
                            filled = cv2.inpaint(source, pred.astype(np.uint8)*255, 3., cv2.INPAINT_TELEA)
                            result[pred] = filled[pred]
                        require(np.array_equal(result[~pred], source[~pred]), "Writeback outside prediction")
                        error = (result.astype(np.int32)-data["reference"].astype(np.int32))**2
                        r = dict(method=method, id=sid, threshold=th, kind=kind, full_mse=float(error.mean()),
                            masked_mse=float(error[truth].mean()), normal_mse=float(error[~truth].mean()),
                            input_mse=float(((source.astype(np.int32)-data["reference"].astype(np.int32))**2).mean()))
                        for suffix, value in (("mask", pred.astype(np.uint8)*255), ("telea", result)):
                            path = OUT / "repair" / method / sid / f"{kind}_{th:.2f}_{suffix}.png"
                            path.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(value).save(path)
                            r[suffix+"_path"] = rel(path)
                            assets[rel(path)] = sha(path)
                        repairs.append(r)
    targets_passed = {sid: all(read(OUT / sid / f"step_{step:04d}/scores.json")["fit_passed"] for step in p["decision_steps"]) for sid in p["targets"]}
    rp = {(r["method"], r["id"]): r for r in repairs if r["threshold"] == .5 and r["kind"] == "damaged"}
    repair_comparison = {}
    for sid in p["targets"]:
        joint, single = rp[("joint_2400", sid)], rp[(f"{sid}_1200", sid)]
        repair_comparison[sid] = dict(full_mse_nonincrease_vs_joint=single["full_mse"] <= joint["full_mse"],
            normal_mse_nonincrease_vs_joint=single["normal_mse"] <= joint["normal_mse"],
            full_mse_nonincrease_vs_input=single["full_mse"] <= single["input_mse"])
    write(OUT / "repair_records.json", repairs)
    write(OUT / "repair_assets.json", assets)
    summary = dict(status="evaluated", protocol_sha256=sha(OUT / "protocol.json"), endpoints=endpoints,
        targets_passed=targets_passed, both_single_fit_passed=all(targets_passed.values()), repair_comparison=repair_comparison,
        baseline_reused=True, production_changed=False, labels_changed=False, diagnostic_only=True)
    write(OUT / "summary.json", summary)
    print(dict(targets_passed=targets_passed, repair_comparison=repair_comparison), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "train", "evaluate"))
    globals()[parser.parse_args().action]()
