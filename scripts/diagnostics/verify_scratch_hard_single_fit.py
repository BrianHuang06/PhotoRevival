"""Independent replay using frozen verification primitives, not training functions."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.diagnostics.verify_scratch_boundary_ablation import read, sha, require, close, state_sha, criteria, measure, repair

OUT = ROOT / "artifacts/evaluations/scratch_hard_single_fit_20261021"


def main():
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from photo_revival.learned_scratch_detection import _load_model
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    p, d = read(OUT / "protocol.json"), read(OUT / "dataset.json")
    digest = sha(OUT / "protocol.json")
    require(digest == (OUT / "protocol.sha256").read_text(), "Frozen protocol")
    for path, value in {**p["dependencies"], **d["assets"], **d["input_sha256"]}.items():
        require(sha(ROOT / path) == value, "Changed dependency: "+path)
    baseline = ROOT / p["baseline_folder"]
    old = read(baseline.parent / "protocol.json")
    require(p["targets"] == ["fit_weak_01", "fit_weak_03"] and p["steps"] == 1200, "Preselected difficult cases / budget")
    require(p["checks"] == [0, 100, 200, 400, 600, 800, 1200] and p["decision_steps"] == [800, 1200], "Fixed checks")
    require(p["checkpoint_steps"] == [600, 800, 1200] and p["exposure_comparison_step"] == 600, "Fixed comparison")
    require(p["thresholds"] == [.5, .78] and p["primary_threshold"] == .5, "Fixed thresholds")
    for key in ("training", "seed", "initial_checkpoint", "initial_sha256", "initial_state_sha256", "frozen_state_sha256", "first_conv_coefficients", "loss", "boundary_weight", "boundary_radius", "criteria", "repair"):
        require(p[key] == old[key], "Different condition: "+key)
    require(sha(ROOT / p["initial_checkpoint"]) == p["initial_sha256"], "Initial checkpoint")
    arrays = {}
    for row in d["samples"]:
        require(row["row"]["source_id"] not in d["forbidden_eval_sources_sorted"], "Forbidden source")
        x, y, x2, y2 = row["bbox"]
        data = {}
        for key, source in (("reference", "clean_path"), ("damaged", "degraded_path"), ("truth", "mask_path")):
            mode = "L" if key == "truth" else "RGB"
            data[key] = np.array(Image.open(ROOT / row["paths"][key]).convert(mode))
            original = np.array(Image.open(ROOT / row["row"][source]).convert(mode))
            require(np.array_equal(data[key], original[y:y2, x:x2]), "Native crop replay")
        mask = data["truth"] > 0
        require(mask.shape == (256, 256), "Native shape")
        alpha = np.array(Image.open(ROOT / row["row"]["alpha_path"]).convert("L"))[y:y2, x:x2]
        require(np.array_equal(mask, alpha > 0), "Original support unchanged")
        rgb = read(ROOT / row["row"]["metadata_path"])["degradation"]["operation"]["color_rgb"]
        composite = np.array(Image.composite(Image.new("RGB", (256, 256), tuple(rgb)), Image.fromarray(data["reference"]), Image.fromarray(alpha)))
        require(np.array_equal(composite, data["damaged"]), "Source composite replay")
        require(np.array_equal(data["damaged"][~mask], data["reference"][~mask]), "Normal pixels unchanged")
        lum = np.array(Image.fromarray(data["reference"]).convert("L"))
        structure = cv2.dilate(cv2.Canny(lum, 50, 150), np.ones((3, 3), np.uint8)) > 0
        require(np.array_equal(structure, np.array(Image.open(ROOT / row["paths"]["structure"])) > 0), "Structure negative")
        arrays[row["id"]] = data
    require(len(arrays) == 6 and len({r["row"]["source_id"] for r in d["samples"]}) == 6, "Distinct six sources")
    selection = read(OUT / "selection.json")
    require(selection["targets"] == p["targets"], "Selection")
    for r in selection["audit"]:
        data = arrays[r["id"]]
        mask = data["truth"] > 0
        delta = abs(data["damaged"].astype(np.int16)-data["reference"].astype(np.int16)).max(2)
        require(r["support"] == int(mask.sum()) and r["rgb_unchanged"] == int((mask&(delta == 0)).sum()), "Selection pixels")
        close(r["max_channel_change_median"], np.median(delta[mask]))
    initial = torch.load(ROOT / p["initial_checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
    initial["first.1.weight"] = initial["first.1.weight"] * torch.tensor([.299, .587, .114])[None, :, None, None]
    require(state_sha(initial) == p["initial_state_sha256"], "Expanded initialization")
    net = copy.deepcopy(_load_model()[0]).float().cpu().eval()
    conv = net.first[1]
    net.first[1] = torch.nn.Conv2d(3, conv.out_channels, conv.kernel_size, stride=conv.stride, padding=conv.padding,
        dilation=conv.dilation, groups=conv.groups, bias=conv.bias is not None, padding_mode=conv.padding_mode)
    net.eval()
    bn_names = {f"{name}.{key}" for name, module in net.named_modules() if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for key, _ in module.named_parameters()}
    trainable = sorted(n for n, _ in net.named_parameters() if n not in bn_names)
    require(state_sha({n: v for n, v in initial.items() if n not in trainable}) == p["frozen_state_sha256"], "Frozen state")
    summary = read(OUT / "summary.json")
    require(summary["protocol_sha256"] == digest and summary["diagnostic_only"] and summary["baseline_reused"], "Summary scope")
    require(not summary["production_changed"] and not summary["labels_changed"], "No production / label changes")
    records = forwards = visibility_records = 0
    maximum = 0.
    flips, first, cpu_probs, cpu_gates = [], None, {}, {}
    for name in ["joint", *p["targets"]]:
        folder = baseline if name == "joint" else OUT / name
        checks = [2400] if name == "joint" else p["checks"]
        runtime = read(folder / "runtime.json")
        require(sorted(runtime["trainable_names"]) == trainable, "Trainable parameter set")
        require(runtime["frozen_after"] == p["frozen_state_sha256"] and runtime["initial_state_sha256"] == p["initial_state_sha256"], "Runtime state hashes")
        require(runtime["min_available_ram_GiB"] >= 4 and runtime["peak_gpu_reserved_GiB"] <= 6.5, "Resources")
        if name != "joint":
            logs = read(folder / "training_log.json")
            require(runtime["steps"] == 1200 and runtime["run"] == name, "Run budget")
            require(sha(folder / "training_log.json") == runtime["training_log_sha256"], "Log hash")
            require([r["step"] for r in logs] == list(range(1, 1201)) and [r["id"] for r in logs] == [name]*1200, "Single target schedule")
            require(all(np.isfinite(r[k]) and r[k] >= 0 for r in logs for k in ("positive_original_loss", "boundary_loss", "negative_loss", "grad_norm", "seconds")), "Finite logs")
            require(all(b["seconds"] >= a["seconds"] for a, b in zip(logs, logs[1:])), "Log clock")
        require(sum(v for n, v in runtime["parameter_delta_squared"].items() if n.startswith("down_path.")) > 0, "Encoder updated")
        for step in checks:
            path = folder / f"step_{step:04d}/responses.npz"
            score = read(OUT / name / f"step_{step:04d}/scores.json")
            require(score["run"] == name and score["step"] == step and score["protocol_sha256"] == digest, "Score metadata")
            require(score["responses_path"] == path.relative_to(ROOT).as_posix() and score["responses_sha256"] == sha(path) and not score["inference_uses_truth"], "Inference provenance")
            with np.load(path) as saved:
                probs = {key: saved[key] for key in saved.files}
            require(set(probs) == {sid+"__"+kind for sid in arrays for kind in ("damaged", "reference")}, "Response keys")
            require(all(a.shape == (256, 256) and np.isfinite(a).all() and ((a >= 0)&(a <= 1)).all() for a in probs.values()), "Valid probabilities")
            if step == 0:
                with np.load(baseline / "step_0000/responses.npz") as origin:
                    require(all(np.array_equal(origin[k], v) for k, v in probs.items()), "Different initial responses")
                if first is None:
                    first = probs
                require(all(np.array_equal(first[k], v) for k, v in probs.items()), "Single run initial mismatch")
            require(len(score["records"]) == 12 and {(r["id"], r["threshold"]) for r in score["records"]} == {(sid, th) for sid in arrays for th in p["thresholds"]}, "Record keys")
            for r in score["records"]:
                sid, th = r["id"], r["threshold"]
                data = arrays[sid]
                mask = data["truth"] > 0
                actual = measure(probs[sid+"__damaged"], probs[sid+"__reference"], mask, th)
                for key, value in actual.items():
                    close(r[key], value)
                role = "fit" if sid == name else "archived_fit" if name == "joint" and sid.startswith("fit_") else "observation"
                require(r["role"] == role, "Sample role")
                change = np.max(np.abs(np.subtract(data["damaged"], data["reference"], dtype=np.int16)), axis=2)
                codes = np.select([change == 0, change == 1, change <= 4], [0, 1, 2], default=3)
                for code, label in enumerate(("rgb_zero", "rgb_one", "rgb_two_to_four", "rgb_five_plus")):
                    select = mask&(codes == code)
                    pixels = int(select.sum())
                    detected = int((select&(probs[sid+"__damaged"] >= th)).sum())
                    require(r["visibility"][label] == dict(pixels=pixels, detected=detected, missed=pixels-detected, recall=detected/pixels if pixels else None), "Visibility stratification")
                    visibility_records += 1
                require(sum(v["detected"] for v in r["visibility"].values()) == r["tp"], "Visibility total")
                records += 1
            require(score["fit_passed"] == all(criteria(r) for r in score["records"] if r["role"] in ("fit", "archived_fit") and r["threshold"] == .5), "Fit condition")
            method = f"{name}_{step:04d}"
            if method in summary["endpoints"]:
                require(summary["endpoints"][method] == score, "Summary endpoint")
            if step in (600, 800, 1200, 2400) or (step == 0 and name == p["targets"][0]):
                state = initial
                if step:
                    cp = folder / f"step_{step:04d}.pt"
                    require(sha(cp) == runtime["checkpoints"][str(step)], "Checkpoint hash")
                    checkpoint = torch.load(cp, map_location="cpu", weights_only=True)
                    require(checkpoint["step"] == step and checkpoint["protocol_sha256"] == (sha(baseline.parent / "protocol.json") if name == "joint" else digest), "Checkpoint metadata")
                    state = checkpoint["state_dict"]
                    for key, value in state.items():
                        require(bool(torch.isfinite(value).all()), "Finite model")
                        if key not in trainable:
                            require(torch.equal(value, initial[key]), "Frozen weights changed")
                        elif step == (2400 if name == "joint" else 1200):
                            close(float((value-initial[key]).square().sum()), runtime["parameter_delta_squared"][key])
                net.load_state_dict(state, strict=True)
                actual_probs = {}
                with torch.inference_mode():
                    for sid, data in arrays.items():
                        for kind in ("damaged", "reference"):
                            x = torch.from_numpy(data[kind].copy()).permute(2, 0, 1).float()[None]/127.5-1
                            a = net(x).sigmoid()[0, 0].numpy().copy()
                            key = sid+"__"+kind
                            actual_probs[key] = a
                            err = float(abs(a-probs[key]).max())
                            maximum = max(maximum, err)
                            require(err < 5e-4, "CPU/GPU divergence")
                            for th in p["thresholds"]:
                                count = int(((a >= th) != (probs[key] >= th)).sum())
                                if count:
                                    flips.append(dict(run=name, step=step, key=key, threshold=th, pixels=count))
                            forwards += 1
                if name != "joint" and step in (800, 1200):
                    item = measure(actual_probs[name+"__damaged"], actual_probs[name+"__reference"], arrays[name]["truth"] > 0, .5)
                    cpu_gates[(name, step)] = criteria(item)
                    require(cpu_gates[(name, step)] == score["fit_passed"], "CPU affects detection gate")
                if step in (1200, 2400):
                    cpu_probs[name] = actual_probs
                print(dict(replayed=name, step=step, cpu_forwards=forwards, max_cpu_gpu_error=maximum), flush=True)
    repairs, assets = read(OUT / "repair_records.json"), read(OUT / "repair_assets.json")
    methods = ["joint_2400"] + [f"{sid}_{step:04d}" for sid in p["targets"] for step in (600, 1200)]
    require(set(summary["endpoints"]) == set(methods), "Endpoint set")
    expected = {(m, sid, t, k) for m in methods for sid in arrays for t in p["thresholds"] for k in ("damaged", "reference")}
    require(len(repairs) == 120 and len(assets) == 240 and {(r["method"], r["id"], r["threshold"], r["kind"]) for r in repairs} == expected, "Repair record keys")
    for path, value in assets.items():
        require(sha(ROOT / path) == value, "Repair asset hash")
    scored_repairs = {}
    for r in repairs:
        name, step = r["method"].rsplit("_", 1)
        folder = baseline if name == "joint" else OUT / name
        with np.load(folder / f"step_{step}/responses.npz") as probs:
            pred = probs[r["id"]+"__"+r["kind"]] >= r["threshold"]
        result, metrics = repair(arrays[r["id"]], pred, r["kind"])
        require(np.array_equal(np.array(Image.open(ROOT / r["mask_path"])), pred.astype(np.uint8)*255), "Saved predicted mask")
        require(np.array_equal(np.array(Image.open(ROOT / r["telea_path"])), result), "Telea pixel replay")
        for key, value in metrics.items():
            close(r[key], value)
        if r["threshold"] == .5 and r["kind"] == "damaged":
            scored_repairs[(r["method"], r["id"])] = metrics
    decision = {sid: all(read(OUT / sid / f"step_{step:04d}/scores.json")["fit_passed"] for step in (800, 1200)) for sid in p["targets"]}
    require(decision == summary["targets_passed"] and summary["both_single_fit_passed"] == all(decision.values()), "Sustained final decision")
    for sid in p["targets"]:
        for use_cpu in (False, True):
            if use_cpu:
                joint = repair(arrays[sid], cpu_probs["joint"][sid+"__damaged"] >= .5, "damaged")[1]
                single = repair(arrays[sid], cpu_probs[sid][sid+"__damaged"] >= .5, "damaged")[1]
            else:
                joint, single = scored_repairs[("joint_2400", sid)], scored_repairs[(f"{sid}_1200", sid)]
            flags = dict(full_mse_nonincrease_vs_joint=single["full_mse"] <= joint["full_mse"],
                normal_mse_nonincrease_vs_joint=single["normal_mse"] <= joint["normal_mse"],
                full_mse_nonincrease_vs_input=single["full_mse"] <= single["input_mse"])
            require(flags == summary["repair_comparison"][sid], "Repair decision replay / CPU robustness")
    verification = dict(status="passed", protocol_sha256=digest, summary_sha256=sha(OUT / "summary.json"),
        source_composites_replayed=6, segmentation_records=records, visibility_bin_records=visibility_records,
        cpu_forwards=forwards, cpu_gpu_max_abs_error=maximum, cpu_gpu_threshold_flips=sum(r["pixels"] for r in flips),
        threshold_flip_details=flips, cpu_detection_and_repair_gates_agree=True,
        repair_records=len(repairs), repair_pngs=len(assets), targets_passed=decision, production_changed=False)
    (OUT / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    print(verification, flush=True)


if __name__ == "__main__":
    main()
