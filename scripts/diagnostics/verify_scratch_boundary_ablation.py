"""Independent pixel, metric, model and repair replay; no trainer imports."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
OUT = ROOT / "artifacts/evaluations/scratch_boundary_ablation_20261021"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(value, message):
    if not value:
        raise AssertionError(message)


def close(a, b):
    import numpy as np
    require(bool(np.isclose(a, b, atol=1e-9, rtol=1e-9)), f"Numeric mismatch {a} vs {b}")


def state_sha(state):
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def bands(truth):
    """Explicit integer offsets, independent of training's distance transform."""
    import numpy as np
    padded = np.pad(truth, 3, constant_values=False)
    exterior = np.zeros_like(truth)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            if dx*dx+dy*dy <= 9:
                exterior |= padded[3+dy:259+dy, 3+dx:259+dx]
    bg = np.pad(~truth, 1, constant_values=False)
    inner = truth & (bg[:-2, 1:-1] | bg[2:, 1:-1] | bg[1:-1, :-2] | bg[1:-1, 2:])
    return exterior & ~truth, inner


def criteria(r):
    return (r["precision"] >= .9 and r["recall"] >= .9 and r["f1"] >= .9 and
            r["normal_fpr"] <= .005 and r["reference_coverage"] <= .001 and r["reference_at_support"] <= .01)


def measure(a, b, truth, th):
    ring, inner = bands(truth)
    pred, ref = a >= th, b >= th
    tp, fp, fn, tn = [int(x.sum()) for x in (pred&truth, pred&~truth, ~pred&truth, ~pred&~truth)]
    result = dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/(tp+fp) if tp+fp else 0.,
        recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn), normal_fpr=fp/(fp+tn), coverage=float(pred.mean()),
        reference_coverage=float(ref.mean()), reference_at_support=float(ref[truth].mean()),
        band_fp=int((pred&ring).sum()), band_pixels=int(ring.sum()), inner_recall=float(pred[inner].mean()),
        inner_pixels=int(inner.sum()))
    result["criteria_passed"] = criteria(result)
    return result


def repair(data, mask, kind):
    import cv2
    import numpy as np
    source, truth = data[kind], data["truth"] > 0
    result = source.copy()
    if mask.any():
        filled = cv2.inpaint(source, mask.astype(np.uint8)*255, 3., cv2.INPAINT_TELEA)
        result[mask] = filled[mask]
    require(np.array_equal(result[~mask], source[~mask]), "Writeback outside prediction")
    error = (result.astype(np.int32)-data["reference"].astype(np.int32))**2
    return result, dict(full_mse=float(error.mean()), masked_mse=float(error[truth].mean()), normal_mse=float(error[~truth].mean()),
        input_mse=float(((source.astype(np.int32)-data["reference"].astype(np.int32))**2).mean()))


def decide(scores, repairs, ids):
    gates = {}
    for sid in ids:
        a, b = scores["control"][sid], scores["boundary"][sid]
        gates[sid] = dict(high_fit=criteria(b), recall_preserved=b["recall"] >= a["recall"]-.02,
            precision_nondecrease=b["precision"] >= a["precision"], f1_nondecrease=b["f1"] >= a["f1"],
            normal_fpr_nonincrease=b["normal_fpr"] <= a["normal_fpr"],
            normal_repair_mse_nonincrease=repairs["boundary"][sid]["normal_mse"] <= repairs["control"][sid]["normal_mse"])
    old = sum(scores["control"][sid]["band_fp"] for sid in ids)
    new = sum(scores["boundary"][sid]["band_fp"] for sid in ids)
    collective = dict(band_fp_at_least_halved=new <= old*.5,
        mean_full_repair_mse_nonincrease=sum(repairs["boundary"][sid]["full_mse"] for sid in ids) <= sum(repairs["control"][sid]["full_mse"] for sid in ids))
    return dict(gates=gates, collective_gates=collective, band_fp_control=old, band_fp_boundary=new,
                passes_screen=all(all(v.values()) for v in gates.values()) and all(collective.values()))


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
    require(digest == (OUT / "protocol.sha256").read_text(), "Protocol digest")
    for path, value in {**p["dependencies"], **d["assets"], **d["input_sha256"]}.items():
        require(sha(ROOT / path) == value, "Changed dependency: "+path)
    control = ROOT / p["control_folder"]
    old = read(control.parent / "protocol.json")
    require(p["control_reused"] and p["schedule"] == old["four_schedule"], "Archived control / schedule")
    require(p["fit_ids"] == old["four_ids"] and len(p["schedule"]) == 2400, "Training set / budget")
    for sid in p["fit_ids"]:
        require(p["schedule"].count(sid) == 600, "Per-case exposure")
    for key in ("training", "seed", "initial_checkpoint", "initial_sha256", "initial_state_sha256", "frozen_state_sha256", "repair", "first_conv_coefficients"):
        require(p[key] == old[key], "Unmatched setting: "+key)
    require(p["checks"] == [0, 200, 400, 800, 1600, 2400] and p["thresholds"] == [.5, .78], "Fixed checks")
    require(p["primary_step"] == 2400 and p["primary_threshold"] == .5, "Fixed endpoint")
    require(p["boundary_weight"] == .5 and p["boundary_radius"] == 3, "Fixed band term")
    require(p["screen"]["recall_drop_max"] == .02 and p["screen"]["boundary_fp_reduction_min"] == .5, "Fixed screen")
    require(p["criteria"] == dict(precision_min=.9, recall_min=.9, f1_min=.9, normal_fpr_max=.005,
        reference_coverage_max=.001, reference_at_support_max=.01), "Original criteria")
    require(sha(ROOT / p["initial_checkpoint"]) == p["initial_sha256"], "Initial file")
    arrays = {}
    audit = {r["id"]: r for r in read(OUT / "band_audit.json")["records"]}
    for row in d["samples"]:
        require(row["row"]["source_id"] not in d["forbidden_eval_sources_sorted"], "Forbidden source")
        data = {}
        x, y, x2, y2 = row["bbox"]
        for key, source in (("reference", "clean_path"), ("damaged", "degraded_path"), ("truth", "mask_path")):
            mode = "L" if key == "truth" else "RGB"
            data[key] = np.array(Image.open(ROOT / row["paths"][key]).convert(mode))
            full = np.array(Image.open(ROOT / row["row"][source]).convert(mode))
            require(np.array_equal(data[key], full[y:y2, x:x2]), "Crop pixel alignment")
        truth = data["truth"] > 0
        require(truth.shape == (256, 256), "Native shape")
        alpha = np.array(Image.open(ROOT / row["row"]["alpha_path"]).convert("L"))[y:y2, x:x2]
        require(np.array_equal(truth, alpha > 0), "Original alpha support")
        rgb = read(ROOT / row["row"]["metadata_path"])["degradation"]["operation"]["color_rgb"]
        replay = np.array(Image.composite(Image.new("RGB", (256, 256), tuple(rgb)), Image.fromarray(data["reference"]), Image.fromarray(alpha)))
        require(np.array_equal(replay, data["damaged"]), "Original composite replay")
        require(np.array_equal(data["damaged"][~truth], data["reference"][~truth]), "Normal pixels equal")
        lum = np.array(Image.fromarray(data["reference"]).convert("L"))
        edges = cv2.dilate(cv2.Canny(lum, 50, 150), np.ones((3, 3), np.uint8)) > 0
        require(np.array_equal(edges, np.array(Image.open(ROOT / row["paths"]["structure"])) > 0), "Structure negative")
        ring, inner = bands(truth)
        ar = audit[row["id"]]
        require(ar["truth_pixels"] == int(truth.sum()) and ar["exterior3_pixels"] == int(ring.sum()) and ar["inner1_pixels"] == int(inner.sum()), "Band counts")
        require(ar["exterior_overlap_truth"] == 0 and not (truth&ring).any(), "Band overlaps positive")
        for name, values in (("outer3", ring), ("inner1", inner)):
            require(np.array_equal(np.array(Image.open(ROOT / ar[name+"_path"])), values.astype(np.uint8)*255), "Band raster replay")
        arrays[row["id"]] = data
    require(len(arrays) == 6 and len({r["row"]["source_id"] for r in d["samples"]}) == 6, "Six distinct sources")
    initial = torch.load(ROOT / p["initial_checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
    initial["first.1.weight"] = initial["first.1.weight"] * torch.tensor([.299, .587, .114])[None, :, None, None]
    require(state_sha(initial) == p["initial_state_sha256"], "Expanded initial state")
    net = copy.deepcopy(_load_model()[0]).float().cpu().eval()
    conv = net.first[1]
    net.first[1] = torch.nn.Conv2d(3, conv.out_channels, conv.kernel_size, stride=conv.stride, padding=conv.padding,
        dilation=conv.dilation, groups=conv.groups, bias=conv.bias is not None, padding_mode=conv.padding_mode)
    net.eval()
    bn_names = {f"{n}.{k}" for n, m in net.named_modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for k, _ in m.named_parameters()}
    trainable = sorted(n for n, _ in net.named_parameters() if n not in bn_names)
    frozen = {n: v for n, v in initial.items() if n not in trainable}
    require(state_sha(frozen) == p["frozen_state_sha256"], "Frozen initial state")
    summary = read(OUT / "summary.json")
    require(summary["protocol_sha256"] == digest and summary["diagnostic_only"] and summary["control_reused"], "Summary metadata")
    require(not summary["production_changed"] and not summary["labels_changed"], "Scope")
    records = forwards = 0
    maximum = 0.
    flip_details, cpu_final, gpu_final, first = [], {}, {}, None
    runtimes = {}
    for arm in ("control", "boundary"):
        folder = control if arm == "control" else OUT / arm
        runtime, logs = read(folder / "runtime.json"), read(folder / "training_log.json")
        runtimes[arm] = runtime
        require([r["id"] for r in logs] == p["schedule"] and [r["step"] for r in logs] == list(range(1, 2401)), "Training order")
        require(runtime["steps"] == 2400 and runtime["initial_state_sha256"] == p["initial_state_sha256"], "Budget / initialization")
        require(sha(folder / "training_log.json") == runtime["training_log_sha256"], "Log hash")
        require(sorted(runtime["trainable_names"]) == trainable, "Trainable parameters")
        require(runtime["min_available_ram_GiB"] >= 4 and runtime["peak_gpu_reserved_GiB"] <= 6.5, "Resource limits")
        require(all(np.isfinite(r["grad_norm"]) and r["seconds"] >= 0 for r in logs), "Finite training")
        require(all(b["seconds"] >= a["seconds"] for a, b in zip(logs, logs[1:])), "Monotonic log time")
        if arm == "control":
            require(runtime["arm"] == "paired_support" and sha(folder / "final.pt") == runtime["checkpoint_sha256"], "Control loss / checkpoint")
        else:
            require(runtime["frozen_after"] == p["frozen_state_sha256"], "Frozen runtime")
            require(sha(folder / "optimizer_2400.pt") == runtime["optimizer_sha256"], "Optimizer hash")
            require(all(np.isfinite(r[k]) and r[k] >= 0 for r in logs for k in ("positive_original_loss", "boundary_loss", "negative_loss")), "Finite losses")
        for step in p["checks"]:
            score = read(OUT / arm / f"step_{step:04d}/scores.json")
            path = folder / f"step_{step:04d}/responses.npz"
            require(score["step"] == step and score["arm"] == arm and score["protocol_sha256"] == digest, "Score metadata")
            require(score["responses_path"] == path.relative_to(ROOT).as_posix() and score["responses_sha256"] == sha(path), "Response provenance")
            require(not score["inference_uses_truth"], "Inference scope")
            with np.load(path) as saved:
                probs = {k: saved[k] for k in saved.files}
            require(set(probs) == {sid+"__"+k for sid in arrays for k in ("damaged", "reference")}, "Response keys")
            require(all(v.shape == (256, 256) and np.isfinite(v).all() and ((v >= 0)&(v <= 1)).all() for v in probs.values()), "Valid responses")
            if step == 0:
                if first is None:
                    first = probs
                require(all(np.array_equal(first[k], v) for k, v in probs.items()), "Initial inference differs")
            require(len(score["records"]) == 12 and {(r["id"], r["threshold"]) for r in score["records"]} == {(sid, th) for sid in arrays for th in p["thresholds"]}, "Score record keys")
            for r in score["records"]:
                sid = r["id"]
                actual = measure(probs[sid+"__damaged"], probs[sid+"__reference"], arrays[sid]["truth"] > 0, r["threshold"])
                for k, value in actual.items():
                    close(r[k], value)
                require(r["role"] == ("fit" if sid in p["fit_ids"] else "observation"), "Sample role")
                records += 1
            require(score["fit_passed"] == all(criteria(r) for r in score["records"] if r["role"] == "fit" and r["threshold"] == .5), "Fit gate")
            if step == 2400:
                require(score == summary["endpoints"][arm], "Endpoint summary")
                gpu_final[arm] = {r["id"]: r for r in score["records"] if r["threshold"] == .5}
            if step in (1600, 2400) or (step == 0 and arm == "control"):
                state = initial
                if step:
                    cp = folder / ("final.pt" if arm == "control" and step == 2400 else f"step_{step:04d}.pt")
                    hashes = runtime["decision_checkpoints"] if arm == "control" else runtime["checkpoints"]
                    require(sha(cp) == hashes[str(step)], "Checkpoint hash")
                    obj = torch.load(cp, map_location="cpu", weights_only=True)
                    require(obj["step"] == step and obj["protocol_sha256"] == (sha(control.parent / "protocol.json") if arm == "control" else digest), "Checkpoint metadata")
                    state = obj["state_dict"]
                    for key, value in state.items():
                        require(bool(torch.isfinite(value).all()), "Finite model state")
                        if key not in trainable:
                            require(torch.equal(value, initial[key]), "Frozen state changed")
                        elif step == 2400:
                            close(float((value-initial[key]).square().sum()), runtime["parameter_delta_squared"][key])
                net.load_state_dict(state, strict=True)
                actual = {}
                with torch.inference_mode():
                    for sid, data in arrays.items():
                        for kind in ("damaged", "reference"):
                            key = sid+"__"+kind
                            x = torch.from_numpy(data[kind].copy()).permute(2, 0, 1).float()[None]/127.5-1
                            a = net(x).sigmoid()[0, 0].numpy().copy()
                            actual[key] = a
                            err = float(abs(a-probs[key]).max())
                            maximum = max(maximum, err)
                            require(err < 5e-4, "CPU/GPU divergence")
                            for th in p["thresholds"]:
                                flips = int(((a >= th) != (probs[key] >= th)).sum())
                                if flips:
                                    flip_details.append(dict(arm=arm, step=step, key=key, threshold=th, pixels=flips))
                            forwards += 1
                if step == 2400:
                    cpu_final[arm] = actual
                print(dict(replayed=arm, step=step, forwards=forwards, max_cpu_gpu_error=maximum), flush=True)
        require(sum(v for k, v in runtime["parameter_delta_squared"].items() if k.startswith("down_path.")) > 0, "Encoder updated")
    repairs, assets = read(OUT / "repair_records.json"), read(OUT / "repair_assets.json")
    require(len(repairs) == 48 and len(assets) == 96, "Repair count")
    expected = {(a, sid, t, k) for a in ("control", "boundary") for sid in arrays for t in p["thresholds"] for k in ("damaged", "reference")}
    require({(r["arm"], r["id"], r["threshold"], r["kind"]) for r in repairs} == expected, "Repair keys")
    for path, value in assets.items():
        require(sha(ROOT / path) == value, "Repair hash")
    repair_scores = {a: {} for a in ("control", "boundary")}
    for r in repairs:
        folder = control if r["arm"] == "control" else OUT / r["arm"]
        with np.load(folder / "step_2400/responses.npz") as probs:
            pred = probs[r["id"]+"__"+r["kind"]] >= r["threshold"]
        result, metrics = repair(arrays[r["id"]], pred, r["kind"])
        require(np.array_equal(np.array(Image.open(ROOT / r["mask_path"])), pred.astype(np.uint8)*255), "Saved mask")
        require(np.array_equal(np.array(Image.open(ROOT / r["telea_path"])), result), "Telea pixel replay")
        for k, value in metrics.items():
            close(r[k], value)
        if r["threshold"] == .5 and r["kind"] == "damaged":
            repair_scores[r["arm"]][r["id"]] = metrics
    decision = decide(gpu_final, repair_scores, p["fit_ids"])
    require(all(summary[k] == v for k, v in decision.items()), "Final screen replay")
    sustained = all(read(OUT / "boundary" / f"step_{step:04d}/scores.json")["fit_passed"] for step in (1600, 2400))
    require(summary["original_sustained_fit"] == sustained, "Sustained fit")
    cpu_scores, cpu_repairs = {}, {}
    for arm, probs in cpu_final.items():
        cpu_scores[arm], cpu_repairs[arm] = {}, {}
        for sid, data in arrays.items():
            a, b = probs[sid+"__damaged"], probs[sid+"__reference"]
            cpu_scores[arm][sid] = measure(a, b, data["truth"] > 0, .5)
            cpu_repairs[arm][sid] = repair(data, a >= .5, "damaged")[1]
    cpu_decision = decide(cpu_scores, cpu_repairs, p["fit_ids"])
    robust = all(cpu_decision[k] == decision[k] for k in ("gates", "collective_gates", "passes_screen"))
    require(robust, "CPU precision affects a final decision gate; investigate before reporting")
    verification = dict(status="passed", protocol_sha256=digest, summary_sha256=sha(OUT / "summary.json"),
        source_composites_replayed=6, band_masks_replayed=12, segmentation_records=records, cpu_forwards=forwards,
        cpu_gpu_max_abs_error=maximum, threshold_flip_details=flip_details,
        cpu_gpu_threshold_flips=sum(r["pixels"] for r in flip_details), cpu_final_gate_agreement=robust,
        repair_records=len(repairs), repair_pngs=len(assets), decision=decision, cpu_decision=cpu_decision,
        control_reused=True, production_changed=False)
    (OUT / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    print(verification, flush=True)


if __name__ == "__main__":
    main()
