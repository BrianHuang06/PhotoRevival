"""Independent replay of frozen pixels, metrics, checkpoints, and predicted-mask repair."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
OUT = ROOT / "artifacts/evaluations/scratch_single_pair_20261021"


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


def criteria(r):
    return (r["precision"] >= .9 and r["recall"] >= .9 and r["f1"] >= .9 and
            r["normal_fpr"] <= .005 and r["reference_coverage"] <= .001 and
            r["reference_at_support"] <= .01)


def main():
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from photo_revival.learned_scratch_detection import _load_model
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    p, d = read(OUT / "protocol.json"), read(OUT / "dataset.json")
    require(sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(), "Protocol digest")
    for path, digest in {**p["dependencies"], **d["assets"], **d["input_sha256"]}.items():
        require(sha(ROOT / path) == digest, "Changed dependency: " + path)
    require(p["single_schedule"] == ["fit_weak_04"]*1200, "Single schedule")
    require(p["single_checks"] == [0, 50, 100, 200, 400, 800, 1200], "Single checks")
    require(p["single_decision_steps"] == [800, 1200] and p["thresholds"] == [.5, .78], "Fixed decisions")
    require(p["four_checks"] == [0, 200, 400, 800, 1600, 2400] and p["four_decision_steps"] == [1600, 2400], "Expansion checks")
    require(len(p["four_schedule"]) == 2400, "Four budget")
    for i in range(0, 2400, 4):
        require(set(p["four_schedule"][i:i+4]) == set(p["four_ids"]), "Four schedule balance")
    require(p["criteria"] == dict(precision_min=.9, recall_min=.9, f1_min=.9, normal_fpr_max=.005,
                                  reference_coverage_max=.001, reference_at_support_max=.01), "Gates")
    selection = read(OUT / "selection.json")
    chosen = sorted([r for r in selection["candidates"] if r["rgb_identical"] == 0],
                    key=lambda r: (-r["median_max_rgb"], r["id"]))[0]
    require(chosen["id"] == p["single_id"] == selection["selected"], "Selection replay")
    arrays = {}
    for row in d["samples"]:
        require(row["row"]["source_id"] not in d["forbidden_eval_sources_sorted"], "Forbidden source")
        data = {}
        x, y, x2, y2 = row["bbox"]
        for key, source in (("reference", "clean_path"), ("damaged", "degraded_path"), ("truth", "mask_path")):
            mode = "L" if key == "truth" else "RGB"
            data[key] = np.array(Image.open(ROOT / row["paths"][key]).convert(mode))
            full = np.array(Image.open(ROOT / row["row"][source]).convert(mode))
            require(np.array_equal(data[key], full[y:y2, x:x2]), "Pixel alignment")
        mask = data["truth"] > 0
        alpha = np.array(Image.open(ROOT / row["row"]["alpha_path"]).convert("L"))[y:y2, x:x2]
        require(np.array_equal(mask, alpha > 0), "Original alpha support")
        color = read(ROOT / row["row"]["metadata_path"])["degradation"]["operation"]["color_rgb"]
        replay = np.array(Image.composite(Image.new("RGB", (256, 256), tuple(color)),
                                         Image.fromarray(data["reference"]), Image.fromarray(alpha)))
        require(np.array_equal(data["damaged"], replay), "Synthetic replay")
        require(np.array_equal(data["damaged"][~mask], data["reference"][~mask]), "Outside-support equality")
        lum = np.array(Image.fromarray(data["reference"]).convert("L"))
        edges = cv2.dilate(cv2.Canny(lum, 50, 150), np.ones((3, 3), np.uint8)) > 0
        require(np.array_equal(edges, np.array(Image.open(ROOT / row["paths"]["structure"])) > 0), "Negative structure")
        if row["id"] == p["single_id"]:
            change = abs(data["damaged"].astype(np.int16)-data["reference"].astype(np.int16)).max(2)
            require(bool((change[mask] > 0).all()), "Identical RGB support in selected crop")
            close(chosen["median_max_rgb"], float(np.median(change[mask])))
        arrays[row["id"]] = data
    require(len(arrays) == 6 and len({r["row"]["source_id"] for r in d["samples"]}) == 6, "Source count")
    initial = torch.load(ROOT / p["initial_checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
    initial["first.1.weight"] = initial["first.1.weight"] * torch.tensor([.299, .587, .114])[None, :, None, None]
    require(state_sha(initial) == p["initial_state_sha256"], "Expanded initialization")
    net = copy.deepcopy(_load_model()[0]).float().cpu().eval()
    original = net.first[1]
    net.first[1] = torch.nn.Conv2d(3, original.out_channels, original.kernel_size, stride=original.stride,
                                  padding=original.padding, dilation=original.dilation, groups=original.groups,
                                  bias=original.bias is not None, padding_mode=original.padding_mode)
    net.eval()
    expansion = read(OUT / "expansion_decision.json")
    gate = {a: all(read(OUT / a / f"step_{s:04d}/scores.json")["fit_passed"] for s in (800, 1200)) for a in p["arms"]}
    chosen_arm = next((a for a in p["arms"] if gate[a]), None)
    require(expansion == dict(single_passed=gate, expansion_arm=chosen_arm, expanded=chosen_arm is not None), "Expansion rule")
    runs = p["arms"] + (["four_pairs"] if chosen_arm else [])
    summary = read(OUT / "summary.json")
    count = forwards = flips = 0
    maximum = 0.
    first_responses = None
    for name in runs:
        folder = OUT / name
        runtime = read(folder / "runtime.json")
        schedule = p["four_schedule"] if name == "four_pairs" else p["single_schedule"]
        checks = p["four_checks"] if name == "four_pairs" else p["single_checks"]
        ids = p["four_ids"] if name == "four_pairs" else [p["single_id"]]
        require(runtime["arm"] == (chosen_arm if name == "four_pairs" else name), "Run arm")
        logs = read(folder / "training_log.json")
        require([r["id"] for r in logs] == schedule and [r["step"] for r in logs] == list(range(1, len(schedule)+1)), "Training order")
        require(runtime["steps"] == len(schedule) and runtime["initial_state_sha256"] == p["initial_state_sha256"], "Run budget/init")
        require(sha(folder / "training_log.json") == runtime["training_log_sha256"], "Log hash")
        require(sha(folder / "final.pt") == runtime["checkpoint_sha256"] == runtime["decision_checkpoints"][str(checks[-1])], "Final checkpoint hash")
        require(runtime["min_available_ram_GiB"] >= 4 and runtime["peak_gpu_reserved_GiB"] <= 6.5, "Resource limits")
        for step in checks:
            sf = folder / f"step_{step:04d}"
            scores = read(sf / "scores.json")
            require(scores["step"] == step and scores["fit_ids"] == ids, "Score metadata")
            require(scores["responses_sha256"] == sha(sf / "responses.npz") and not scores["inference_uses_truth"], "Response provenance")
            require(scores["protocol_sha256"] == sha(OUT / "protocol.json"), "Score protocol")
            with np.load(sf / "responses.npz") as probs:
                require(set(probs.files) == {sid+"__"+k for sid in arrays for k in ("damaged", "reference")}, "Response keys")
                require(len(scores["records"]) == 12, "Score record count")
                if step == 0:
                    if first_responses is None:
                        first_responses = {k: probs[k].copy() for k in probs.files}
                    for key in probs.files:
                        require(np.array_equal(first_responses[key], probs[key]), "Initial inference differs")
                for r in scores["records"]:
                    mask = arrays[r["id"]]["truth"] > 0
                    a, b = probs[r["id"]+"__damaged"], probs[r["id"]+"__reference"]
                    require(a.shape == b.shape == (256, 256) and np.isfinite(a).all() and np.isfinite(b).all(), "Invalid response")
                    require(bool(((a >= 0)&(a <= 1)&(b >= 0)&(b <= 1)).all()), "Probability range")
                    pred, ref = a >= r["threshold"], b >= r["threshold"]
                    tp, fp, fn, tn = [int(z.sum()) for z in (pred&mask, pred&~mask, ~pred&mask, ~pred&~mask)]
                    vals = dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn),
                        f1=2*tp/(2*tp+fp+fn), normal_fpr=fp/(fp+tn), coverage=float(pred.mean()),
                        reference_coverage=float(ref.mean()), reference_at_support=float(ref[mask].mean()),
                        separated_support=float((pred&~ref)[mask].mean()), damaged_support_probability=float(a[mask].mean()),
                        reference_support_probability=float(b[mask].mean()), support_probability_gap=float((a[mask]-b[mask]).mean()),
                        support_rank_fraction=float((a[mask]>b[mask]).mean()), prediction_pair_disagreement=float((pred!=ref).mean()))
                    for key, value in vals.items():
                        close(r[key], value)
                    require(r["criteria_passed"] == criteria(vals), "Per-case gate")
                    require(r["role"] == ("fit" if r["id"] in ids else "observation"), "Sample role")
                    count += 1
                require(scores["fit_passed"] == all(criteria(r) for r in scores["records"] if r["id"] in ids and r["threshold"] == .5), "Run gate")
                if step in (0, checks[-2], checks[-1]):
                    state = initial
                    if step:
                        cp = folder / f"step_{step:04d}.pt"
                        require(sha(cp) == runtime["decision_checkpoints"][str(step)], "Decision checkpoint hash")
                        obj = torch.load(cp, map_location="cpu", weights_only=True)
                        require(obj["step"] == step and obj["protocol_sha256"] == sha(OUT / "protocol.json"), "Checkpoint metadata")
                        state = obj["state_dict"]
                        for key, value in state.items():
                            require(bool(torch.isfinite(value).all()), "Invalid state")
                            if key not in runtime["trainable_names"]:
                                require(torch.equal(value, initial[key]), "Frozen state changed")
                            elif step == checks[-1]:
                                close(runtime["parameter_delta_squared"][key], float((value-initial[key]).square().sum()))
                    net.load_state_dict(state, strict=True)
                    with torch.inference_mode():
                        for sid, data in arrays.items():
                            for kind in ("damaged", "reference"):
                                x = torch.from_numpy(data[kind].copy()).permute(2, 0, 1).float()[None]/127.5-1
                                actual = net(x).sigmoid()[0, 0].numpy()
                                saved = probs[sid+"__"+kind]
                                err = float(abs(actual-saved).max())
                                maximum = max(maximum, err)
                                require(err < 5e-4, "CPU/GPU response divergence")
                                for th in p["thresholds"]:
                                    flips += int(((actual >= th) != (saved >= th)).sum())
                                forwards += 1
                    print(dict(replayed=name, step=step, forwards=forwards, max_cpu_gpu_error=maximum, threshold_flips=flips), flush=True)
            if step in (0, checks[-1]):
                require(summary["endpoints"][f"{name}_{step:04d}"] == scores, "Summary endpoint mismatch")
    # Decisions above are based on GPU responses. Report any CPU boundary flips explicitly.
    repairs = read(OUT / "repair_records.json")
    require(len(repairs) == len(runs)*2*6*2*2, "Repair count")
    assets = read(OUT / "repair_assets.json")
    for path, digest in assets.items():
        require(sha(ROOT / path) == digest, "Repair asset hash")
    for r in repairs:
        name, step = r["method"].rsplit("_", 1)
        with np.load(OUT / name / f"step_{step}/responses.npz") as probs:
            mask = probs[r["id"]+"__"+r["kind"]] >= r["threshold"]
        data = arrays[r["id"]]
        source = data[r["kind"]]
        actual = source.copy()
        if mask.any():
            filled = cv2.inpaint(source, mask.astype(np.uint8)*255, 3., cv2.INPAINT_TELEA)
            actual[mask] = filled[mask]
        require(np.array_equal(mask.astype(np.uint8)*255, np.array(Image.open(ROOT / r["mask_path"]))), "Saved predicted mask")
        require(np.array_equal(actual, np.array(Image.open(ROOT / r["telea_path"]))), "Telea replay")
        require(np.array_equal(actual[~mask], source[~mask]), "Outside-prediction writeback")
        truth = data["truth"] > 0
        err = (actual.astype(np.int32)-data["reference"].astype(np.int32))**2
        for k, v in dict(full_mse=float(err.mean()), masked_mse=float(err[truth].mean()), normal_mse=float(err[~truth].mean()),
                         input_mse=float(((source.astype(np.int32)-data["reference"].astype(np.int32))**2).mean())).items():
            close(r[k], v)
    four_passed = (all(read(OUT / "four_pairs" / f"step_{s:04d}/scores.json")["fit_passed"] for s in (1600, 2400)) if chosen_arm else None)
    require(summary["decision"] == {**expansion, "four_passed": four_passed}, "Final decision")
    report = dict(status="passed", protocol_sha256=sha(OUT / "protocol.json"), summary_sha256=sha(OUT / "summary.json"),
        source_composites_replayed=6, segmentation_records=count, cpu_forwards=forwards,
        cpu_gpu_max_abs_error=maximum, cpu_gpu_threshold_flips=flips, repair_records=len(repairs), repair_pngs=len(assets),
        decision=summary["decision"], production_changed=False)
    (OUT / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
