"""Independent small-fit verifier; never imports its sampler/trainer/scorer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
OUT = ROOT / "artifacts/evaluations/scratch_smallfit_20261020"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected):
    import numpy as np
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), "Dictionary keys differ")
        for key in expected:
            close(actual[key], expected[key])
    elif isinstance(expected, list):
        require(len(actual) == len(expected), "List lengths differ")
        for a, b in zip(actual, expected):
            close(a, b)
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        require(np.isclose(actual, expected, atol=1e-10, rtol=1e-10), f"Numeric mismatch: {actual} != {expected}")
    else:
        require(actual == expected, "Value mismatch")


def main():
    import copy
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from photo_revival.learned_scratch_detection import _load_model
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    p, d = read(OUT / "protocol.json"), read(OUT / "dataset.json")
    require(digest(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(), "Protocol digest")
    for path, sha in {**p["dependencies"], **d["input_sha256"], **d["assets"]}.items():
        require(digest(ROOT / path) == sha, "Changed dependency/data: " + path)
    parent = read(ROOT / "artifacts/evaluations/native512_method_comparison_20261020/protocol.json")
    pool = {r["record_id"]: r for r in parent["train"]}
    require(len(d["samples"]) == 30 and len({r["row"]["source_id"] for r in d["samples"]}) == 30, "Sampling matrix")
    require(len({r["row"]["content_group"] for r in d["samples"]}) == 30, "Content overlap")
    require(len({r["row"]["source_content_hash"] for r in d["samples"]}) == 30, "Identical reference overlap")
    forbidden = {r["source_id"] for r in parent["dev"] + parent["confirmation"]}
    samples = {}
    for row in d["samples"]:
        close(row["row"], pool[row["row"]["record_id"]])
        require(row["row"]["source_id"] not in forbidden, "Evaluation source leaked")
        samples[row["id"]] = {}
        for key, source_key in (("reference", "clean_path"), ("damaged", "degraded_path"), ("truth", "mask_path")):
            mode = "L" if key == "truth" else "RGB"
            original = np.array(Image.open(ROOT / row["row"][source_key]).convert(mode))
            crop = np.array(Image.open(ROOT / row["paths"][key]).convert(mode))
            x, y, x2, y2 = row["bbox"]
            require(np.array_equal(original[y:y2, x:x2], crop), "Crop pixels altered")
            require(crop.shape[:2] == (256, 256), "Crop shape")
            samples[row["id"]][key] = crop
        data = samples[row["id"]]
        truth = data["truth"] > 0
        require(np.array_equal(data["reference"][~truth], data["damaged"][~truth]), "Unlabelled changes")
        st = cv2.dilate(cv2.Canny(np.array(Image.fromarray(data["reference"]).convert("L")), 50, 150),
                        np.ones((3, 3), np.uint8)) > 0
        require(np.array_equal(st, np.array(Image.open(ROOT / row["paths"]["structure"])) > 0), "Structure negative mismatch")
    for category in ("dark", "bright", "weak", "thin_proxy", "structure"):
        for group, n in (("fit", 4), ("probe", 2)):
            require(sum(r["category"] == category and r["group"] == group for r in d["samples"]) == n, "Bucket count")
    initial = torch.load(ROOT / p["initial_checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
    folders, runtimes, checkpoints = [OUT / "initial"], {}, {"initial": initial}
    for arm in p["arms"]:
        runtime = read(OUT / arm / "runtime.json")
        logs = read(OUT / arm / "training_log.json")
        require(digest(OUT / arm / "training_log.json") == runtime["training_log_sha256"], "Training log digest")
        require(digest(OUT / arm / "final.pt") == runtime["checkpoint_sha256"], "Checkpoint digest")
        checkpoint = torch.load(OUT / arm / "final.pt", map_location="cpu", weights_only=True)
        require(checkpoint["protocol_sha256"] == digest(OUT / "protocol.json"), "Checkpoint protocol")
        require(checkpoint["epochs"] == runtime["final_epoch"] and checkpoint["steps"] == runtime["steps"] == len(logs), "Update count")
        require(len(logs) == 20 * runtime["final_epoch"], "Incomplete epoch")
        for index, (log, job) in enumerate(zip(logs, p["schedule"]), 1):
            require(log["step"] == index and log["id"] == job["id"] and log["epoch"] == job["epoch"], "Changed schedule")
            require(np.isfinite([log["positive_loss"], log["negative_loss"], log["grad_norm"]]).all(), "Nonfinite log")
            require(log["positive_loss"] > 0 and (log["negative_loss"] > 0 if arm == "paired_structure" else log["negative_loss"] == 0), "Loss arm")
        net = copy.deepcopy(_load_model()[0])
        bn = set()
        for name, layer in net.named_modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                bn.update(name+"."+k for k, _ in layer.named_parameters())
        names = sorted(set(dict(net.named_parameters())) - bn)
        require(names == runtime["trainable_names"], "Training scope")
        frozen, deltas = hashlib.sha256(), {}
        for name, value in initial.items():
            final = checkpoint["state_dict"][name]
            require(torch.isfinite(final).all().item(), "Nonfinite state")
            if name not in names:
                require(torch.equal(value, final), "Frozen parameter/statistic changed")
                frozen.update(name.encode())
                frozen.update(value.numpy().tobytes())
            else:
                deltas[name] = float((value-final).square().sum())
        require(frozen.hexdigest() == runtime["frozen_before"] == runtime["frozen_after"], "Normalization digest")
        close(sum(deltas.values())**.5, runtime["parameter_delta_l2"])
        close(sum(v for k, v in deltas.items() if k.startswith("down_path."))**.5, runtime["encoder_delta_l2"])
        require(runtime["encoder_delta_l2"] > 0, "Encoder unchanged")
        require(runtime["peak_gpu_reserved_GiB"] <= 6.5 and runtime["min_available_ram_GiB"] >= 4, "Resource limits")
        folders += [OUT / arm / f"epoch_{e:03d}" for e in runtime["assessments"]]
        runtimes[arm], checkpoints[arm] = runtime, checkpoint["state_dict"]
    count = 0
    for folder in folders:
        scores = read(folder / "scores.json")
        require(digest(folder / "responses.npz") == scores["responses_sha256"], "Response digest")
        require(scores["protocol_sha256"] == digest(OUT / "protocol.json") and not scores["inference_uses_truth"], "Inference binding")
        with np.load(folder / "responses.npz") as responses:
            require(set(responses.files) == {r["id"]+"__"+kind for r in d["samples"] for kind in ("damaged", "reference")}, "Response completeness")
            expected_records = []
            for threshold in p["thresholds"]:
                for row in d["samples"]:
                    pred = responses[row["id"]+"__damaged"] >= threshold
                    truth = samples[row["id"]]["truth"] > 0
                    tp, fp = np.count_nonzero(pred & truth), np.count_nonzero(pred & ~truth)
                    fn, tn = np.count_nonzero(~pred & truth), np.count_nonzero(~pred & ~truth)
                    expected_records.append(dict(id=row["id"], group=row["group"], category=row["category"], threshold=threshold,
                        tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn),
                        f1=2*tp/(2*tp+fp+fn), normal_fpr=fp/(fp+tn), coverage=float(pred.mean()),
                        reference_coverage=float((responses[row["id"]+"__reference"] >= threshold).mean())))
            close(scores["records"], expected_records)
            count += len(expected_records)
            groups = {}
            for threshold in p["thresholds"]:
                groups[f"{threshold:.2f}"] = {}
                for group in ("fit", "probe"):
                    part = [r for r in expected_records if r["group"] == group and r["threshold"] == threshold]
                    tp, fp = sum(r["tp"] for r in part), sum(r["fp"] for r in part)
                    groups[f"{threshold:.2f}"][group] = dict(pixel_precision=tp/(tp+fp) if tp+fp else 0.,
                        macro_recall=float(np.mean([r["recall"] for r in part])),
                        macro_f1=float(np.mean([r["f1"] for r in part])),
                        normal_fpr=sum(r["fp"] for r in part)/sum(r["fp"]+r["tn"] for r in part),
                        fraction_cases_f1_ge_085=float(np.mean([r["f1"] >= .85 for r in part])),
                        reference_coverage=float(np.mean([r["reference_coverage"] for r in part])))
            close(scores["groups"], groups)
            fit, c = groups["0.50"]["fit"], p["fit_criteria"]
            passed = fit["pixel_precision"] >= c["pixel_precision_min"] and fit["macro_recall"] >= c["macro_recall_min"] and fit["macro_f1"] >= c["macro_f1_min"] and fit["fraction_cases_f1_ge_085"] >= c["fraction_cases_f1_ge_085_min"]
            require(passed == scores["fit_criterion_met"], "Fit criterion")
    for arm, runtime in runtimes.items():
        results = [read(OUT / arm / f"epoch_{e:03d}/scores.json")["fit_criterion_met"] for e in runtime["assessments"]]
        stop = next((i for i in range(1, len(results)) if results[i-1] and results[i]), None)
        require((stop is not None) == runtime["early_stopped"], "Early-stop decision")
        require(stop == len(results)-1 if stop is not None else runtime["final_epoch"] == max(p["epochs"]), "Wrong stopping point")
    replay, max_error, flips = 0, 0., 0
    for method, state in checkpoints.items():
        net = copy.deepcopy(_load_model()[0]).float().eval()
        net.load_state_dict(state, strict=True)
        folder = OUT / "initial" if method == "initial" else OUT / method / f'epoch_{runtimes[method]["final_epoch"]:03d}'
        with np.load(folder / "responses.npz") as responses, torch.inference_mode():
            for row in d["samples"]:
                for kind in ("damaged", "reference"):
                    image = np.array(Image.fromarray(samples[row["id"]][kind]).convert("L"))
                    x = torch.from_numpy(image).float()[None, None]/127.5-1
                    actual = net(x).sigmoid()[0, 0].numpy()
                    stored = responses[row["id"]+"__"+kind]
                    error = float(np.max(np.abs(actual-stored)))
                    require(error <= 5e-5, "Independent CPU/GPU response mismatch")
                    for threshold in (.5, .78):
                        different = (actual >= threshold) != (stored >= threshold)
                        require(not np.any(different & (abs(stored-threshold) > 5e-5)), "Threshold flip outside float tolerance")
                        flips += int(different.sum())
                    max_error, replay = max(max_error, error), replay+1
        del net
        print(json.dumps(dict(phase="replay", method=method, checked=replay, max_error=max_error)), flush=True)
    repairs = read(OUT / "repair_records.json")
    require(len(repairs) == 3*30*2*2, "Repair matrix incomplete")
    require(len({(r["method"], r["id"], r["threshold"], r["kind"]) for r in repairs}) == len(repairs), "Duplicate repair")
    for path, sha in read(OUT / "repair_assets.json").items():
        require(digest(ROOT / path) == sha, "Repair asset changed")
    response_sets = {}
    for method in checkpoints:
        folder = OUT / "initial" if method == "initial" else OUT / method / f'epoch_{runtimes[method]["final_epoch"]:03d}'
        response_sets[method] = np.load(folder / "responses.npz")
    for row in repairs:
        data = samples[row["id"]]
        mask = response_sets[row["method"]][row["id"]+"__"+row["kind"]] >= row["threshold"]
        require(np.array_equal(np.array(Image.open(ROOT / row["mask_path"])) > 0, mask), "Repair mask mismatch")
        source = data[row["kind"]]
        expected = source.copy()
        if mask.any():
            filled = cv2.inpaint(source, mask.astype(np.uint8)*255, 3., cv2.INPAINT_TELEA)
            expected[mask] = filled[mask]
        actual = np.array(Image.open(ROOT / row["telea_path"]).convert("RGB"))
        require(np.array_equal(actual, expected), "Telea output mismatch")
        require(np.array_equal(actual[~mask], source[~mask]), "Modified outside prediction")
        error = (actual.astype(np.int64)-data["reference"].astype(np.int64))**2
        truth = data["truth"] > 0
        for key, value in dict(full_mse=error.mean(), masked_mse=error[truth].mean(),
                               normal_mse=error[~truth].mean(),
                               input_mse=((source.astype(np.int64)-data["reference"].astype(np.int64))**2).mean()).items():
            close(row[key], float(value))
    for row in read(OUT / "contrast_records.json"):
        data = samples[row["id"]]
        delta = np.array(Image.fromarray(data["damaged"]).convert("L"), np.int16)-np.array(Image.fromarray(data["reference"]).convert("L"), np.int16)
        truth = data["truth"] > 0
        region = truth & {"dark": delta <= -3, "bright": delta >= 3, "weak": abs(delta) < 3, "gray_identical": delta == 0}[row["kind"]]
        pred = response_sets[row["method"]][row["id"]+"__damaged"] >= row["threshold"]
        require(row["pixels"] == int(region.sum()) and row["detected"] == int((region & pred).sum()), "Contrast counts")
    summary = read(OUT / "summary.json")
    require(summary["diagnostic_only"] and not summary["production_changed"], "Diagnostic semantics")
    for method, data in summary["methods"].items():
        folder = OUT / "initial" if method == "initial" else OUT / method / f'epoch_{runtimes[method]["final_epoch"]:03d}'
        scores = read(folder / "scores.json")
        close(data["fixed05"], scores["groups"]["0.50"])
        close(data["fixed078"], scores["groups"]["0.78"])
        require(data["epoch"] == scores["epoch"] and data["fit_criterion_met"] == scores["fit_criterion_met"], "Summary state")
        for group in ("fit", "probe"):
            for kind in ("damaged", "reference"):
                part = [r for r in repairs if r["method"] == method and r["group"] == group and r["kind"] == kind and r["threshold"] == .5]
                close(data["repair"][group][kind], {k: float(np.mean([r[k] for r in part])) for k in ("full_mse", "input_mse", "masked_mse", "normal_mse")})
    result = dict(status="passed", protocol_sha256=digest(OUT / "protocol.json"),
                  summary_sha256=digest(OUT / "summary.json"), verified_crop_sources=30,
                  checked_segmentation_records=count, independent_forward_replays=replay,
                  cpu_gpu_max_absolute_error=max_error, cpu_gpu_threshold_flips_within_tolerance=flips,
                  checked_repair_records=len(repairs), all_repairs_mask_only=True,
                  training_scope_and_schedule_verified=True, probe_not_a_new_blind_test=True)
    (OUT / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
