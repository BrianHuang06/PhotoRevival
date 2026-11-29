"""Independent pixel/metric/model verifier; does not import the ablation trainer."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
OUT = ROOT / "artifacts/evaluations/scratch_color_ablation_20261021"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def close(a, b):
    import numpy as np
    if isinstance(b, dict):
        require(a.keys() == b.keys(), "Keys differ")
        for k in b:
            close(a[k], b[k])
    elif isinstance(b, list):
        require(len(a) == len(b), "Length differs")
        for x, y in zip(a, b):
            close(x, y)
    elif isinstance(b, (int, float)) and not isinstance(b, bool):
        require(np.isclose(a, b, atol=1e-10, rtol=1e-10), f"Numeric mismatch {a} != {b}")
    else:
        require(a == b, "Value differs")


def main():
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from photo_revival.learned_scratch_detection import _load_model
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    p, d = read(OUT / "protocol.json"), read(OUT / "dataset.json")
    require(sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(), "Protocol hash")
    for path, digest in {**p["dependencies"], **d["assets"], **d["input_sha256"]}.items():
        require(sha(ROOT / path) == digest, "Changed asset: " + path)
    prior = read(ROOT / "artifacts/evaluations/scratch_smallfit_20261020/protocol.json")
    require(p["schedule"] == prior["schedule"] and p["training"] == prior["training"], "Changed training conditions")
    require(len(p["schedule"]) == 1920 and p["primary_epoch"] == 96, "Training budget")
    require(len(d["samples"]) == 30, "Sample count")
    for key in ("source_id", "content_group", "source_content_hash"):
        require(len({r["row"][key] for r in d["samples"]}) == 30, "Source overlap")
    arrays = {}
    numeric_audit = {r["id"]: r for r in read(OUT / "audit/numeric_audit.json")["records"]}
    for row in d["samples"]:
        require(row["row"]["source_id"] not in d["forbidden_eval_sources_sorted"], "Forbidden evaluation source")
        data = {}
        x, y, x2, y2 = row["bbox"]
        for key, source in (("reference", "clean_path"), ("damaged", "degraded_path"), ("truth", "mask_path")):
            mode = "L" if key == "truth" else "RGB"
            data[key] = np.array(Image.open(ROOT / row["paths"][key]).convert(mode))
            full = np.array(Image.open(ROOT / row["row"][source]).convert(mode))
            require(np.array_equal(full[y:y2, x:x2], data[key]), "Altered crop")
        require(data["damaged"].shape == (256, 256, 3), "Native dimensions")
        mask = data["truth"] > 0
        a = np.array(Image.open(ROOT / row["row"]["alpha_path"]).convert("L"))[y:y2, x:x2]
        require(np.array_equal(mask, a > 0), "Alpha/mask mismatch")
        metadata = read(ROOT / row["row"]["metadata_path"])
        color = metadata["degradation"]["operation"]["color_rgb"]
        replay = np.array(Image.composite(Image.new("RGB", (256, 256), tuple(color)),
                                         Image.fromarray(data["reference"]), Image.fromarray(a)))
        require(np.array_equal(replay, data["damaged"]), "Composite mismatch")
        require(np.array_equal(data["damaged"][~mask], data["reference"][~mask]), "Outside-label changes")
        gray_ref = np.array(Image.fromarray(data["reference"]).convert("L"))
        dg = np.array(Image.fromarray(data["damaged"]).convert("L"), np.int16) - gray_ref.astype(np.int16)
        dr = abs(data["damaged"].astype(np.int16)-data["reference"].astype(np.int16)).max(2)
        for name, value in dict(support=mask.sum(), gray_identical=(mask & (dg==0)).sum(),
            rgb_identical=(mask & (dr==0)).sum(), gray_lost_but_rgb_changed=(mask & (dg==0) & (dr>0)).sum(),
            weak_gray=(mask & (abs(dg)<3)).sum(), rgb_change_below3=(mask & (dr<3)).sum(),
            median_abs_gray=np.median(abs(dg[mask])), median_max_rgb=np.median(dr[mask])).items():
            close(numeric_audit[row["id"]][name], float(value))
        structure = cv2.dilate(cv2.Canny(gray_ref, 50, 150), np.ones((3, 3), np.uint8)) > 0
        require(np.array_equal(structure, np.array(Image.open(ROOT / row["paths"]["structure"])) > 0), "Negative structure mask")
        arrays[row["id"]] = data
    initial = torch.load(ROOT / p["initial_checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
    expanded = {k: v.clone() for k, v in initial.items()}
    expanded["first.1.weight"] = initial["first.1.weight"] * torch.tensor(p["first_conv_coefficients"])[None, :, None, None]
    digest = hashlib.sha256()
    for n, v in expanded.items():
        digest.update(n.encode())
        digest.update(v.numpy().tobytes())
    require(digest.hexdigest() == p["expanded_initial_state_sha256"], "Expanded initialization hash")
    scores_all, responses_all, checkpoints = {}, {}, {}
    count = 0

    def aggregate(rows):
        tp, fp = sum(r["tp"] for r in rows), sum(r["fp"] for r in rows)
        return dict(pixel_precision=tp/(tp+fp) if tp+fp else 0.,
            macro_recall=float(np.mean([r["recall"] for r in rows])),
            macro_f1=float(np.mean([r["f1"] for r in rows])),
            normal_fpr=fp/sum(r["fp"]+r["tn"] for r in rows),
            fraction_cases_f1_ge_085=float(np.mean([r["f1"]>=.85 for r in rows])),
            reference_coverage=float(np.mean([r["reference_coverage"] for r in rows])))

    trainable_sets = []
    for arm in ("gray", "rgb"):
        runtime = read(OUT / arm / "runtime.json")
        logs = read(OUT / arm / "training_log.json")
        require(sha(OUT / arm / "training_log.json") == runtime["training_log_sha256"], "Training log hash")
        require(sha(OUT / arm / "final.pt") == runtime["checkpoint_sha256"], "Weight hash")
        require(runtime["steps"] == len(logs) == 1920 and runtime["final_epoch"] == 96, "Unequal updates")
        require([dict(epoch=r["epoch"], id=r["id"]) for r in logs] == p["schedule"], "Sample order changed")
        require(all(np.isfinite([r["positive_loss"], r["negative_loss"], r["grad_norm"]]).all() and r["negative_loss"]>0 for r in logs), "Invalid losses")
        require(runtime["initial_state_sha256"] == p["expanded_initial_state_sha256"], "Unequal initialization")
        require(runtime["frozen_before"] == runtime["frozen_after"], "BN changed")
        require(runtime["peak_gpu_reserved_GiB"] <= 6.5 and runtime["min_available_ram_GiB"] >= 4, "Resource limits")
        state = torch.load(OUT / arm / "final.pt", map_location="cpu", weights_only=True)["state_dict"]
        checkpoints[arm] = state
        trainable = set(runtime["trainable_names"])
        trainable_sets.append(trainable)
        require(trainable.issubset(state), "Invalid trainable names")
        for key in state:
            require(state[key].shape == expanded[key].shape and bool(torch.isfinite(state[key]).all()), "Invalid state")
            if key not in trainable:
                require(torch.equal(state[key], expanded[key]), "Frozen buffer/parameter changed")
            else:
                close(runtime["parameter_delta_squared"][key], float((state[key]-expanded[key]).square().sum()))
        require(sum(v for n, v in runtime["parameter_delta_squared"].items() if n.startswith("down_path."))>0, "Encoder not trained")
        for epoch in (0, 4, 8, 16, 32, 64, 96):
            folder = OUT / arm / f"epoch_{epoch:03d}"
            scores = read(folder / "scores.json")
            require(sha(folder / "responses.npz") == scores["responses_sha256"], "Response hash")
            require(scores["protocol_sha256"] == sha(OUT / "protocol.json") and not scores["inference_uses_truth"], "Score provenance")
            with np.load(folder / "responses.npz") as probs:
                require(len(probs.files) == 60, "Response count")
                require(len(scores["records"]) == 390, "Score count")
                for record in scores["records"]:
                    data, th = arrays[record["id"]], record["threshold"]
                    mask = data["truth"]>0
                    prob = probs[record["id"]+"__damaged"]
                    require(prob.shape == (256, 256) and np.isfinite(prob).all(), "Invalid probability")
                    prediction = prob>=th
                    tp, fp = int((prediction&mask).sum()), int((prediction&~mask).sum())
                    fn, tn = int((~prediction&mask).sum()), int((~prediction&~mask).sum())
                    values = dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/(tp+fp) if tp+fp else 0.,
                        recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn), normal_fpr=fp/(fp+tn),
                        coverage=float(prediction.mean()), reference_coverage=float((probs[record["id"]+"__reference"]>=th).mean()))
                    for key, value in values.items():
                        close(record[key], value)
                    count += 1
                for threshold in p["thresholds"]:
                    for group in ("fit", "probe"):
                        part = [r for r in scores["records"] if r["threshold"] == threshold and r["group"] == group]
                        close(scores["groups"][f"{threshold:.2f}"][group], aggregate(part))
                        for cat in ("dark", "bright", "weak", "thin_proxy", "structure"):
                            close(scores["categories"][f"{threshold:.2f}"][group][cat], aggregate([r for r in part if r["category"] == cat]))
                f, c = scores["groups"]["0.50"]["fit"], p["fit_criteria"]
                require(scores["fit_criterion_met"] == (f["pixel_precision"]>=c["pixel_precision_min"] and f["macro_recall"]>=c["macro_recall_min"] and f["macro_f1"]>=c["macro_f1_min"] and f["fraction_cases_f1_ge_085"]>=c["fraction_cases_f1_ge_085_min"]), "Fit criterion")
                if epoch in (0, 96):
                    method = f"{arm}_{epoch:03d}"
                    scores_all[method] = scores
                    responses_all[method] = {k: probs[k].copy() for k in probs.files}
    require(trainable_sets[0] == trainable_sets[1], "Trainable set differs")
    forward_count, max_error, flips = 0, 0., 0
    for arm in ("gray", "rgb"):
        for epoch in (0, 96):
            net = copy.deepcopy(_load_model()[0]).float().eval()
            net.first[1] = torch.nn.Conv2d(3, 64, 7)
            net.load_state_dict(expanded if epoch == 0 else checkpoints[arm], strict=True)
            net.requires_grad_(True)
            for layer in net.modules():
                if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                    layer.requires_grad_(False)
            require({n for n, v in net.named_parameters() if v.requires_grad} == trainable_sets[0], "Trainable scope")
            require(sum(v.numel() for v in net.parameters()) == p["parameter_count"], "Parameter count")
            require(sum(v.numel() for v in net.parameters() if v.requires_grad) == p["trainable_count"], "Trainable count")
            with torch.inference_mode():
                for row in d["samples"]:
                    for kind in ("damaged", "reference"):
                        im = arrays[row["id"]][kind]
                        if arm == "gray":
                            im = np.repeat(np.array(Image.fromarray(im).convert("L"))[..., None], 3, axis=2)
                        x = torch.from_numpy(im.copy()).permute(2, 0, 1).float().unsqueeze(0)/127.5-1
                        actual = net(x).sigmoid()[0, 0].numpy()
                        saved = responses_all[f"{arm}_{epoch:03d}"][row["id"]+"__"+kind]
                        error = float(abs(actual-saved).max())
                        require(error <= 5e-5, "Independent CPU inference differs")
                        for threshold in (.5, .78):
                            difference = (actual>=threshold)!=(saved>=threshold)
                            require(not np.any(difference & (abs(saved-threshold)>5e-5)), "Unexplained threshold flip")
                            flips += int(difference.sum())
                        max_error, forward_count = max(max_error, error), forward_count+1
            del net
            print(json.dumps(dict(phase="cpu_replay", arm=arm, epoch=epoch, replays=forward_count, max_error=max_error)), flush=True)
    records = read(OUT / "repair_records.json")
    require(len(records) == len({(r["method"], r["id"], r["threshold"], r["kind"]) for r in records}) == 480, "Repair matrix")
    for path, digest in read(OUT / "repair_assets.json").items():
        require(sha(ROOT / path) == digest, "Repair asset hash")
    for r in records:
        data = arrays[r["id"]]
        pred = responses_all[r["method"]][r["id"]+"__"+r["kind"]]>=r["threshold"]
        require(np.array_equal(pred, np.array(Image.open(ROOT / r["mask_path"]))>0), "Repair mask")
        source, truth = data[r["kind"]], data["truth"]>0
        expected = source.copy()
        if pred.any():
            filled = cv2.inpaint(source, pred.astype(np.uint8)*255, 3., cv2.INPAINT_TELEA)
            expected[pred] = filled[pred]
        actual = np.array(Image.open(ROOT / r["telea_path"]).convert("RGB"))
        require(np.array_equal(actual, expected) and np.array_equal(actual[~pred], source[~pred]), "Mask-only repair")
        error = (actual.astype(np.int64)-data["reference"].astype(np.int64))**2
        for k, v in dict(full_mse=error.mean(), masked_mse=error[truth].mean(), normal_mse=error[~truth].mean(),
            input_mse=((source.astype(np.int64)-data["reference"].astype(np.int64))**2).mean()).items():
            close(r[k], float(v))
    for r in read(OUT / "contrast_records.json"):
        data = arrays[r["id"]]
        dg = np.array(Image.fromarray(data["damaged"]).convert("L"), np.int16)-np.array(Image.fromarray(data["reference"]).convert("L"), np.int16)
        dr = abs(data["damaged"].astype(np.int16)-data["reference"].astype(np.int16)).max(2)
        region = (data["truth"]>0) & {"weak":abs(dg)<3, "gray_lost":(dg==0)&(dr>0), "rgb_identical":dr==0,
                                     "dark":dg<=-3, "bright":dg>=3}[r["kind"]]
        pred = responses_all[r["method"]][r["id"]+"__damaged"]>=r["threshold"]
        require(r["pixels"] == int(region.sum()) and r["detected"] == int((region & pred).sum()), "Contrast metric")
    summary = read(OUT / "summary.json")
    for method, result in summary["methods"].items():
        scores = scores_all[method]
        close(result["fixed05"], scores["groups"]["0.50"])
        close(result["fixed078"], scores["groups"]["0.78"])
        close(result["categories05"], scores["categories"]["0.50"])
        require(result["fit_criterion_met"] == scores["fit_criterion_met"], "Summary fit criterion")
        for threshold in (.5, .78):
            for group in ("fit", "probe"):
                for kind in ("damaged", "reference"):
                    part = [r for r in records if r["method"]==method and r["threshold"]==threshold and r["group"]==group and r["kind"]==kind]
                    close(result["repair"][f"{threshold:.2f}"][group][kind], {
                        k: float(np.mean([r[k] for r in part])) for k in ("full_mse", "input_mse", "masked_mse", "normal_mse")})
    a, b = summary["methods"]["gray_096"], summary["methods"]["rgb_096"]
    differences = {}
    for group in ("fit", "probe"):
        for metric in ("macro_recall", "macro_f1"):
            key = f"weak_{group}_{metric}_" + ("gain" if group == "fit" else "change")
            differences[key] = (b["categories05"][group]["weak"][metric]-a["categories05"][group]["weak"][metric],
                                .05 if group == "fit" else 0., True)
        for metric in ("macro_recall", "macro_f1", "normal_fpr", "reference_coverage"):
            differences[f"{group}_{metric}_change"] = (b["fixed05"][group][metric]-a["fixed05"][group][metric], 0., metric in ("macro_recall", "macro_f1"))
        differences[group+"_normal_repair_mse_change"] = (b["repair"]["0.50"][group]["damaged"]["normal_mse"]-a["repair"]["0.50"][group]["damaged"]["normal_mse"], 0., False)
    differences["probe_full_repair_mse_change"] = (b["repair"]["0.50"]["probe"]["damaged"]["full_mse"]-a["repair"]["0.50"]["probe"]["damaged"]["full_mse"], 0., False)
    require(differences.keys() == summary["decision_gates"].keys(), "Decision gates missing")
    for key, (value, bound, higher) in differences.items():
        close(summary["decision_gates"][key]["value"], value)
        require(summary["decision_gates"][key]["passed"] == (value>=bound if higher else value<=bound), "Wrong decision")
    require(summary["passes_investigation_screen"] == all(g["passed"] for g in summary["decision_gates"].values()), "Combined decision")
    require(summary["diagnostic_only"] and not summary["production_changed"] and not summary["probe_is_new_blind_test"], "Scope")
    result = dict(status="passed", protocol_sha256=sha(OUT / "protocol.json"), summary_sha256=sha(OUT / "summary.json"),
        verified_sources_and_alpha_replays=30, checked_segmentation_records=count, independent_cpu_forwards=forward_count,
        cpu_gpu_max_absolute_error=max_error, threshold_flips_within_tolerance=flips,
        checked_repair_records=len(records), equal_initialization_and_schedule=True,
        all_repairs_mask_only=True, labels_unchanged=True, diagnostic_only=True)
    (OUT / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
