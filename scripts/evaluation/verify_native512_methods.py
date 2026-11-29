"""Independent scoring, protocol-selection and training-scope verification.

Shares model definitions and prior independent pixel routines, never imports
the new training/evaluation driver.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.evaluation import verify_native512_finetune_v2 as v
from photo_revival import native_damage_models as models
OUT = ROOT / "artifacts/evaluations/native512_method_comparison_20261020"
CURRENT = ROOT / "artifacts/evaluations/native512_threshold_refinement_20261020"
read, sha, require, close = v.read, v.digest, v.require, v.close
ARMS = ("unet_full", "hrnet_rgb")


def gate(c, b, i, w):
    cm, bm, im = (x["damaged"]["means"] for x in (c, b, i))
    pairs = dict((r["source_id"], r["full_mse"]) for r in c["damaged"]["source_metrics"])
    wins = sum(pairs[r["source_id"]] < r["full_mse"] for r in b["damaged"]["source_metrics"])
    precision = c["damaged"]["pixel_precision"]
    conditions = dict(
        recall_gain_at_least25pct=cm["recall"] >= bm["recall"] * 1.25,
        pixel_precision_no_worse=precision is not None and precision >= b["damaged"]["pixel_precision"],
        normal_mse_no_worse=cm["normal_mse"] <= bm["normal_mse"],
        clean_control_mse_no_worse=c["controls"]["means"]["full_mse"] <= b["controls"]["means"]["full_mse"],
        full_mse_below_baseline=cm["full_mse"] < bm["full_mse"],
        full_mse_below_input=cm["full_mse"] < im["full_mse"],
        masked_mse_below_baseline=cm["masked_mse"] < bm["masked_mse"],
        source_wins=wins >= w, full_mse_reduction_at_least5pct=cm["full_mse"] <= bm["full_mse"] * .95)
    budget = all(conditions[k] for k in ("pixel_precision_no_worse", "normal_mse_no_worse", "clean_control_mse_no_worse"))
    return dict(eligible=all(conditions.values()), clauses=conditions, source_wins_vs_baseline=wins, budget_passed=budget)


def order(candidates, k, metric="recall"):
    c = candidates[k]
    return (-(c["damaged"]["means"][metric] or 0.), c["damaged"]["means"]["full_mse"], -c["threshold"], k)


def forward(model, arm, pixels):
    import numpy as np
    import torch
    from PIL import Image
    if arm == "unet_full":
        gray = np.array(Image.fromarray(pixels).convert("L"))
        x = torch.from_numpy(gray).float().unsqueeze(0).unsqueeze(0) / 127.5 - 1
    else:
        x = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float()[None] / 255
        x = (x - torch.tensor([.485, .456, .406])[None, :, None, None]) / torch.tensor([.229, .224, .225])[None, :, None, None]
    with torch.inference_mode():
        return model(x).sigmoid()[0, 0].numpy()


def audit(phase):
    import numpy as np
    import torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    p, s = read(OUT / "protocol.json"), read(OUT / "selection.json")
    for file in ("protocol", "selection"):
        require(sha(OUT / (file + ".json")) == (OUT / (file + ".sha256")).read_text().strip(), "Changed " + file)
    for path, expected in {**p["dependencies"], **p["train_input_sha256"], **p["eval_input_sha256"],
                           **{x["path"]: x["sha256"] for x in p["structure_masks"].values()}}.items():
        require(sha(ROOT / path) == expected, "Changed input: " + path)
    parent = read(ROOT / "artifacts/evaluations/native512_finetune_20261019/protocol.json")
    close(p["train"], parent["train"])
    close(p["schedule"], parent["schedule"])
    require(not {r["source_id"] for r in p["train"]} & {r["source_id"] for r in p["dev"] + p["confirmation"]}, "Source leak")
    require(not {r["content_group"] for r in p["train"]} & {r["content_group"] for r in p["dev"] + p["confirmation"]}, "Content leak")
    require(s["protocol_sha256"] == sha(OUT / "protocol.json"), "Selection binding")
    training, loaded = {}, {}
    for arm in ARMS:
        runtime, logs = read(OUT / arm / "runtime.json"), read(OUT / arm / "training_log.json")
        require(sha(OUT / arm / "final.pt") == runtime["checkpoint_sha256"] == s["checkpoint_sha256"][arm], "Checkpoint digest")
        require(sha(OUT / arm / "training_log.json") == runtime["training_log_sha256"], "Training log digest")
        ck = torch.load(OUT / arm / "final.pt", map_location="cpu", weights_only=True)
        require(ck["protocol_sha256"] == sha(OUT / "protocol.json") and ck["steps"] == 900 and ck["native_size"] == 512 and ck["arm"] == arm, "Checkpoint config")
        require(len(logs) == len(p["schedule"]) == 900, "Updates missing")
        rowmap = {r["record_id"]: r for r in p["train"]}
        for log, job in zip(logs, p["schedule"]):
            require(log["step"] == job["step"] and log["id"] == job["record_id"], "Schedule changed")
            require(log["source_id"] == rowmap[job["record_id"]]["source_id"] and log["level"] == rowmap[job["record_id"]]["level"], "Log data binding")
            require(all(np.isfinite(log[k]) and log[k] > 0 for k in ("positive_loss", "negative_loss", "grad_norm")), "Invalid training loss")
        torch.manual_seed(p["seed"])
        model = models.build(arm)
        params = dict(model.named_parameters())
        bn = set()
        for n, module in model.named_modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                bn.update(n + "." + k for k, _ in module.named_parameters())
        names = sorted(set(params) - bn)
        require(names == runtime["trainable_names"], "Wrong trained scope")
        frozen = hashlib.sha256()
        initial = model.state_dict()
        require(set(initial) == set(ck["state_dict"]), "State keys changed")
        deltas = {}
        for n, tensor in initial.items():
            actual = ck["state_dict"][n]
            require(torch.isfinite(actual).all().item(), "Nonfinite state")
            if n not in names:
                require(torch.equal(actual, tensor), "Frozen normalization changed: " + n)
                frozen.update(n.encode())
                frozen.update(tensor.numpy().tobytes())
            else:
                deltas[n] = float((actual - tensor).square().sum())
        require(frozen.hexdigest() == runtime["frozen_state_before"] == runtime["frozen_state_after"], "Frozen hash mismatch")
        close(runtime["parameter_delta_l2"], sum(deltas[n] for n in names) ** .5)
        prefix = "down_path." if arm == "unet_full" else "backbone."
        delta = sum(deltas[n] for n in names if n.startswith(prefix)) ** .5
        close(runtime["encoder_delta_l2"], delta)
        require(delta > 0, "Encoder did not train")
        require(runtime["peak_gpu_reserved_GiB"] <= 6.5 and runtime["min_available_ram_GiB"] >= 4, "Resource limit exceeded")
        model.load_state_dict(ck["state_dict"], strict=True)
        loaded[arm] = model.eval().requires_grad_(False)
        training[arm] = dict(steps=900, paired_negative_updates=900, encoder_changed=True, normalization_unchanged=True)
        del initial, params, ck
    assets = read(OUT / phase / "assets.json")
    for path, expected in assets.items():
        require(sha(ROOT / path) == expected, "Response changed")
    done = read(OUT / phase / "prediction_complete.json")
    require(done["protocol_sha256"] == sha(OUT / "protocol.json") and not done["truth_read_for_inference"], "Inference protocol")
    require(done["manifest_sha256"] == sha(OUT / phase / "response_manifest.json") and done["assets_sha256"] == sha(OUT / phase / "assets.json"), "Prediction binding")
    records = read(OUT / phase / "records.json")
    rows = p["dev" if phase == "development" else "confirmation"]
    lookup = {r["id"]: r for r in rows} | {r["source_id"] + "_control": r for r in rows}
    methods = ["input", "baseline"] + ([f"{a}_t{t:.2f}" for a in ARMS for t in p["thresholds"]] if phase == "development" else list(ARMS))
    require({(r["id"], r["method"]) for r in records} == {(i, m) for i in lookup for m in methods}, "Incomplete evaluation matrix")
    require(len(records) == len(lookup) * len(methods), "Duplicate records")
    historic = {(r["id"], r["method"]): r for r in read(CURRENT / phase / "records.json")}
    predictions = {}
    if phase == "confirmation":
        require(done["selection_sha256"] == sha(OUT / "selection.json") and s["selected"] is not None, "Confirmation selection binding")
        predictions = {(r["id"], r["method"]): r for r in read(OUT / phase / "prediction_records.json")}
        for path, expected in read(OUT / phase / "output_assets.json").items():
            require(sha(ROOT / path) == expected, "Saved output changed")
    replay_sources = sorted({r["source_id"] for r in rows})[:2]
    replays, seen = [], set()
    for index, r in enumerate(records, 1):
        row = lookup[r["id"]]
        clean = v.array(row["clean_path"], True)
        damaged = clean if r["control"] else v.array(row["degraded_path"], True)
        truth = np.zeros((512, 512), bool) if r["control"] else v.array(row["mask_path"]) > 0
        prob = None if r["method"] == "input" else np.load(ROOT / r["response_path"], allow_pickle=False)
        arm = next((a for a in ARMS if r["method"].startswith(a)), None)
        if prob is not None:
            require(r["response_path"] in assets, "Unbound response")
            require(prob.dtype == np.float32 and prob.shape == (512, 512) and np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all(), "Invalid score map")
            expected_t = .74 if not arm else float(r["method"].split("_t")[-1]) if phase == "development" else s["arms"][arm]["threshold"]
            require(r["threshold"] == expected_t, "Wrong threshold")
        predicted = np.zeros((512, 512), bool) if prob is None else prob >= r["threshold"]
        metrics, repaired = v.score(clean, damaged, predicted, truth)
        close(r, metrics)
        expected_contrast = {}
        if not r["control"]:
            delta = v.array(row["degraded_path"]).astype(np.int16) - v.array(row["clean_path"]).astype(np.int16)
            for b, mask in dict(dark=truth & (delta <= -3), bright=truth & (delta >= 3), weak=truth & (np.abs(delta) < 3)).items():
                expected_contrast[b] = dict(pixels=int(mask.sum()), detected=int((mask & predicted).sum()))
        close(r["contrast"], expected_contrast)
        if r["method"] in ("input", "baseline"):
            hm = "input" if r["method"] == "input" else "paired_structure_t0.74" if phase == "development" else "selected"
            close(historic[(r["id"], hm)], metrics)
        if phase == "confirmation" and r["method"] != "input":
            pred = predictions[(r["id"], r["method"])]
            require(np.array_equal(v.array(pred["mask_path"]) > 0, predicted), "Saved mask differs")
            require(np.array_equal(v.array(pred["telea_path"], True), repaired), "Saved Telea differs")
        if arm and row["source_id"] in replay_sources and (r["id"], arm) not in seen:
            require(np.array_equal(forward(loaded[arm], arm, damaged), prob), "Image-only forward mismatch")
            seen.add((r["id"], arm))
            replays.append(dict(id=r["id"], arm=arm))
        if index % 200 == 0:
            print(json.dumps(dict(phase=phase, verified=index, total=len(records))), flush=True)
    groups = v.group(records)
    if phase == "development":
        require(s["records_sha256"] == sha(OUT / phase / "records.json") and s["assets_sha256"] == sha(OUT / phase / "assets.json"), "Development binding")
        close(s["baseline"], groups["baseline"])
        close(s["input"], groups["input"])
        candidates = {}
        for arm in ARMS:
            for t in p["thresholds"]:
                k = f"{arm}_t{t:.2f}"
                candidates[k] = dict(arm=arm, threshold=t, **groups[k], **gate(groups[k], groups["baseline"], groups["input"], 8))
                close(s["candidates"][k], candidates[k])
            keys = [k for k, c in candidates.items() if c["arm"] == arm]
            eligible = [k for k in keys if candidates[k]["eligible"]]
            budget = [k for k in keys if candidates[k]["budget_passed"]]
            chosen = min(eligible or budget or keys, key=lambda k: order(candidates, k, "recall" if eligible or budget else "f1"))
            close(s["arms"][arm], dict(candidate=chosen, threshold=candidates[chosen]["threshold"], eligible=bool(eligible),
                                      budget_passed=candidates[chosen]["budget_passed"], diagnostic_only=not bool(eligible)))
        eligible = [k for k, c in candidates.items() if c["eligible"]]
        best = min(eligible, key=lambda k: order(candidates, k)) if eligible else None
        require(s["selected"] == best and s["selected_arm"] == (candidates[best]["arm"] if best else None), "Wrong primary")
    if phase == "confirmation" or s["selected"] is None:
        verify_summary(p, s, records, phase)
    result = dict(status="passed", phase=phase, checked_records=len(records), training=training,
                  historical_baseline_and_input_replays=len(lookup) * 2, forward_replays=replays,
                  protocol_sha256=sha(OUT / "protocol.json"), selection_sha256=sha(OUT / "selection.json"),
                  records_sha256=sha(OUT / phase / "records.json"), verifier_sha256=sha(Path(__file__)))
    if (OUT / "summary.json").exists():
        result["summary_sha256"] = sha(OUT / "summary.json")
    (OUT / phase / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(status="passed", phase=phase, records=len(records), forward_replays=len(replays))), flush=True)


def verify_summary(p, s, records, phase):
    import numpy as np
    summary = read(OUT / "summary.json")
    require(summary["selection_sha256"] == sha(OUT / "selection.json") and summary["records_sha256"] == sha(OUT / phase / "records.json"), "Summary binding")
    if phase == "development":
        mapping = {x["candidate"]: a for a, x in s["arms"].items()} | {"baseline": "baseline", "input": "input"}
        records = [dict(r, method=mapping[r["method"]]) for r in records if r["method"] in mapping]
    groups = v.group(records)
    close(summary["groups"], groups)
    gates = {a: gate(groups[a], groups["baseline"], groups["input"], 8 if phase == "development" else 36) for a in ARMS}
    close(summary["arms"], gates)
    require(summary["accepted"] == (phase == "confirmation" and s["selected_arm"] is not None and gates[s["selected_arm"]]["eligible"]), "Wrong adoption decision")
    require(summary["phase"] == phase and summary["confirmation_run"] == (phase == "confirmation"), "Wrong summary phase")
    for level in ("light", "medium", "heavy"):
        close(summary["by_level"][level], v.group([r for r in records if r["level"] in (level, "control")]))
    lookup = {(r["id"], r["method"]): r for r in records}
    failures = []
    for a in ARMS:
        for r in p["dev" if phase == "development" else "confirmation"]:
            c, b = lookup[(r["id"], a)], lookup[(r["id"], "baseline")]
            if c["full_mse"] > b["full_mse"] or c["masked_mse"] > b["masked_mse"]:
                failures.append(dict(arm=a, id=r["id"], source_id=r["source_id"], level=r["level"],
                                     full_mse_delta=c["full_mse"] - b["full_mse"], masked_mse_delta=c["masked_mse"] - b["masked_mse"]))
        b = np.array([r["full_mse"] for r in groups["baseline"]["damaged"]["source_metrics"]])
        c = np.array([r["full_mse"] for r in groups[a]["damaged"]["source_metrics"]])
        draws = np.random.default_rng(p["seed"]).integers(0, len(b), size=(10000, len(b)))
        close(summary["gains"][a], dict(full_mse_reduction_percent=100 * (1 - c.mean() / b.mean()),
              conditional_source_bootstrap95_percent=np.quantile(100 * (1 - c[draws].mean(1) / b[draws].mean(1)), [.025, .975]).tolist()))
    close(summary["failures"], failures)
    for method in ("baseline",) + ARMS:
        for bin_name in ("dark", "bright", "weak"):
            rr = [r["contrast"][bin_name] for r in records if r["method"] == method and not r["control"]]
            total, found = sum(x["pixels"] for x in rr), sum(x["detected"] for x in rr)
            close(summary["contrast"][method][bin_name], dict(pixels=total, detected=found, pixel_recall=found / total if total else None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("development", "confirmation"))
    audit(parser.parse_args().phase)
