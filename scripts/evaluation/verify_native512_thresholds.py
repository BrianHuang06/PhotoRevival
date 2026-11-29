"""Independent scoring and selection audit; does not import the refinement evaluator."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
# Prior independent auditor supplies integer-pixel scoring, not evaluator logic.
from scripts.evaluation.verify_native512_finetune_v2 import array, close, digest, group, read, require, score, gate

OUT = ROOT / "artifacts/evaluations/native512_threshold_refinement_20261020"
OLD = ROOT / "artifacts/evaluations/native512_finetune_20261019"


def improvement(candidate, current, minimum):
    a = candidate["damaged"]["means"]
    b = current["damaged"]["means"]
    old_sources = {r["source_id"]: r["full_mse"] for r in current["damaged"]["source_metrics"]}
    wins = sum(r["full_mse"] < old_sources[r["source_id"]] for r in candidate["damaged"]["source_metrics"])
    clauses = dict(recall_increases=a["recall"] > b["recall"], full_mse_decreases=a["full_mse"] < b["full_mse"],
                   masked_mse_decreases=a["masked_mse"] < b["masked_mse"], source_wins=wins >= minimum)
    return dict(eligible=all(clauses.values()), clauses=clauses, source_wins_vs_current=wins)


def audit(phase):
    import numpy as np
    p = read(OUT / "protocol.json")
    selection = read(OUT / "selection.json")
    require(digest(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip(), "Protocol changed")
    require(digest(OUT / "selection.json") == (OUT / "selection.sha256").read_text().strip(), "Selection changed")
    require(selection["protocol_sha256"] == digest(OUT / "protocol.json"), "Selection protocol binding")
    require(p["new_thresholds"] == [.72, .74, .76, .78] and p["evaluation_grid"] == [.7, .72, .74, .76, .78, .8], "Grid changed")
    for path, sha in {**p["dependencies"], **p["input_sha256"]}.items():
        require(digest(ROOT / path) == sha, "Changed frozen file: " + path)
    old_protocol = read(OLD / "protocol.json")
    require(p["parent_protocol_sha256"] == digest(OLD / "protocol.json"), "Parent binding")
    close(p["dev"], old_protocol["dev"])
    close(p["confirmation"], old_protocol["confirmation"])
    require(not {r["source_id"] for r in p["dev"]} & {r["source_id"] for r in p["confirmation"]}, "Source overlap")
    assets = read(OUT / phase / "assets.json")
    inherited_assets = read(OLD / phase / "assets.json")
    for path, sha in assets.items():
        require(digest(ROOT / path) == sha, "Changed output/cache")
        if not path.startswith(OUT.relative_to(ROOT).as_posix()):
            require(inherited_assets[path] == sha, "Cache not bound to prior audit")
    rows = p["dev" if phase == "development" else "confirmation"]
    lookup = {r["id"]: r for r in rows}
    lookup.update({r["source_id"] + "_control": r for r in rows})
    records = read(OUT / phase / "records.json")
    methods = ["input", "baseline"] + [f"paired_structure_t{t:.2f}" for t in p["evaluation_grid"]] if phase == "development" else ["input", "baseline", "current", "selected"]
    require({(r["id"], r["method"]) for r in records} == {(sid, m) for sid in lookup for m in methods}, "Incomplete matrix")
    require(len(records) == len(lookup) * len(methods), "Duplicate matrix entries")
    previous = {(r["id"], r["method"]): r for r in read(OLD / phase / "records.json")}
    predictions = {(r["id"], r["method"]): r for r in read(OUT / "confirmation/prediction_records.json")} if phase == "confirmation" else {}
    if phase == "confirmation":
        require(len(predictions) == len(lookup) * 3, "Prediction matrix")
        marker = read(OUT / "confirmation/prediction_complete.json")
        require(marker["selection_sha256"] == digest(OUT / "selection.json") and
                marker["prediction_records_sha256"] == digest(OUT / "confirmation/prediction_records.json"), "Prediction freeze binding")
        require(marker["truth_read_for_inference"] is False, "Unexpected inference inputs")
    verified_previous = 0
    for index, r in enumerate(records, 1):
        row = lookup[r["id"]]
        require(r["control"] == r["id"].endswith("_control") and r["source_id"] == row["source_id"], "Identity mismatch")
        require(r["level"] == ("control" if r["control"] else row["level"]), "Level mismatch")
        clean = array(row["clean_path"], True)
        image = clean if r["control"] else array(row["degraded_path"], True)
        truth = np.zeros((512, 512), bool) if r["control"] else array(row["mask_path"]) > 0
        if r["method"] == "input":
            require(r["threshold"] is None and r["response_path"] is None, "Invalid input method")
            predicted = np.zeros((512, 512), bool)
        else:
            threshold = (.6 if r["method"] == "baseline" else float(r["method"].split("_t")[-1])) if phase == "development" else (
                .6 if r["method"] == "baseline" else .8 if r["method"] == "current" else selection["threshold"])
            require(r["threshold"] == threshold, "Threshold not frozen")
            expected_arm = "baseline" if r["method"] == "baseline" else ("paired_structure_t0.80" if phase == "development" else "paired_structure")
            require(r["response_path"] == previous[(r["id"], expected_arm)]["response_path"], "Wrong model response")
            require(r["response_path"] in assets, "Response not bound")
            prob = np.load(ROOT / r["response_path"], allow_pickle=False)
            require(prob.dtype == np.float32 and prob.shape == (512, 512) and np.isfinite(prob).all(), "Invalid response")
            predicted = prob >= threshold
        metrics, repaired = score(clean, image, predicted, truth)
        close(r, metrics, f"record{index}")
        old_method = r["method"] if phase == "development" else {"current": "paired_structure"}.get(r["method"], r["method"])
        if (r["id"], old_method) in previous:
            close(previous[(r["id"], old_method)], metrics)
            verified_previous += 1
        if phase == "confirmation" and r["method"] != "input":
            pred = predictions[(r["id"], r["method"])]
            for key in ("source_id", "control", "threshold", "response_path"):
                require(pred[key] == r[key], "Prediction identity/threshold mismatch")
            require(pred["mask_path"] in assets and pred["telea_path"] in assets, "Unbound saved prediction")
            require(np.array_equal(array(pred["mask_path"]) > 0, predicted), "Saved mask differs")
            require(np.array_equal(array(pred["telea_path"], True), repaired), "Saved repair differs")
        if index % 192 == 0:
            print(json.dumps(dict(phase=phase, checked=index, total=len(records))), flush=True)
    groups = group(records)
    if phase == "development":
        require(selection["records_sha256"] == digest(OUT / phase / "records.json") and
                selection["assets_sha256"] == digest(OUT / phase / "assets.json"), "Selection output binding")
        for key, method in (("baseline", "baseline"), ("current", "paired_structure_t0.80"), ("input", "input")):
            close(selection[key], groups[method])
        require(set(selection["candidates"]) == set(methods) - {"input", "baseline"}, "Wrong candidate set")
        eligible = []
        for key, candidate in selection["candidates"].items():
            threshold = float(key.split("_t")[-1])
            require(candidate["threshold"] == threshold, "Candidate threshold")
            close(candidate, groups[key])
            guard = gate(groups[key], groups["baseline"], groups["input"], 8)
            gain = improvement(groups[key], groups["paired_structure_t0.80"], 8)
            close(candidate["guardrails"], guard)
            close(candidate["incremental"], gain)
            qualifies = threshold in p["new_thresholds"] and guard["eligible"] and gain["eligible"]
            require(candidate["eligible"] == qualifies, "Eligibility mismatch")
            if qualifies:
                eligible.append(key)
        chosen = min(eligible, key=lambda k: (-groups[k]["damaged"]["means"]["recall"],
                                              groups[k]["damaged"]["means"]["full_mse"],
                                              -selection["candidates"][k]["threshold"])) if eligible else None
        require(selection["selected"] == chosen, "Incorrect selection")
        require(selection["status"] == ("selected" if chosen else "keep_current"), "Incorrect selection status")
        require(selection["threshold"] == (selection["candidates"][chosen]["threshold"] if chosen else .8), "Incorrect selected threshold")
        require(selection["confirmation_refinement_not_started"] is True, "Missing freeze declaration")
    else:
        s = read(OUT / "summary.json")
        require(s["protocol_sha256"] == digest(OUT / "protocol.json") and s["selection_sha256"] == digest(OUT / "selection.json"), "Summary protocol binding")
        require(s["records_sha256"] == digest(OUT / phase / "records.json"), "Summary records binding")
        require(s["threshold"] == selection["threshold"], "Summary threshold mismatch")
        close(s["groups"], groups)
        guard = gate(groups["selected"], groups["baseline"], groups["input"], 36)
        gain = improvement(groups["selected"], groups["current"], 36)
        close(s["guardrails"], guard)
        close(s["incremental"], gain)
        require(s["accepted"] == (guard["eligible"] and gain["eligible"]), "Adoption status")
        for level in ("light", "medium", "heavy"):
            close(s["by_level"][level], group([r for r in records if r["level"] in (level, "control")]))
        a = np.array([r["full_mse"] for r in groups["selected"]["damaged"]["source_metrics"]])
        b = np.array([r["full_mse"] for r in groups["current"]["damaged"]["source_metrics"]])
        draws = np.random.default_rng(p["seed"]).integers(0, 54, size=(10000, 54))
        close(s["full_mse_reduction_vs_current_percent"], 100 * (1 - a.mean() / b.mean()))
        close(s["source_bootstrap95_gain_vs_current_percent"], np.quantile(100 * (1 - a[draws].mean(1) / b[draws].mean(1)), [.025, .975]).tolist())
        rmap = {(r["id"], r["method"]): r for r in records}
        failures = []
        for row in rows:
            candidate = rmap[(row["id"], "selected")]
            for comparator in ("current", "baseline", "input"):
                prior = rmap[(row["id"], comparator)]
                if candidate["full_mse"] > prior["full_mse"] or candidate["masked_mse"] > prior["masked_mse"]:
                    failures.append(dict(id=row["id"], source_id=row["source_id"], level=row["level"], comparator=comparator,
                                         full_mse_delta=candidate["full_mse"] - prior["full_mse"],
                                         masked_mse_delta=candidate["masked_mse"] - prior["masked_mse"]))
        close(s["failures"], failures)
    result = dict(status="passed", phase=phase, checked_records=len(records),
                  historical_records_reproduced=verified_previous, protocol_sha256=digest(OUT / "protocol.json"),
                  selection_sha256=digest(OUT / "selection.json"), records_sha256=digest(OUT / phase / "records.json"),
                  verifier_sha256=digest(Path(__file__)), independent_pixel_rescoring=True,
                  response_provenance="Bitwise inherited response caches; prior independent forward replay remains bound",
                  summary_sha256=digest(OUT / "summary.json") if phase == "confirmation" else None)
    (OUT / phase / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("development", "confirmation"))
    audit(parser.parse_args().phase)
