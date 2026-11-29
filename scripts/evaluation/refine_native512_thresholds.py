"""Frozen threshold-only refinement of the previously audited native512 model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.training import finetune_native512_detector as old

OUT = ROOT / "artifacts/evaluations/native512_threshold_refinement_20261020"
GRID = (.70, .72, .74, .76, .78, .80)
NEW = (.72, .74, .76, .78)
read, write, sha, relative, require = old.read, old.write, old.sha, old.relative, old.require


def name(threshold):
    return f"paired_structure_t{threshold:.2f}"


def prepare():
    require(not OUT.exists(), "Preserve the existing refinement run")
    p = old.check()
    selection = read(old.OUT / "selection.json")
    require(selection["selected"] == name(.8), "Unexpected starting candidate")
    require(sha(old.OUT / "selection.json") == (old.OUT / "selection.sha256").read_text().strip(), "Old selection changed")
    for phase in ("development", "confirmation"):
        audit = read(old.OUT / phase / "verification.json")
        require(audit["status"] == "passed", "Prior audit must pass")
        require(audit["records_sha256"] == sha(old.OUT / phase / "records.json"), "Prior records binding")
        require(audit["selection_sha256"] == sha(old.OUT / "selection.json"), "Prior selection binding")
    require(read(old.OUT / "confirmation/verification.json")["summary_sha256"] == sha(old.OUT / "summary.json"), "Prior summary binding")
    config = read(old.OUT / "selected_detector.json")
    for path, digest in config["bindings"].items():
        require(sha(ROOT / path) == digest, "Changed existing detector configuration dependency")
    require(sha(ROOT / config["checkpoint_path"]) == config["checkpoint_sha256"], "Checkpoint changed")
    dependencies = [Path(__file__), ROOT / "scripts/evaluation/verify_native512_thresholds.py",
                    ROOT / "scripts/evaluation/verify_native512_finetune_v2.py",
                    old.OUT / "verification_amendment.json",
                    Path(old.__file__), Path(old.prior.__file__), Path(old.prior.base.__file__),
                    old.OUT / "protocol.json", old.OUT / "selection.json", old.OUT / "summary.json",
                    old.OUT / "selected_detector.json", old.OUT / "implementation_parity.json",
                    old.OUT / "paired_structure/final.pt",
                    ROOT / "src/photo_revival/finetuned_native_scratch_detection.py"]
    for phase in ("development", "confirmation"):
        dependencies += [old.OUT / phase / f for f in ("records.json", "assets.json", "verification.json")]
    dependencies += [old.OUT / "confirmation/prediction_records.json"]
    protocol = dict(
        name=OUT.name, at=old.prior.base.stamp(), parent_protocol_sha256=sha(old.OUT / "protocol.json"),
        checkpoint_path=config["checkpoint_path"], checkpoint_sha256=config["checkpoint_sha256"],
        new_thresholds=list(NEW), contextual_thresholds=[.7, .8], evaluation_grid=list(GRID),
        current_threshold=.8, guardrail_baseline=dict(model="original_pretrained_native512", threshold=.6),
        dev=p["dev"], confirmation=p["confirmation"], visual_sources=p["visual_sources"],
        input_sha256=p["eval_input_sha256"],
        dependencies={**p["dependencies"], **config["bindings"],
                      **{relative(path): sha(path) for path in dependencies}},
        runtime=p["runtime"], seed=2026102001,
        inference="Reuse audited float32 native512 score maps. Only >= threshold changes. No resizing, dilation, training or new data.",
        selection=dict(
            data="Original12 development sources:36 damaged images and12 reference controls",
            unchanged_guardrails=p["selection"]["gates"],
            incremental_gate="Recall strictly increases, whole and damaged MSE strictly decrease, >=8/12 source whole-MSE wins versus current0.8",
            candidates=list(NEW),
            objective="Maximum source-macro recall among candidates passing both gates; ties lower whole MSE, then higher threshold",
            fallback="Keep0.8 and stop before54 if none qualify",
        ),
        confirmation_gate="Same eight original guardrails, >=36/54 wins versus original baseline; incremental gate versus0.8 uses >=36/54 wins. No retuning.",
        false_positive_budget="Same absolute caps as prior original512/0.6 baseline. False positives may increase relative to conservative0.8; disclose both comparisons.",
        limitations=p["limitations"] + [
            "This is an adaptive follow-up on historically observed validation data, not a fresh blind test.",
            "Threshold refinement does not improve the underlying score ranking and may trade precision/normal preservation for recall.",
        ],
    )
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json") + "\n", encoding="ascii")
    print(json.dumps(dict(status="prepared", thresholds=NEW, protocol_sha256=sha(OUT / "protocol.json"))), flush=True)


def check():
    p = read(OUT / "protocol.json")
    require(sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip(), "Protocol changed")
    require(old.prior.base.versions() == p["runtime"], "Runtime changed")
    old.check()
    for path, digest in {**p["dependencies"], **p["input_sha256"]}.items():
        require(sha(ROOT / path) == digest, "Changed frozen input/dependency: " + path)
    return p


def response(row, control, phase, baseline=False):
    import numpy as np
    sid = row["source_id"] + "_control" if control else row["id"]
    path = ((old.prior.OUT / phase / "responses/base512") if baseline else
            (old.OUT / phase / "responses/paired_structure")) / (sid + ".npy")
    digest = read(old.OUT / phase / "assets.json")[relative(path)]
    require(sha(path) == digest, "Audited response cache changed")
    prob = np.load(path, allow_pickle=False)
    require(prob.shape == (512, 512) and prob.dtype == np.float32, "Unexpected response geometry/precision")
    require(np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all(), "Invalid cached response")
    return prob, path


def incremental(candidate, current, required_wins):
    c, b = (x["damaged"]["means"] for x in (candidate, current))
    lookup = {r["source_id"]: r for r in candidate["damaged"]["source_metrics"]}
    wins = sum(lookup[r["source_id"]]["full_mse"] < r["full_mse"] for r in current["damaged"]["source_metrics"])
    clauses = dict(recall_increases=c["recall"] > b["recall"],
                   full_mse_decreases=c["full_mse"] < b["full_mse"],
                   masked_mse_decreases=c["masked_mse"] < b["masked_mse"],
                   source_wins=wins >= required_wins)
    return dict(eligible=all(clauses.values()), clauses=clauses, source_wins_vs_current=wins)


def brief(g):
    return dict(recall=g["damaged"]["means"]["recall"], precision=g["damaged"]["pixel_precision"],
                full_mse=g["damaged"]["means"]["full_mse"], normal_mse=g["damaged"]["means"]["normal_mse"],
                control_mse=g["controls"]["means"]["full_mse"])


def develop():
    p = check()
    require(not (OUT / "selection.json").exists(), "Selection already frozen")
    records, assets = [], {}
    for index, (row, control) in enumerate(old.input_rows(p, "development"), 1):
        records.append(old.score_row(row, control, "input")[0])
        prob, path = response(row, control, "development", baseline=True)
        assets[relative(path)] = sha(path)
        records.append(old.score_row(row, control, "baseline", prob, .6, path)[0])
        prob, path = response(row, control, "development")
        assets[relative(path)] = sha(path)
        for threshold in p["evaluation_grid"]:
            records.append(old.score_row(row, control, name(threshold), prob, threshold, path)[0])
        if index % 12 == 0:
            print(json.dumps(dict(phase="development", images=index, total=48)), flush=True)
    write(OUT / "development/records.json", records)
    write(OUT / "development/assets.json", assets)
    groups = old.groups(records)
    candidates = {}
    for threshold in p["evaluation_grid"]:
        key = name(threshold)
        guard = old.gates(groups[key], groups["baseline"], groups["input"], 8)
        improvement = incremental(groups[key], groups[name(.8)], 8)
        candidates[key] = dict(threshold=threshold, **groups[key], guardrails=guard, incremental=improvement,
                               eligible=threshold in p["new_thresholds"] and guard["eligible"] and improvement["eligible"])
    eligible = [k for k, v in candidates.items() if v["eligible"]]
    chosen = min(eligible, key=lambda k: (-candidates[k]["damaged"]["means"]["recall"],
                                        candidates[k]["damaged"]["means"]["full_mse"],
                                        -candidates[k]["threshold"])) if eligible else None
    selection = dict(status="selected" if chosen else "keep_current", at=old.prior.base.stamp(),
                     selected=chosen, threshold=candidates[chosen]["threshold"] if chosen else .8,
                     candidates=candidates, baseline=groups["baseline"], current=groups[name(.8)], input=groups["input"],
                     protocol_sha256=sha(OUT / "protocol.json"),
                     records_sha256=sha(OUT / "development/records.json"),
                     assets_sha256=sha(OUT / "development/assets.json"),
                     confirmation_refinement_not_started=True)
    write(OUT / "selection.json", selection)
    (OUT / "selection.sha256").write_text(sha(OUT / "selection.json") + "\n", encoding="ascii")
    print(json.dumps(dict(status=selection["status"], selected=chosen,
                          candidates={k: dict(**brief(v), eligible=v["eligible"],
                                              failed_guardrails=[n for n, ok in v["guardrails"]["clauses"].items() if not ok],
                                              incremental=v["incremental"]) for k, v in candidates.items()})), flush=True)


def selected():
    selection = read(OUT / "selection.json")
    require(sha(OUT / "selection.json") == (OUT / "selection.sha256").read_text().strip(), "Selection changed")
    return selection


def confirm():
    import numpy as np
    from PIL import Image
    p = check()
    selection = selected()
    require(selection["status"] == "selected", "Keep current; no confirmation authorized by protocol")
    audit = read(OUT / "development/verification.json")
    require(audit["status"] == "passed" and audit["selection_sha256"] == sha(OUT / "selection.json"), "Dev audit required")
    require(not (OUT / "confirmation/records.json").exists(), "Confirmation already completed")
    inputs = old.input_rows(p, "confirmation")
    previous = {(r["id"], r["method"]): r for r in read(old.OUT / "confirmation/prediction_records.json")}
    predictions, assets = [], {}
    # All masks and Telea results are fixed before loading scoring references/labels.
    for index, (row, control) in enumerate(inputs, 1):
        sid = row["source_id"] + "_control" if control else row["id"]
        image = old.native(ROOT / row["clean_path" if control else "degraded_path"], rgb=True)
        for method in ("baseline", "current", "selected"):
            prob, path = response(row, control, "confirmation", baseline=method == "baseline")
            threshold = .6 if method == "baseline" else .8 if method == "current" else selection["threshold"]
            if method != "selected":
                prior = previous[(sid, "baseline" if method == "baseline" else "paired_structure")]
                require(prior["threshold"] == threshold and prior["response_path"] == relative(path), "Previous prediction mismatch")
                mask_path, telea_path = ROOT / prior["mask_path"], ROOT / prior["telea_path"]
            else:
                mask = prob >= threshold
                repaired = old.prior.telea(image, mask)
                directory = OUT / "confirmation/predictions" / sid
                directory.mkdir(parents=True, exist_ok=True)
                mask_path, telea_path = directory / "mask.png", directory / "telea.png"
                Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
                Image.fromarray(repaired).save(telea_path)
            for file in (path, mask_path, telea_path):
                assets[relative(file)] = sha(file)
            predictions.append(dict(id=sid, source_id=row["source_id"], control=control, method=method, threshold=threshold,
                                    response_path=relative(path), mask_path=relative(mask_path), telea_path=relative(telea_path)))
        if index % 36 == 0:
            print(json.dumps(dict(phase="confirmation_predictions", images=index, total=216)), flush=True)
    write(OUT / "confirmation/prediction_records.json", predictions)
    write(OUT / "confirmation/assets.json", assets)
    write(OUT / "confirmation/prediction_complete.json", dict(
        at=old.prior.base.stamp(), selection_sha256=sha(OUT / "selection.json"),
        prediction_records_sha256=sha(OUT / "confirmation/prediction_records.json"),
        truth_read_for_inference=False, cached_responses="Previously audited image-only predictions"))
    lookup = {(r["id"], r["method"]): r for r in predictions}
    records = []
    for index, (row, control) in enumerate(inputs, 1):
        records.append(old.score_row(row, control, "input")[0])
        sid = row["source_id"] + "_control" if control else row["id"]
        for method in ("baseline", "current", "selected"):
            pred = lookup[(sid, method)]
            path = ROOT / pred["response_path"]
            item, mask, repaired = old.score_row(row, control, method, np.load(path, allow_pickle=False), pred["threshold"], path)
            require(np.array_equal(old.native(ROOT / pred["mask_path"]) > 0, mask), "Prediction mask mismatch")
            require(np.array_equal(old.native(ROOT / pred["telea_path"], rgb=True), repaired), "Prediction repair mismatch")
            records.append(item)
        if index % 54 == 0:
            print(json.dumps(dict(phase="confirmation_scoring", images=index, total=216)), flush=True)
    write(OUT / "confirmation/records.json", records)
    groups = old.groups(records)
    guard = old.gates(groups["selected"], groups["baseline"], groups["input"], 36)
    improvement = incremental(groups["selected"], groups["current"], 36)
    current = np.array([r["full_mse"] for r in groups["current"]["damaged"]["source_metrics"]])
    new = np.array([r["full_mse"] for r in groups["selected"]["damaged"]["source_metrics"]])
    draws = np.random.default_rng(p["seed"]).integers(0, 54, size=(10000, 54))
    records_by_key = {(r["id"], r["method"]): r for r in records}
    failures = []
    for row in p["confirmation"]:
        candidate = records_by_key[(row["id"], "selected")]
        for comparator in ("current", "baseline", "input"):
            previous_record = records_by_key[(row["id"], comparator)]
            if candidate["full_mse"] > previous_record["full_mse"] or candidate["masked_mse"] > previous_record["masked_mse"]:
                failures.append(dict(id=row["id"], source_id=row["source_id"], level=row["level"], comparator=comparator,
                                     full_mse_delta=candidate["full_mse"] - previous_record["full_mse"],
                                     masked_mse_delta=candidate["masked_mse"] - previous_record["masked_mse"]))
    summary = dict(
        status="complete", accepted=guard["eligible"] and improvement["eligible"], threshold=selection["threshold"],
        protocol_sha256=sha(OUT / "protocol.json"), selection_sha256=sha(OUT / "selection.json"),
        records_sha256=sha(OUT / "confirmation/records.json"), groups=groups, guardrails=guard, incremental=improvement,
        by_level={level: old.groups([r for r in records if r["level"] in (level, "control")]) for level in old.LEVELS},
        full_mse_reduction_vs_current_percent=100 * (1 - new.mean() / current.mean()),
        source_bootstrap95_gain_vs_current_percent=np.quantile(
            100 * (1 - new[draws].mean(1) / current[draws].mean(1)), [.025, .975]).tolist(),
        failures=failures, limitations=p["limitations"],
    )
    write(OUT / "summary.json", summary)
    print(json.dumps(dict(status="complete", accepted=summary["accepted"], threshold=selection["threshold"],
                          guardrails=guard, incremental=improvement, groups={k: brief(v) for k, v in groups.items()})), flush=True)


def export():
    import numpy as np
    import torch
    from photo_revival.finetuned_native_scratch_detection import FineTunedNative512ScratchDetector
    p = check()
    selection = selected()
    summary = read(OUT / "summary.json")
    audit = read(OUT / "confirmation/verification.json")
    require(audit["status"] == "passed" and audit["summary_sha256"] == sha(OUT / "summary.json"), "Confirmation audit required")
    require(summary["accepted"], "Do not export a failed candidate")
    config = read(old.OUT / "selected_detector.json")
    config.update(threshold=selection["threshold"], calibration_protocol_sha256=sha(OUT / "protocol.json"),
                  limitations=p["limitations"] + ["Only native512 input is supported; arbitrary-size inference has not been validated."])
    for file in ("protocol.json", "selection.json", "summary.json", "confirmation/verification.json"):
        config["bindings"][relative(OUT / file)] = sha(OUT / file)
    config["bindings"][relative(Path(__file__))] = sha(Path(__file__))
    config_path = OUT / "selected_detector.json"
    write(config_path, config)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    detector = FineTunedNative512ScratchDetector(config_path)
    rows = [r for r in p["confirmation"] if r["source_id"] in p["visual_sources"]]
    require(len(rows) == 18, "Expected six-source parity check")
    predictions = {r["id"]: r for r in read(OUT / "confirmation/prediction_records.json") if r["method"] == "selected"}
    checked = []
    for row in rows:
        result = detector.detect_with_details(old.native(ROOT / row["degraded_path"], rgb=True))
        pred = predictions[row["id"]]
        require(np.array_equal(result.score, np.load(ROOT / pred["response_path"], allow_pickle=False)), "Entry response differs")
        require(np.array_equal(result.mask, old.native(ROOT / pred["mask_path"])), "Entry mask differs")
        checked.append(row["id"])
    rejected = False
    try:
        detector.detect(np.zeros((256, 256, 3), np.uint8))
    except ValueError:
        rejected = True
    require(rejected, "Unsupported size must be rejected")
    write(OUT / "implementation_parity.json", dict(
        status="passed", checked_pairs=checked, score_maps_bitwise_equal=True, masks_bitwise_equal=True,
        unsupported_size_rejected=True, configuration_sha256=sha(config_path),
        selection_sha256=sha(OUT / "selection.json"), production_default_changed=False))
    print(json.dumps(dict(status="passed", threshold=selection["threshold"], checked_pairs=len(checked))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "develop", "confirm", "export"))
    globals()[parser.parse_args().action]()
