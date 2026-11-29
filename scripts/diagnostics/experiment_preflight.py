"""Read-only gate for new scratch experiment plans; never starts training.

Usage: python -m scripts.diagnostics.experiment_preflight --plan PATH
Legacy frozen protocols are evidence, not inputs to this new planning schema.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def check(plan: dict, root: Path = ROOT) -> list[str]:
    errors = []

    def require(ok, message):
        if not ok:
            errors.append(message)

    require(plan.get("schema") == "scratch-experiment-plan-v1", "Unsupported plan schema")
    stage = plan.get("stage")
    require(stage in {"diagnostic", "pilot", "confirmation"}, "Stage must be explicit")
    for key in ("question", "decision_if_supported", "decision_if_rejected", "hypothesis_evidence"):
        require(bool(plan.get(key)), f"Missing decision-bearing field: {key}")
    require(plan.get("pipeline") == "detect_then_repair", "Keep detector -> predicted mask -> repair")
    require(plan.get("new_real_annotations") is False, "New real annotations are currently deferred")
    require(plan.get("historical54_role") == "regression_only", "Historical 54 sources cannot become a new blind test")
    require(plan.get("teacher_is_ground_truth") is False, "Teacher predictions are not ground truth")
    require(bool(plan.get("source_lineage_check")), "Source coordinate/resize lineage must be recorded")
    require(bool(plan.get("label_semantics")), "Visible injection, support, unknown and original damage must be distinguished")
    for raw in plan.get("hypothesis_evidence", []):
        require((root / raw).is_file(), f"Missing evidence: {raw}")
    splits = plan.get("sources", {})
    sets = {key: set(splits.get(key, [])) for key in ("train", "selection", "regression")}
    for a, b in (("train", "selection"), ("train", "regression"), ("selection", "regression")):
        require(not (sets[a] & sets[b]), f"Source overlap: {a}/{b}")
    require(bool(sets["selection"]), "List actual development source IDs")
    require(bool(plan.get("sources_verified_against_manifest")), "Verify source lists against actual manifest")
    # Compare roles to the existing frozen dataset; a boolean assertion is insufficient.
    protocol_file = root / "artifacts/evaluations/segformer_geometry_matched_rendering_20261025/protocol.json"
    if protocol_file.is_file():
        protocol = json.loads(protocol_file.read_text(encoding="utf-8-sig"))
        def source_ids(rows):
            return {str(r["source_id"]) for r in rows}
        expected = {"train": source_ids(protocol["train"]),
                    "selection": source_ids(protocol["evaluation"]["development"]),
                    "regression": source_ids(protocol["evaluation"]["confirmation"])}
        for role in sets:
            require(sets[role] <= expected[role], f"Sources do not belong to frozen {role} pool")
    else:
        errors.append("Frozen source-role protocol unavailable")
    resources = plan.get("resources", {})
    for key in ("estimated_new_bytes", "max_new_bytes", "minimum_free_bytes"):
        value = resources.get(key)
        require(isinstance(value, int) and not isinstance(value, bool) and value >= 0, f"Invalid resource budget: {key}")
    if all(isinstance(resources.get(k), int) for k in ("estimated_new_bytes", "max_new_bytes")):
        require(resources["estimated_new_bytes"] <= resources["max_new_bytes"], "Estimated output exceeds storage cap")
    if all(type(resources.get(k)) is int for k in ("max_new_bytes", "minimum_free_bytes")):
        require(shutil.disk_usage(root).free - resources["max_new_bytes"] >= resources["minimum_free_bytes"], "Storage cap would breach required free-space reserve")
    require(bool(resources.get("cache_retention")), "Record bounded score cache retention")
    require(plan.get("overwrite_historical_outputs") is False, "Historical outputs must remain immutable")
    require(bool(plan.get("stop_conditions")), "Specify stopping conditions before execution")
    runs = plan.get("runs", [])
    total = sum(r.get("updates", 0) for r in runs if type(r.get("updates")) is int)
    require(type(plan.get("total_updates")) is int and plan.get("total_updates") == total, "Declared total_updates disagrees with run list")
    require(type(plan.get("run_count")) is int and plan.get("run_count") == len(runs), "Declared run_count disagrees with run list")
    if stage == "diagnostic":
        require(not runs and total == 0, "Diagnostic stage must not train")
        require(bool(plan.get("cache_inputs")), "Identify existing cache inputs for the no-training diagnostic")
        for raw in plan.get("cache_inputs", []):
            require((root / raw).exists(), f"Missing cached input: {raw}")
    else:
        require(bool(runs), "Training needs explicit matched runs")
        require(bool(sets["train"]) and bool(sets["regression"]), "Training requires all source lists")
        require(plan.get("comparison") == "same_budget_control", "Primary comparator must be same-budget control")
        require(plan.get("threshold_selection_split") == "selection", "Choose thresholds only on development sources")
        require(bool(plan.get("fixed_endpoint")), "Freeze endpoint selection rule")
        require(bool(plan.get("prior_diagnostic")), "Training requires a completed diagnostic record")
        if plan.get("prior_diagnostic"):
            require((root / plan["prior_diagnostic"]).is_file(), "Prior diagnostic file does not exist")
        primary = plan.get("primary", {})
        require(primary.get("direction") in {"increase", "decrease"}, "Invalid primary direction")
        require(primary.get("unit") in {"fraction", "percent", "mse"}, "Invalid primary unit")
        for key in ("metric", "unit", "direction", "effect_rationale"):
            require(bool(primary.get(key)), f"Missing primary metric field: {key}")
        base, effect = primary.get("control_value"), primary.get("minimum_effect")
        numeric = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
        require(numeric(base) and numeric(effect) and effect > 0, "Primary baseline/effect must be finite and effect positive")
        if numeric(base) and numeric(effect) and primary.get("unit") in {"fraction", "percent"}:
            target = base + effect if primary.get("direction") == "increase" else base - effect
            ceiling = 1 if primary["unit"] == "fraction" else 100
            require(0 <= base <= ceiling and 0 <= target <= ceiling, "Primary gain is impossible given metric bounds")
        if numeric(base) and numeric(effect) and primary.get("unit") == "mse":
            require(base >= 0 and (primary.get("direction") != "decrease" or effect <= base), "MSE improvement cannot imply negative MSE")
        guards = plan.get("guardrails", {})
        require(all(k in guards for k in ("injection_precision", "uninjected_change_mse", "whole_repair_mse")), "Missing detection/repair guardrails")
        require(all(isinstance(v, dict) and numeric(v.get("max_regression")) and v["max_regression"] >= 0 and v.get("rationale") for v in guards.values()), "Guardrail tolerances and rationale must be frozen")
        require(all(r.get("arm") and type(r.get("seed")) is int and r["seed"] >= 0 and type(r.get("updates")) is int and r["updates"] > 0 for r in runs), "Incomplete run specification")
        require("control" in {r.get("arm") for r in runs} and len({r.get("arm") for r in runs}) >= 2, "Need control and at least one candidate arm")
        by_seed = {}
        for r in runs:
            by_seed.setdefault(r.get("seed"), []).append(r)
        arms = {r.get("arm") for r in runs}
        for seed, entries in by_seed.items():
            require(len(entries) == len(arms) and {r.get("arm") for r in entries} == arms and len({r.get("updates") for r in entries}) == 1, f"Unmatched arms/budget for seed {seed}")
        if stage == "confirmation":
            require(len(by_seed) >= 3, "Confirmation needs at least three paired training orders/seeds")
        if plan.get("consecutive_primary_failures", 0) >= 2:
            require(bool(plan.get("new_mechanistic_evidence")), "Two failed rounds require new evidence, not another coefficient")
        raw_output = plan.get("output_directory", "")
        output = (root / raw_output).resolve()
        base_output = (root / "artifacts/evaluations").resolve()
        require(bool(raw_output) and output.is_relative_to(base_output) and output != base_output, "Output must be a new child of artifacts/evaluations")
        require(not output.exists(), "Use a fresh output directory, especially after hardlink deduplication")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    errors = check(plan)
    print(json.dumps({"ready_within_declared_stage": not errors, "stage": plan.get("stage"), "errors": errors,
                      "limits": "Checks declared plan and file availability; does not establish scientific benefit or independently re-audit all source lineage. Does not launch training."}, ensure_ascii=False, indent=2))
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
