"""Describe the already-declared .39 workpoint on supplementary probe scores.

Run after confirmation. No new threshold, checkpoint, gate or training change.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from scripts.training import refine_synthetic_faint_sampling as exp


def main():
    p = exp.check()
    assert p["selection"]["fixed_threshold_supplement"] == .39
    probe = exp.read(exp.OUT / "supplementary_probe.json")
    sources = {r["source_id"]: r for r in p["evaluation"]["confirmation"] if r["control"]}
    results = {}
    for arm in exp.ARMS:
        records = []
        for row in probe["arms"][arm]["records"]:
            clean = exp.rgb(sources[row["source_id"]]["clean_path"])
            image, truth, ignore = exp.diagnosis.probe(clean, row["source_id"], row["width"], row["delta"], row["broken"], row["polarity"])
            assert exp.base.digest(truth) == row["truth_digest"]
            path = exp.OUT / arm / "supplementary_probe" / f'{row["id"]}.npz'
            assert exp.sha(path) == row["score_sha256"]
            with np.load(path) as z:
                mask = z["score"] >= .39
            c = exp.diagnosis.counts(mask, truth, ignore)
            positive = mask[truth & ~ignore]
            negative = mask[~truth & ~ignore]
            assert c == {"tp": int(positive.sum()), "fn": int(positive.size - positive.sum()), "fp": int(negative.sum()), "tn": int(negative.size - negative.sum())}
            records.append({"id": row["id"], "source_id": row["source_id"], **c})
        results[arm] = {"metrics": exp.diagnosis.metric(records), "records": records}
    exp.write(exp.OUT / "supplementary_probe_fixed039.json", {"status": "passed", "threshold": .39, "arms": results,
        "script_sha256": exp.sha(__file__), "phase": "post_confirmation_description_at_predeclared_fixed_threshold",
        "used_for_checkpoint_or_threshold_selection": False, "additional_repair_outputs": False})
    print({arm: result["metrics"] for arm, result in results.items()}, flush=True)


if __name__ == "__main__":
    main()
