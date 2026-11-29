"""Serialize numpy scalar decisions without modifying frozen evaluation logic."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
import numpy as np
from scripts.evaluation import evaluate_scratch_research_candidates as evaluation
from scripts.evaluation import run_scratch_candidate_workers as workers
from scripts.evaluation import report_scratch_research_candidates as report


def scalar(value):
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=scalar),encoding="utf-8")


def main(stage):
    exp=evaluation.exp
    original_write=exp.write
    note=exp.OUT/"serialization_fix.json"
    if not note.exists():
        original_write(note,dict(created_utc=exp.now(),error="numpy boolean decision is not supported by default json.dumps",
            fix="Convert numpy scalar values to their identical Python scalar values only at JSON serialization.",
            frozen_evaluator_sha256=exp.sha(evaluation.__file__),worker_script_sha256=exp.sha(workers.__file__),
            serialization_wrapper_sha256=exp.sha(__file__),metric_formulas_changed=False,decision_rules_changed=False,
            thresholds_changed=False,retraining_required=False))
    else:
        record=exp.read(note)
        assert record["serialization_wrapper_sha256"]==exp.sha(__file__)
        assert record["frozen_evaluator_sha256"]==exp.sha(evaluation.__file__)
    exp.write=write
    {"analysis":evaluation.analysis,"finalize":workers.finalize,"report":report.report}[stage]()


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("analysis","finalize","report"));args=parser.parse_args()
    main(args.stage)
