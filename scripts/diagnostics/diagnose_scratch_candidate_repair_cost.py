"""Post-hoc oracle-mask diagnostic, never an automatic detector result.

All automatic scores/thresholds are already fixed. This separates the cost of
Telea on a correctly located injection from changes caused by selected pixels
outside the injection. No training, tuning, or product output uses this mask.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
import numpy as np
from scripts.evaluation import evaluate_scratch_research_candidates as e


def main():
    e.exp.configure();p,selections=e.check()
    for ident in selections:
        for ds in e.DATASETS:assert (e.OUT/ident/ds/"result.json").exists()
    records=[]
    for row in e.exp.read(e.OUT/"evaluation_inputs.json"):
        if row["control"]:continue
        image,truth,ignore=e.load_input(row);clean=e.exp.rgb(row["clean_path"])
        restored=e.repair(image,truth.astype(np.uint8)*255)
        assert np.array_equal(restored[~truth],image[~truth])
        records.append(dict(id=row["id"],source_id=row["source_id"],dataset=row["dataset"],group=row["group"],
            input_mse=e.mse(image,clean),oracle_whole_mse=e.mse(restored,clean),
            oracle_noninjected_mse=e.mse(restored,clean,~truth & ~ignore)))
        if len(records)%300==0:print("Oracle mask diagnostic",len(records),"/1512",flush=True)
    assert len(records)==1512 and all(r["oracle_noninjected_mse"]==0 for r in records)
    summary={}
    for ds in e.DATASETS:
        rows=[r for r in records if r["dataset"]==ds]
        summary[ds]={k:float(np.mean([r[k] for r in rows])) for k in ("input_mse","oracle_whole_mse","oracle_noninjected_mse")}
        summary[ds]["cases"]=len(rows)
        summary[ds]["oracle_worse_than_input_cases"]=sum(r["oracle_whole_mse"]>r["input_mse"] for r in rows)
    e.exp.write(e.OUT/"posthoc_oracle_repair_diagnostic.json",dict(status="completed",posthoc=True,
        role="Known visible-injection mask diagnostic only; NOT an automatic detector score, NOT a mathematical performance bound.",
        used_for_selection=False,training_updates=0,new_real_annotations=0,
        evaluator_sha256=e.exp.sha(e.__file__),diagnostic_sha256=e.exp.sha(__file__),
        automatic_results_sha256={i:{ds:e.exp.sha(e.OUT/i/ds/"result.json") for ds in e.DATASETS} for i in selections},
        summary=summary,records=records))
    print(summary,flush=True)


if __name__=="__main__":main()
