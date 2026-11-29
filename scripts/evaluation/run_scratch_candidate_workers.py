"""Disjoint evaluation/verification workers; never changes the frozen evaluator.

Only scheduling and output-status paths differ. Model arithmetic, inputs,
thresholds, metric code and Telea implementation remain frozen.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
import numpy as np
from scripts.evaluation import evaluate_scratch_research_candidates as e
exp=e.exp;OUT=e.OUT
GROUPS=(("frozen","control_s1","multi_renderer_s2","control_s3"),
        ("multi_renderer_s1","local_distance_s2","multi_renderer_s3"),
        ("local_distance_s1","control_s2","local_distance_s3"))


def prepare():
    p,selections=e.check()
    assert not (OUT/"execution_orchestration.json").exists()
    assert set(sum(GROUPS,()))==set(selections) and len(sum(GROUPS,()))==len(selections)
    quarantined=[]
    # The interrupted sequential evaluator may have left one incomplete file.
    # Preserve any such generated file by renaming it, never touching inputs.
    for ident in selections:
        for dataset in e.DATASETS:
            directory=OUT/ident/dataset
            if not directory.exists():continue
            for path in list((directory/"scores").glob("*.npz"))+list(directory.glob("result.json")):
                try:
                    if path.suffix==".npz":
                        with np.load(path) as z:
                            score=z["score"]
                            assert score.shape==(512,512) and score.dtype==np.float32 and np.isfinite(score).all()
                    else:exp.read(path)
                except (ValueError,EOFError,OSError,AssertionError,KeyError) as error:
                    assert path.resolve().is_relative_to(OUT.resolve())
                    target=path.with_name(path.name+".interrupted")
                    assert not target.exists()
                    path.rename(target);quarantined.append(dict(path=str(target),reason=repr(error)))
    exp.write(OUT/"execution_orchestration.json",dict(created_utc=exp.now(),groups=GROUPS,
        script_sha256=exp.sha(__file__),frozen_evaluator_sha256=exp.sha(e.__file__),
        selections_sha256=exp.sha(OUT/"frozen_selections.json"),quarantined=quarantined,
        reason="Evaluation CPU/statistics/Telea overlap across independent model outputs;9training runs already completed serially.",
        model_arithmetic_changed=False,thresholds_changed=False,decision_rules_changed=False))
    exp.write(OUT/"status.json",dict(status="parallel_evaluation_and_replay",workers=3,confirmation_opened=True))
    print("Prepared disjoint workers",GROUPS,"quarantined",quarantined,flush=True)


def check():
    record=exp.read(OUT/"execution_orchestration.json")
    assert record["script_sha256"]==exp.sha(__file__) and record["frozen_evaluator_sha256"]==exp.sha(e.__file__)
    assert record["selections_sha256"]==exp.sha(OUT/"frozen_selections.json")
    return e.check()


def worker(index):
    exp.configure();p,selections=check()
    subset={ident:selections[ident] for ident in GROUPS[index]}
    original_check=e.check
    original_write=exp.write
    def local_write(path,obj):
        if path==OUT/"status.json":path=OUT/f"status_worker{index}.json"
        return original_write(path,obj)
    e.check=lambda:(p,subset);exp.write=local_write
    e.evaluate()
    e.check=original_check
    rows=exp.read(OUT/"evaluation_inputs.json");lookup={(r["dataset"],r["id"]):r for r in rows}
    replayed=baseline_exact=0;results=[]
    for ident in subset:
        for dataset in e.DATASETS:
            folder=OUT/ident/dataset;result=exp.read(folder/"result.json")
            assert e.summarize(result["records"],result["threshold"])==result["selected"]
            fixed=e.summarize(result["records"],.39);fixed.pop("repairs")
            assert fixed==result["fixed039"]
            for rec in result["records"]:
                row=lookup[dataset,rec["id"]];image,truth,ignore=e.load_input(row);clean=exp.rgb(row["clean_path"])
                path=folder/"scores"/f'{row["id"]}.npz';assert exp.sha(path)==rec["score_sha256"]
                with np.load(path) as z:score=z["score"]
                points,metrics,mask,restored=e.measure(row,image,clean,truth,ignore,score,result["threshold"])
                assert points==rec["points"] and metrics==rec["repair"]
                path=folder/"masks"/f'{row["id"]}.png'
                assert exp.sha(path)==rec["mask_sha256"] and np.array_equal(exp.gray(path),mask)
                example=folder/"repairs"/f'{row["id"]}.png'
                if example.exists():assert np.array_equal(exp.rgb(example),restored)
                if ident=="frozen" and dataset in ("regression","additive"):
                    old_path=e.OLD/"frozen"/("confirmation/scores" if dataset=="regression" else "supplementary_probe")/f'{row["id"]}.npz'
                    with np.load(old_path) as z:assert np.array_equal(score,z["score"])
                    baseline_exact+=1
                replayed+=1
            results.append(dict(id=ident,dataset=dataset,records=len(result["records"]),result_sha256=exp.sha(folder/"result.json")))
            original_write(OUT/f"status_worker{index}.json",dict(status="verifying",run=ident,dataset=dataset,replayed=replayed,confirmation_opened=True))
            print("REPLAY",index,ident,dataset,"passed",flush=True)
    original_write(OUT/f"verification_worker{index}.json",dict(status="passed",ids=list(subset),full_pipeline_replays=replayed,
        baseline_scores_exact=baseline_exact,results=results,script_sha256=exp.sha(__file__),evaluator_sha256=exp.sha(e.__file__)))
    original_write(OUT/f"status_worker{index}.json",dict(status="completed",models=list(subset),replayed=replayed))
    print("WORKER COMPLETE",index,replayed,flush=True)


def finalize():
    import torch
    exp.configure();p,selections=check()
    workers=[exp.read(OUT/f"verification_worker{i}.json") for i in range(3)]
    assert all(v["status"]=="passed" and v["script_sha256"]==exp.sha(__file__) and v["evaluator_sha256"]==exp.sha(e.__file__) for v in workers)
    assert sorted(i for v in workers for i in v["ids"])==sorted(selections)
    for worker_record in workers:
        for row in worker_record["results"]:
            assert exp.sha(OUT/row["id"]/row["dataset"]/"result.json")==row["result_sha256"]
    assert sum(v["full_pipeline_replays"] for v in workers)==15660
    assert sum(v["baseline_scores_exact"] for v in workers)==918
    assert exp.sha(OUT/"evaluation_inputs.json")== (OUT/"evaluation_inputs.sha256").read_text().strip()
    jobs=exp.read(OUT/"training_manifest.json");cache_count=update_count=input_checks=0
    for j in jobs:
        for cache in j["versions"].values():
            assert exp.sha(cache["path"])==cache["sha256"]
            with np.load(cache["path"]) as z:
                assert exp.base.digest(z["image"])==cache["image_digest"] and exp.base.digest(z["truth"])==cache["truth_digest"] and exp.base.digest(z["ignore"])==cache["ignore_digest"]
            cache_count+=1
    for run in p["runs"]:
        logs=exp.read(OUT/run["id"]/"training_log.json");assert len(logs)==2284
        ordered=[j for epoch in range(1,5) for j in exp.ordered_jobs(jobs,epoch,run["seed"])]
        assert [j["key"] for j in ordered]==p["job_orders"][str(run["seed"])]
        for j,log in zip(ordered,logs):
            version="r1" if run["arm"]=="multi_renderer" and j["r1"] else "r0"
            assert log["key"]==j["key"] and log["version"]==version and log["cache_sha256"]==j["versions"][version]["sha256"]
            update_count+=1
    rows=exp.read(OUT/"evaluation_inputs.json")
    for row in rows:
        assert exp.sha(row["clean_path"])==row["clean_sha256"]
        if "cache" in row:assert exp.sha(row["cache"])==row["cache_sha256"]
        else:
            for item in row["files"].values():assert exp.sha(item["path"])==item["sha256"]
        image,truth,ignore=e.load_input(row);clean=exp.rgb(row["clean_path"])
        assert exp.base.digest(image)==row["image_digest"] and exp.base.digest(truth)==row["truth_digest"] and exp.base.digest(ignore)==row["ignore_digest"]
        assert np.array_equal(truth,np.abs(image.astype(np.int16)-clean.astype(np.int16)).max(2)>=3)
        input_checks+=1
    from photo_revival.native_zoo_detection import NativeZooScratchDetector,_load
    adapter_checks=[];cpu_checks=[];digests={};row=rows[0];image,_,_=e.load_input(row)
    for ident,selection in selections.items():
        with np.load(OUT/ident/"regression/scores"/f'{row["id"]}.npz') as z:expected=z["score"]
        pred=NativeZooScratchDetector(OUT/f"{ident}_research_detector.json","cuda").detect_with_details(image)
        assert np.array_equal(pred.score,expected) and not pred.metadata["uses_annotations"] and not pred.metadata["resize"]
        adapter_checks.append(ident);_load.cache_clear();torch.cuda.empty_cache()
        model=exp.base.previous.load_model(OUT/ident/"endpoint.pt",device="cpu").eval().requires_grad_(False)
        digest=hashlib.sha256()
        for name,tensor in model.state_dict().items():digest.update(name.encode());digest.update(tensor.detach().contiguous().numpy().tobytes())
        digests[ident]=digest.hexdigest()
        with torch.inference_mode():actual=model(exp.models.tensor(image,"cpu")).sigmoid()[0,0].numpy()
        delta=float(np.max(np.abs(actual-expected)));assert delta<.0001
        cpu_checks.append(dict(id=ident,max_score_delta=delta,mask_flips=int(np.count_nonzero((actual>=selection["threshold"])!=(expected>=selection["threshold"])))))
        del model;gc.collect()
    for arm in exp.ARMS:assert len({digests[f"{arm}_s{s}"] for s in range(1,4)})==3
    opening=exp.read(OUT/"confirmation_opening.json");frozen=exp.read(OUT/"evaluation_protocol.json")
    assert opening["created_utc"]>frozen["created_utc"] and opening["evaluation_protocol_sha256"]==exp.sha(OUT/"evaluation_protocol.json")
    assert exp.sha(e.OLD/"supplementary_probe.json")==frozen["historical_probe_manifest_sha256"]
    e.analysis()
    exp.write(OUT/"verification.json",dict(status="passed",cache_checks=cache_count,training_update_checks=update_count,
        input_checks=input_checks,full_pipeline_replays=15660,baseline_scores_exact=918,adapter_checks=adapter_checks,cpu_checks=cpu_checks,
        weight_digests=digests,three_distinct_endpoints_per_arm=True,protocol_before_confirmation=True,new_real_annotations=0,
        product_default_changed=False,verification_worker_sha256=[exp.sha(OUT/f"verification_worker{i}.json") for i in range(3)],
        orchestration_sha256=exp.sha(OUT/"execution_orchestration.json"),frozen_evaluator_sha256=exp.sha(e.__file__)))
    print("ALL VERIFIED",update_count,"updates;15660 pipeline replays",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("prepare","worker","finalize"));parser.add_argument("--index",type=int,choices=range(3));args=parser.parse_args()
    {"prepare":prepare,"worker":lambda:worker(args.index),"finalize":finalize}[args.stage]()
