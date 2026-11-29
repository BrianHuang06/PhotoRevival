"""Frozen replay of the historical three-suite benchmark for matched renderer A."""
from __future__ import annotations
import argparse
import gc
import hashlib
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from scripts.training import compare_matched_scratch_renderer as exp
from scripts.evaluation import evaluate_scratch_research_candidates as e

OUT, OLD = exp.OUT, exp.OLD
DATASETS = e.DATASETS


def freeze():
    p = exp.check(); assert not (OUT / "evaluation_protocol.json").exists()
    selections = exp.read(OUT / "frozen_selections.json")
    assert len(selections) == 3
    for ident, s in selections.items(): assert exp.sha(OUT / ident / "endpoint.pt") == s["checkpoint_sha256"]
    selection_freeze = exp.read(OUT / "selection_freeze.json")
    assert selection_freeze["selections_sha256"] == exp.sha(OUT / "frozen_selections.json")
    assert exp.sha(p["evaluation_inputs"]) == p["evaluation_inputs_sha256"]
    shutil.copyfile(p["evaluation_inputs"], OUT / "evaluation_inputs.json")
    (OUT / "evaluation_inputs.sha256").write_text(exp.sha(OUT / "evaluation_inputs.json"), encoding="ascii")
    exp.write(OUT / "evaluation_protocol.json", dict(created_utc=exp.now(), script_sha256=exp.sha(__file__),
        protocol_sha256=exp.sha(OUT / "protocol.json"), selections_sha256=exp.sha(OUT / "frozen_selections.json"),
        inherited_measurement_sha256=exp.sha(e.__file__), input_manifest_sha256=exp.sha(OUT / "evaluation_inputs.json"),
        rules=p["decision_rules"], evaluation_spec=p["evaluation_spec"],
        benchmark_previously_seen=True, new_candidate_outputs_previously_seen=False))
    (OUT / "evaluation_protocol.sha256").write_text(exp.sha(OUT / "evaluation_protocol.json"), encoding="ascii")
    print("EVALUATION FROZEN: historical regression;3 new models x1566", flush=True)


def check():
    p = exp.check(); f = exp.read(OUT / "evaluation_protocol.json")
    assert exp.sha(OUT / "evaluation_protocol.json") == (OUT / "evaluation_protocol.sha256").read_text().strip()
    assert exp.sha(__file__) == f["script_sha256"] and exp.sha(e.__file__) == f["inherited_measurement_sha256"]
    assert exp.sha(OUT / "protocol.json") == f["protocol_sha256"]
    assert exp.sha(OUT / "frozen_selections.json") == f["selections_sha256"]
    assert exp.sha(OUT / "evaluation_inputs.json") == f["input_manifest_sha256"] == p["evaluation_inputs_sha256"]
    for ident, ref in p["reused_references"].items():
        assert exp.sha(Path(ref["path"]) / "endpoint.pt") == ref["checkpoint_sha256"]
        assert exp.sha(Path(ref["path"]) / "runtime.json") == ref["runtime_sha256"]
        for d, digest in ref["results"].items(): assert exp.sha(Path(ref["path"]) / d / "result.json") == digest
    return p, exp.read(OUT / "frozen_selections.json")


def worker(index):
    p, selections = check(); ident = f"matched_s{index+1}"
    exp.write(OUT / f"worker{index}_opening.json", dict(created_utc=exp.now(), run=ident,
        evaluation_protocol_sha256=exp.sha(OUT / "evaluation_protocol.json"), benchmark_previously_seen=True))
    original_out, original_check, original_write = e.OUT, e.check, e.exp.write
    try:
        e.OUT, e.check = OUT, lambda: (p, {ident: selections[ident]})
        def worker_write(path, value):
            target = OUT / f"status_worker{index}.json" if Path(path) == OUT / "status.json" else path
            exp.write(target, value)
        e.exp.write = worker_write
        e.evaluate()
    finally:
        e.OUT, e.check, e.exp.write = original_out, original_check, original_write
    rows = exp.read(OUT / "evaluation_inputs.json"); replayed = 0; result_checks = []
    for dataset in DATASETS:
        result = exp.read(OUT / ident / dataset / "result.json")
        by_id = {r["id"]: r for r in result["records"]}; threshold = selections[ident]["threshold"]
        expected_rows = [r for r in rows if r["dataset"] == dataset]
        assert len(by_id) == len(expected_rows) == len(result["records"])
        for row in expected_rows:
            record = by_id[row["id"]]; folder = OUT / ident / dataset
            score_path = folder / "scores" / f'{row["id"]}.npz'
            mask_path = folder / "masks" / f'{row["id"]}.png'
            assert exp.sha(score_path) == record["score_sha256"] and exp.sha(mask_path) == record["mask_sha256"]
            with np.load(score_path) as z: score = z["score"]
            assert score.dtype == np.float32 and score.shape == (512,512) and np.isfinite(score).all()
            image, truth, ignore = e.load_input(row); clean = exp.rgb(row["clean_path"])
            points, repair_metrics, mask, restored = e.measure(row,image,clean,truth,ignore,score,threshold)
            assert points == record["points"] and repair_metrics == record["repair"]
            assert np.array_equal(mask, exp.gray(mask_path))
            repair_path = folder / "repairs" / f'{row["id"]}.png'
            if row["source_id"] == p["evaluation"]["confirmation"][0]["source_id"]:
                assert np.array_equal(restored, exp.rgb(repair_path))
            replayed += 1
        assert e.summarize(result["records"],threshold) == result["selected"]
        fixed = e.summarize(result["records"],.39); fixed.pop("repairs")
        assert fixed == result["fixed039"]
        result_checks.append(dict(dataset=dataset, result_sha256=exp.sha(OUT / ident / dataset / "result.json")))
        print("REPLAY VERIFIED", ident, dataset, len(expected_rows), flush=True)
    exp.write(OUT / f"verification_worker{index}.json", dict(status="passed", run=ident,
        score_mask_metric_repair_replays=replayed, results=result_checks, script_sha256=exp.sha(__file__),
        checkpoint_sha256=selections[ident]["checkpoint_sha256"], completed_utc=exp.now()))
    exp.write(OUT / f"status_worker{index}.json", dict(status="complete", run=ident, replays=replayed))


def results():
    p, selections = check()
    values = {i:{d:exp.read(OUT / i / d / "result.json") for d in DATASETS} for i in selections}
    values.update({i:{d:exp.read(Path(ref["path"]) / d / "result.json") for d in DATASETS}
                   for i,ref in p["reused_references"].items()})
    return p, selections, values


def analysis():
    p, selections, values = results()
    def per_run(value, point="selected"):
        r = value["regression"][point]; w = value["withheld"][point]
        return dict(faint_recall=r["faint"]["source_macro_recall"], fragment_recall=r["fragments"]["source_macro_recall"],
            r2_recall=w["all"]["source_macro_recall"], r2_precision=w["all"]["precision"],
            additive_recall=value["additive"][point]["all"]["source_macro_recall"], near_band_fp=r["near_band_fp"],
            old_recall=r["all"]["source_macro_recall"], old_precision=r["all"]["precision"])
    metrics = {i:per_run(v) for i,v in values.items()}
    arms = {a:[f"{a}_s{s}" for s in range(1,4)] for a in ("control","multi_renderer","matched")}
    means = {a:{k:float(np.mean([metrics[i][k] for i in ids])) for k in next(iter(metrics.values()))} for a,ids in arms.items()}
    repair_means = {a:{d:{k:float(np.mean([values[i][d]["selected"]["repairs"][k] for i in ids]))
        for k in ("input_mse","whole_mse","normal_mse","scratch_mse")} for d in DATASETS} for a,ids in arms.items()}
    comparisons = {}
    for other in ("control","multi_renderer"):
        paired = []
        for seed in range(1,4):
            a,b = f"matched_s{seed}",f"{other}_s{seed}"
            paired.append(dict(seed=seed,**{k:metrics[a][k]-metrics[b][k] for k in metrics[a]}))
        delta = {k:means["matched"][k]-means[other][k] for k in means[other]}
        relative = {d:{k:repair_means["matched"][d][k]/repair_means[other][d][k]-1
            for k in ("whole_mse","normal_mse")} for d in DATASETS}
        group_delta = {g:float(np.mean([values[f"matched_s{s}"]["regression"]["selected"]["groups"][g]["source_macro_recall"]-
                                      values[f"{other}_s{s}"]["regression"]["selected"]["groups"][g]["source_macro_recall"] for s in range(1,4)]))
                       for g in values["matched_s1"]["regression"]["selected"]["groups"]}
        clustered = {}
        for d,kind in (("regression","faint"),("regression","fragments"),("withheld","all"),("additive","all")):
            differences = []
            for s in range(1,4):
                a=e.source_values(values[f"matched_s{s}"][d],kind); b=e.source_values(values[f"{other}_s{s}"][d],kind)
                assert a.keys() == b.keys(); differences.append([a[sid]-b[sid] for sid in sorted(a)])
            clustered[d+"_"+kind] = e.bootstrap(np.mean(differences,axis=0))
        comparisons[other]=dict(paired_orders=paired, mean_delta=delta, old_class_recall_delta=group_delta,
            repair_relative=relative, descriptive_source_cluster_bootstrap=clustered)
    c = comparisons["control"]; d = c["mean_delta"]
    signal = dict(r2_recall_plus2pp=d["r2_recall"]>=.02,
        positive_in_two_orders=sum(x["r2_recall"]>0 for x in c["paired_orders"])>=2,
        r2_precision_retained=d["r2_precision"]>=-.005)
    guardrails = dict(development_eligible=all(v["eligible"] for v in selections.values()) and
        all(p["reused_references"][f"control_s{s}"]["selection"]["eligible"] for s in range(1,4)),
        faint_recall_retained=d["faint_recall"]>=-.005,fragment_recall_retained=d["fragment_recall"]>=-.005,
        each_old_class_retained=min(c["old_class_recall_delta"].values())>=-.01,
        telea_whole_and_normal_retained=all(v<=.01 for ds in c["repair_relative"].values() for v in ds.values()))
    fixed = {a:{k:float(np.mean([per_run(values[i],"fixed039")[k] for i in ids])) for k in next(iter(metrics.values()))} for a,ids in arms.items()}
    output = dict(created_utc=exp.now(), status="analyzed", benchmark_previously_seen=True, means=means, repair_means=repair_means,
        metrics=metrics, comparisons=comparisons, fixed039_detection_only=fixed, signal=signal, guardrails=guardrails,
        passed=all(signal.values()) and all(guardrails.values()), thresholds={i:v["threshold"] for i,v in selections.items()},
        retention="All three endpoints retained; partial benefits and regressions reported together; product default unchanged",
        result_hashes={i:{ds:exp.sha((OUT if i.startswith("matched_") else OLD)/i/ds/"result.json") for ds in DATASETS} for i in values})
    exp.write(OUT / "analysis.json", output)
    print("ANALYSIS", dict(means=means, signal=signal,guardrails=guardrails,passed=output["passed"]), flush=True)
    return output


def finalize():
    import torch
    exp.configure(); p,selections = check()
    workers = [exp.read(OUT / f"verification_worker{i}.json") for i in range(3)]
    for index,worker_record in enumerate(workers):
        assert worker_record["status"] == "passed" and worker_record["script_sha256"] == exp.sha(__file__)
        assert worker_record["run"] == f"matched_s{index+1}"
        for item in worker_record["results"]:
            assert exp.sha(OUT / worker_record["run"] / item["dataset"] / "result.json") == item["result_sha256"]
        opening = exp.read(OUT / f"worker{index}_opening.json")
        assert opening["created_utc"] > exp.read(OUT / "evaluation_protocol.json")["created_utc"]
    assert sum(w["score_mask_metric_repair_replays"] for w in workers) == 4698
    jobs=exp.read(OUT / "training_manifest.json"); cache_checks=update_checks=label_matches=histogram_checks=0
    train_sources={row["source_id"]:row for row in p["train"]}
    backgrounds={}
    original_jobs=exp.read(OLD / "training_manifest.json")
    for j,original in zip(jobs,original_jobs):
        assert {k:v for k,v in j.items() if k not in ("versions","original_r1_reference")} == {k:v for k,v in original.items() if k!="versions"}
        for version,cache in j["versions"].items():
            assert exp.sha(cache["path"]) == cache["sha256"]
            with np.load(cache["path"]) as z:
                assert exp.base.digest(z["image"])==cache["image_digest"] and exp.base.digest(z["truth"])==cache["truth_digest"] and exp.base.digest(z["ignore"])==cache["ignore_digest"]
            cache_checks+=1
        if j["r1"]:
            assert all(j["versions"]["r1"][k]==j["versions"]["r0"][k] for k in ("truth_digest","ignore_digest","positive_pixels","difference_bins"));label_matches+=1
            sid=j["source_id"]
            if sid not in backgrounds: backgrounds[sid]=exp.rgb(train_sources[sid]["clean_path"])
            clean=exp.old.render.transformed(backgrounds[sid],j)
            with np.load(j["versions"]["r0"]["path"]) as z: r0=z["image"].copy();truth=z["truth"].copy()
            with np.load(j["versions"]["r1"]["path"]) as z: matched=z["image"].copy()
            before=r0.astype(np.int16)-clean.astype(np.int16);after=matched.astype(np.int16)-clean.astype(np.int16)
            d0=np.abs(before).max(2);d1=np.abs(after).max(2)
            s0=np.sign(np.take_along_axis(before,np.abs(before).argmax(2)[...,None],axis=2)[...,0])
            s1=np.sign(np.take_along_axis(after,np.abs(after).argmax(2)[...,None],axis=2)[...,0])
            assert np.array_equal(d1>=3,truth) and np.array_equal(d0>=3,truth)
            assert np.array_equal(s0[truth],s1[truth]) and np.array_equal(matched[~truth],r0[~truth])
            for polarity in (-1,1):
                selected=truth&(s0==polarity)
                assert np.array_equal(np.bincount(d0[selected],minlength=256),np.bincount(d1[selected],minlength=256))
            histogram_checks+=1
    del backgrounds
    for index,run in enumerate(p["runs"],1):
        dev=exp.read(OUT / run["id"] / "development/records.json")
        choice=exp.read(OUT / run["id"] / "selection.json")
        assert exp.base.parent.select(dev)==choice
        logs=exp.read(OUT / run["id"] / "training_log.json")
        control=exp.read(OLD / f"control_s{index}" / "training_log.json")
        previous_a=exp.read(OLD / f"multi_renderer_s{index}" / "training_log.json")
        ordered=[j for epoch in range(1,5) for j in exp.old.ordered_jobs(jobs,epoch,run["seed"])]
        assert len(logs)==len(control)==len(previous_a)==len(ordered)==2284
        assert [j["key"] for j in ordered]==p["job_orders"][str(run["seed"])]
        for j,log,c,a in zip(ordered,logs,control,previous_a):
            version="r1" if j["r1"] else "r0"
            assert j["key"]==log["key"]==c["key"]==a["key"]
            assert log["version"]==a["version"]==version and c["version"]=="r0"
            assert log["cache_sha256"]==j["versions"][version]["sha256"] and c["cache_sha256"]==j["versions"]["r0"]["sha256"]
            assert a["cache_sha256"]==(j["original_r1_reference"]["sha256"] if j["r1"] else j["versions"]["r0"]["sha256"])
            update_checks+=1
    inputs=exp.read(OUT / "evaluation_inputs.json")
    for row in inputs:
        assert exp.sha(row["clean_path"])==row["clean_sha256"]
        if "cache" in row: assert exp.sha(row["cache"])==row["cache_sha256"]
        else:
            for file in row["files"].values(): assert exp.sha(file["path"])==file["sha256"]
        image,truth,ignore=e.load_input(row);clean=exp.rgb(row["clean_path"])
        assert exp.base.digest(image)==row["image_digest"] and exp.base.digest(truth)==row["truth_digest"] and exp.base.digest(ignore)==row["ignore_digest"]
        assert np.array_equal(truth,np.abs(image.astype(np.int16)-clean.astype(np.int16)).max(2)>=3)
    by_split=[p["train"],p["evaluation"]["development"],p["evaluation"]["confirmation"]]
    for key in ("source_id","content_group","clean_sha256"):
        groups=[{r[key] for r in rows} for rows in by_split]
        assert all(not groups[i]&groups[j] for i in range(3) for j in range(i))
    from photo_revival.native_zoo_detection import NativeZooScratchDetector,_load
    row=inputs[0];image,_,_=e.load_input(row); adapters=[];cpu=[];digests={}
    for ident,s in selections.items():
        with np.load(OUT / ident / "regression/scores" / f'{row["id"]}.npz') as z: expected=z["score"]
        actual=NativeZooScratchDetector(OUT / f"{ident}_research_detector.json","cuda").detect_with_details(image)
        assert np.array_equal(expected,actual.score) and not actual.metadata["uses_annotations"] and not actual.metadata["resize"]
        adapters.append(ident);_load.cache_clear();torch.cuda.empty_cache()
        model=exp.base.previous.load_model(OUT / ident / "endpoint.pt",device="cpu").eval().requires_grad_(False)
        assert sum(v.numel() for v in model.parameters())==3449569
        digest=hashlib.sha256()
        for name,tensor in model.state_dict().items(): digest.update(name.encode());digest.update(tensor.detach().contiguous().numpy().tobytes())
        digests[ident]=digest.hexdigest()
        with torch.inference_mode(): score=model(exp.models.tensor(image,"cpu")).sigmoid()[0,0].numpy()
        delta=float(np.max(np.abs(score-expected)));assert delta<.0001
        cpu.append(dict(run=ident,max_score_delta=delta,mask_flips=int(np.count_nonzero((score>=s["threshold"])!=(expected>=s["threshold"])))))
        del model;gc.collect()
    assert len(set(digests.values()))==3
    result=analysis()
    verification=dict(status="passed", completed_utc=exp.now(), cache_checks=cache_checks, exact_label_matches=label_matches,
        independent_contrast_histogram_checks=histogram_checks, development_selection_replays=3,
        matched_update_checks=update_checks, input_checks=len(inputs), score_mask_metric_repair_replays=4698,
        references_reused_by_hash=list(p["reused_references"]), adapter_checks=adapters, cpu_checks=cpu,
        weight_digests=digests, three_distinct_endpoints=True, source_splits_disjoint=True, new_real_annotations=0,
        parameters=3449569, product_default_changed=False, benchmark_previously_seen=True,
        analysis_sha256=exp.sha(OUT / "analysis.json"), evaluation_protocol_sha256=exp.sha(OUT / "evaluation_protocol.json"))
    exp.write(OUT / "verification.json",verification)
    print("VERIFIED",4698,"score-mask-repair replays;",update_checks,"matched updates; decision",result["passed"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("freeze","worker","analysis","finalize"));parser.add_argument("--index",type=int,choices=range(3));args=parser.parse_args()
    {"freeze":freeze,"worker":lambda:worker(args.index),"analysis":analysis,"finalize":finalize}[args.stage]()
