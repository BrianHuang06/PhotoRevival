"""Matched clDice comparison, fixed Telea, and an explicit known-gap probe."""
from __future__ import annotations
import argparse
import gc
import hashlib
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
import numpy as np
from scripts.training import compare_cldice_scratch_detector as exp
from scripts.evaluation import evaluate_scratch_research_candidates as e

OUT,OLD=exp.OUT,exp.OLD
HISTORICAL=("regression","additive","withheld")
DATASETS=HISTORICAL+("gaps",)


def freeze():
    p=exp.check();assert not (OUT/"evaluation_protocol.json").exists()
    selections=exp.read(OUT/"frozen_selections.json")
    assert len(selections)==3 and exp.read(OUT/"selection_freeze.json")["selections_sha256"]==exp.sha(OUT/"frozen_selections.json")
    assert exp.sha(p["historical_inputs"])==p["historical_inputs_sha256"]
    rows=exp.read(p["historical_inputs"])
    for row in (r for r in p["evaluation"]["confirmation"] if r["control"]):
        clean=exp.rgb(row["clean_path"]);native=exp.gray(row["files"]["ignore"]["path"])>0;sid=row["source_id"]
        for gap in (12,24):
            for polarity in ("bright","dark"):
                image,truth,ignore,geometry=exp.gaps.render(clean,sid,gap,polarity,native)
                group=f"gap{gap}_{polarity}";ident=sid+"_"+group
                path=OUT/"evaluation_inputs/gaps"/f"{ident}.npz";path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,image=image,truth=truth,ignore=ignore,**geometry)
                rows.append(dict(id=ident,source_id=sid,group=group,control=False,dataset="gaps",gap=gap,polarity=polarity,
                    cache=str(path),cache_sha256=exp.sha(path),clean_path=row["clean_path"],clean_sha256=row["clean_sha256"],
                    native_ignore_path=row["files"]["ignore"]["path"],native_ignore_sha256=row["files"]["ignore"]["sha256"],
                    image_digest=exp.base.digest(image),truth_digest=exp.base.digest(truth),ignore_digest=exp.base.digest(ignore)))
    assert len(rows)==1782 and sum(r["dataset"]=="gaps" for r in rows)==216
    exp.write(OUT/"evaluation_inputs.json",rows);(OUT/"evaluation_inputs.sha256").write_text(exp.sha(OUT/"evaluation_inputs.json"),encoding="ascii")
    for ident,ref in p["reused_references"].items():
        folder=OUT/ident;folder.mkdir(exist_ok=True)
        if not (folder/"endpoint.pt").exists():shutil.copyfile(Path(ref["path"])/"endpoint.pt",folder/"endpoint.pt")
        assert exp.sha(folder/"endpoint.pt")==ref["checkpoint_sha256"]
    frozen=dict(created_utc=exp.now(),script_sha256=exp.sha(__file__),evaluator_sha256=exp.sha(e.__file__),
        protocol_sha256=exp.sha(OUT/"protocol.json"),selections_sha256=exp.sha(OUT/"frozen_selections.json"),
        input_manifest_sha256=exp.sha(OUT/"evaluation_inputs.json"),rules=p["decision_rules"],evaluation_spec=p["evaluation_spec"],
        benchmark_previously_seen=True,new_candidate_outputs_previously_seen=False,new_gap_geometry_frozen_in_training_protocol=True)
    exp.write(OUT/"evaluation_protocol.json",frozen);(OUT/"evaluation_protocol.sha256").write_text(exp.sha(OUT/"evaluation_protocol.json"),encoding="ascii")
    print("EVALUATION FROZEN 3x1782new +3x216control gap cases",flush=True)


def check():
    p=exp.check();f=exp.read(OUT/"evaluation_protocol.json")
    assert exp.sha(OUT/"evaluation_protocol.json")== (OUT/"evaluation_protocol.sha256").read_text().strip()
    assert exp.sha(__file__)==f["script_sha256"] and exp.sha(e.__file__)==f["evaluator_sha256"]
    for name,key in (("protocol.json","protocol_sha256"),("frozen_selections.json","selections_sha256"),("evaluation_inputs.json","input_manifest_sha256")):
        assert exp.sha(OUT/name)==f[key]
    for ident,ref in p["reused_references"].items():
        for name,key in (("endpoint.pt","checkpoint_sha256"),("runtime.json","runtime_sha256")):
            assert exp.sha(Path(ref["path"])/name)==ref[key]
        assert exp.sha(OUT/ident/"endpoint.pt")==ref["checkpoint_sha256"]
        for d,digest in ref["results"].items():assert exp.sha(Path(ref["path"])/d/"result.json")==digest
    return p,exp.read(OUT/"frozen_selections.json")


def geometry(row):
    with np.load(row["cache"]) as z:return {k:z[k] for k in ("corridors","left","right","gaps")}


def gap_summary(records):
    tracks=[t for row in records for t in row["tracks"] if t["eligible"]]
    n=len(tracks);both=sum(t["both_anchors_detected"] for t in tracks);bridged=sum(t["bridged"] for t in tracks)
    pixels=sum(t["gap_pixels"] for t in tracks);selected=sum(t["selected_gap_pixels"] for t in tracks)
    return dict(eligible_tracks=n,bridged=bridged,both_anchors_detected=both,bridge_rate=bridged/n if n else 0.,
        both_anchor_rate=both/n if n else 0.,conditional_bridge_rate=bridged/both if both else None,
        gap_pixels=pixels,selected_gap_pixels=selected,gap_fill_fraction=selected/pixels if pixels else 0.)


def worker(index):
    p,selections=check();candidate=f"cldice_s{index+1}";control=f"control_s{index+1}"
    exp.write(OUT/f"worker{index}_opening.json",dict(created_utc=exp.now(),evaluation_protocol_sha256=exp.sha(OUT/"evaluation_protocol.json")))
    original_out,original_check,original_write,original_ds=e.OUT,e.check,e.exp.write,e.DATASETS
    try:
        e.OUT=OUT
        def local_write(path,value):exp.write(OUT/f"status_worker{index}.json" if Path(path)==OUT/"status.json" else path,value)
        e.exp.write=local_write
        for ident,selection,datasets in ((candidate,selections[candidate],DATASETS),(control,p["reused_references"][control]["selection"],("gaps",))):
            e.check=lambda ident=ident,selection=selection:(p,{ident:selection});e.DATASETS=datasets;e.evaluate()
    finally:e.OUT,e.check,e.exp.write,e.DATASETS=original_out,original_check,original_write,original_ds
    rows=exp.read(OUT/"evaluation_inputs.json");replayed=0;hashes=[]
    for ident,datasets in ((candidate,DATASETS),(control,("gaps",))):
        for dataset in datasets:
            folder=OUT/ident/dataset;r=exp.read(folder/"result.json");lookup={v["id"]:v for v in r["records"]};gap_records=[]
            expected_rows=[row for row in rows if row["dataset"]==dataset];assert len(lookup)==len(expected_rows)==len(r["records"])
            for row in expected_rows:
                record=lookup[row["id"]];sp=folder/"scores"/f'{row["id"]}.npz';mp=folder/"masks"/f'{row["id"]}.png'
                assert exp.sha(sp)==record["score_sha256"] and exp.sha(mp)==record["mask_sha256"]
                with np.load(sp) as z:score=z["score"]
                assert score.dtype==np.float32 and score.shape==(512,512) and np.isfinite(score).all()
                image,truth,ignore=e.load_input(row);clean=exp.rgb(row["clean_path"])
                points,metrics,mask,restored=e.measure(row,image,clean,truth,ignore,score,r["threshold"])
                assert points==record["points"] and metrics==record["repair"] and np.array_equal(mask,exp.gray(mp))
                if row["source_id"]==p["evaluation"]["confirmation"][0]["source_id"]:assert np.array_equal(restored,exp.rgb(folder/"repairs"/f'{row["id"]}.png'))
                if dataset=="gaps":
                    tracks=exp.gaps.measure(mask>0,ignore,geometry(row))
                    gap_records.append(dict(id=row["id"],source_id=row["source_id"],group=row["group"],tracks=tracks))
                replayed+=1
            assert e.summarize(r["records"],r["threshold"])==r["selected"]
            fixed=e.summarize(r["records"],.39);fixed.pop("repairs");assert fixed==r["fixed039"]
            if dataset=="gaps":exp.write(folder/"bridges.json",dict(threshold=r["threshold"],records=gap_records,summary=gap_summary(gap_records)))
            hashes.append(dict(id=ident,dataset=dataset,result_sha256=exp.sha(folder/"result.json"),
                bridges_sha256=exp.sha(folder/"bridges.json") if dataset=="gaps" else None))
            print("REPLAY VERIFIED",ident,dataset,len(expected_rows),flush=True)
    assert replayed==1998
    exp.write(OUT/f"verification_worker{index}.json",dict(status="passed",run=candidate,replays=replayed,results=hashes,
        script_sha256=exp.sha(__file__),completed_utc=exp.now()))


def results():
    p,selections=check();values={};bridges={}
    for arm in ("control","cldice"):
        for seed in range(1,4):
            ident=f"{arm}_s{seed}";values[ident]={}
            for ds in DATASETS:
                folder=OLD if arm=="control" and ds!="gaps" else OUT
                values[ident][ds]=exp.read(folder/ident/ds/"result.json")
            bridges[ident]=exp.read(OUT/ident/"gaps/bridges.json")
    return p,selections,values,bridges


def analysis():
    p,selections,values,bridges=results();per_run={};means={};repair_means={};hashes={}
    for ident,ds in values.items():
        old=ds["regression"]["selected"];r2=ds["withheld"]["selected"];control_rows=[r for r in ds["regression"]["records"] if r["control"]]
        per_run[ident]=dict(faint_recall=old["faint"]["source_macro_recall"],fragment_recall=old["fragments"]["source_macro_recall"],
            old_precision=old["all"]["precision"],old_recall=old["all"]["source_macro_recall"],r2_recall=r2["all"]["source_macro_recall"],
            r2_precision=r2["all"]["precision"],additive_recall=ds["additive"]["selected"]["all"]["source_macro_recall"],
            additive_precision=ds["additive"]["selected"]["all"]["precision"],gap_recall=ds["gaps"]["selected"]["all"]["source_macro_recall"],
            gap_precision=ds["gaps"]["selected"]["all"]["precision"],near_band_fp=old["near_band_fp"],
            control_whole_mse=float(np.mean([r["repair"]["whole_mse"] for r in control_rows])),
            bridge_rate=bridges[ident]["summary"]["bridge_rate"],gap_fill_fraction=bridges[ident]["summary"]["gap_fill_fraction"],
            both_anchor_rate=bridges[ident]["summary"]["both_anchor_rate"])
        hashes[ident]={d:exp.sha((OLD if ident.startswith("control_") and d!="gaps" else OUT)/ident/d/"result.json") for d in DATASETS}
    for arm in ("control","cldice"):
        means[arm]={k:float(np.mean([per_run[f"{arm}_s{s}"][k] for s in range(1,4)])) for k in next(iter(per_run.values()))}
        repair_means[arm]={d:{k:float(np.mean([values[f"{arm}_s{s}"][d]["selected"]["repairs"][k] for s in range(1,4)])) for k in ("input_mse","whole_mse","normal_mse","scratch_mse")} for d in DATASETS}
    paired=[dict(seed=s,**{k:per_run[f"cldice_s{s}"][k]-per_run[f"control_s{s}"][k] for k in means["control"]}) for s in range(1,4)]
    delta={k:means["cldice"][k]-means["control"][k] for k in means["control"]}
    class_delta={g:float(np.mean([values[f"cldice_s{s}"]["regression"]["selected"]["groups"][g]["source_macro_recall"]-
        values[f"control_s{s}"]["regression"]["selected"]["groups"][g]["source_macro_recall"] for s in range(1,4)])) for g in values["cldice_s1"]["regression"]["selected"]["groups"]}
    relative={d:{k:repair_means["cldice"][d][k]/repair_means["control"][d][k]-1 for k in ("whole_mse","normal_mse")} for d in DATASETS}
    control_cost=means["cldice"]["control_whole_mse"]/means["control"]["control_whole_mse"]-1
    clustered={}
    for ds,kind in (("regression","faint"),("regression","fragments"),("withheld","all"),("additive","all"),("gaps","all")):
        differences=[]
        for s in range(1,4):
            a=e.source_values(values[f"cldice_s{s}"][ds],kind);b=e.source_values(values[f"control_s{s}"][ds],kind)
            assert a.keys()==b.keys();differences.append([a[sid]-b[sid] for sid in sorted(a)])
        clustered[ds+"_"+kind]=e.bootstrap(np.mean(differences,axis=0))
    signal=dict(faint_recall_plus1pp=delta["faint_recall"]>=.01,positive_in_two_orders=sum(x["faint_recall"]>0 for x in paired)>=2)
    guardrails=dict(development_eligible=all(s["eligible"] for s in selections.values()) and all(r["selection"]["eligible"] for r in p["reused_references"].values()),
        fragments_retained=delta["fragment_recall"]>=-.005,old_classes_retained=min(class_delta.values())>=-.01,
        old_precision_retained=delta["old_precision"]>=-.005,r2_precision_retained=delta["r2_precision"]>=-.005,
        telea_all_suites_retained=all(v<=.01 for ds in relative.values() for v in ds.values()),uninjected_controls_retained=control_cost<=.01,
        gap_recall_retained=delta["gap_recall"]>=-.005,bridge_rate_retained=delta["bridge_rate"]<=.01,gap_fill_retained=delta["gap_fill_fraction"]<=.005)
    fixed={arm:{ds:dict(recall=float(np.mean([values[f"{arm}_s{s}"][ds]["fixed039"]["all"]["source_macro_recall"] for s in range(1,4)])),
        precision=float(np.mean([values[f"{arm}_s{s}"][ds]["fixed039"]["all"]["precision"] for s in range(1,4)]))) for ds in DATASETS} for arm in ("control","cldice")}
    value=dict(created_utc=exp.now(),means=means,per_run=per_run,paired=paired,mean_delta=delta,class_delta=class_delta,repair_means=repair_means,
        repair_relative=relative,control_mse_relative=control_cost,signal=signal,guardrails=guardrails,passed=all(signal.values()) and all(guardrails.values()),
        descriptive_source_bootstrap=clustered,fixed039_detection_only=fixed,thresholds={i:s["threshold"] for i,s in selections.items()},
        gap_summary={i:b["summary"] for i,b in bridges.items()},result_hashes=hashes,benchmark_previously_seen=True,
        gap_probe_note="New fixed geometry on previously used background sources; no new source-blind claim",product_default_changed=False)
    exp.write(OUT/"analysis.json",value);print("ANALYSIS",dict(means=means,signal=signal,guardrails=guardrails,passed=value["passed"]),flush=True)
    return value


def finalize():
    import torch
    exp.configure();p,selections=check();workers=[exp.read(OUT/f"verification_worker{i}.json") for i in range(3)]
    for i,w in enumerate(workers):
        assert w["status"]=="passed" and w["run"]==f"cldice_s{i+1}" and w["script_sha256"]==exp.sha(__file__)
        assert exp.read(OUT/f"worker{i}_opening.json")["created_utc"]>exp.read(OUT/"evaluation_protocol.json")["created_utc"]
        for r in w["results"]:
            assert exp.sha(OUT/r["id"]/r["dataset"]/"result.json")==r["result_sha256"]
            if r["bridges_sha256"]:assert exp.sha(OUT/r["id"]/r["dataset"]/"bridges.json")==r["bridges_sha256"]
    assert sum(w["replays"] for w in workers)==5994
    jobs=exp.read(OUT/"training_manifest.json");original=exp.read(OLD/"training_manifest.json");cache_checks=updates=0
    for j,old in zip(jobs,original):
        assert {k:v for k,v in j.items() if k!="topology_cache"}==old
        cache=j["versions"]["r0"];aux=j["topology_cache"]
        assert exp.sha(cache["path"])==cache["sha256"] and exp.sha(aux["path"])==aux["sha256"]
        with np.load(cache["path"]) as z:
            assert exp.base.digest(z["image"])==cache["image_digest"] and exp.base.digest(z["truth"])==cache["truth_digest"] and exp.base.digest(z["ignore"])==cache["ignore_digest"]
            expected=exp.topology.skeleton_numpy(z["truth"])>0
        with np.load(aux["path"]) as z:assert np.array_equal(z["skeleton"],expected) and exp.base.digest(z["skeleton"])==aux["skeleton_digest"]
        cache_checks+=1
    for s,run in enumerate(p["runs"],1):
        logs=exp.read(OUT/run["id"]/"training_log.json");controls=exp.read(OLD/f"control_s{s}"/"training_log.json")
        ordered=[j for epoch in range(1,5) for j in exp.old.ordered_jobs(jobs,epoch,run["seed"])]
        assert len(logs)==len(controls)==len(ordered)==2284
        assert [j["key"] for j in ordered]==p["job_orders"][str(run["seed"])]
        for j,l,c in zip(ordered,logs,controls):
            assert l["key"]==c["key"]==j["key"] and l["version"]==c["version"]=="r0"
            assert l["cache_sha256"]==c["cache_sha256"]==j["versions"]["r0"]["sha256"] and l["topology_sha256"]==j["topology_cache"]["sha256"]
            assert abs(l["loss"]-(l["original_loss"]+.2*l["auxiliary"]))<2e-6
            if j["control"]:assert l["auxiliary"]==0
            updates+=1
        assert exp.base.parent.select(exp.read(OUT/run["id"]/"development/records.json"))==exp.read(OUT/run["id"]/"selection.json")
    rows=exp.read(OUT/"evaluation_inputs.json");input_checks=0
    for row in rows:
        assert exp.sha(row["clean_path"])==row["clean_sha256"]
        if "cache" in row:assert exp.sha(row["cache"])==row["cache_sha256"]
        else:
            for f in row["files"].values():assert exp.sha(f["path"])==f["sha256"]
        image,truth,ignore=e.load_input(row);clean=exp.rgb(row["clean_path"])
        assert exp.base.digest(image)==row["image_digest"] and exp.base.digest(truth)==row["truth_digest"] and exp.base.digest(ignore)==row["ignore_digest"]
        assert np.array_equal(truth,np.abs(image.astype(np.int16)-clean.astype(np.int16)).max(2)>=3)
        if row["dataset"]=="gaps":
            assert exp.sha(row["native_ignore_path"])==row["native_ignore_sha256"]
            x,y,ig,g=exp.gaps.render(clean,row["source_id"],row["gap"],row["polarity"],exp.gray(row["native_ignore_path"])>0)
            assert np.array_equal(x,image) and np.array_equal(y,truth) and np.array_equal(ig,ignore)
            assert all(np.array_equal(g[k],geometry(row)[k]) for k in g)
        input_checks+=1
    splits=[p["train"],p["evaluation"]["development"],p["evaluation"]["confirmation"]]
    for key in ("source_id","content_group","clean_sha256"):
        sets=[{r[key] for r in split} for split in splits];assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))
    from photo_revival.native_zoo_detection import NativeZooScratchDetector,_load
    cpu=[];adapters=[];digests={}
    for arm in ("cldice","control"):
        row=rows[0] if arm=="cldice" else next(r for r in rows if r["dataset"]=="gaps")
        image,_,_=e.load_input(row)
        for seed in range(1,4):
            ident=f"{arm}_s{seed}";folder=OUT if arm=="cldice" else OLD
            with np.load(OUT/ident/row["dataset"]/"scores"/f'{row["id"]}.npz') as z:expected=z["score"]
            pred=NativeZooScratchDetector(folder/f"{ident}_research_detector.json","cuda").detect_with_details(image)
            assert np.array_equal(pred.score,expected) and not pred.metadata["uses_annotations"] and not pred.metadata["resize"]
            adapters.append(ident);_load.cache_clear();torch.cuda.empty_cache()
            model=exp.base.previous.load_model(folder/ident/"endpoint.pt",device="cpu").eval().requires_grad_(False)
            assert sum(v.numel() for v in model.parameters())==3449569
            with torch.inference_mode():actual=model(exp.models.tensor(image,"cpu")).sigmoid()[0,0].numpy()
            error=float(np.abs(actual-expected).max());assert error<.0001
            threshold=selections[ident]["threshold"] if arm=="cldice" else p["reused_references"][ident]["selection"]["threshold"]
            cpu.append(dict(id=ident,max_score_delta=error,mask_flips=int(np.count_nonzero((actual>=threshold)!=(expected>=threshold)))))
            h=hashlib.sha256()
            for name,t in model.state_dict().items():h.update(name.encode());h.update(t.detach().contiguous().numpy().tobytes())
            digests[ident]=h.hexdigest();del model;gc.collect()
    assert len({digests[f"cldice_s{s}"] for s in range(1,4)})==3
    result=analysis()
    exp.write(OUT/"verification.json",dict(status="passed",completed_utc=exp.now(),r0_and_skeleton_replays=cache_checks,
        matched_updates=updates,input_checks=input_checks,score_mask_metric_repair_replays=5994,gap_inputs_exact_replays=216,
        adapter_checks=adapters,cpu_checks=cpu,weight_digests=digests,three_distinct_endpoints=True,source_splits_disjoint=True,
        parameters=3449569,new_real_annotations=0,product_default_changed=False,benchmark_previously_seen=True,
        analysis_sha256=exp.sha(OUT/"analysis.json"),evaluation_protocol_sha256=exp.sha(OUT/"evaluation_protocol.json")))
    print("ALL VERIFIED",5994,"pipeline replays;",updates,"matched updates; decision",result["passed"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("freeze","worker","analysis","finalize"));parser.add_argument("--index",type=int,choices=range(3));args=parser.parse_args()
    {"freeze":freeze,"worker":lambda:worker(args.index),"analysis":analysis,"finalize":finalize}[args.stage]()
