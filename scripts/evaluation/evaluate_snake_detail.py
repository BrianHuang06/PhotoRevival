"""Frozen structural comparison with storage-bounded exact inference replay."""
from __future__ import annotations
import argparse
import gc
import hashlib
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
import numpy as np
from PIL import Image
from scripts.training import compare_snake_detail as exp
from scripts.evaluation import evaluate_scratch_research_candidates as e
from scripts.evaluation import evaluate_cldice_scratch_detector as gap_eval

OUT=exp.OUT
DATASETS=("regression","additive","withheld","gaps")
ARMS=("control","conv","snake")


def freeze():
    p=exp.check();assert not (OUT/"evaluation_protocol.json").exists()
    s=exp.read(OUT/"frozen_selections.json");assert len(s)==6
    assert exp.read(OUT/"selection_freeze.json")["selections_sha256"]==exp.sha(OUT/"frozen_selections.json")
    f=dict(created_utc=exp.now(),training_protocol_sha256=exp.sha(OUT/"protocol.json"),script_sha256=exp.sha(__file__),
        evaluator_sha256=exp.sha(e.__file__),gap_evaluator_sha256=exp.sha(gap_eval.__file__),selections_sha256=exp.sha(OUT/"frozen_selections.json"),
        input_manifest_sha256=exp.sha(OUT/"evaluation_inputs.json"),rules=p["decision_rules"],evaluation_spec=p["evaluation_spec"],
        benchmark_previously_seen=True,new_candidate_outputs_previously_seen=False)
    exp.write(OUT/"evaluation_protocol.json",f);(OUT/"evaluation_protocol.sha256").write_text(exp.sha(OUT/"evaluation_protocol.json"),encoding="ascii")
    print("EVALUATION FROZEN 6x1782 predictions and full checkpoint re-inference replay",flush=True)


def check():
    p=exp.check();f=exp.read(OUT/"evaluation_protocol.json")
    assert exp.sha(OUT/"evaluation_protocol.json")== (OUT/"evaluation_protocol.sha256").read_text().strip()
    assert exp.sha(__file__)==f["script_sha256"] and exp.sha(e.__file__)==f["evaluator_sha256"] and exp.sha(gap_eval.__file__)==f["gap_evaluator_sha256"]
    for name,key in (("protocol.json","training_protocol_sha256"),("evaluation_inputs.json","input_manifest_sha256"),("frozen_selections.json","selections_sha256")):
        assert exp.sha(OUT/name)==f[key]
    for ref in p["reused_references"].values():
        assert exp.sha(Path(ref["path"])/"endpoint.pt")==ref["checkpoint_sha256"]
        for ds,digest in ref["results"].items():assert exp.sha(Path(ref["path"])/ds/"result.json")==digest
        assert exp.sha(ref["gap_result_path"])==ref["gap_result_sha256"] and exp.sha(ref["gap_bridges_path"])==ref["gap_bridges_sha256"]
    return p,exp.read(OUT/"frozen_selections.json")


def predict(model,image):
    import torch
    with torch.inference_mode():score=model(exp.models.tensor(image,"cuda")).sigmoid()[0,0].cpu().numpy()
    assert score.shape==(512,512) and score.dtype==np.float32 and np.isfinite(score).all()
    return score


def evaluate_one(ident,selection,p,index):
    import torch
    folder=OUT/ident;assert exp.sha(folder/"endpoint.pt")==selection["checkpoint_sha256"]
    rows=exp.read(OUT/"evaluation_inputs.json");first=p["evaluation"]["confirmation"][0]["source_id"]
    model=exp.detail.load(folder/"endpoint.pt").eval().requires_grad_(False)
    for ds in DATASETS:
        root=folder/ds;root.mkdir(exist_ok=True)
        if (root/"result.json").exists():continue
        records=[];tick=time.perf_counter();selected=[r for r in rows if r["dataset"]==ds]
        for number,row in enumerate(selected,1):
            image,truth,ignore=e.load_input(row);clean=exp.rgb(row["clean_path"]);score=predict(model,image)
            points,metrics,mask,restored=e.measure(row,image,clean,truth,ignore,score,selection["threshold"])
            path=root/"masks"/f'{row["id"]}.png';path.parent.mkdir(exist_ok=True);Image.fromarray(mask).save(path)
            if row["source_id"]==first:
                sp=root/"scores"/f'{row["id"]}.npz';sp.parent.mkdir(exist_ok=True);np.savez_compressed(sp,score=score)
                rp=root/"repairs"/f'{row["id"]}.png';rp.parent.mkdir(exist_ok=True);Image.fromarray(restored).save(rp)
            records.append({**{k:row[k] for k in ("id","source_id","group","control","dataset")},"points":points,"repair":metrics,
                "score_digest":exp.base.digest(score),"mask_sha256":exp.sha(path)})
            if number%200==0:
                exp.write(OUT/f"status_eval{index}.json",dict(status="evaluating",run=ident,dataset=ds,index=number,total=len(selected)))
                print("EVAL",ident,ds,number,"/",len(selected),round(time.perf_counter()-tick,1),"s",flush=True)
        result=dict(threshold=selection["threshold"],eligible=selection["eligible"],records=records,selected=e.summarize(records,selection["threshold"]),
            fixed039=e.summarize(records,.39),fixed039_repair_note="Detection-only supplement",seconds=time.perf_counter()-tick)
        result["fixed039"].pop("repairs");exp.write(root/"result.json",result)
        print("EVAL COMPLETE",ident,ds,flush=True)
    del model;gc.collect();torch.cuda.empty_cache()
    # Reload the frozen checkpoint, rather than reuse the evaluation model object.
    model=exp.detail.load(folder/"endpoint.pt").eval().requires_grad_(False);replayed=0;hashes=[]
    for ds in DATASETS:
        root=folder/ds;result=exp.read(root/"result.json");lookup={r["id"]:r for r in result["records"]};bridges=[]
        selected=[r for r in rows if r["dataset"]==ds];assert len(lookup)==len(selected)==len(result["records"])
        for number,row in enumerate(selected,1):
            record=lookup[row["id"]];image,truth,ignore=e.load_input(row);score=predict(model,image)
            assert exp.base.digest(score)==record["score_digest"],(ident,row["id"],"score replay")
            points,metrics,mask,restored=e.measure(row,image,exp.rgb(row["clean_path"]),truth,ignore,score,result["threshold"])
            mp=root/"masks"/f'{row["id"]}.png';assert exp.sha(mp)==record["mask_sha256"]
            assert points==record["points"] and metrics==record["repair"] and np.array_equal(mask,exp.gray(mp))
            if row["source_id"]==first:
                with np.load(root/"scores"/f'{row["id"]}.npz') as z:assert np.array_equal(score,z["score"])
                assert np.array_equal(restored,exp.rgb(root/"repairs"/f'{row["id"]}.png'))
            if ds=="gaps":bridges.append(dict(id=row["id"],source_id=row["source_id"],group=row["group"],tracks=exp.prior.gaps.measure(mask>0,ignore,gap_eval.geometry(row))))
            replayed+=1
            if number%300==0:exp.write(OUT/f"status_eval{index}.json",dict(status="replaying",run=ident,dataset=ds,index=number,total=len(selected)))
        assert e.summarize(result["records"],result["threshold"])==result["selected"]
        fixed=e.summarize(result["records"],.39);fixed.pop("repairs");assert fixed==result["fixed039"]
        if ds=="gaps":exp.write(root/"bridges.json",dict(threshold=result["threshold"],records=bridges,summary=gap_eval.gap_summary(bridges)))
        hashes.append(dict(id=ident,dataset=ds,result_sha256=exp.sha(root/"result.json"),bridges_sha256=exp.sha(root/"bridges.json") if ds=="gaps" else None))
        print("REPLAY VERIFIED",ident,ds,len(selected),flush=True)
    del model;gc.collect();torch.cuda.empty_cache();assert replayed==1782
    return hashes


def worker(index):
    exp.configure();p,s=check();exp.write(OUT/f"worker{index}_opening.json",dict(created_utc=exp.now(),evaluation_protocol_sha256=exp.sha(OUT/"evaluation_protocol.json")))
    hashes=[]
    for arm in ("conv","snake"):
        ident=f"{arm}_s{index+1}";hashes.extend(evaluate_one(ident,s[ident],p,index))
    exp.write(OUT/f"verification_worker{index}.json",dict(status="passed",replays=3564,results=hashes,script_sha256=exp.sha(__file__),completed_utc=exp.now()))


def result_path(arm,s,ds):
    root=(exp.CLDICE if ds=="gaps" else exp.OLD) if arm=="control" else OUT
    return root/f"{arm}_s{s}"/ds


def analysis():
    p,selections=check();results={};per_run={};means={};repairs={};gap={};hashes={}
    for arm in ARMS:
        for s in range(1,4):
            ident=f"{arm}_s{s}";ds={d:exp.read(result_path(arm,s,d)/"result.json") for d in DATASETS};results[ident]=ds
            g=exp.read(result_path(arm,s,"gaps")/"bridges.json")["summary"];gap[ident]=g
            old=ds["regression"]["selected"];r2=ds["withheld"]["selected"]
            per_run[ident]=dict(faint_recall=old["faint"]["source_macro_recall"],fragment_recall=old["fragments"]["source_macro_recall"],
                old_recall=old["all"]["source_macro_recall"],old_precision=old["all"]["precision"],r2_recall=r2["all"]["source_macro_recall"],r2_precision=r2["all"]["precision"],
                additive_recall=ds["additive"]["selected"]["all"]["source_macro_recall"],additive_precision=ds["additive"]["selected"]["all"]["precision"],
                gap_recall=ds["gaps"]["selected"]["all"]["source_macro_recall"],gap_precision=ds["gaps"]["selected"]["all"]["precision"],
                control_whole_mse=float(np.mean([r["repair"]["whole_mse"] for r in ds["regression"]["records"] if r["control"]])),near_band_fp=old["near_band_fp"],
                bridge_rate=g["bridge_rate"],gap_fill_fraction=g["gap_fill_fraction"],both_anchor_rate=g["both_anchor_rate"])
            hashes[ident]={d:exp.sha(result_path(arm,s,d)/"result.json") for d in DATASETS}
        means[arm]={k:float(np.mean([per_run[f"{arm}_s{s}"][k] for s in range(1,4)])) for k in per_run[ident]}
        repairs[arm]={d:{k:float(np.mean([results[f"{arm}_s{s}"][d]["selected"]["repairs"][k] for s in range(1,4)])) for k in ("input_mse","whole_mse","normal_mse","scratch_mse")} for d in DATASETS}
    comparisons={}
    for candidate,reference,required_gain in (("conv","control",.01),("snake","control",.01),("snake","conv",.005)):
        delta={k:means[candidate][k]-means[reference][k] for k in means[candidate]}
        paired=[dict(order=s,**{k:per_run[f"{candidate}_s{s}"][k]-per_run[f"{reference}_s{s}"][k] for k in delta}) for s in range(1,4)]
        relative={d:{k:repairs[candidate][d][k]/repairs[reference][d][k]-1 for k in ("whole_mse","normal_mse")} for d in DATASETS}
        control_relative=means[candidate]["control_whole_mse"]/means[reference]["control_whole_mse"]-1
        classes={g:float(np.mean([results[f"{candidate}_s{s}"]["regression"]["selected"]["groups"][g]["source_macro_recall"]-
            results[f"{reference}_s{s}"]["regression"]["selected"]["groups"][g]["source_macro_recall"] for s in range(1,4)])) for g in results[f"{candidate}_s1"]["regression"]["selected"]["groups"]}
        signal=dict(faint_gain=delta["faint_recall"]>=required_gain,positive_in_two_orders=sum(v["faint_recall"]>0 for v in paired)>=2)
        guards=dict(eligible=all(results[f"{arm}_s{s}"]["regression"]["eligible"] for arm in (candidate,reference) for s in range(1,4)),
            fragments=delta["fragment_recall"]>=-.005,old_classes=min(classes.values())>=-.01,old_precision=delta["old_precision"]>=-.005,
            r2_precision=delta["r2_precision"]>=-.005,additive_precision=delta["additive_precision"]>=-.005,
            repair=all(v<=.01 for ds in relative.values() for v in ds.values()),uninjected_controls=control_relative<=.01,gap_recall=delta["gap_recall"]>=-.005,
            bridges=delta["bridge_rate"]<=.01,gap_fill=delta["gap_fill_fraction"]<=.005)
        ci={}
        for ds,kind in (("regression","faint"),("regression","fragments"),("withheld","all"),("additive","all"),("gaps","all")):
            differences=[]
            for s in range(1,4):
                av=e.source_values(results[f"{candidate}_s{s}"][ds],kind);bv=e.source_values(results[f"{reference}_s{s}"][ds],kind);assert av.keys()==bv.keys()
                differences.append([av[k]-bv[k] for k in sorted(av)])
            ci[ds+"_"+kind]=e.bootstrap(np.mean(differences,axis=0))
        comparisons[candidate+"_vs_"+reference]=dict(delta=delta,paired=paired,repair_relative=relative,control_mse_relative=control_relative,
            class_delta=classes,signal=signal,guardrails=guards,passes=all(signal.values()) and all(guards.values()),descriptive_bootstrap=ci)
    fixed={arm:{ds:{k:float(np.mean([results[f"{arm}_s{s}"][ds]["fixed039"]["all"][key] for s in range(1,4)])) for k,key in (("recall","source_macro_recall"),("precision","precision"))} for ds in DATASETS} for arm in ARMS}
    value=dict(created_utc=exp.now(),means=means,per_run=per_run,repair_means=repairs,comparisons=comparisons,gap_summary=gap,
        snake_passes=all(comparisons[k]["passes"] for k in ("snake_vs_control","snake_vs_conv")),conv_passes=comparisons["conv_vs_control"]["passes"],
        fixed039_detection_only=fixed,thresholds={i:s["threshold"] for i,s in selections.items()},parameters=p["model_parameters"],result_hashes=hashes,
        benchmark_previously_seen=True,new_real_annotations=0,product_default_changed=False)
    exp.write(OUT/"analysis.json",value);print("ANALYSIS",dict(means=means,snake_passes=value["snake_passes"],conv_passes=value["conv_passes"]),flush=True)
    return value


def finalize():
    import torch
    exp.configure();p,selections=check();workers=[exp.read(OUT/f"verification_worker{i}.json") for i in range(3)]
    for i,w in enumerate(workers):
        assert w["status"]=="passed" and w["script_sha256"]==exp.sha(__file__)
        assert exp.read(OUT/f"worker{i}_opening.json")["created_utc"]>exp.read(OUT/"evaluation_protocol.json")["created_utc"]
        for record in w["results"]:
            folder=OUT/record["id"]/record["dataset"];assert exp.sha(folder/"result.json")==record["result_sha256"]
            if record["bridges_sha256"]:assert exp.sha(folder/"bridges.json")==record["bridges_sha256"]
    assert sum(w["replays"] for w in workers)==10692
    jobs=exp.read(OUT/"training_manifest.json");assert jobs==exp.read(exp.OLD/"training_manifest.json")
    for j in jobs:assert exp.sha(j["versions"]["r0"]["path"])==j["versions"]["r0"]["sha256"]
    updates=0
    for run in p["runs"]:
        logs=exp.read(OUT/run["id"]/"training_log.json");control=exp.read(exp.OLD/f'control_s{old_index(run["seed"])}'/"training_log.json")
        order=[j for epoch in range(1,5) for j in exp.old.ordered_jobs(jobs,epoch,run["seed"])]
        assert len(logs)==len(control)==len(order)==2284
        assert [j["key"] for j in order]==p["job_orders"][str(run["seed"])];assert abs(logs[0]["loss"]-control[0]["loss"])<1e-7
        for j,a,b in zip(order,logs,control):
            assert a["key"]==b["key"]==j["key"] and a["cache_sha256"]==b["cache_sha256"]==j["versions"]["r0"]["sha256"];updates+=1
        assert exp.base.parent.select(exp.read(OUT/run["id"]/"development/records.json"))==exp.read(OUT/run["id"]/"selection.json")
    inputs=exp.read(OUT/"evaluation_inputs.json");assert inputs==exp.read(exp.CLDICE/"evaluation_inputs.json")
    for row in inputs:
        assert exp.sha(row["clean_path"])==row["clean_sha256"]
        if "cache" in row:assert exp.sha(row["cache"])==row["cache_sha256"]
        else:
            for v in row["files"].values():assert exp.sha(v["path"])==v["sha256"]
        image,truth,ignore=e.load_input(row)
        assert all(exp.base.digest(v)==row[k+"_digest"] for k,v in (("image",image),("truth",truth),("ignore",ignore)))
        assert np.array_equal(truth,np.abs(image.astype(np.int16)-exp.rgb(row["clean_path"]).astype(np.int16)).max(2)>=3)
    for key in ("source_id","content_group","clean_sha256"):
        sets=[{r[key] for r in rows} for rows in (p["train"],p["evaluation"]["development"],p["evaluation"]["confirmation"])];assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))
    row=inputs[0];image,_,_=e.load_input(row);checks=[];digests={}
    for run in p["runs"]:
        ident=run["id"];folder=OUT/ident
        with np.load(folder/row["dataset"]/"scores"/f'{row["id"]}.npz') as z:expected=z["score"]
        pred=exp.adapter.NativeDetailScratchDetector(OUT/f"{ident}_research_detector.json","cuda").detect_with_details(image)
        assert np.array_equal(pred.score,expected) and not pred.metadata["uses_annotations"] and not pred.metadata["resize"]
        exp.adapter._load.cache_clear();torch.cuda.empty_cache()
        model=exp.detail.load(folder/"endpoint.pt","cpu").eval().requires_grad_(False)
        with torch.inference_mode():actual=model(exp.models.tensor(image,"cpu")).sigmoid()[0,0].numpy()
        error=float(np.abs(actual-expected).max());assert error<1e-4
        threshold=selections[ident]["threshold"]
        checks.append(dict(id=ident,gpu_adapter_exact=True,cpu_max_score_delta=error,cpu_mask_flips=int(np.count_nonzero((actual>=threshold)!=(expected>=threshold)))))
        h=hashlib.sha256()
        for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().contiguous().numpy().tobytes())
        digests[ident]=h.hexdigest();assert sum(v.numel() for v in model.parameters())==p["model_parameters"][run["arm"]]
        del model;gc.collect()
    assert len(set(digests.values()))==6
    detector=exp.adapter.NativeDetailScratchDetector(OUT/"snake_s1_research_detector.json","cuda")
    shapes=[]
    for im in (image[:257,:319],np.tile(image,(2,2,1))[:601,:575],image[:1,:1,0]):
        pred=detector.detect_with_details(im);assert pred.mask.shape==im.shape[:2] and np.isfinite(pred.score).all();shapes.append(dict(shape=list(im.shape),tiles=len(pred.metadata["tiles"])))
    exp.adapter._load.cache_clear();torch.cuda.empty_cache();a=analysis()
    exp.write(OUT/"verification.json",dict(status="passed",completed_utc=exp.now(),matched_updates=updates,original_R0_cache_checks=len(jobs),input_checks=len(inputs),
        exact_checkpoint_score_mask_metric_repair_replays=10692,adapter_checks=checks,non512_shape_checks=shapes,six_distinct_weight_digests=digests,
        source_splits_disjoint=True,analysis_sha256=exp.sha(OUT/"analysis.json"),evaluation_protocol_sha256=exp.sha(OUT/"evaluation_protocol.json"),
        new_real_annotations=0,product_default_changed=False))
    print("ALL VERIFIED",updates,"updates,10692 checkpoint pipeline replays",flush=True)


def old_index(seed):return list(exp.old.SEEDS).index(seed)+1


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("freeze","worker","analysis","finalize"));parser.add_argument("--index",type=int,choices=range(3));args=parser.parse_args()
    {"freeze":freeze,"worker":lambda:worker(args.index),"analysis":analysis,"finalize":finalize}[args.stage]()
