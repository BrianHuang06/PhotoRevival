"""Frozen three-seed regression, withheld rendering, and predicted-mask Telea."""
from __future__ import annotations
import argparse
import gc
import hashlib
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import cv2
import numpy as np
from PIL import Image
from scripts.training import compare_scratch_research_candidates as exp
from scripts.evaluation.confirm_segformer_scratch_lines import repair, mse

OUT = exp.OUT
OLD = ROOT / "artifacts/evaluations/segformer_synthetic_faint_sampling_20261025"
DATASETS = ("regression", "additive", "withheld")
COUNTS = ("tp", "fp", "fn", "tn")


def freeze():
    p = exp.check()
    assert not (OUT / "evaluation_protocol.json").exists()
    selections = exp.read(OUT / "frozen_selections.json")
    assert len(selections) == 10
    for ident, s in selections.items():
        assert exp.sha(OUT / ident / "endpoint.pt") == s["checkpoint_sha256"]
    exp.write(OUT / "evaluation_protocol.json", dict(created_utc=exp.now(), script_sha256=exp.sha(__file__),
        protocol_sha256=exp.sha(OUT / "protocol.json"), selections_sha256=exp.sha(OUT / "frozen_selections.json"),
        datasets=dict(regression=702, additive=216, withheld=648), strict_fp32=True, telea_radius=3,
        near_band="Chebyshev radius3: dilate(truth|ignore,7x7 square); count pred outside truth and ignore",
        examples="first source in frozen confirmation manifest, all12 old classes, four old additive cases, all12 R2cases; top-left-tied largest-truth256 quadrant; seeds1/2/3 kept, displayed seed1 not best seed",
        guardrail_interpretation="Shared Telea whole and noninjected MSE +1% applied to each of all3 datasets; any-single-class -1pp applies to12 historical classes; all9 development points must be individually eligible for their candidate comparisons.",
        historical_probe_manifest_sha256=exp.sha(OLD / "supplementary_probe.json"),
        decision_rules=p["decision_rules"], bootstrap=dict(seed=2026102506, repeats=2000, clusters=54)))


def check():
    p = exp.check(); freeze_record = exp.read(OUT / "evaluation_protocol.json")
    assert exp.sha(__file__) == freeze_record["script_sha256"]
    assert exp.sha(OUT / "frozen_selections.json") == freeze_record["selections_sha256"]
    assert exp.sha(OUT / "protocol.json") == freeze_record["protocol_sha256"]
    return p, exp.read(OUT / "frozen_selections.json")


def prepare_inputs():
    p, _ = check()
    if (OUT / "evaluation_inputs.json").exists():
        return
    assert not (OUT / "confirmation_opening.json").exists()
    exp.write(OUT / "confirmation_opening.json", dict(created_utc=exp.now(), evaluation_protocol_sha256=exp.sha(OUT / "evaluation_protocol.json")))
    records = []
    for row in p["evaluation"]["confirmation"]:
        assert exp.sha(row["clean_path"]) == row["clean_sha256"]
        for item in row["files"].values():
            assert exp.sha(item["path"]) == item["sha256"]
        x, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
        y, ig = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
        diff = np.abs(x.astype(np.int16)-clean.astype(np.int16)).max(2)
        assert np.array_equal(y, diff >= 3) and not (y & ig).any()
        records.append(dict(row, dataset="regression", image_digest=exp.base.digest(x), truth_digest=exp.base.digest(y), ignore_digest=exp.base.digest(ig)))
    old_probe = {r["id"]: r for r in exp.read(OLD / "supplementary_probe.json")["arms"]["frozen"]["records"]}
    for index, row in enumerate((r for r in p["evaluation"]["confirmation"] if r["control"]), 1):
        sid = row["source_id"]; clean = exp.rgb(row["clean_path"])
        for dataset in ("additive", "withheld"):
            settings = [(1,9,True,p) for p in ("bright","dark")] + [(2,18,False,p) for p in ("bright","dark")] if dataset == "additive" else [(w,d,None,p) for w in (1,2) for d in (6,12,24) for p in ("bright","dark")]
            for width, delta, broken, polarity in settings:
                group = f'w{width}_d{delta}_{int(broken)}_{polarity}' if dataset == "additive" else f'w{width}_d{delta}_{polarity}'
                ident = sid + "_" + group
                if dataset == "additive":
                    x, y, ig = exp.diagnosis.probe(clean, sid, width, delta, broken, polarity)
                    assert exp.base.digest(x) == old_probe[ident]["image_digest"] and exp.base.digest(y) == old_probe[ident]["truth_digest"]
                    extra = {}
                else:
                    assert exp.render.seed_for("withheld:" + sid) == p["withheld_seeds"][sid]
                    x, y, ig, instances = exp.render.withheld_r2(clean, sid, width, delta, polarity)
                    extra = dict(instances=instances)
                folder = OUT / "evaluation_inputs" / dataset; folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"{ident}.npz"
                np.savez_compressed(path, image=x, truth=y, ignore=ig, **extra)
                records.append(dict(id=ident, source_id=sid, group=group, control=False, width=width, delta=delta,
                    broken=broken, polarity=polarity, dataset=dataset, cache=str(path), cache_sha256=exp.sha(path),
                    clean_path=row["clean_path"], clean_sha256=row["clean_sha256"], image_digest=exp.base.digest(x),
                    truth_digest=exp.base.digest(y), ignore_digest=exp.base.digest(ig)))
        if index % 10 == 0:
            print("Frozen evaluation inputs", index, "/54 sources", flush=True)
    assert {d:sum(r["dataset"]==d for r in records) for d in DATASETS} == dict(regression=702, additive=216, withheld=648)
    exp.write(OUT / "evaluation_inputs.json", records)
    (OUT / "evaluation_inputs.sha256").write_text(exp.sha(OUT / "evaluation_inputs.json"), encoding="ascii")


def load_input(row):
    if "cache" in row:
        with np.load(row["cache"]) as z:
            image, truth, ignore = z["image"], z["truth"], z["ignore"]
    else:
        image = exp.rgb(row["files"]["input"]["path"])
        truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
    return image, truth, ignore


def family(rows, threshold):
    values = [dict(r["points"][str(threshold)]["counts"], source_id=r["source_id"]) for r in rows if not r["control"]]
    return exp.diagnosis.metric(values)


def summarize(rows, threshold):
    damaged = [r for r in rows if not r["control"]]
    control = [r for r in rows if r["control"]]
    key = str(threshold)
    result = dict(all=family(damaged, threshold), groups={g:family([r for r in damaged if r["group"]==g], threshold) for g in sorted({r["group"] for r in damaged})},
        near_band_fp=sum(r["points"][key]["near_band_fp"] for r in damaged),
        control_area=sum(r["points"][key]["selected"] for r in control) / (len(control)*512*512) if control else None,
        repairs={k:float(np.mean([r["repair"][k] for r in damaged])) for k in ("input_mse", "whole_mse", "normal_mse", "scratch_mse")},
        bins=[dict(low=lo, high=hi, tp=sum(r["points"][key]["bins"][i]["tp"] for r in damaged),
            positive=sum(r["points"][key]["bins"][i]["positive"] for r in damaged)) for i,(lo,hi) in enumerate(exp.diagnosis.BINS)])
    if rows[0]["dataset"] == "regression":
        for name, groups in (("faint", ("faint_bright","faint_dark")), ("fragments",exp.base.parent.NEW_GROUPS), ("legacy",exp.base.parent.base.GROUPS)):
            result[name] = family([r for r in damaged if r["group"] in groups], threshold)
    return result


def measure(row, image, clean, truth, ignore, score, threshold):
    diff = np.abs(image.astype(np.int16)-clean.astype(np.int16)).max(2)
    near = cv2.dilate((truth | ignore).astype(np.uint8), np.ones((7,7),np.uint8)) > 0
    points = {}
    for t in dict.fromkeys((threshold, .39)):
        pred = score >= t
        bins = []
        for low, high in exp.diagnosis.BINS:
            selected = truth & ~ignore & (diff >= low) & (diff < high)
            bins.append(dict(tp=int((pred & selected).sum()), positive=int(selected.sum())))
        points[str(t)] = dict(counts=exp.diagnosis.counts(pred,truth,ignore), selected=int(pred.sum()),
            near_band_fp=int((pred & ~truth & ~ignore & near).sum()), bins=bins)
    mask = (score >= threshold).astype(np.uint8)*255
    restored = repair(image,mask)
    assert np.array_equal(restored[mask==0],image[mask==0])
    repair_metrics = dict(input_mse=mse(image,clean), whole_mse=mse(restored,clean), normal_mse=mse(restored,clean,~truth & ~ignore),
        scratch_mse=mse(restored,clean,truth) if truth.any() else 0., repair_digest=exp.base.digest(restored))
    return points, repair_metrics, mask, restored


def evaluate():
    import torch
    exp.configure(); p,selections=check()
    assert exp.sha(OUT / "evaluation_inputs.json") == (OUT / "evaluation_inputs.sha256").read_text().strip()
    all_rows=exp.read(OUT / "evaluation_inputs.json")
    first_source=p["evaluation"]["confirmation"][0]["source_id"]
    for ident, selection in selections.items():
        threshold=selection["threshold"]
        assert exp.sha(OUT / ident / "endpoint.pt") == selection["checkpoint_sha256"]
        model=exp.base.previous.load_model(OUT / ident / "endpoint.pt").eval().requires_grad_(False)
        for dataset in DATASETS:
            folder=OUT / ident / dataset; folder.mkdir(exist_ok=True)
            if (folder / "result.json").exists():
                continue
            rows=[r for r in all_rows if r["dataset"]==dataset]; records=[]; tick=time.perf_counter()
            for index,row in enumerate(rows,1):
                image,truth,ignore=load_input(row); clean=exp.rgb(row["clean_path"])
                score_path=folder / "scores" / f'{row["id"]}.npz'; score_path.parent.mkdir(exist_ok=True)
                if score_path.exists():
                    with np.load(score_path) as z: score=z["score"]
                else:
                    with torch.inference_mode():
                        score=model(exp.models.tensor(image,"cuda")).sigmoid()[0,0].cpu().numpy()
                    assert score.shape==(512,512) and score.dtype==np.float32 and np.isfinite(score).all()
                    # Full float32 scores; avoid repeated CPU compression stalls.
                    np.savez(score_path,score=score)
                points,metrics,mask,restored=measure(row,image,clean,truth,ignore,score,threshold)
                mask_path=folder / "masks" / f'{row["id"]}.png'; mask_path.parent.mkdir(exist_ok=True)
                Image.fromarray(mask).save(mask_path)
                if row["source_id"]==first_source:
                    path=folder / "repairs" / f'{row["id"]}.png'; path.parent.mkdir(exist_ok=True)
                    Image.fromarray(restored).save(path)
                records.append({**{k:row[k] for k in ("id","source_id","group","control","dataset")},
                    "points":points,"repair":metrics,"score_sha256":exp.sha(score_path),"mask_sha256":exp.sha(mask_path)})
                if index%100==0:
                    print("EVAL",ident,dataset,index,"/",len(rows),round(time.perf_counter()-tick,1),"s",flush=True)
                    exp.write(OUT / "status.json",dict(status="evaluating",run=ident,dataset=dataset,index=index,total=len(rows),confirmation_opened=True))
            result=dict(threshold=threshold,eligible=selection["eligible"],records=records,
                selected=summarize(records,threshold),fixed039=summarize(records,.39),
                fixed039_repair_note="Repair metrics stored once at selected threshold; fixed039 supplement is detection only.",seconds=time.perf_counter()-tick)
            # Do not accidentally label selected-threshold repairs as fixed039.
            result["fixed039"].pop("repairs")
            exp.write(folder / "result.json",result)
            print("EVAL COMPLETE",ident,dataset,"R",result["selected"]["all"]["source_macro_recall"],"P",result["selected"]["all"]["precision"],flush=True)
        del model;gc.collect();torch.cuda.empty_cache()


def bootstrap(values):
    a=np.asarray(values,float);rng=np.random.default_rng(2026102506)
    sampled=a[rng.integers(0,len(a),(2000,len(a)))].mean(1)
    return dict(mean=float(a.mean()),ci95=[float(x) for x in np.percentile(sampled,[2.5,97.5])],sources=len(a))


def source_values(result, kind):
    t=result["threshold"];rows=[r for r in result["records"] if not r["control"]]
    if kind=="faint":rows=[r for r in rows if r["group"] in ("faint_bright","faint_dark")]
    if kind=="fragments":rows=[r for r in rows if r["group"] in exp.base.parent.NEW_GROUPS]
    values={}
    for sid in sorted({r["source_id"] for r in rows}):
        selected=[r for r in rows if r["source_id"]==sid]
        values[sid]=sum(r["points"][str(t)]["near_band_fp"] for r in selected) if kind=="near_band_fp" else family(selected,t)["recall"]
    return values


def analysis():
    p,selections=check();results={i:{d:exp.read(OUT/i/d/"result.json") for d in DATASETS} for i in selections}
    summaries={i:{d:dict(selected=r["selected"],fixed039=r["fixed039"]) for d,r in ds.items()} for i,ds in results.items()}
    comparisons={}
    for arm in exp.ARMS[1:]:
        differences=[]
        for seed in range(1,4):
            a,b=results[f"{arm}_s{seed}"],results[f"control_s{seed}"]
            ar,br=a["regression"]["selected"],b["regression"]["selected"]
            aw,bw=a["withheld"]["selected"],b["withheld"]["selected"]
            differences.append(dict(seed=seed,withheld_recall=aw["all"]["source_macro_recall"]-bw["all"]["source_macro_recall"],
                withheld_precision=aw["all"]["precision"]-bw["all"]["precision"],
                faint_recall=ar["faint"]["source_macro_recall"]-br["faint"]["source_macro_recall"],
                fragment_recall=ar["fragments"]["source_macro_recall"]-br["fragments"]["source_macro_recall"],
                near_band_fp=ar["near_band_fp"]-br["near_band_fp"],near_band_fraction=ar["near_band_fp"]/br["near_band_fp"]-1,
                groups={g:ar["groups"][g]["source_macro_recall"]-br["groups"][g]["source_macro_recall"] for g in ar["groups"]},
                repair_relative={d:{k:a[d]["selected"]["repairs"][k]/b[d]["selected"]["repairs"][k]-1 for k in ("whole_mse","normal_mse")} for d in DATASETS}))
        means={k:float(np.mean([x[k] for x in differences])) for k in ("withheld_recall","withheld_precision","faint_recall","fragment_recall","near_band_fp","near_band_fraction")}
        # B's 10% rule compares mean FP counts, not the mean of individual ratios.
        means["near_band_fraction"]=np.mean([results[f"{arm}_s{s}"]["regression"]["selected"]["near_band_fp"] for s in range(1,4)])/np.mean([results[f"control_s{s}"]["regression"]["selected"]["near_band_fp"] for s in range(1,4)])-1
        groups={g:float(np.mean([x["groups"][g] for x in differences])) for g in differences[0]["groups"]}
        repairs={d:{k:float(np.mean([results[f"{arm}_s{s}"][d]["selected"]["repairs"][k] for s in range(1,4)])/np.mean([results[f"control_s{s}"][d]["selected"]["repairs"][k] for s in range(1,4)])-1) for k in ("whole_mse","normal_mse")} for d in DATASETS}
        shared=dict(development_eligible=all(selections[f"{a}_s{s}"]["eligible"] for a in ("control",arm) for s in range(1,4)),
            fragment_recall_retained=means["fragment_recall"]>=-.005,each_class_retained=min(groups.values())>=-.01,
            telea_all_datasets_retained=all(v<=.01 for ds in repairs.values() for v in ds.values()),
            withheld_precision_retained=means["withheld_precision"]>=-.005)
        signal=dict(withheld_recall_plus2pp=means["withheld_recall"]>=.02,
            positive_in_two_seeds=sum(x["withheld_recall"]>0 for x in differences)>=2) if arm=="multi_renderer" else dict(near_band_fp_minus10pct=means["near_band_fraction"]<=-.10,
            decreased_in_two_seeds=sum(x["near_band_fp"]<0 for x in differences)>=2,faint_recall_retained=means["faint_recall"]>=-.005)
        paired={}
        for dataset,kind in (("regression","faint"),("regression","fragments"),("regression","near_band_fp"),("withheld","all"),("additive","all")):
            per_seed=[]
            for s in range(1,4):
                a=source_values(results[f"{arm}_s{s}"][dataset],kind);b=source_values(results[f"control_s{s}"][dataset],kind)
                per_seed.append({sid:a[sid]-b[sid] for sid in a})
            per_source={sid:float(np.mean([v[sid] for v in per_seed])) for sid in per_seed[0]}
            paired[dataset+"_"+kind]=dict(**bootstrap(list(per_source.values())),per_source=per_source,
                seed_mean_differences=[float(np.mean(list(v.values()))) for v in per_seed])
        ranges={k:[float(min(x[k] for x in differences)),float(max(x[k] for x in differences))] for k in means}
        directions={k:dict(positive=sum(x[k]>0 for x in differences),negative=sum(x[k]<0 for x in differences),zero=sum(x[k]==0 for x in differences)) for k in means}
        comparisons[arm]=dict(per_seed=differences,mean_differences=means,seed_delta_ranges=ranges,seed_directions=directions,mean_class_recall_differences=groups,
            relative_repair_differences=repairs,shared_guardrails=shared,signal=signal,passes=all(shared.values()) and all(signal.values()),paired=paired)
    exp.write(OUT / "analysis.json",dict(per_run=summaries,selections=selections,comparisons=comparisons,
        interpretation="Descriptive repeated-source comparison; no new real labels or real-accuracy claim; all seeds reported; no test-set threshold tuning.",product_default_changed=False))
    for arm,c in comparisons.items():print("DECISION",arm,c["passes"],c["mean_differences"],c["shared_guardrails"],flush=True)


def verify():
    import torch
    exp.configure();p,selections=check();rows=exp.read(OUT / "evaluation_inputs.json")
    lookup={(r["dataset"],r["id"]):r for r in rows}
    jobs=exp.read(OUT / "training_manifest.json");cache_count=0
    for j in jobs:
        for version, cache in j["versions"].items():
            assert exp.sha(cache["path"])==cache["sha256"]
            with np.load(cache["path"]) as z:
                assert exp.base.digest(z["image"])==cache["image_digest"] and exp.base.digest(z["truth"])==cache["truth_digest"] and exp.base.digest(z["ignore"])==cache["ignore_digest"]
            cache_count+=1
    update_count=0
    for run in p["runs"]:
        logs=exp.read(OUT/run["id"]/"training_log.json");assert len(logs)==2284
        ordered = [j for epoch in range(1,5) for j in exp.ordered_jobs(jobs,epoch,run["seed"])]
        assert [j["key"] for j in ordered] == p["job_orders"][str(run["seed"])]
        for j,log in zip(ordered,logs):
            version="r1" if run["arm"]=="multi_renderer" and j["r1"] else "r0"
            assert log["key"]==j["key"] and log["version"]==version and log["cache_sha256"]==j["versions"][version]["sha256"]
            update_count+=1
    input_checks=0
    for row in rows:
        assert exp.sha(row["clean_path"])==row["clean_sha256"]
        if "cache" in row:assert exp.sha(row["cache"])==row["cache_sha256"]
        else:
            for item in row["files"].values():assert exp.sha(item["path"])==item["sha256"]
        image,truth,ignore=load_input(row);clean=exp.rgb(row["clean_path"])
        assert exp.base.digest(image)==row["image_digest"] and exp.base.digest(truth)==row["truth_digest"] and exp.base.digest(ignore)==row["ignore_digest"]
        assert np.array_equal(truth,np.abs(image.astype(np.int16)-clean.astype(np.int16)).max(2)>=3)
        input_checks+=1
    replayed=0;baseline_exact=0
    for ident,selection in selections.items():
        for dataset in DATASETS:
            folder=OUT/ident/dataset;result=exp.read(folder/"result.json")
            assert summarize(result["records"],result["threshold"])==result["selected"]
            for rec in result["records"]:
                row=lookup[dataset,rec["id"]];image,truth,ignore=load_input(row);clean=exp.rgb(row["clean_path"])
                path=folder/"scores"/f'{row["id"]}.npz';assert exp.sha(path)==rec["score_sha256"]
                with np.load(path) as z:score=z["score"]
                points,metrics,mask,_=measure(row,image,clean,truth,ignore,score,result["threshold"])
                assert points==rec["points"] and metrics==rec["repair"]
                path=folder/"masks"/f'{row["id"]}.png'
                assert exp.sha(path)==rec["mask_sha256"] and np.array_equal(exp.gray(path),mask)
                if ident=="frozen" and dataset in ("regression","additive"):
                    old_path=OLD/"frozen"/("confirmation/scores" if dataset=="regression" else "supplementary_probe")/f'{row["id"]}.npz'
                    with np.load(old_path) as z:assert np.array_equal(score,z["score"])
                    baseline_exact+=1
                replayed+=1
            print("VERIFY",ident,dataset,"pipeline replay passed",flush=True)
    from photo_revival.native_zoo_detection import NativeZooScratchDetector,_load
    adapter_checks=[];cpu_checks=[];weight_digests={};row=rows[0];image,_,_=load_input(row)
    for ident,selection in selections.items():
        with np.load(OUT/ident/"regression/scores"/f'{row["id"]}.npz') as z:expected=z["score"]
        prediction=NativeZooScratchDetector(OUT/f"{ident}_research_detector.json","cuda").detect_with_details(image)
        assert np.array_equal(prediction.score,expected) and not prediction.metadata["uses_annotations"] and not prediction.metadata["resize"]
        adapter_checks.append(ident);_load.cache_clear();torch.cuda.empty_cache()
        model=exp.base.previous.load_model(OUT/ident/"endpoint.pt",device="cpu").eval().requires_grad_(False)
        digest=hashlib.sha256()
        for name,tensor in model.state_dict().items():
            digest.update(name.encode());digest.update(tensor.detach().contiguous().numpy().tobytes())
        weight_digests[ident]=digest.hexdigest()
        with torch.inference_mode():actual=model(exp.models.tensor(image,"cpu")).sigmoid()[0,0].numpy()
        delta=float(np.max(np.abs(actual-expected)));assert delta<.0001
        cpu_checks.append(dict(id=ident,max_score_delta=delta,mask_flips=int(np.count_nonzero((actual>=selection["threshold"])!=(expected>=selection["threshold"])))))
        del model;gc.collect()
    for arm in exp.ARMS:
        assert len({weight_digests[f"{arm}_s{s}"] for s in range(1,4)})==3, "Repeated training orders must yield distinct weights"
    opening=exp.read(OUT/"confirmation_opening.json");freeze_record=exp.read(OUT/"evaluation_protocol.json")
    assert opening["created_utc"]>freeze_record["created_utc"] and opening["evaluation_protocol_sha256"]==exp.sha(OUT/"evaluation_protocol.json")
    exp.write(OUT/"verification.json",dict(status="passed",cache_checks=cache_count,training_update_checks=update_count,
        input_checks=input_checks,full_pipeline_replays=replayed,baseline_scores_exact=baseline_exact,adapter_checks=adapter_checks,
        cpu_checks=cpu_checks,weight_digests=weight_digests,three_distinct_endpoints_per_arm=True,
        protocol_before_confirmation=True,new_real_annotations=0,product_default_changed=False))


def all_stages():
    if not (OUT/"evaluation_protocol.json").exists():freeze()
    prepare_inputs();evaluate();analysis()
    if not (OUT/"verification.json").exists():verify()


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("all","freeze","inputs","evaluate","analysis","verify"));args=parser.parse_args()
    {"all":all_stages,"freeze":freeze,"inputs":prepare_inputs,"evaluate":evaluate,"analysis":analysis,"verify":verify}[args.stage]()
