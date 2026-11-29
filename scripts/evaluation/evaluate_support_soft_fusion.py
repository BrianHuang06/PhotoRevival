"""Try smooth support/alpha fusion using only frozen validation caches."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts/training"))
import hard_negative_alpha_finetune as old

SUPPORT=ROOT/"artifacts/evaluations/combined_alpha_support_head_20260919"
SOFT=ROOT/"artifacts/evaluations/combined_alpha_soft_floor_20260919"
OUT=ROOT/"artifacts/evaluations/combined_alpha_support_softfusion_20260919"
STEPS=(300,600,900,1200); POWERS=(.25,.5,1.0); WEIGHTS=(.25,.5,1.0); DOMAINS=old.DOMAINS

def fuse(alpha,support,power,weight,scale):
    gate=(1-weight)+weight*np.power(np.clip(support,0,1),power)
    return np.clip(alpha*gate*scale,0,1)

def main():
    if OUT.exists(): raise RuntimeError(f"Preserve existing output: {OUT}")
    OUT.mkdir(parents=True)
    validation=old.read_csv(old.DATA/"paired_validation.csv"); clean_rows=old.unique_sources(validation)
    deps=[Path(__file__),SUPPORT/"protocol.json",SUPPORT/"selection.json",SOFT/"protocol.json"]+sorted((SUPPORT/"validation_support").glob("step*/*.npz"))+sorted((SOFT/"validation_cache").glob("*.npz"))
    protocol={"experiment":OUT.name,"support_source":str(SUPPORT),"alpha_source":str(SOFT),"steps":list(STEPS),"powers":list(POWERS),"weights":list(WEIGHTS),"fusion":"clip(alpha_raw*((1-weight)+weight*support**power)*scale,0,1)","selection":{"data":"validation damage plus paired-clean targets","scale":"equal-domain least-squares estimate refined +/-0.1","eligibility":"macro MSE <= base*1.05 and Pearson >= base*0.98","criterion":"lowest clean coverage alpha>0.1; test unused"},"dependencies":{str(p):old.sha256(p) for p in deps}}
    old.write_json(OUT/"protocol.json",protocol); (OUT/"protocol.sha256").write_text(old.sha256(OUT/"protocol.json"),encoding="ascii")
    damaged_data=[]; clean_alpha=[]; base_metrics=[]; base_clean=[]
    for i,row in enumerate(validation,1):
        with np.load(SOFT/"validation_cache"/f"damaged_{i:04d}.npz") as z: alpha=z["raw"].astype(np.float32); target=z["target"].astype(np.float32)
        damaged_data.append((row,alpha,target))
        base_metrics.append({"source_dataset":row["source_dataset"],**old.parent.alpha_metrics(np.clip(alpha*1.35,0,1),target)})
    for i,_ in enumerate(clean_rows,1):
        with np.load(SOFT/"validation_cache"/f"clean_{i:04d}.npz") as z: alpha=z["raw"].astype(np.float32)
        clean_alpha.append(alpha); base_clean.append(np.clip(alpha*1.35,0,1))
    base=old.paired_summary(base_metrics); base.update(step=0,power=0,weight=0,scale=1.35,clean_validation={"sources":len(base_clean),"mean_coverage_gt_0_1":float(np.mean([np.mean(p>.1) for p in base_clean])),"mean_alpha":float(np.mean([p.mean() for p in base_clean]))},eligible=True)
    candidates={"base":base}
    for step in STEPS:
      step_dir=SUPPORT/"validation_support"/f"step{step}"
      damaged_support=[]; clean_support=[]
      for i,_ in enumerate(validation,1):
        with np.load(step_dir/f"damaged_{i:04d}.npz") as z: damaged_support.append(z["support"].astype(np.float32))
      for i,_ in enumerate(clean_rows,1):
        with np.load(step_dir/f"clean_{i:04d}.npz") as z: clean_support.append(z["support"].astype(np.float32))
      for power in POWERS:
       for weight in WEIGHTS:
        stats={d:[0.,0.,0] for d in DOMAINS}
        for (row,alpha,target),support in zip(damaged_data,damaged_support):
            p=alpha*((1-weight)+weight*np.power(np.clip(support,0,1),power)); cell=stats[row["source_dataset"]]; cell[0]+=float(np.sum(p*target,dtype=np.float64)); cell[1]+=float(np.sum(p*p,dtype=np.float64)); cell[2]+=p.size
        estimate=float(np.clip(np.mean([stats[d][0]/stats[d][2] for d in DOMAINS])/max(np.mean([stats[d][1]/stats[d][2] for d in DOMAINS]),1e-12),.5,3.0))
        scales=sorted(set(round(float(np.clip(estimate+x,.5,3)),4) for x in (-.1,-.05,0,.05,.1)))
        curve=[]
        for scale in scales:
            dm={d:[] for d in DOMAINS}
            for (row,alpha,target),support in zip(damaged_data,damaged_support):
                dm[row["source_dataset"]].append(float(np.mean((fuse(alpha,support,power,weight,scale)-target)**2)))
            curve.append({"scale":scale,"macro_mse":float(np.mean([np.mean(dm[d]) for d in DOMAINS]))})
        scale=min(curve,key=lambda x:(x["macro_mse"],x["scale"]))["scale"]; metrics=[]
        for (row,alpha,target),support in zip(damaged_data,damaged_support):
            metrics.append({"source_dataset":row["source_dataset"],**old.parent.alpha_metrics(fuse(alpha,support,power,weight,scale),target)})
        clean=[]
        for alpha,support in zip(clean_alpha,clean_support):
            clean.append(fuse(alpha,support,power,weight,scale))
        value=old.paired_summary(metrics); value.update(step=step,power=power,weight=weight,scale=scale,estimated_scale=estimate,curve=curve,clean_validation={"sources":len(clean),"mean_coverage_gt_0_1":float(np.mean([np.mean(p>.1) for p in clean])),"mean_alpha":float(np.mean([p.mean() for p in clean]))}); value["eligible"]=value["macro_mean_mse"]<=base["macro_mean_mse"]*1.05 and value["macro_mean_pearson"]>=base["macro_mean_pearson"]*.98
        candidates[f"s{step}_p{power}_w{weight}"]=value
        print(f"step={step} power={power} weight={weight} mse={value['macro_mean_mse']:.6f} r={value['macro_mean_pearson']:.4f} clean={value['clean_validation']['mean_coverage_gt_0_1']:.6f} eligible={value['eligible']}",flush=True)
    eligible=[(k,v) for k,v in candidates.items() if v["eligible"]]; name,value=min(eligible,key=lambda kv:(kv[1]["clean_validation"]["mean_coverage_gt_0_1"],kv[1]["macro_mean_mse"],kv[1]["step"])); selection={"selected":name,"candidate":value,"criterion":protocol["selection"],"candidates":candidates,"test_used":False}; old.write_json(OUT/"selection.json",selection); old.write_json(OUT/"status.json",{"status":"selected" if name!="base" else "rejected_on_validation","selected":name,"test_run":False}); old.write_json(OUT/"audit.json",{"status":"passed","selected_before_test":True,"test_run":False,"selection_sha256":old.sha256(OUT/"selection.json")}); print(json.dumps({"selected":name,"step":value["step"],"power":value["power"],"weight":value["weight"],"scale":value["scale"],"mse":value["macro_mean_mse"],"pearson":value["macro_mean_pearson"],"clean_coverage":value["clean_validation"]["mean_coverage_gt_0_1"]},indent=2),flush=True)

if __name__=="__main__": main()
