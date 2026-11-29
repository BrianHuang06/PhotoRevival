"""Evaluate the validation-selected combined support soft fusion on held-out data."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts/training"))
import hard_negative_alpha_finetune as old
import train_combined_support_head as support_run

SELECT=ROOT/"artifacts/evaluations/combined_alpha_support_softfusion_20260919"
OUT=ROOT/"artifacts/evaluations/combined_alpha_support_softfusion_test_20260919"

def fuse(alpha,support,power,weight,scale):
    gate=(1-weight)+weight*np.power(np.clip(support,0,1),power)
    return np.clip(alpha*gate*scale,0,1)

def main():
    if OUT.exists(): raise RuntimeError(f"Preserve existing output: {OUT}")
    selection=old.read_json(SELECT/"selection.json"); chosen=selection["candidate"]
    if selection["selected"]=="base" or selection["test_used"]: raise RuntimeError("no frozen nonbase selection")
    step=int(chosen["step"]); power=float(chosen["power"]); weight=float(chosen["weight"]); scale=float(chosen["scale"])
    checkpoint=support_run.OUT/f"support_step{step}.pt"
    dependencies=[Path(__file__),SELECT/"protocol.json",SELECT/"selection.json",checkpoint,support_run.OUT/"protocol.json",old.DATA/"paired_test.csv",old.DATA/"real_test_manifest.csv",old.BASE_RESULT,old.HISTORY_SUMMARY]
    OUT.mkdir(parents=True); protocol={"experiment":OUT.name,"selection_source":str(SELECT/"selection.json"),"selected":{"step":step,"power":power,"weight":weight,"scale":scale},"selection_frozen_before_test":True,"dependencies":{str(p):old.sha256(p) for p in dependencies}}
    old.write_json(OUT/"protocol.json",protocol); (OUT/"protocol.sha256").write_text(old.sha256(OUT/"protocol.json"),encoding="ascii")
    ckpt=torch.load(checkpoint,map_location="cpu",weights_only=True); model,_=support_run.make_model(ckpt["support_state"]); model.to("cuda").float().eval().requires_grad_(False)
    test_records=[]; restoration=[]; (OUT/"restorations").mkdir()
    for row in old.read_csv(old.DATA/"paired_test.csv"):
        alpha,support=support_run.predict_multiscale(model,old.parent.gray(ROOT/row["degraded_path"]),"cuda"); probability=fuse(alpha,support,power,weight,scale); target=old.parent.alpha(ROOT/row["alpha_path"]); test_records.append({"record_id":row["record_id"],**old.parent.alpha_metrics(probability,target)})
        if row["level"]=="medium":
            sample=row["original_sample_id"]; clean=np.asarray(Image.open(ROOT/row["clean_path"]).convert("RGB"),np.uint8); degraded=np.asarray(Image.open(ROOT/row["degraded_path"]).convert("RGB"),np.float32); generated=np.asarray(Image.open(old.RESTORE/f"{sample}_s40_hard.png").convert("RGB"),np.float32); mask=old.parent.gray(ROOT/row["mask_path"])>=128; output=np.clip(generated*probability[...,None]+degraded*(1-probability[...,None]),0,255).round().astype(np.uint8); path=OUT/"restorations"/f"{sample}.png"; Image.fromarray(output).save(path); restoration.append({"sample_id":sample,**old.restoration_metrics(clean,output,mask),"output_path":str(path)})
    real_records=[]; real_rows=old.read_csv(old.DATA/"real_test_manifest.csv")
    for index,row in enumerate(real_rows,1):
        alpha,support=support_run.predict_multiscale(model,old.parent.gray(ROOT/row["image_path"]),"cuda"); probability=fuse(alpha,support,power,weight,scale); flat=probability.ravel(); count=max(1,round(flat.size*.01)); real_records.append({"record_id":row["record_id"],"dataset_class":row["dataset_class"],"mean_alpha":float(flat.mean()),"top1pct_mean":float(np.partition(flat,-count)[-count:].mean()),"coverage_gt_0_1":float(np.mean(flat>.1))})
        if index%50==0: print(f"real [{index}/{len(real_rows)}]",flush=True)
    clean=[r for r in real_records if r["dataset_class"]=="clean_near"]
    test={"rows":len(test_records),**{"mean_"+k:float(np.mean([r[k] for r in test_records if r[k] is not None])) for k in ("mae","mse","support_mae","background_mean","pearson")}}
    real={"weak_image_auc":old.weak_auc(real_records),"clean_mean_coverage_gt_0_1":float(np.mean([r["coverage_gt_0_1"] for r in clean])),"clean_mean_alpha":float(np.mean([r["mean_alpha"] for r in clean]))}
    restore={"sources":len(restoration),**{"mean_"+k:float(np.mean([r[k] for r in restoration])) for k in ("psnr_db","ssim","masked_mse")},"records":restoration}
    histories=old.read_json(old.HISTORY_SUMMARY); history=histories["history"]; seed2=old.read_json(old.BASE_RESULT)
    decision={"real_clean_reduction_at_least_25pct_vs_seed2":real["clean_mean_coverage_gt_0_1"]<=seed2["real_test"]["clean_mean_coverage_gt_0_1"]*.75,"real_clean_within_10pct_history":real["clean_mean_coverage_gt_0_1"]<=history["real"]["classes"]["clean_near"]["mean_coverage_gt_0_1"]*1.1,"test_pearson_beats_history":test["mean_pearson"]>history["test"]["macro_mean_pearson"],"restoration_beats_history":restore["mean_masked_mse"]<history["restoration"]["mean_masked_mse"]}; decision["all_pass"]=all(decision.values())
    summary={"status":"complete","selected":protocol["selected"],"paired_test":test,"real_test":real,"restoration":restore,"decision":decision,"references":{"seed2":seed2,"history":history}}
    old.write_json(OUT/"test_records.json",test_records); old.write_json(OUT/"real_records.json",real_records); old.write_json(OUT/"summary.json",summary); old.write_json(OUT/"audit.json",{"status":"passed","selection_frozen_before_test":True,"summary_sha256":old.sha256(OUT/"summary.json")}); old.write_json(OUT/"status.json",{"status":"complete","success":decision["all_pass"]}); print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__": main()
