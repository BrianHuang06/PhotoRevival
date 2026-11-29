"""Train a support-only head on the frozen combined alpha detector."""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/training"))
from photo_revival import learned_scratch_detection as detector
import hard_negative_alpha_finetune as old

OUT = ROOT / "artifacts/evaluations/combined_alpha_support_head_20260919"
PARENT = ROOT / "artifacts/evaluations/combined_alpha_ablation_1200_20260919"
SOFT = ROOT / "artifacts/evaluations/combined_alpha_soft_floor_20260919"
STEPS = 1200
CHECKPOINTS = (300, 600, 900, 1200)
THRESHOLDS = tuple(round(float(x), 2) for x in np.arange(.05, .951, .05))
SEED = 2026091906
SCALE = 1.35


class FrozenAlphaSupport(nn.Module):
    def __init__(self, alpha_head: nn.Conv2d):
        super().__init__()
        self.alpha_head = alpha_head
        self.support_head = copy.deepcopy(alpha_head)

    def forward(self, x):
        return torch.cat((self.alpha_head(x), self.support_head(x)), dim=1)


def make_model(support_state: dict | None = None):
    detector._load_model.cache_clear(); model, provenance = detector._load_model()
    checkpoint = torch.load(old.BASE_CHECKPOINT, map_location="cpu", weights_only=True)
    if checkpoint["base_sha256"] != provenance["weights_sha256"]: raise RuntimeError("base mismatch")
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in checkpoint["trainable_state"].items(): parameters[name].copy_(value)
    model.last[1] = FrozenAlphaSupport(model.last[1])
    model.requires_grad_(False); model.last[1].support_head.requires_grad_(True)
    if support_state is not None:
        model.last[1].support_head.load_state_dict(support_state)
    return model, provenance


def visible_truth(clean_path: Path, damaged_path: Path) -> np.ndarray:
    clean = old.parent.gray(clean_path).astype(np.int16); damaged = old.parent.gray(damaged_path).astype(np.int16)
    return (np.abs(clean - damaged) >= 3).astype(np.float32)


def verify(protocol: dict) -> None:
    if old.sha256(OUT / "protocol.json") != (OUT / "protocol.sha256").read_text().strip(): raise RuntimeError("protocol changed")
    for path, digest in protocol["dependencies"].items():
        if old.sha256(Path(path)) != digest: raise RuntimeError(f"dependency changed: {path}")


def prepare() -> None:
    if OUT.exists(): raise RuntimeError(f"Preserve existing output: {OUT}")
    parent = old.read_json(PARENT / "protocol.json"); schedule = parent["schedules"]["combined_3to1_1200"]
    if len(schedule) != STEPS: raise RuntimeError("schedule mismatch")
    validation_cache = sorted((SOFT / "validation_cache").glob("*.npz"))
    if len(validation_cache) != 284: raise RuntimeError("validation cache incomplete")
    dependencies = [Path(__file__), PARENT / "protocol.json", old.BASE_CHECKPOINT, old.DATA / "paired_train.csv", old.DATA / "paired_validation.csv", old.DATA / "paired_test.csv", old.DATA / "real_test_manifest.csv", SOFT / "protocol.json", SOFT / "audit.json", Path(detector.__file__), detector.CHECKPOINT] + validation_cache
    protocol = {
        "experiment": OUT.name, "seed": SEED, "steps": STEPS, "checkpoints": list(CHECKPOINTS),
        "initialization": "combined seed2 alpha checkpoint; support head copied from frozen alpha head",
        "frozen": "entire network including alpha head", "trainable": "new support head only",
        "support_truth": "absolute paired grayscale difference >=3; paired clean controls are all zero",
        "schedule": schedule, "schedule_source": str(PARENT / "protocol.json"),
        "loss": "support BCE + 0.25 Dice + 0.25 top-5% false response on clean controls",
        "optimizer": "AdamW(lr=3e-4, weight_decay=1e-4)",
        "selection": {"data": "paired validation plus 71 paired-clean targets", "fusion": "base calibrated alpha multiplied by binary support gate", "eligibility": "macro MSE <= base*1.05 and macro Pearson >= base*0.98", "criterion": "lowest clean coverage alpha>0.1, then MSE; test unused"},
        "dependencies": {str(path): old.sha256(path) for path in dependencies},
        "limitations": ["Support supervision is synthetic paired visibility", "Inherited texture pool is not disjoint", "Real-photo labels are weak image labels"],
    }
    OUT.mkdir(parents=True); shutil.copyfile(__file__, OUT / "experiment_script_snapshot.py")
    old.write_json(OUT / "protocol.json", protocol); (OUT / "protocol.sha256").write_text(old.sha256(OUT / "protocol.json"), encoding="ascii"); old.write_json(OUT / "status.json", {"status": "prepared"})
    print(json.dumps({"steps": STEPS, "schedule_counts": parent["schedule_counts"]["combined_3to1_1200"], "trainable": protocol["trainable"]}, indent=2), flush=True)


def train() -> None:
    protocol = old.read_json(OUT / "protocol.json"); verify(protocol)
    if old.read_json(OUT / "status.json")["status"] != "prepared": raise RuntimeError("requires prepared")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    torch.set_num_threads(4); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.backends.cuda.matmul.allow_tf32 = False
    rows = {row["record_id"]: row for row in old.read_csv(old.DATA / "paired_train.csv")}
    model, provenance = make_model(); model.to("cuda").eval(); trainable = list(model.last[1].support_head.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    logs = []; started = time.perf_counter(); peak_rss = 0; min_available = psutil.virtual_memory().available; torch.cuda.reset_peak_memory_stats()
    old.write_json(OUT / "status.json", {"status": "training", "steps": 0})
    for job in protocol["schedule"]:
        row = rows[job["record_id"]]; negative = bool(job["negative"])
        x = old.parent.gray(ROOT / (row["clean_path"] if negative else row["degraded_path"]))
        y = np.zeros_like(x, np.float32) if negative else visible_truth(ROOT / row["clean_path"], ROOT / row["degraded_path"])
        x, y = np.rot90(x, job["rotate"]), np.rot90(y, job["rotate"])
        if job["flip"]: x, y = np.fliplr(x), np.fliplr(y)
        if job["invert"]: x = 255 - x
        xt = F.interpolate(torch.from_numpy(x.copy()).float()[None, None].to("cuda") / 127.5 - 1, (256, 256), mode="bilinear", align_corners=False)
        yt = F.interpolate(torch.from_numpy(y.copy()).float()[None, None].to("cuda"), (256, 256), mode="area")
        optimizer.zero_grad(set_to_none=True); logits = model(xt)[:, 1:2].float(); probability = logits.sigmoid()
        bce = F.binary_cross_entropy_with_logits(logits, yt); dice = 1 - (2 * (probability * yt).sum() + 1) / (probability.sum() + yt.sum() + 1)
        if negative:
            count = max(1, round(probability.numel() * .05)); hard = torch.topk(probability.flatten(), count).values.mean()
        else: hard = torch.zeros((), device="cuda")
        loss = bce + .25 * dice + .25 * hard
        if not torch.isfinite(loss): raise RuntimeError("nonfinite loss")
        loss.backward(); norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True); optimizer.step()
        peak_rss = max(peak_rss, psutil.Process().memory_info().rss); min_available = min(min_available, psutil.virtual_memory().available)
        logs.append({"step": job["step"], "record_id": row["record_id"], "negative": negative, "loss": float(loss.detach()), "bce": float(bce.detach()), "dice": float(dice.detach()), "hard": float(hard.detach()), "grad_norm": float(norm)})
        if job["step"] in CHECKPOINTS:
            path = OUT / f"support_step{job['step']}.pt"; torch.save({"support_state": {k: v.detach().cpu().clone() for k, v in model.last[1].support_head.state_dict().items()}, "base_sha256": provenance["weights_sha256"], "protocol_sha256": old.sha256(OUT / "protocol.json"), "step": job["step"]}, path)
        if job["step"] == 1 or job["step"] % 100 == 0:
            old.write_json(OUT / "training_log.json", logs); print(f"[{job['step']}/{STEPS}] {'clean' if negative else 'damage'} loss={float(loss):.4f}", flush=True)
    torch.cuda.synchronize(); runtime = {"seconds": time.perf_counter() - started, "steps": STEPS, "trainable_parameters": sum(p.numel() for p in trainable), "peak_gpu_reserved_GiB": torch.cuda.max_memory_reserved()/2**30, "peak_gpu_allocated_GiB": torch.cuda.max_memory_allocated()/2**30, "peak_rss_GiB": peak_rss/2**30, "min_available_ram_GiB": min_available/2**30, "downloads": 0, "checkpoints": {str(step): {"path": str(OUT / f"support_step{step}.pt"), "sha256": old.sha256(OUT / f"support_step{step}.pt")} for step in CHECKPOINTS}}
    old.write_json(OUT / "training_log.json", logs); old.write_json(OUT / "training_runtime.json", runtime); old.write_json(OUT / "status.json", {"status": "trained"}); print(json.dumps(runtime, indent=2), flush=True)


def predict_once(model, gray: np.ndarray, min_target: int, max_target: int, device: str) -> np.ndarray:
    h, w = gray.shape; scale = min(min_target/min(h,w), max_target/max(h,w)); th=max(32,round(h*scale/16)*16); tw=max(32,round(w*scale/16)*16)
    tensor=torch.from_numpy(gray.copy()).float()[None,None].to(device)/127.5-1; tensor=F.interpolate(tensor,(th,tw),mode="bilinear",align_corners=False)
    with torch.inference_mode(): p=torch.sigmoid(model(tensor))[0].float().cpu().numpy()
    return np.stack([cv2.resize(channel,(w,h),interpolation=cv2.INTER_LINEAR) for channel in p]).astype(np.float32)


def predict_support_low(model, gray: np.ndarray, device: str) -> np.ndarray:
    return np.maximum(predict_once(model, gray, 256, 512, device)[1], predict_once(model, 255-gray, 256, 512, device)[1])


def predict_multiscale(model, gray: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    def polarity(a,b): return np.maximum(predict_once(model,gray,a,b,device),predict_once(model,255-gray,a,b,device))
    result=(polarity(256,512)+polarity(512,1024))*.5
    return result[0], result[1]


def select() -> None:
    protocol=old.read_json(OUT/"protocol.json"); verify(protocol); runtime=old.read_json(OUT/"training_runtime.json")
    if old.read_json(OUT/"status.json")["status"]!="trained": raise RuntimeError("requires trained")
    validation=old.read_csv(old.DATA/"paired_validation.csv"); clean_rows=old.unique_sources(validation); candidates={}
    base_metrics=[]
    for index,row in enumerate(validation,1):
        with np.load(SOFT/"validation_cache"/f"damaged_{index:04d}.npz") as z: probability=np.clip(z["raw"].astype(np.float32)*SCALE,0,1); target=z["target"].astype(np.float32)
        base_metrics.append({"source_dataset":row["source_dataset"],**old.parent.alpha_metrics(probability,target)})
    base_clean=[]
    for index,_ in enumerate(clean_rows,1):
        with np.load(SOFT/"validation_cache"/f"clean_{index:04d}.npz") as z: base_clean.append(np.clip(z["raw"].astype(np.float32)*SCALE,0,1))
    base=old.paired_summary(base_metrics); base.update(clean_validation={"sources":len(base_clean),"mean_coverage_gt_0_1":float(np.mean([np.mean(p>.1) for p in base_clean])),"mean_alpha":float(np.mean([p.mean() for p in base_clean]))},eligible=True,step=0,threshold=0.0); candidates["base"]=base
    (OUT/"validation_support").mkdir()
    for step in CHECKPOINTS:
        ckpt=torch.load(OUT/f"support_step{step}.pt",map_location="cpu",weights_only=True); model,_=make_model(ckpt["support_state"]); model.to("cuda").float().eval().requires_grad_(False)
        step_dir=OUT/"validation_support"/f"step{step}"; step_dir.mkdir()
        for index,row in enumerate(validation,1):
            p=predict_support_low(model,old.parent.gray(ROOT/row["degraded_path"]),"cuda"); np.savez_compressed(step_dir/f"damaged_{index:04d}.npz",support=p.astype(np.float16))
        for index,row in enumerate(clean_rows,1):
            p=predict_support_low(model,old.parent.gray(ROOT/row["clean_path"]),"cuda"); np.savez_compressed(step_dir/f"clean_{index:04d}.npz",support=p.astype(np.float16))
        del model; torch.cuda.empty_cache(); print(f"support validation step {step} complete",flush=True)
        for threshold in THRESHOLDS:
            metrics=[]
            for index,row in enumerate(validation,1):
                with np.load(SOFT/"validation_cache"/f"damaged_{index:04d}.npz") as z: alpha=np.clip(z["raw"].astype(np.float32)*SCALE,0,1); target=z["target"].astype(np.float32)
                with np.load(step_dir/f"damaged_{index:04d}.npz") as z: support=z["support"].astype(np.float32)
                metrics.append({"source_dataset":row["source_dataset"],**old.parent.alpha_metrics(alpha*(support>=threshold),target)})
            clean_outputs=[]
            for index,_ in enumerate(clean_rows,1):
                with np.load(SOFT/"validation_cache"/f"clean_{index:04d}.npz") as z: alpha=np.clip(z["raw"].astype(np.float32)*SCALE,0,1)
                with np.load(step_dir/f"clean_{index:04d}.npz") as z: support=z["support"].astype(np.float32)
                clean_outputs.append(alpha*(support>=threshold))
            summary=old.paired_summary(metrics); summary.update(step=step,threshold=threshold,clean_validation={"sources":len(clean_outputs),"mean_coverage_gt_0_1":float(np.mean([np.mean(p>.1) for p in clean_outputs])),"mean_alpha":float(np.mean([p.mean() for p in clean_outputs]))}); summary["eligible"]=summary["macro_mean_mse"]<=base["macro_mean_mse"]*1.05 and summary["macro_mean_pearson"]>=base["macro_mean_pearson"]*.98
            candidates[f"step{step}_t{threshold:.2f}"]=summary
    eligible=[(name,value) for name,value in candidates.items() if value["eligible"]]; selected_name,selected=min(eligible,key=lambda item:(item[1]["clean_validation"]["mean_coverage_gt_0_1"],item[1]["macro_mean_mse"],item[1]["step"],item[1]["threshold"]))
    selection={"selected":selected_name,"selected_step":selected["step"],"selected_threshold":selected["threshold"],"criterion":protocol["selection"],"candidates":candidates,"test_used":False}; old.write_json(OUT/"selection.json",selection); old.write_json(OUT/"status.json",{"status":"selected"}); print(json.dumps({"selected":selected_name,"step":selected["step"],"threshold":selected["threshold"],"mse":selected["macro_mean_mse"],"pearson":selected["macro_mean_pearson"],"clean_coverage":selected["clean_validation"]["mean_coverage_gt_0_1"],"eligible_count":len(eligible)},indent=2),flush=True)


def evaluate() -> None:
    protocol=old.read_json(OUT/"protocol.json"); verify(protocol); selection=old.read_json(OUT/"selection.json"); step=int(selection["selected_step"]); threshold=float(selection["selected_threshold"])
    if step==0: old.write_json(OUT/"status.json",{"status":"rejected_on_validation","selected":"base","test_run":False}); print("base selected; test not run",flush=True); return
    ckpt=torch.load(OUT/f"support_step{step}.pt",map_location="cpu",weights_only=True); model,_=make_model(ckpt["support_state"]); model.to("cuda").float().eval().requires_grad_(False)
    test_records=[]; restoration=[]; (OUT/"restorations").mkdir()
    for row in old.read_csv(old.DATA/"paired_test.csv"):
        alpha,support=predict_multiscale(model,old.parent.gray(ROOT/row["degraded_path"]),"cuda"); probability=np.clip(alpha*SCALE,0,1)*(support>=threshold); target=old.parent.alpha(ROOT/row["alpha_path"]); test_records.append({"record_id":row["record_id"],**old.parent.alpha_metrics(probability,target)})
        if row["level"]=="medium":
            sample=row["original_sample_id"]; clean=np.asarray(Image.open(ROOT/row["clean_path"]).convert("RGB"),np.uint8); degraded=np.asarray(Image.open(ROOT/row["degraded_path"]).convert("RGB"),np.float32); generated=np.asarray(Image.open(old.RESTORE/f"{sample}_s40_hard.png").convert("RGB"),np.float32); mask=old.parent.gray(ROOT/row["mask_path"])>=128; output=np.clip(generated*probability[...,None]+degraded*(1-probability[...,None]),0,255).round().astype(np.uint8); path=OUT/"restorations"/f"{sample}.png"; Image.fromarray(output).save(path); restoration.append({"sample_id":sample,**old.restoration_metrics(clean,output,mask),"output_path":str(path)})
    real_records=[]; real_rows=old.read_csv(old.DATA/"real_test_manifest.csv")
    for index,row in enumerate(real_rows,1):
        alpha,support=predict_multiscale(model,old.parent.gray(ROOT/row["image_path"]),"cuda"); probability=np.clip(alpha*SCALE,0,1)*(support>=threshold); flat=probability.ravel(); count=max(1,round(flat.size*.01)); real_records.append({"record_id":row["record_id"],"dataset_class":row["dataset_class"],"mean_alpha":float(flat.mean()),"top1pct_mean":float(np.partition(flat,-count)[-count:].mean()),"coverage_gt_0_1":float(np.mean(flat>.1))})
        if index%50==0: print(f"real [{index}/{len(real_rows)}]",flush=True)
    clean=[r for r in real_records if r["dataset_class"]=="clean_near"]; test={"rows":len(test_records),**{"mean_"+key:float(np.mean([r[key] for r in test_records if r[key] is not None])) for key in ("mae","mse","support_mae","background_mean","pearson")}}; real={"weak_image_auc":old.weak_auc(real_records),"clean_mean_coverage_gt_0_1":float(np.mean([r["coverage_gt_0_1"] for r in clean])),"clean_mean_alpha":float(np.mean([r["mean_alpha"] for r in clean]))}; restore={"sources":len(restoration),**{"mean_"+key:float(np.mean([r[key] for r in restoration])) for key in ("psnr_db","ssim","masked_mse")},"records":restoration}
    histories=old.read_json(old.HISTORY_SUMMARY); history=histories["history"]; seed2=old.read_json(old.BASE_RESULT); decision={"real_clean_reduction_at_least_25pct_vs_seed2":real["clean_mean_coverage_gt_0_1"]<=seed2["real_test"]["clean_mean_coverage_gt_0_1"]*.75,"real_clean_within_10pct_history":real["clean_mean_coverage_gt_0_1"]<=history["real"]["classes"]["clean_near"]["mean_coverage_gt_0_1"]*1.1,"test_pearson_beats_history":test["mean_pearson"]>history["test"]["macro_mean_pearson"],"restoration_beats_history":restore["mean_masked_mse"]<history["restoration"]["mean_masked_mse"]}; decision["all_pass"]=all(decision.values()); summary={"status":"complete","selected":selection["selected"],"paired_test":test,"real_test":real,"restoration":restore,"decision":decision,"references":{"seed2":seed2,"history":history}}
    old.write_json(OUT/"test_records.json",test_records); old.write_json(OUT/"real_records.json",real_records); old.write_json(OUT/"summary.json",summary); old.write_json(OUT/"audit.json",{"status":"passed","selected_before_test":True,"summary_sha256":old.sha256(OUT/"summary.json")}); old.write_json(OUT/"status.json",{"status":"complete","success":decision["all_pass"]}); print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("action",choices=("prepare","train","select","evaluate")); {"prepare":prepare,"train":train,"select":select,"evaluate":evaluate}[parser.parse_args().action]()
