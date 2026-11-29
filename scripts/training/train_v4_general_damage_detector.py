"""Train a compact general-damage decoder on the v4 original-colour pairs.

The photo-source split is fixed by the dataset.  Validation selects only a
probability threshold; test is scored once after that selection.  The original
production checkpoint is never overwritten.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np
import psutil
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
from photo_revival import learned_scratch_detection as detector
import scratch_candidate_verifier as candidate

DATA = ROOT / "data/work/clean_texture_scratch_v4_unfiltered_random"
OUT = ROOT / "artifacts/evaluations/v4_general_damage_segmentation_fp32_20260917"
SEED, STEPS = 2026091702, 300
PREFIXES = ("up_path.2.", "up_path.3.", "last.")
THRESHOLDS = tuple(round(x, 2) for x in np.arange(.05, .951, .05))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def stamp(path):
    path = Path(path)
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def gray(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), np.uint8)


def visible_truth(clean_path, degraded_path):
    a, b = gray(clean_path), gray(degraded_path)
    return np.abs(a.astype(np.int16) - b.astype(np.int16)) >= 3


def score(mask, truth):
    mask, truth = np.asarray(mask, bool), np.asarray(truth, bool)
    tp = int((mask & truth).sum()); fp = int((mask & ~truth).sum()); fn = int((~mask & truth).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp/max(tp+fp,1), "recall": tp/max(tp+fn,1),
            "f1": 2*tp/max(2*tp+fp+fn,1), "prediction_coverage": float(mask.mean()), "truth_coverage": float(truth.mean())}


def pooled(rows, method):
    tp = sum(r["outputs"][method]["tp"] for r in rows); fp = sum(r["outputs"][method]["fp"] for r in rows); fn = sum(r["outputs"][method]["fn"] for r in rows)
    source_scores = []
    for source in sorted({r["source_id"] for r in rows}):
        group = [r["outputs"][method] for r in rows if r["source_id"] == source]
        a=sum(x["tp"] for x in group);b=sum(x["fp"] for x in group);c=sum(x["fn"] for x in group)
        source_scores.append(2*a/max(2*a+b+c,1))
    return {"tp":tp,"fp":fp,"fn":fn,"precision":tp/max(tp+fp,1),"recall":tp/max(tp+fn,1),
            "f1":2*tp/max(2*tp+fp+fn,1),"source_macro_f1":float(np.mean(source_scores)),"sources":len(source_scores)}


def load_rows():
    rows = list(csv.DictReader((DATA/"manifest.csv").open(encoding="utf-8-sig", newline="")))
    assert len(rows) == 192
    assert {s:len({r['source_id'] for r in rows if r['split']==s}) for s in ('train','validation','test')} == {'train':54,'validation':5,'test':5}
    return [{**r,"clean_path":str(DATA/r["clean_path"]),"degraded_path":str(DATA/r["degraded_path"])} for r in rows]


def verify(protocol):
    assert sha(OUT/"protocol.json") == (OUT/"protocol.sha256").read_text().strip()
    for path,digest in protocol["dependencies"].items(): assert sha(path)==digest, f"Changed dependency: {path}"


def prepare():
    if OUT.exists(): raise RuntimeError(f"Preserve existing experiment: {OUT}")
    audit=read(DATA/"audit.json");assert audit["status"]=="passed" and audit["color_mode"]=="original_texture_rgb" and not audit["forced_light_or_dark_tone"]
    rows=load_rows();training=[r for r in rows if r["split"]=="train"]
    rng=random.Random(SEED);order=list(range(len(training)));rng.shuffle(order)
    schedule=[{"step":i+1,"training_index":order[i%len(order)],"negative":i%4==3,"rotate":rng.randrange(4),"flip":bool(rng.randrange(2)),"invert":bool(rng.randrange(2))} for i in range(STEPS)]
    deps=[Path(__file__),Path(detector.__file__),detector.CHECKPOINT,detector.MODEL_DIR/"detection_models/networks.py",detector.MODEL_DIR/"detection_models/antialiasing.py",DATA/"manifest.csv",DATA/"audit.json",DATA/"protocol.json",DATA/"files_sha256.json",DATA/"final_manifest.json"]
    protocol={"experiment":OUT.name,"seed":SEED,"steps":STEPS,"data":str(DATA),"training":training,"evaluation":[r for r in rows if r["split"] in ("validation","test")],"schedule":schedule,
              "dependencies":{str(p):sha(p) for p in deps},"supervision":"absolute paired grayscale difference >= 3; clean reference is used only to create train/evaluation labels, never at inference",
              "splits":{"train_sources":54,"validation_sources":5,"test_sources":5,"source_isolated":True,"three_levels_grouped_within_source":True},
              "training_config":{"trainable_prefixes":list(PREFIXES),"steps":STEPS,"positive_steps":225,"clean_control_steps":75,"resolution":256,"batch_size":1,"lr":3e-5,"optimizer":"AdamW","loss":"BCEWithLogits(pos_weight=3)+0.5 Dice on damaged; BCE on clean controls","augmentation":"rot90, horizontal flip, intensity inversion","batchnorm":"all parameters and running statistics frozen","precision":"float32 retry after the separately preserved float16 run produced a non-finite gradient at step 2","checkpoint":"final trainable parameters only"},
              "selection":{"threshold_grid":list(THRESHOLDS),"criterion":"maximum pooled validation F1; lower threshold breaks ties","test_used_for_selection":False},
              "comparisons":["base_fixed_0.4","base_validation_selected","tuned_fixed_0.4","tuned_validation_selected"],
              "limits":["The same texture pool is shared across splits","Only five validation and five test photo sources","Targets are generated pair differences rather than human real-damage labels","This is a general texture-aging detector, not a scratch-only detector"]}
    OUT.mkdir(parents=True);write(OUT/"protocol.json",protocol);(OUT/"protocol.sha256").write_text(sha(OUT/"protocol.json"),encoding="ascii");write(OUT/"status.json",{"status":"prepared","steps":0})
    print(json.dumps(protocol["splits"],ensure_ascii=False),flush=True)


def train():
    import torch
    import torch.nn.functional as F
    p=read(OUT/"protocol.json");verify(p);assert read(OUT/"status.json")["status"]=="prepared"
    if not torch.cuda.is_available():raise RuntimeError("CUDA GPU required for bounded pilot")
    if torch.cuda.mem_get_info()[0]<4*2**30 or psutil.virtual_memory().available<6*2**30:raise RuntimeError("Insufficient available memory")
    torch.set_num_threads(4);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
    model,provenance=detector._load_model()
    for name,param in model.named_parameters():param.requires_grad_(name.startswith(PREFIXES))
    for module in model.modules():
        if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.requires_grad_(False)
    names={n for n,v in model.named_parameters() if v.requires_grad};initial={n:v.detach().clone() for n,v in model.named_parameters() if n in names}
    def frozen_digest():
        h=hashlib.sha256()
        for n,v in model.state_dict().items():
            if n not in names:h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    frozen_before=frozen_digest();model.to("cuda").eval();opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=3e-5,weight_decay=.0001)
    torch.cuda.reset_peak_memory_stats();started=time.perf_counter();logs=[];peak_rss=0;min_available=psutil.virtual_memory().available;write(OUT/"status.json",{"status":"training","steps":0})
    for job in p["schedule"]:
        row=p["training"][job["training_index"]];x=gray(row["clean_path"] if job["negative"] else row["degraded_path"]);y=np.zeros_like(x,bool) if job["negative"] else visible_truth(row["clean_path"],row["degraded_path"])
        x=np.rot90(x,job["rotate"]);y=np.rot90(y,job["rotate"])
        if job["flip"]:x=np.fliplr(x);y=np.fliplr(y)
        if job["invert"]:x=255-x
        xt=torch.from_numpy(x.copy()).float()[None,None].to("cuda")/127.5-1;yt=torch.from_numpy(y.copy()).float()[None,None].to("cuda")
        xt=F.interpolate(xt,(256,256),mode="bilinear",align_corners=False);yt=F.interpolate(yt,(256,256),mode="area")
        opt.zero_grad(set_to_none=True)
        logits=model(xt).float();bce=F.binary_cross_entropy_with_logits(logits,yt,pos_weight=torch.tensor(3.,device="cuda"));prob=logits.sigmoid();dice=1-(2*(prob*yt).sum()+1)/(prob.sum()+yt.sum()+1);loss=bce if job["negative"] else bce+.5*dice
        if not torch.isfinite(loss):raise RuntimeError("Non-finite loss")
        loss.backward();norm=torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1.,error_if_nonfinite=True);opt.step()
        peak_rss=max(peak_rss,psutil.Process().memory_info().rss);min_available=min(min_available,psutil.virtual_memory().available);logs.append({"step":job["step"],"sample_id":row["sample_id"],"negative":job["negative"],"loss":float(loss.detach()),"bce":float(bce.detach()),"dice":float(dice.detach()),"grad_norm":float(norm),"seconds":time.perf_counter()-started})
        if job["step"]==1 or job["step"]%25==0:
            write(OUT/"training_log.json",logs);write(OUT/"status.json",{"status":"training","steps":job["step"]});print(f"[{job['step']}/{STEPS}] loss={float(loss):.4f} peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB",flush=True)
        if torch.cuda.max_memory_reserved()>6.5*2**30 or min_available<4*2**30:raise RuntimeError("Resource guard reached")
    torch.cuda.synchronize();elapsed=time.perf_counter()-started;allocated=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved();model.cpu();assert frozen_digest()==frozen_before
    tuned={n:v.detach().cpu().clone() for n,v in model.named_parameters() if n in names};delta=sum(float((tuned[n]-initial[n]).square().sum()) for n in names)**.5;assert delta>0
    ck=OUT/"decoder_step300.pt";torch.save({"trainable_state":tuned,"base_sha256":provenance["weights_sha256"],"protocol_sha256":sha(OUT/"protocol.json"),"steps":STEPS},ck)
    write(OUT/"training_log.json",logs);write(OUT/"training_runtime.json",{"seconds":elapsed,"steps":STEPS,"trainable_parameters":sum(v.numel() for v in model.parameters() if v.requires_grad),"checkpoint":stamp(ck),"peak_gpu_allocated_GiB":allocated/2**30,"peak_gpu_reserved_GiB":reserved/2**30,"peak_rss_GiB":peak_rss/2**30,"min_available_ram_GiB":min_available/2**30,"frozen_state_unchanged":True,"parameter_delta_l2":delta,"downloads":0,"base":provenance});write(OUT/"status.json",{"status":"trained","steps":STEPS});print(f"training complete {elapsed:.1f}s",flush=True)


def predict(model, image):
    p,q=candidate.predict(model,image);return np.maximum(p,q)


def evaluate():
    import torch
    p=read(OUT/"protocol.json");verify(p);assert read(OUT/"status.json")["status"]=="trained";runtime=read(OUT/"training_runtime.json");assert sha(runtime["checkpoint"]["path"])==runtime["checkpoint"]["sha256"]
    torch.set_num_threads(4);cv2.setNumThreads(1);detector._load_model.cache_clear();model,provenance=detector._load_model();model.cpu().float().eval().requires_grad_(False);ck=torch.load(runtime["checkpoint"]["path"],map_location="cpu",weights_only=True);assert ck["base_sha256"]==provenance["weights_sha256"] and ck["protocol_sha256"]==sha(OUT/"protocol.json");params=dict(model.named_parameters());base_trainable={n:params[n].detach().clone() for n in ck["trainable_state"]}
    records=[];(OUT/"probabilities").mkdir();started=time.perf_counter()
    for i,row in enumerate(p["evaluation"]):
        image=gray(row["degraded_path"]);truth=visible_truth(row["clean_path"],row["degraded_path"])
        with torch.no_grad():
            for n,v in base_trainable.items():params[n].copy_(v)
        base=predict(model,image)
        with torch.no_grad():
            for n,v in ck["trainable_state"].items():params[n].copy_(v)
        tuned=predict(model,image)
        f=OUT/"probabilities"/f"{row['sample_id']}.npz";np.savez_compressed(f,base=base,tuned=tuned)
        records.append({"sample_id":row["sample_id"],"source_id":row["source_id"],"split":row["split"],"level":row["level"],"clean_path":row["clean_path"],"degraded_path":row["degraded_path"],"truth_pixels":int(truth.sum()),"truth_coverage":float(truth.mean()),"probabilities":stamp(f)})
        print(f"inference [{i+1}/{len(p['evaluation'])}] {row['sample_id']}",flush=True)
    # Select thresholds only from validation.
    curves={}
    for arm in ("base","tuned"):
        curves[arm]={}
        for t in THRESHOLDS:
            tp=fp=fn=0
            for r in records:
                if r["split"]!="validation":continue
                with np.load(r["probabilities"]["path"]) as z:prob=z[arm]
                s=score(prob>=t,visible_truth(r["clean_path"],r["degraded_path"]));tp+=s["tp"];fp+=s["fp"];fn+=s["fn"]
            curves[arm][str(t)]={"tp":tp,"fp":fp,"fn":fn,"precision":tp/max(tp+fp,1),"recall":tp/max(tp+fn,1),"f1":2*tp/max(2*tp+fp+fn,1)}
    selected={arm:max(THRESHOLDS,key=lambda t:(curves[arm][str(t)]["f1"],-t)) for arm in ("base","tuned")}
    write(OUT/"selection.json",{"thresholds":selected,"curves":curves,"criterion":p["selection"]["criterion"],"test_used_for_selection":False})
    methods={"base_fixed_0.4":("base",.4),"base_validation_selected":("base",selected["base"]),"tuned_fixed_0.4":("tuned",.4),"tuned_validation_selected":("tuned",selected["tuned"])}
    (OUT/"masks").mkdir();output_records=[]
    for r in records:
        truth=visible_truth(r["clean_path"],r["degraded_path"]);outputs={}
        with np.load(r["probabilities"]["path"]) as z:arrays={k:z[k].copy() for k in z.files}
        for method,(arm,t) in methods.items():
            mask=arrays[arm]>=t;f=OUT/"masks"/f"{r['sample_id']}_{method}.png";Image.fromarray(mask.astype(np.uint8)*255).save(f);outputs[method]={**score(mask,truth),"threshold":t,"mask_path":str(f.relative_to(OUT)),"mask_sha256":sha(f)}
        output_records.append({**r,"outputs":outputs})
    write(OUT/"records.json",output_records)
    summary={}
    for split in ("validation","test"):
        summary[split]={}
        for level in ("light","medium","heavy","all"):
            group=[r for r in output_records if r["split"]==split and (level=="all" or r["level"]==level)];summary[split][level]={m:pooled(group,m) for m in methods}
    write(OUT/"summary.json",summary)
    write(OUT/"evaluation_runtime.json",{"seconds":time.perf_counter()-started,"images":len(records),"downloads":0,"device":"CPU float32"})
    # Full saved-output replay.
    for r in output_records:
        truth=visible_truth(r["clean_path"],r["degraded_path"])
        for method,o in r["outputs"].items():
            f=OUT/o["mask_path"];assert sha(f)==o["mask_sha256"];assert score(gray(f)>0,truth)=={k:o[k] for k in ("tp","fp","fn","precision","recall","f1","prediction_coverage","truth_coverage")}
    assert read(OUT/"summary.json")==summary
    audit={"status":"passed","records":len(output_records),"masks_verified":len(output_records)*len(methods),"validation_thresholds":selected,"protocol_sha256":sha(OUT/"protocol.json"),"records_sha256":sha(OUT/"records.json"),"summary_sha256":sha(OUT/"summary.json")};write(OUT/"audit.json",audit);write(OUT/"status.json",{"status":"complete"})
    print(json.dumps({"audit":audit,"test":summary["test"]["all"]},ensure_ascii=False,indent=2),flush=True)


def report():
    p=read(OUT/"protocol.json");verify(p);assert read(OUT/"audit.json")["status"]=="passed";s=read(OUT/"summary.json");sel=read(OUT/"selection.json");run=read(OUT/"training_runtime.json")
    lines=["# v4 广义破损分割基线","","用 54 个 train 来源训练 300 步，只在 5 个 validation 来源选择阈值，对 5 个 test 来源一次确认。推理只读取破损图。","",f"validation 选择阈值：base={sel['thresholds']['base']:.2f}，tuned={sel['thresholds']['tuned']:.2f}。","","## Test（浅中深按来源汇总）","","| 方法 | Precision | Recall | F1 | 来源宏 F1 |","|---|---:|---:|---:|---:|"]
    labels={"base_fixed_0.4":"原模型固定 0.4","base_validation_selected":"原模型验证阈值","tuned_fixed_0.4":"新模型固定 0.4","tuned_validation_selected":"新模型验证阈值"}
    for m in labels:
        x=s["test"]["all"][m];lines.append(f"| {labels[m]} | {x['precision']:.4f} | {x['recall']:.4f} | {x['f1']:.4f} | {x['source_macro_f1']:.4f} |")
    b=s["test"]["all"]["base_validation_selected"];t=s["test"]["all"]["tuned_validation_selected"]
    lines += ["","## 判定","",f"验证选阈值后，新模型相对原模型的 test 来源宏 F1 变化为 {t['source_macro_f1']-b['source_macro_f1']:+.4f}，recall 变化为 {t['recall']-b['recall']:+.4f}。",f"训练耗时 {run['seconds']:.1f} 秒，峰值显存分配 {run['peak_gpu_allocated_GiB']:.3f} GiB；没有下载。","","这只是合成广义破损基线。真实照片上的正常结构保护仍需独立标注验证，不能由本实验直接推出。"]
    (OUT/"experiment_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("report written",flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("action",choices=("prepare","train","evaluate","report"));globals()[parser.parse_args().action]()
