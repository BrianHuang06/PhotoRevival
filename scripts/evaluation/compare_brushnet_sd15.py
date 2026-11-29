"""Pinned SD1.5 + BrushNet random-mask inference on the existing 198 local pairs.

Uses the unchanged upstream BrushNet implementation in a process-local import path.
No training. Both stochastic streams are seeded, including upstream VAE sampling.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"artifacts/evaluations/brushnet_sd15_baseline_20261005"
PRIOR=ROOT/"artifacts/evaluations/local1024_mask_lora_balanced_20260927"
VENDOR=ROOT/"third_party/brushnet_official"
BASE=ROOT/"models/base/sd15_official_fp16"
BRUSH=ROOT/"models/base/brushnet_random_mask"
os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("MKL_NUM_THREADS","4")
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont
from scripts.evaluation import compare_local1024_mask_lora_balanced as old

SEEDS=(42,817)
LABELS={"input":"破损输入","telea":"Telea","A":"原 SDXL 基础＋原掩码",
        "D":"原 SDXL＋LoRA＋扩展掩码","brushnet":"SD1.5＋BrushNet（同原写回流程）",
        "brushnet_single":"BrushNet（仅最后一次写回，诊断）"}


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def sha(path): return old.sha(Path(path))
def write(path,value): old.write(Path(path),value)
def stamp(): return time.strftime("%Y-%m-%dT%H:%M:%S")


def guard(start=False):
    assert psutil.virtual_memory().available>(10 if start else 5)*2**30,"Insufficient available RAM"
    assert shutil.disk_usage(ROOT).free>5*2**30,"Less than 5 GiB free disk"


def upstream():
    # Import-only compatibility with newer huggingface_hub. No download is allowed
    # through the removed legacy helper; inference loads all assets locally.
    import huggingface_hub
    if not hasattr(huggingface_hub,"cached_download"):
        def unavailable_legacy_download(*args,**kwargs):
            raise RuntimeError("Legacy dynamic downloads are unavailable in this frozen offline evaluation")
        huggingface_hub.cached_download=unavailable_legacy_download
    sys.path.insert(0,str(VENDOR/"src"))
    import diffusers
    assert Path(diffusers.__file__).resolve().is_relative_to(VENDOR.resolve())
    from diffusers import BrushNetModel,StableDiffusionBrushNetPipeline,UniPCMultistepScheduler
    return BrushNetModel,StableDiffusionBrushNetPipeline,UniPCMultistepScheduler


def probe():
    classes=upstream()
    result=dict(passed=True,classes=[c.__name__ for c in classes],
         vendor_revision=read(OUT/"vendor_manifest.json")["revision"],
         compatibility="Process-local cached_download import stub; raises if used. Original site-packages and vendor files unchanged.")
    write(OUT/"dependency_probe.json",result); print(json.dumps(result),flush=True)


def geometry(row):
    d,c,m=old.pair(row); box=row["crop_box"]
    crop=d.crop(box); support=m.crop(box)
    working=crop.resize((512,512),Image.Resampling.LANCZOS)
    mask=support.resize((512,512),Image.Resampling.NEAREST)
    a=np.array(working); a[np.asarray(mask)>0]=0
    condition=Image.fromarray(a)
    assert np.asarray(condition)[np.asarray(mask)>0].max()==0
    return d,c,m,crop,support,working,mask,condition


def compose(row,raw,single=False):
    d,c,m,crop,support,working,mask,condition=geometry(row)
    # Primary matches the previous evaluation's two-stage writeback algorithm.
    # The additional CPU-only variant identifies losses introduced by that choice.
    work=raw if single else Image.composite(raw,working,mask)
    resized=work.resize(crop.size,Image.Resampling.LANCZOS)
    local=Image.composite(resized,crop,support)
    output=d.copy(); output.paste(local,row["crop_box"][:2])
    global_support=Image.new("L",d.size,0); global_support.paste(support,row["crop_box"][:2])
    assert np.array_equal(np.asarray(output)[np.asarray(global_support)==0],np.asarray(d)[np.asarray(global_support)==0])
    return output


def verify(full=False):
    p=read(OUT/"protocol.json")
    assert sha(OUT/"protocol.json")== (OUT/"protocol.sha256").read_text().strip()
    for path,digest in p["file_hashes"].items():
        if full or path.endswith(".py"):
            assert sha(ROOT/path)==digest,f"Frozen input changed: {path}"
    return p


def prepare():
    assert not (OUT/"protocol.json").exists(),"Existing frozen protocol must be resumed, not overwritten"
    guard(start=True)
    assert read(OUT/"dependency_probe.json")["passed"]
    assert read(PRIOR/"status.json")["status"]=="complete"
    assert sha(PRIOR/"protocol.json")==(PRIOR/"protocol.sha256").read_text().strip()
    previous=read(PRIOR/"protocol.json"); rows=previous["validation"]
    previous_hashes={Path(k).as_posix():v for k,v in previous["file_hashes"].items()}
    assert len(rows)==198 and len({r["source_id"] for r in rows})==66
    paths={Path(__file__),Path(old.__file__),PRIOR/"protocol.json",PRIOR/"records.json",
           OUT/"model_manifest.json",OUT/"vendor_manifest.json",OUT/"dependency_probe.json"}
    for f in read(OUT/"model_manifest.json")["files"]:
        path=ROOT/f["path"]; assert sha(path)==f["sha256"]; paths.add(path)
    vendor=read(OUT/"vendor_manifest.json")
    for rel,digest in vendor["files"].items():
        path=VENDOR/rel; assert sha(path)==digest; paths.add(path)
    audits=[]
    for row in rows+[previous["train_control"]]:
        for key in ("clean_path","degraded_path","mask_path"):
            path=ROOT/row[key]; paths.add(path)
            assert sha(path)==previous_hashes[Path(row[key]).as_posix()]
        d,c,m,crop,support,work,wm,cond=geometry(row)
        a=np.asarray(wm)>0
        nearest=a[::8,::8]; touched=a.reshape(64,8,64,8).max(axis=(1,3))
        audits.append(dict(record_id=row["record_id"],working_mask_coverage=float(a.mean()),
            latent_nearest_coverage=float(nearest.mean()),
            touched_latent_tiles_missing_mask=float((touched&~nearest).sum()/touched.sum()),
            damage_fraction_in_crop=float((np.asarray(support)>0).sum()/(np.asarray(m)>0).sum())))
        # Oracle/no-op geometry checks do not enter the model input.
        assert compose(row,work).size==d.size
    p=dict(name=OUT.name,created_at=stamp(),validation=rows,train_control=previous["train_control"],
        seeds=list(SEEDS),planned_generations=396,working_resolution=512,crop_side=384,
        input="Same frozen damaged image and exact original mask; resize crop to 512, nearest binary mask, zero masked RGB pixels as upstream example. No clean pixels enter inference.",
        primary_writeback="Same algorithm as old experiment: original working support composite, resize, original native support composite; original pixels outside native support exact.",
        secondary_writeback="CPU diagnostic from same raw output: resize raw first, then original native support composite once.",
        inference=dict(prompt=previous["prompt"],negative_prompt="",steps=50,guidance=7.5,
            conditioning_scale=1.0,scheduler="UniPCMultistepScheduler.from_config(SD1.5 scheduler)",
            strength="not applicable; official BrushNet starts from Gaussian latent noise",
            global_seed="torch.manual_seed and cuda.manual_seed_all before EVERY call, since upstream VAE posterior sample does not accept the supplied generator",
            noise_generator="cuda generator with same seed",guess_mode=False),
        primary_comparisons=["brushnet versus Telea","brushnet versus existing SDXL A and D"],
        model_manifest=read(OUT/"model_manifest.json"),upstream_revision=vendor["revision"],
        limitations=["Known synthetic masks, not a detector test; previously inspected validation set, not independent generalization",
            "Only fixed 384px crops: average 62.13% of original damaged pixels; not full-photo repair",
            "Configured-system comparison: BrushNet works at 512 with 50 steps, prior SDXL at 1024 with 12 effective steps, not a compute-matched architecture ablation",
            "BrushNet original generation masks versus prior D expanded generation masks; A uses original masks",
            "No LoRA or training. Vanilla SD1.5 base, not the optional RealisticVision checkpoint in upstream demo",
            "Two inference seeds, source-equal averaging and exploratory source bootstrap; no training-seed estimate",
            "Safety checker remains enabled; flagged outputs are recorded and retained, not silently dropped",
            "BrushNet weights fetched from public mirror, hash cross-matches another mirror, author Drive not independently verified"],
        file_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)})
    write(OUT/"input_audit.json",audits); write(OUT/"protocol.json",p)
    (OUT/"protocol.sha256").write_text(sha(OUT/"protocol.json"),encoding="ascii")
    write(OUT/"status.json",dict(status="prepared",at=stamp(),planned_generations=396))
    print(json.dumps({"pairs":198,"sources":66,"generations":396,"resolution":512,"seeds":SEEDS}),flush=True)


def loader():
    import torch
    guard(start=True); torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(.9,0)
    torch.backends.cudnn.benchmark=False
    Model,Pipeline,Scheduler=upstream()
    brush,loading=Model.from_pretrained(str(BRUSH),torch_dtype=torch.float16,local_files_only=True,
        low_cpu_mem_usage=True,use_safetensors=True,output_loading_info=True)
    assert not loading.get("missing_keys") and not loading.get("unexpected_keys") and not loading.get("mismatched_keys"),loading
    pipe=Pipeline.from_pretrained(str(BASE),brushnet=brush,torch_dtype=torch.float16,
        variant="fp16",local_files_only=True,low_cpu_mem_usage=True,use_safetensors=True)
    assert pipe.unet.config.in_channels==4 and pipe.brushnet.config.conditioning_channels==5
    assert pipe.safety_checker is not None
    pipe.scheduler=Scheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload(); pipe.enable_vae_slicing(); pipe.set_progress_bar_config(disable=True)
    write(OUT/"loaded_model.json",dict(at=stamp(),loading_info=loading,
        unet_parameters=sum(p.numel() for p in pipe.unet.parameters()),
        brushnet_parameters=sum(p.numel() for p in pipe.brushnet.parameters()),
        scheduler=dict(pipe.scheduler.config),safety_checker_enabled=True))
    return pipe


def infer(pipe,row,seed):
    import torch
    p=read(OUT/"protocol.json"); *_,wm,condition=geometry(row)
    # Upstream VAE posterior samples from the global RNG, independently of the
    # explicit noise generator. Reset both, otherwise resume is order dependent.
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    expected=(np.asarray(wm)[::8,::8]==0).astype(np.float32)
    steps=[]; checked=[]; decodes=[]; min_ram=psutil.virtual_memory().available
    def callback(_pipe,i,t,values):
        nonlocal min_ram
        assert torch.isfinite(values["latents"]).all(),"Nonfinite denoising latent"
        steps.append(i)
        if i%5==0: guard(); min_ram=min(min_ram,psutil.virtual_memory().available)
        return {}
    def condition_hook(_module,args,kwargs):
        if checked: return
        value=kwargs["brushnet_cond"]
        assert value.shape==(2,5,64,64) and torch.isfinite(value).all()
        actual=value[:,-1].detach().float().cpu().numpy()
        assert np.array_equal(actual[0],expected) and np.array_equal(actual[1],expected),"Mask polarity or latent geometry mismatch"
        checked.append(True)
    def decoder_hook(_module,args,output):
        assert torch.isfinite(output).all(),"Nonfinite decoder"
        decodes.append(True)
    h1=pipe.brushnet.register_forward_pre_hook(condition_hook,with_kwargs=True)
    h2=pipe.vae.decoder.register_forward_hook(decoder_hook)
    torch.cuda.reset_peak_memory_stats(); started=time.monotonic()
    try:
        with torch.inference_mode():
            result=pipe(prompt=p["inference"]["prompt"],negative_prompt="",image=condition,mask=wm.convert("RGB"),
                height=512,width=512,num_inference_steps=50,guidance_scale=7.5,
                brushnet_conditioning_scale=1.0,guess_mode=False,
                generator=torch.Generator("cuda").manual_seed(seed),callback_on_step_end=callback)
        assert len(steps)==50 and checked and decodes
        raw=result.images[0].convert("RGB"); assert raw.size==(512,512)
        return raw,dict(seconds=time.monotonic()-started,steps=len(steps),mask_condition_checked=True,
            finite_decodes=len(decodes),peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30,
            min_available_ram_GiB=min_ram/2**30,
            nsfw_flag=bool(result.nsfw_content_detected[0]) if result.nsfw_content_detected else False)
    finally:
        h1.remove();h2.remove();pipe.maybe_free_model_hooks()


def smoke():
    p=verify(full=True); pipe=loader(); row=p["train_control"]
    assert row["source_id"] not in {r["source_id"] for r in p["validation"]}
    outputs=[]; stats=[]
    for index,seed in enumerate((42,42,817)):
        raw,stat=infer(pipe,row,seed); outputs.append(np.asarray(raw)); stats.append(stat)
        raw.save(OUT/f"control_raw_{index}.png")
        compose(row,raw).save(OUT/f"control_final_{index}.png")
    assert np.array_equal(outputs[0],outputs[1]),"Same-seed repeat is not exact"
    assert not np.array_equal(outputs[0],outputs[2]),"Different seeds unexpectedly identical"
    result=dict(passed=True,train_control_only=True,same_seed_exact=True,different_seed_changes_output=True,
                stats=stats,protocol_sha256=sha(OUT/"protocol.json"))
    write(OUT/"smoke.json",result); print(json.dumps(result,indent=2),flush=True)


def run():
    p=verify(full=True); control=read(OUT/"smoke.json")
    assert control["passed"] and control["protocol_sha256"]==sha(OUT/"protocol.json")
    pipe=loader(); started=time.monotonic(); completed=0
    write(OUT/"status.json",dict(status="running",pid=os.getpid(),at=stamp(),planned_generations=396))
    for row in p["validation"]:
        folder=OUT/"predictions"/row["record_id"]; folder.mkdir(parents=True,exist_ok=True)
        for seed in SEEDS:
            meta=folder/f"{seed}.json"
            if meta.exists():
                rec=read(meta); assert rec["protocol_sha256"]==sha(OUT/"protocol.json")
                for f,digest in rec["output_hashes"].items(): assert sha(ROOT/f)==digest
                completed+=1; continue
            names={"raw":folder/f"raw_{seed}.png","brushnet":folder/f"brushnet_{seed}.png",
                   "brushnet_single":folder/f"brushnet_single_{seed}.png"}
            assert not any(f.exists() for f in names.values()),"Orphan output requires investigation"
            raw,stats=infer(pipe,row,seed)
            images={"raw":raw,"brushnet":compose(row,raw),"brushnet_single":compose(row,raw,single=True)}
            for key,path in names.items(): images[key].save(path)
            rec=dict(record_id=row["record_id"],source_id=row["source_id"],level=row["level"],seed=seed,
                crop_box=row["crop_box"],stats=stats,
                scores={arm:old.scores(row,images[arm]) for arm in ("brushnet","brushnet_single")},
                outputs={k:f.relative_to(ROOT).as_posix() for k,f in names.items()},
                output_hashes={f.relative_to(ROOT).as_posix():sha(f) for f in names.values()},
                protocol_sha256=sha(OUT/"protocol.json"))
            write(meta,rec);completed+=1
            write(OUT/"progress.json",dict(completed=completed,total=396,last_record=row["record_id"],last_seed=seed,
                at=stamp(),seconds_last=stats["seconds"],peak_gpu_GiB=stats["peak_gpu_GiB"],elapsed_session_seconds=time.monotonic()-started))
            if completed%10==0: print(f"BrushNet: {completed}/396 generations; last {stats['seconds']:.1f}s",flush=True)
    verify(full=True)
    write(OUT/"status.json",dict(status="generated",completed=completed,at=stamp(),seconds_session=time.monotonic()-started))
    print("All 396 generations saved. Ready for independent report.",flush=True)


def report():
    p=verify(full=True); assert read(OUT/"status.json")["status"] in {"generated","complete"}
    rows={r["record_id"]:r for r in p["validation"]}; records=[]; generated=[]
    for rec in read(PRIOR/"records.json"):
        if rec["arm"] in {"input","telea","A","D"}:
            assert sha(ROOT/rec["image_path"])==rec["image_sha256"]
            records.append(rec)
    for row in rows.values():
        for seed in SEEDS:
            rec=read(OUT/"predictions"/row["record_id"]/f"{seed}.json");generated.append(rec)
            assert rec["protocol_sha256"]==sha(OUT/"protocol.json")
            for path,digest in rec["output_hashes"].items(): assert sha(ROOT/path)==digest
            for arm in ("brushnet","brushnet_single"):
                records.append(dict(record_id=row["record_id"],source_id=row["source_id"],level=row["level"],seed=seed,
                    arm=arm,scores=rec["scores"][arm],image_path=rec["outputs"][arm]))
    assert len(generated)==396 and len(records)==1980
    for rec in records:
        row=rows[rec["record_id"]]; d,c,m=old.pair(row)
        output=old.image(ROOT/rec["image_path"])
        selected=np.zeros((512,512),bool);x,y,r,b=row["crop_box"]
        selected[y:b,x:r]=np.asarray(m)[y:b,x:r]>0
        diff=(np.asarray(output,dtype=np.int64)-np.asarray(c,dtype=np.int64))[selected]
        actual=float((diff**2).sum(dtype=np.int64)/diff.size)
        assert abs(actual-rec["scores"]["masked_mse"])<1e-9
        assert np.array_equal(np.asarray(output)[~selected],np.asarray(d)[~selected])
    methods=list(LABELS); metrics=("masked_mse","roi_ssim","damaged_edge_mae")
    grouped=defaultdict(list)
    for r in records: grouped[r["source_id"],r["arm"]].append(r)
    ids=sorted({r["source_id"] for r in rows.values()})
    assert Counter((r["record_id"],r["arm"]) for r in records)=={
        (rid,a):(1 if a in {"input","telea"} else 2) for rid in rows for a in methods}
    source_means={key:{metric:float(np.mean([r["scores"][metric] for r in values if r["scores"][metric] is not None]))
        for metric in metrics} for key,values in grouped.items()}
    means={a:{m:float(np.mean([source_means[s,a][m] for s in ids])) for m in metrics} for a in methods}
    comparisons={};rng=np.random.default_rng(20261005);indices=rng.integers(0,66,(10000,66))
    for a,b in (("brushnet","telea"),("brushnet","A"),("brushnet","D"),("brushnet","input"),
                ("brushnet_single","brushnet"),("brushnet_single","telea")):
        delta=np.array([source_means[s,a]["masked_mse"]-source_means[s,b]["masked_mse"] for s in ids])
        comparisons[f"{a}_minus_{b}"]=dict(mean_difference=float(delta.mean()),
            ci95=np.quantile(delta[indices].mean(axis=1),[.025,.975]).tolist(),source_wins=int((delta<0).sum()),
            relative_reduction_percent=float(-delta.mean()/means[b]["masked_mse"]*100))
    per_seed={str(seed):{a:float(np.mean([r["scores"]["masked_mse"] for r in records if r["arm"]==a and r["seed"]==seed]))
        for a in ("A","D","brushnet","brushnet_single")} for seed in SEEDS}
    summary=dict(status="complete",pairs=198,sources=66,new_generations=396,verified_metrics=1980,
        means=means,comparisons=comparisons,per_seed_masked_mse=per_seed,
        by_level={lv:{a:float(np.mean([r["scores"]["masked_mse"] for r in records if r["arm"]==a and r["level"]==lv])) for a in methods} for lv in ("light","medium","heavy")},
        safety_flag_count=sum(r["stats"]["nsfw_flag"] for r in generated),
        seconds_generated=sum(r["stats"]["seconds"] for r in generated),
        peak_gpu_GiB=max(r["stats"]["peak_gpu_GiB"] for r in generated),
        min_available_ram_GiB=min(r["stats"]["min_available_ram_GiB"] for r in generated),
        downloaded_model_bytes=p["model_manifest"]["total_bytes"],limitations=p["limitations"])
    write(OUT/"records.json",records);write(OUT/"summary.json",summary)
    visual=[]
    for reference in ("D","telea"):
        ranked=sorted(ids,key=lambda s:source_means[s,"brushnet"]["masked_mse"]-source_means[s,reference]["masked_mse"])
        for label,index in (("best",0),("median",len(ids)//2),("worst",-1)):
            sid=ranked[index];row=next(r for r in rows.values() if r["source_id"]==sid and r["level"]=="medium")
            rid=row["record_id"]; folder=OUT/"predictions"/rid
            d,c,m,*_=geometry(row)
            panels=[("破损",d.crop(row["crop_box"])),("参考干净图",c.crop(row["crop_box"])),
                ("Telea",old.image(PRIOR/"predictions"/rid/"telea_roi.png")),
                ("SDXL＋LoRA D",old.image(PRIOR/"predictions"/rid/"D_42_roi.png")),
                ("BrushNet",old.image(folder/"brushnet_42.png").crop(row["crop_box"])),
                ("BrushNet 单次写回",old.image(folder/"brushnet_single_42.png").crop(row["crop_box"]))]
            sheet=Image.new("RGB",(384*3,430*2+65),"#f5f3ee"); draw=ImageDraw.Draw(sheet)
            font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",19)
            draw.text((12,8),f"BrushNet vs {reference} / {label} / {sid} / medium / seed 42",font=font,fill="#17352c")
            for i,(title,im) in enumerate(panels):
                x=(i%3)*384;y=65+(i//3)*430
                draw.text((x+10,y+5),title,font=font,fill="#17352c");sheet.paste(im,(x,y+38))
            filename=f"comparison_vs_{reference}_{label}.png";sheet.save(OUT/filename)
            visual.append(dict(reference=reference,rank=label,source_id=sid,record_id=rid,file=filename))
    write(OUT/"visual_review_selection.json",visual)
    table="".join(f'<tr><td>{LABELS[a]}</td><td>{means[a]["masked_mse"]:.2f}</td><td>{means[a]["roi_ssim"]:.4f}</td><td>{means[a]["damaged_edge_mae"]:.2f}</td></tr>' for a in methods)
    cards=[];image_links=[]
    for row in rows.values():
        rid=row["record_id"];folder=OUT/"predictions"/rid; prior=PRIOR/"predictions"/rid
        panels=[("干净参考",prior/"clean_roi.png"),("破损输入",prior/"input_roi.png"),("原始掩码",prior/"mask_roi.png"),
            ("Telea",prior/"telea_roi.png"),("SDXL 基础 42",prior/"A_42_roi.png"),("SDXL＋LoRA D 42",prior/"D_42_roi.png")]
        for arm,seed in (("brushnet",42),("brushnet",817),("brushnet_single",42)):
            target=folder/f"{arm}_{seed}_roi.png"
            old.image(folder/f"{arm}_{seed}.png").crop(row["crop_box"]).save(target)
            panels.append((LABELS[arm]+f" · {seed}",target))
        figures=[]
        for title,path in panels:
            assert path.is_file();rel=os.path.relpath(path,OUT).replace("\\","/");image_links.append(rel)
            figures.append(f'<figure><figcaption>{html.escape(title)}</figcaption><a href="{rel}"><img loading="lazy" src="{rel}"></a></figure>')
        cards.append(f'<section data-key="{html.escape(rid+" "+row["source_id"])}"><h2>{html.escape(rid)} · {row["source_id"]}</h2><div class="grid">'+"".join(figures)+"</div></section>")
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SD1.5＋BrushNet 基线</title><style>body{font:16px/1.6 system-ui;background:#f5f3ee;color:#17352c;margin:24px}main{max-width:1500px;margin:auto}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}figure{margin:0;background:white;padding:10px}img{width:100%;object-fit:contain}h2{font-size:17px}td,th{padding:9px 18px;border-bottom:1px solid #c7d3cd}input{font:inherit;padding:10px;min-width:320px}section{margin:36px 0}@media(max-width:800px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}</style><main><h1>SD1.5＋BrushNet 预训练基线</h1><p>198对 · 66来源 · 两个种子 · 固定局部 · 已知合成掩码。没有训练，没有新增退化。</p><p>BrushNet：512工作尺寸、50步；原SDXL：1024工作尺寸、12个实际去噪步骤。比较完整配置，不能把差异全部归因于网络架构。</p><p>主结果沿用原来的两次写回流程；“单次写回”由同一原始生成图计算，用于定位合成误差。</p><table><tr><th>方法</th><th>破损MSE↓</th><th>局部SSIM↑</th><th>结构区域MAE↓</th></tr>'''+table+'''</table><p><a href="summary.json">完整统计与限制</a> · <a href="protocol.json">冻结方案</a></p><input id="filter" placeholder="按照片编号或来源筛选" aria-label="筛选照片">'''+"".join(cards)+'''</main><script>document.querySelector('#filter').addEventListener('input',e=>{let q=e.target.value.toLowerCase();document.querySelectorAll('section').forEach(s=>s.hidden=!s.dataset.key.toLowerCase().includes(q))})</script></html>'''
    (OUT/"index.html").write_text(page,encoding="utf-8")
    assert len(image_links)==1782 and all((OUT/link).resolve().is_file() for link in image_links)
    write(OUT/"output_audit.json",dict(passed=True,metrics_independently_recomputed=1980,raw_and_final_hashes_checked=1188,
        outside_original_support_unchanged=True,gallery_images_verified=1782,finite_50_step_runs=396))
    write(OUT/"status.json",dict(status="complete",at=stamp(),generations=396,metrics=1980))
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=("probe","prepare","smoke","run","report"));args=parser.parse_args()
    # OS file lock prevents duplicate model inference, including detached resumes.
    import msvcrt
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"runner.lock").open("a+b") as lock:
        lock.seek(0);lock.write(b"0");lock.flush();lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            globals()[args.action]()
        except Exception as e:
            write(OUT/"error.json",dict(action=args.action,at=stamp(),error=repr(e),traceback=traceback.format_exc()))
            write(OUT/"status.json",dict(status="failed",action=args.action,at=stamp(),error=repr(e)))
            raise
