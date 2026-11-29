"""Frozen 2x2 local-1024 mask/LoRA validation on all 198 existing v3 pairs.

One mask-selected 384px crop per source, shared by its three damage levels.
All four arms write back only the original support inside that crop.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np
import psutil
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
OUT = ROOT / "artifacts/evaluations/local1024_mask_lora_balanced_20260927"
PRIOR = ROOT / "artifacts/evaluations/unified_training_control_20260921"
BASE = ROOT / "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1"
LORA = ROOT / "models/checkpoints/unified_training_control_20260921/legacy/final"
ARMS = {"A": ("base", "original"), "B": ("lora", "original"),
        "C": ("base", "expanded"), "D": ("lora", "expanded")}
LABELS = {"input":"破损输入", "resize_only":"仅缩放写回", "telea":"原尺寸 Telea",
          "A":"A 基础＋原掩码", "B":"B LoRA＋原掩码", "C":"C 基础＋扩展掩码", "D":"D LoRA＋扩展掩码"}
SEEDS = (42, 817)
SIDE = 384


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def image(path, mode="RGB"):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert(mode)


def guard(start=False):
    if psutil.virtual_memory().available < (11 if start else 6)*2**30:
        raise RuntimeError("Available RAM below fixed guard; do not automatically change experiment settings")
    if shutil.disk_usage(ROOT).free < 5*2**30:
        raise RuntimeError("Free disk below 5 GiB")


def setup():
    import torch
    guard(start=True)
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.9, 0)


def choose_crop(masks, side=SIDE):
    union=np.logical_or.reduce(masks).astype(np.uint8)
    h,w=union.shape
    assert h>=side and w>=side and union.any()
    fractions=[]
    for mask in masks:
        assert mask.any()
        integral=cv2.integral(mask.astype(np.uint8),sdepth=cv2.CV_32S)
        counts=integral[side:,side:]-integral[:-side,side:]-integral[side:,:-side]+integral[:-side,:-side]
        fractions.append(counts.astype(np.float64)/mask.sum())
    fractions=np.stack(fractions)
    weakest=fractions.min(axis=0)
    candidates=np.isclose(weakest,weakest.max(),atol=1e-12,rtol=0)
    scores=np.where(candidates,fractions.mean(axis=0),-1.)
    y,x=np.unravel_index(int(scores.argmax()),scores.shape)
    return [int(x),int(y),int(x+side),int(y+side)]


def expand_mask(mask):
    values=np.asarray(mask)>0
    h,w=values.shape
    assert h%8==w%8==0
    tiles=values.reshape(h//8,8,w//8,8).max(axis=(1,3))
    expanded=np.repeat(np.repeat(tiles,8,axis=0),8,axis=1)
    assert np.all(expanded[values]) and np.array_equal(expanded[::8,::8],tiles)
    return Image.fromarray(expanded.astype(np.uint8)*255)


def pair(row):
    d,c,m=[image(ROOT/row[k],"L" if k=="mask_path" else "RGB")
           for k in ("degraded_path","clean_path","mask_path")]
    assert d.size==c.size==m.size==(512,512)
    support=np.asarray(m)>0
    assert support.any() and np.isin(np.asarray(m),(0,255)).all()
    assert np.array_equal(np.asarray(d)[~support],np.asarray(c)[~support])
    return d,c,m


def geometry(row, variant):
    from photo_revival import restoration_inputs as inputs
    d,c,m=pair(row)
    box=row["crop_box"]
    crop=d.crop(box); support=m.crop(box)
    work,fitted=inputs.prepare_working_image(crop,1024)
    assert work.size==fitted==(1024,1024)
    writeback=inputs.mask_to_working(support,fitted,work.size)
    assert np.asarray(support).any() and np.asarray(writeback).any()
    generation=writeback if variant=="original" else expand_mask(writeback)
    assert np.all((np.asarray(generation)>0)[np.asarray(writeback)>0])
    return d,c,m,crop,support,work,writeback,generation,fitted


def compose(row, raw):
    from photo_revival import restoration_inputs as inputs
    d,c,m,crop,support,work,working_support,_,fitted=geometry(row,"original")
    working=inputs.composite_writeback(raw,work,working_support)
    restored=inputs.composite_writeback(inputs.to_original(working,fitted,crop.size),crop,support)
    result=d.copy(); result.paste(restored,row["crop_box"][:2])
    global_support=Image.new("L",d.size,0); global_support.paste(support,row["crop_box"][:2])
    assert np.array_equal(np.asarray(result)[np.asarray(global_support)==0],np.asarray(d)[np.asarray(global_support)==0])
    return result


def scores(row, output):
    from skimage.metrics import structural_similarity
    d,c,m=pair(row); box=row["crop_box"]
    target=np.asarray(c.crop(box),dtype=np.int64)
    restored=np.asarray(output.crop(box),dtype=np.int64)
    support=np.asarray(m.crop(box))>0
    diff=target-restored
    masked=diff[support]
    masked_mse=float(np.square(masked).sum(dtype=np.int64)/(support.sum()*3))
    # High-gradient target pixels inside support: an error proxy, not face identity.
    gray=cv2.cvtColor(target.astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32)
    edges=cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))
    structural=support & (edges>=np.quantile(edges,.9))
    edge_mae=float(np.abs(diff[structural]).mean()) if structural.any() else None
    global_support=Image.new("L",d.size,0); global_support.paste(m.crop(box),box[:2])
    assert np.array_equal(np.asarray(output)[np.asarray(global_support)==0],np.asarray(d)[np.asarray(global_support)==0])
    full_mse=float(np.square(diff).mean())
    return dict(masked_mse=masked_mse,masked_mae=float(np.abs(masked).mean()),roi_mse=full_mse,
        roi_psnr_db=10*math.log10(255**2/full_mse) if full_mse else None,
        roi_ssim=float(structural_similarity(target,restored,data_range=255,channel_axis=2)),
        damaged_edge_mae=edge_mae,outside_writeback_mae=0.)


def cpu_checks():
    mask=np.zeros((32,32),np.uint8); mask[7,7]=255
    expanded=np.asarray(expand_mask(Image.fromarray(mask)))>0
    assert expanded.sum()==64 and expanded[:8,:8].all() and expanded[::8,::8].sum()==1
    assert np.array_equal(np.asarray(expand_mask(Image.fromarray(expanded.astype(np.uint8)*255)))>0,expanded)
    mask=np.zeros((512,512),bool); mask[400:410,450:460]=True
    box=choose_crop([mask]); assert mask[box[1]:box[3],box[0]:box[2]].sum()==100
    return ["single_off_grid_pixel_preserved_at_latent_sampling_point", "expansion_idempotent", "crop_captures_known_support"]


def prepare():
    if OUT.exists():
        raise FileExistsError("Experiment exists; inspect protocol and resume instead of re-preparing")
    guard(start=True)
    prior=read(PRIOR/"protocol.json")
    assert sha(PRIOR/"protocol.json")==(PRIOR/"protocol.sha256").read_text().strip()
    rows=[dict(r) for r in prior["validation"] if r["source_dataset"]=="markedimages_texture_v3_512"]
    groups=defaultdict(list)
    for row in rows:
        groups[row["source_id"]].append(row)
    assert len(rows)==198 and len(groups)==66
    for group in groups.values():
        assert len(group)==3 and {r["level"] for r in group}=={"light","medium","heavy"}
        box=choose_crop([np.asarray(pair(r)[2])>0 for r in group])
        for row in group:
            row["crop_box"]=box
    control=dict(prior["train_control"])
    assert control["source_dataset"]=="markedimages_texture_v3_512"
    assert control["source_id"] not in groups
    control["crop_box"]=choose_crop([np.asarray(pair(control)[2])>0])
    paths={Path(__file__),ROOT/"src/photo_revival/restoration_inputs.py",ROOT/"src/photo_revival/spatial_lora.py",
           ROOT/"src/photo_revival/two_stage_restoration.py",PRIOR/"protocol.json",PRIOR/"prompt.pt",
           PRIOR/"standard_control.json",PRIOR/"training_legacy.json"}
    prior_hashes={Path(k).as_posix():v for k,v in prior["data_hashes"].items()}
    for row in rows+[control]:
        for key in ("clean_path","degraded_path","mask_path"):
            path=ROOT/row[key]
            assert sha(path)==prior_hashes[Path(row[key]).as_posix()]
            paths.add(path)
    for folder in (BASE,LORA):
        paths.update(p for p in folder.rglob("*") if p.is_file() and p.suffix in {".json",".txt",".safetensors"})
    assert sha(LORA/"adapter_model.safetensors")==read(PRIOR/"training_legacy.json")["adapter_sha256"]
    assert sha(PRIOR/"prompt.pt")==read(PRIOR/"standard_control.json")["prompt_sha256"]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}
    audits=[]
    for row in rows:
        d,c,m,crop,support,work,wm,original,fit=geometry(row,"original")
        expanded=expand_mask(original)
        raw=np.asarray(original)>0; ext=np.asarray(expanded)>0
        target_tiles=raw.reshape(128,8,128,8).max(axis=(1,3))
        assert np.array_equal(ext[::8,::8],target_tiles)
        coverage=float((np.asarray(support)>0).sum()/(np.asarray(m)>0).sum())
        audits.append(dict(record_id=row["record_id"],source_id=row["source_id"],crop_box=row["crop_box"],
            fraction_of_all_damage_evaluated=coverage,original_generation_coverage=float(raw.mean()),
            expanded_generation_coverage=float(ext.mean()),original_input_latent_coverage=float(raw[::8,::8].mean()),
            expanded_input_latent_coverage=float(ext[::8,::8].mean()),
            original_supervised_tiles_missing_input=float((target_tiles & ~raw[::8,::8]).sum()/target_tiles.sum()),
            expanded_supervised_tiles_missing_input=0.,working_image_pixel_sha256=hashlib.sha256(work.tobytes()).hexdigest(),
            writeback_pixel_sha256=hashlib.sha256(wm.tobytes()).hexdigest()))
    p=dict(name=OUT.name,created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),validation=rows,train_control=control,
        arms=ARMS,seeds=list(SEEDS),resolution=1024,crop_side=SIDE,
        crop_rule="One 384x384 crop per photo source maximizing minimum fraction of original damaged pixels covered across three levels; secondary tie break mean fraction, then row-major; exhaustive integer scan without clean content or model outputs",
        scope="198 existing paired local crops, 66 source photos; partial image restoration, not full-photo scratch coverage",
        generation="original nearest working mask vs union of complete 8x8 working-pixel cells touching original mask (minimal cover on the fixed latent grid)",
        writeback="Same original, unexpanded support: compose in working space, project crop, compose with original crop; outside crop left unchanged",
        prompt=prior["inference"]["prompt"],strength=.4,steps=30,actual_steps=12,guidance=7.5,
        lora=str(LORA.relative_to(ROOT)),lora_training_resolution=256,allow_resolution_mismatch=True,
        planned_diffusion_calls=198*4*2,planned_metric_records=198*(4*2+3),
        primary="D-C source-paired masked MSE (LoRA increment with expanded mask); D-Telea practical comparison",
        secondary=["B-A LoRA increment with original mask","C-A and D-B mask effects","(D-C)-(B-A) interaction", "ROI SSIM and damaged high-gradient MAE"],
        aggregation="Average three levels and two inference seeds within each source; equal source weighting; 10000 paired source bootstrap resamples, exploratory unadjusted 95% intervals",
        stop_rule="Complete fixed cells without outcome-based seed/crop/parameter changes; OOM/nonfinite/resource errors stop for investigation, no automatic resolution reduction or blind restart",
        limits=dict(start_ram_GiB=11,stop_ram_GiB=6,free_disk_GiB=5,cuda_fraction=.9),
        limitations=["Known synthetic masks, not automatic detector performance", "Previously inspected validation set, shared textures, checkpoint already selected on this set; exploratory, not an independent confirmatory test",
            "One local crop per photo source; chosen for high damage coverage, not random image location; unprocessed damage outside crop is not credited as repaired",
            "Fixed 256-trained checkpoint at 1024 is resolution transfer, not proof that training-inference consistency has been solved",
            "8x8 expansion also changes masked-image conditioning and generation area; cannot isolate a pure nearest-versus-maxpool tensor operation",
            "Two inference seeds do not quantify training-seed uncertainty", "No v4 neural rerun: broad semitransparent aging requires a separate condition-preservation experiment",
            "Telea radius3 runs at native crop resolution with same original support; practical baseline, not compute matched", "No full-model retraining or parameter search"],
        file_hashes=hashes)
    OUT.mkdir(parents=True)
    write(OUT/"protocol.json",p); (OUT/"protocol.sha256").write_text(sha(OUT/"protocol.json"),encoding="ascii")
    write(OUT/"input_audit.json",audits)
    write(OUT/"cpu_checks.json",dict(passed=cpu_checks(),input_audit_cases=198,
        crops_shared_by_three_levels=True,all_expanded_masks_cover_original=True,all_expanded_input_tiles_cover_original_damage_tiles=True))
    write(OUT/"status.json",dict(status="prepared",planned_diffusion_calls=p["planned_diffusion_calls"]))
    print(json.dumps(dict(pairs=198,sources=66,crops=198,planned_calls=p["planned_diffusion_calls"],
        damage_coverage_mean=float(np.mean([a["fraction_of_all_damage_evaluated"] for a in audits])),
        damage_coverage_min=min(a["fraction_of_all_damage_evaluated"] for a in audits),
        original_coverage=float(np.mean([a["original_generation_coverage"] for a in audits])),
        expanded_coverage=float(np.mean([a["expanded_generation_coverage"] for a in audits])),
        available_ram_GiB=psutil.virtual_memory().available/2**30,free_disk_GiB=shutil.disk_usage(ROOT).free/2**30),indent=2),flush=True)


def protocol(full=False):
    assert sha(OUT/"protocol.json")==(OUT/"protocol.sha256").read_text().strip()
    p=read(OUT/"protocol.json")
    for name,digest in p["file_hashes"].items():
        path=ROOT/name
        if full or path.suffix==".py" or path.is_relative_to(LORA):
            assert sha(path)==digest,f"Frozen file changed: {path}"
    return p


def loader(kind):
    import torch
    from diffusers import UNet2DConditionModel, StableDiffusionXLInpaintPipeline
    unet=UNet2DConditionModel.from_pretrained(str(BASE/"unet"),torch_dtype=torch.float16,
        variant="fp16",local_files_only=True,low_cpu_mem_usage=True,use_safetensors=True)
    if kind=="lora":
        from peft import PeftModel
        unet=PeftModel.from_pretrained(unet,str(LORA),local_files_only=True)
    pipe=StableDiffusionXLInpaintPipeline.from_pretrained(str(BASE),unet=unet,text_encoder=None,
        text_encoder_2=None,tokenizer=None,tokenizer_2=None,torch_dtype=torch.float16,
        variant="fp16",local_files_only=True,low_cpu_mem_usage=True,use_safetensors=True)
    pipe.enable_model_cpu_offload(); pipe.enable_vae_tiling(); pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def infer(pipe,row,variant,seed,embeddings):
    import torch
    _,_,_,_,_,work,_,generation,_=geometry(row,variant)
    steps=[]; decodes=[]
    def callback(_pipe,index,timestep,values):
        assert torch.isfinite(values["latents"]).all(),"Nonfinite denoising latent"
        steps.append(index); guard(); return {}
    def hook(_module,_args,output):
        assert torch.isfinite(output).all(),"Nonfinite VAE decoder output"
        decodes.append(True)
    handle=pipe.vae.decoder.register_forward_hook(hook)
    torch.cuda.reset_peak_memory_stats(); started=time.monotonic()
    try:
        with torch.no_grad():
            raw=pipe(image=work,mask_image=generation,height=1024,width=1024,strength=.4,
                num_inference_steps=30,guidance_scale=7.5,generator=torch.Generator("cuda").manual_seed(seed),
                callback_on_step_end=callback,**embeddings).images[0].convert("RGB")
        assert len(steps)==12 and decodes
    finally:
        handle.remove(); pipe.maybe_free_model_hooks()
    output=compose(row,raw)
    return output,dict(seconds=time.monotonic()-started,steps=len(steps),finite_decodes=len(decodes),
        peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30,available_ram_GiB=psutil.virtual_memory().available/2**30)


def standard_control():
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline
    p=protocol(); setup()
    pipeline=TwoStageRestorationPipeline(str(BASE),device="cuda")
    pipeline.load_sdxl(); pipeline.sdxl_pipe.set_progress_bar_config(disable=True)
    output,stats=infer(pipeline.sdxl_pipe,p["train_control"],"original",42,{"prompt":p["prompt"]})
    output.save(OUT/"standard_control.png")
    write(OUT/"standard_control.json",dict(stats=stats,image_sha256=sha(OUT/"standard_control.png")))
    pipeline.cleanup()


def load_embeddings():
    import torch
    assert sha(PRIOR/"prompt.pt")==read(PRIOR/"standard_control.json")["prompt_sha256"]
    return torch.load(PRIOR/"prompt.pt",map_location="cpu",weights_only=True)


def control(kind):
    p=protocol(); setup(); pipe=loader(kind); embeddings=load_embeddings()
    output,stats=infer(pipe,p["train_control"],"original",42,embeddings)
    expected=np.asarray(image(OUT/"standard_control.png"))
    if kind=="base":
        assert np.array_equal(np.asarray(output),expected),"Cached text embeddings change base output"
    else:
        with pipe.unet.disable_adapter():
            disabled,_=infer(pipe,p["train_control"],"original",42,embeddings)
        assert np.array_equal(np.asarray(disabled),expected),"Disabled adapter does not reproduce base"
        assert not np.array_equal(np.asarray(output),expected),"Enabled adapter has no visible effect"
    expanded,expanded_stats=infer(pipe,p["train_control"],"expanded",42,embeddings)
    expanded.save(OUT/f"control_{kind}_expanded.png")
    output.save(OUT/f"control_{kind}_original.png")
    write(OUT/f"control_{kind}.json",dict(passed=True,standard_or_disabled_base_exact=True,
        original=stats,expanded=expanded_stats,formal_validation_used_for_control=False))
    pipe.maybe_free_model_hooks(); pipe.remove_all_hooks()


def evaluate(kind):
    p=protocol(); setup()
    assert read(OUT/f"control_{kind}.json")["passed"]
    pipe=loader(kind); embeddings=load_embeddings()
    arms=[a for a,(k,_) in ARMS.items() if k==kind]
    for i,row in enumerate(p["validation"]):
        for seed in SEEDS:
            for arm in arms:
                path=OUT/"predictions"/row["record_id"]/f"{arm}_{seed}.png"
                meta=path.with_suffix(".json")
                if meta.exists():
                    old=read(meta)
                    assert old["protocol_sha256"]==sha(OUT/"protocol.json") and old["image_sha256"]==sha(path)
                    continue
                if path.exists():
                    raise FileExistsError(f"Image without a completion record; inspect before retry: {path}")
                output,stats=infer(pipe,row,ARMS[arm][1],seed,embeddings)
                path.parent.mkdir(parents=True,exist_ok=True); output.save(path)
                write(meta,dict(record_id=row["record_id"],source_id=row["source_id"],level=row["level"],
                    arm=arm,seed=seed,crop_box=row["crop_box"],scores=scores(row,output),stats=stats,
                    image_path=str(path.relative_to(ROOT)),image_sha256=sha(path),protocol_sha256=sha(OUT/"protocol.json")))
                write(OUT/"progress.json",dict(stage="evaluate",model=kind,completed_pairs=i,
                    total_pairs=198,last_sample=row["record_id"],last_arm=arm,last_seed=seed,
                    stage_calls=i*4+list(SEEDS).index(seed)*2+arms.index(arm)+1,total_stage_calls=792,
                    seconds_last=stats["seconds"],peak_gpu_GiB=stats["peak_gpu_GiB"]))
        if (i+1)%5==0:
            print(f"{kind}: {i+1}/198 pairs (both masks and both seeds)",flush=True)
    pipe.maybe_free_model_hooks(); pipe.remove_all_hooks(); protocol(full=True)


def report():
    p=protocol(full=True); records=[]
    for row in p["validation"]:
        d,c,m,crop,support,work,_,_,_=geometry(row,"original")
        native_telea=Image.fromarray(cv2.inpaint(np.asarray(crop),np.asarray(support),3,cv2.INPAINT_TELEA))
        telea=d.copy(); telea.paste(native_telea,row["crop_box"][:2])
        for method,output in (("input",d),("resize_only",compose(row,work)),("telea",telea)):
            path=OUT/"predictions"/row["record_id"]/f"{method}.png"
            path.parent.mkdir(parents=True,exist_ok=True); output.save(path)
            records.append(dict(record_id=row["record_id"],source_id=row["source_id"],level=row["level"],
                arm=method,seed=None,crop_box=row["crop_box"],scores=scores(row,output),image_path=str(path.relative_to(ROOT)),image_sha256=sha(path)))
        for arm in ARMS:
            for seed in SEEDS:
                record=read(OUT/"predictions"/row["record_id"]/f"{arm}_{seed}.json")
                assert record["protocol_sha256"]==sha(OUT/"protocol.json")
                assert sha(ROOT/record["image_path"])==record["image_sha256"]
                # Re-read saved output and recompute primary metric without the scores helper.
                target=np.asarray(c.crop(row["crop_box"]),dtype=np.int64)
                result=np.asarray(image(ROOT/record["image_path"]).crop(row["crop_box"]),dtype=np.int64)
                selected=(target-result)[np.asarray(support)>0]
                actual=float((selected**2).sum(dtype=np.int64)/selected.size)
                assert abs(actual-record["scores"]["masked_mse"])<1e-9
                records.append(record)
    assert len(records)==p["planned_metric_records"]==2178
    groups=defaultdict(list)
    for r in records:
        groups[r["source_id"],r["arm"]].append(r)
    metrics=("masked_mse","masked_mae","roi_psnr_db","roi_ssim","damaged_edge_mae")
    def defined_mean(values):
        finite=[v for v in values if v is not None]
        return float(np.mean(finite)) if finite else None
    sources={key:{metric:defined_mean([r["scores"][metric] for r in values]) for metric in metrics}
             for key,values in groups.items()}
    ids=sorted({r["source_id"] for r in records}); assert len(ids)==66
    methods=("input","resize_only","telea",*ARMS)
    for (sid,arm),values in groups.items():
        assert len(values)==(6 if arm in ARMS else 3)
    means={a:{k:defined_mean([sources[sid,a][k] for sid in ids]) for k in metrics} for a in methods}
    def contrast(delta,denominator=None):
        rng=np.random.default_rng(20260927)
        boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(axis=1)
        return dict(mean_difference=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
            source_wins=int((delta<0).sum()),sources=66,
            relative_reduction_percent=float(-delta.mean()/denominator*100) if denominator else None)
    comparisons={}
    for left,right in (("B","A"),("D","C"),("C","A"),("D","B"),("A","telea"),("B","telea"),("C","telea"),("D","telea"),("D","input"),("D","resize_only")):
        delta=np.array([sources[s,left]["masked_mse"]-sources[s,right]["masked_mse"] for s in ids])
        comparisons[f"{left}_minus_{right}"]=contrast(delta,means[right]["masked_mse"])
    interaction=np.array([(sources[s,"D"]["masked_mse"]-sources[s,"C"]["masked_mse"])-(sources[s,"B"]["masked_mse"]-sources[s,"A"]["masked_mse"]) for s in ids])
    comparisons["interaction"]=contrast(interaction)
    per_seed={str(seed):{a:float(np.mean([r["scores"]["masked_mse"] for r in records if r["arm"]==a and r["seed"]==seed])) for a in ARMS} for seed in SEEDS}
    levels={level:{a:float(np.mean([r["scores"]["masked_mse"] for r in records if r["arm"]==a and r["level"]==level])) for a in methods} for level in ("light","medium","heavy")}
    summary=dict(status="complete",pairs=198,sources=66,diffusion_calls=1584,metric_records=len(records),
        means=means,comparisons=comparisons,per_seed_masked_mse=per_seed,by_level_masked_mse=levels,
        undefined_metric_counts={a:{k:sum(r["scores"][k] is None for r in records if r["arm"]==a) for k in metrics} for a in methods},
        limitations=p["limitations"],outside_writeback_unchanged=True)
    write(OUT/"records.json",records); write(OUT/"summary.json",summary)
    md=["# 局部 1024：生成掩码与 LoRA 四组对照", "", "全部 198 对、66 个来源；每个来源一个预先固定的 384×384 局部，三个等级共用，工作尺寸 1024；种子 42 和 817。结论限定为选定局部，原图其他破损没有宣称已修复。", "",
        "| 方法 | 局部破损 MSE↓ | 局部 PSNR↑ | 局部 SSIM↑ | 破损高梯度区域 MAE↓ |", "|---|---:|---:|---:|---:|"]
    for a in methods:
        v=means[a]; md.append(f"| {LABELS[a]} | {v['masked_mse']:.3f} | {v['roi_psnr_db']:.3f} | {v['roi_ssim']:.4f} | {v['damaged_edge_mae']:.3f} |")
    md += ["", "## 配对比较", "", "负差值表示左侧方法误差更低。来源内先平均三个等级和两个推理种子；区间是未作多重比较修正的探索性来源 bootstrap，不包含训练随机性。", ""]
    for name,value in comparisons.items():
        md.append(f"- {name}：差值 {value['mean_difference']:.3f}，95% 区间 {value['ci95']}，改善来源 {value['source_wins']}/66。")
    md += ["", "## 范围与限制", ""]+["- "+v for v in p["limitations"]]
    (OUT/"报告.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    cards=[]
    for row in p["validation"]:
        folder=OUT/"predictions"/row["record_id"]
        d,c,m=pair(row)
        for label,im in (("clean_roi",c.crop(row["crop_box"])),("input_roi",d.crop(row["crop_box"])),("mask_roi",m.crop(row["crop_box"]))):
            im.save(folder/f"{label}.png")
        panels=[("干净局部",folder/"clean_roi.png"),("破损局部",folder/"input_roi.png"),("写回掩码",folder/"mask_roi.png")]
        for method in ("resize_only","telea"):
            target=folder/f"{method}_roi.png"; image(folder/f"{method}.png").crop(row["crop_box"]).save(target)
            panels.append((LABELS[method],target))
        for seed in SEEDS:
            for arm in ARMS:
                target=folder/f"{arm}_{seed}_roi.png"; image(folder/f"{arm}_{seed}.png").crop(row["crop_box"]).save(target)
                panels.append((LABELS[arm]+f" · {seed}",target))
        figures="".join(f'<figure><figcaption>{label}</figcaption><a href="{os.path.relpath(path,OUT).replace(chr(92),"/")}"><img loading="lazy" src="{os.path.relpath(path,OUT).replace(chr(92),"/")}"></a></figure>' for label,path in panels)
        cards.append(f'<section><h2>{html.escape(row["record_id"])}</h2><p>原图裁剪框：{row["crop_box"]}</p><div class="grid">{figures}</div></section>')
    table="".join(f'<tr><td>{LABELS[a]}</td><td>{means[a]["masked_mse"]:.3f}</td><td>{means[a]["roi_ssim"]:.4f}</td></tr>' for a in methods)
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>局部 1024 掩码与 LoRA 对照</title><style>body{font:16px/1.6 system-ui;margin:24px;background:#f5f3ee;color:#20332b}table{border-collapse:collapse}td,th{padding:8px 20px;border-bottom:1px solid #aaa}.grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}figure{margin:0;background:white;padding:8px}img{width:100%;height:230px;object-fit:contain}section{margin:32px 0}h2{font-size:17px}@media(max-width:900px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}</style><h1>局部 1024 · 固定四组对照</h1><p>198 对、66 来源；每个来源仅一个自动选定的 384×384 局部。已知合成掩码，已观察验证集，非盲测。</p><p>两种生成掩码，最终写回范围相同。LoRA 训练分辨率 256，本轮是 1024 迁移验证。</p><table><tr><th>方法</th><th>局部破损 MSE↓</th><th>局部 SSIM↑</th></tr>'+table+'</table><p><a href="报告.md">指标与限制</a> · <a href="protocol.json">固定方案</a></p>'+"".join(cards)+'</html>'
    (OUT/"index.html").write_text(page,encoding="utf-8")
    protocol(full=True)
    write(OUT/"status.json",dict(status="complete",diffusion_calls=1584,metric_records=2178))
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def run():
    protocol(full=True)
    stages=[("standard_control",None),("control","base"),("control","lora"),("evaluate","base"),("evaluate","lora"),("report",None)]
    for action,kind in stages:
        label=action+("_"+kind if kind else "")
        done=OUT/f"done_{label}.json"
        if done.exists():
            assert read(done)["protocol_sha256"]==sha(OUT/"protocol.json")
            continue
        guard(start=True); started=time.monotonic(); minimum=psutil.virtual_memory().available; low=0
        write(OUT/"status.json",dict(status="running",stage=action,model=kind,planned_diffusion_calls=1584))
        command=[sys.executable,str(Path(__file__)),action]+(["--model",kind] if kind else [])
        print(f"Starting {label}",flush=True)
        with (OUT/f"{label}.log").open("w",encoding="utf-8") as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    available=psutil.virtual_memory().available; minimum=min(minimum,available)
                    low=low+1 if available<6*2**30 else 0
                    if low>=3 or shutil.disk_usage(ROOT).free<5*2**30:
                        child.terminate(); child.wait(timeout=30)
                        raise RuntimeError("Resource guard stopped stage; inspect before any retry")
                    time.sleep(5)
                if child.returncode:
                    raise RuntimeError(f"{label} failed; see its log")
            except BaseException:
                if child.poll() is None:
                    child.terminate(); child.wait(timeout=30)
                raise
        write(done,dict(protocol_sha256=sha(OUT/"protocol.json"),seconds=time.monotonic()-started,min_available_ram_GiB=minimum/2**30))
        print(f"Finished {label}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run","standard_control","control","evaluate","report"))
    parser.add_argument("--model",choices=("base","lora"))
    args=parser.parse_args()
    try:
        if args.action in {"control","evaluate"}:
            assert args.model is not None
            globals()[args.action](args.model)
        else:
            globals()[args.action]()
    except Exception as error:
        if OUT.exists():
            write(OUT/"error.json",dict(action=args.action,model=args.model,error=repr(error)))
            write(OUT/"status.json",dict(status="failed",stage=args.action,model=args.model,error=repr(error)))
        raise
