"""Matched full-epoch legacy/unified LoRA training and two-domain validation.

All weights and data are local. Each large-model stage gets a fresh process.
The fixed validation set is exploratory, with known masks and shared textures.
"""
from __future__ import annotations

import argparse
import csv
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

import numpy as np
import psutil
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
OUT = ROOT / "artifacts/evaluations/unified_training_control_20260921"
MODELS = ROOT / "models/checkpoints/unified_training_control_20260921"
BASE = ROOT / "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1"
OLD_CONFIG = ROOT / "models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909/config.json"
MANIFEST = ROOT / "data/work/combined_damage_v1/paired_manifest.csv"
ARMS = ("legacy", "unified")
SEEDS = (42, 817)
METHODS = ("input", "telea", "base", "legacy", "unified")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image(path, mode="RGB"):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert(mode)


def guard(start=False):
    available = psutil.virtual_memory().available / 2**30
    if available < (11 if start else 6):
        raise RuntimeError(f"Available RAM below guard: {available:.2f} GiB")
    if shutil.disk_usage(ROOT).free < 5*2**30:
        raise RuntimeError("Free disk below 5 GiB")


def setup():
    import torch
    guard(start=True)
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.9, 0)


def prepare():
    if OUT.exists() or MODELS.exists():
        raise FileExistsError("Preserve existing experiment; inspect status instead of preparing again")
    guard(start=True)
    with MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    train = [r for r in rows if r["split"] == "train" and r["source_dataset"] == "markedimages_texture_v3_512"]
    val = sorted([r for r in rows if r["split"] == "validation"], key=lambda r:r["record_id"])
    assert len(train) == 1713 and len(val) == 213
    assert not {r["source_content_hash"] for r in train} & {r["source_content_hash"] for r in val}
    configs = {}
    for arm in ARMS:
        cfg = read(OLD_CONFIG)
        cfg.update(output_dir=str(MODELS / arm), preprocessing_version=("aspect_pad_v1" if arm == "unified" else "legacy_square_maxpool_v0"),
                   checkpoint_steps=[], preprocessor="none", resume_from=None)
        configs[arm] = cfg
    assert {k for k in configs["legacy"] if configs["legacy"][k] != configs["unified"][k]} == {"output_dir", "preprocessing_version"}
    paths = {MANIFEST, OLD_CONFIG, ROOT / configs["legacy"]["manifest"]}
    for row in train + val:
        paths.update(ROOT / row[k] for k in ("clean_path", "degraded_path", "mask_path"))
    data_hashes = {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}
    source_paths = [Path(__file__), ROOT / "scripts/training/train_lora.py", ROOT / "src/photo_revival/restoration_inputs.py",
                    ROOT / "src/photo_revival/spatial_lora.py", ROOT / "src/photo_revival/two_stage_restoration.py"]
    source_paths += sorted((ROOT / "src/photo_revival/training").glob("*.py"))
    sources = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    base_hashes = {str(p.relative_to(ROOT)): sha(p) for p in sorted(BASE.rglob("*"))
                   if p.is_file() and p.suffix in {".json", ".safetensors", ".txt"}}
    assert base_hashes
    p = dict(name=OUT.name, training_seed=42, inference_seeds=list(SEEDS), arms=configs,
             train_pairs=1713, train_sources=len({r["source_id"] for r in train}),
             train_record_ids=[r["record_id"] for r in train], validation=val,
             train_control=train[0], inference=dict(resolution=256, strength=.4, steps=30, actual_steps=12,
                 guidance=7.5, prompt=configs["legacy"]["prompt"], generation_expansion=0,
                 geometry="whole image aspect fit and pad; same for base and both LoRAs",
                 writeback="working binary support then projection then original binary support; no alpha blend"),
             selection="Both final429 checkpoints only; no intermediate selection or early stopping",
             primary="source-level paired masked MSE, mean over 3 severities and 2 inference seeds; domains separate",
             bootstrap="10000 paired source resamples; fixed training seed; inference seeds are repeated measures",
             limits=["One matched training seed; no training-seed uncertainty estimate",
                     "Validation has been inspected before and textures overlap training; not blind generalization",
                     "v4 is migration validation only, not a training domain; only five v4 sources",
                     "v3 train images are already square; this does not isolate benefits of aspect-preserving TRAINING geometry",
                     "Known synthetic masks; no automatic detection or real-photo restoration claim",
                     "Saved targets may contain native imperfections; supervise only injected texture",
                     "Telea native mask/radius3 is a practical comparator, not compute-matched"],
             data_hashes=data_hashes, source_hashes=sources, base_hashes=base_hashes)
    OUT.mkdir(parents=True)
    for arm, cfg in configs.items():
        write(OUT / f"config_{arm}.json", cfg)
    write(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    write(OUT / "status.json", dict(status="prepared", train_updates_per_arm=429, planned_diffusion=1278))
    print(json.dumps(dict(train_pairs=1713, validation_pairs=213, planned_diffusion=1278,
                          available_ram_GiB=psutil.virtual_memory().available/2**30,
                          free_disk_GiB=shutil.disk_usage(ROOT).free/2**30)), flush=True)


def verify(data=False, base=False):
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    p = read(OUT / "protocol.json")
    for group in [p["source_hashes"]] + ([p["data_hashes"]] if data else []) + ([p["base_hashes"]] if base else []):
        for path, expected in group.items():
            assert sha(ROOT / path) == expected, f"Frozen input changed: {path}"
    for arm in ARMS:
        assert read(OUT / f"config_{arm}.json") == p["arms"][arm]
    return p


def train(arm):
    import torch
    from scripts.training.train_lora import main as training_main
    from photo_revival.training import lora_trainer as trainer
    p = verify(data=True)
    setup()
    destination = MODELS / arm
    if destination.exists():
        raise FileExistsError(f"Do not restart or overwrite partial training: {destination}")
    original_optimizer = trainer._build_optimizer
    original_loss = trainer._training_loss
    fingerprints = []
    initial = {}
    def optimizer(model, config):
        digest = hashlib.sha256()
        count = 0
        for name, value in model.named_parameters():
            if value.requires_grad:
                digest.update(name.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
                count += value.numel()
        initial.update(sha256=digest.hexdigest(), parameters=count)
        write(OUT / f"initial_{arm}.json", initial)
        return original_optimizer(model, config)
    def loss(*args, **kwargs):
        result = original_loss(*args, **kwargs)
        # Corresponding targets/noisy-clean latents must match between both arms.
        digest = hashlib.sha256()
        for tensor in (args[1], args[2], args[4]):
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        fingerprints.append(digest.hexdigest())
        if len(fingerprints) == 1 or len(fingerprints) % 20 == 0:
            write(OUT / "progress.json", dict(stage="training", arm=arm,
                examples=len(fingerprints), total_examples=1713, latest_loss=float(result[0].detach()),
                peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30))
        return result
    trainer._build_optimizer = optimizer
    trainer._training_loss = loss
    sys.argv = ["train_lora", "--config", str(OUT / f"config_{arm}.json")]
    training_main()
    summary = read(destination / "training_summary.json")
    assert summary["optimizer_steps"] == 429 and summary["skipped_overflow_updates"] == 0
    assert summary["train_samples"] == len(fingerprints) == 1713
    write(OUT / f"stochastic_inputs_{arm}.json", fingerprints)
    write(OUT / f"training_{arm}.json", dict(summary=summary, initial=initial,
          adapter_sha256=sha(destination / "final/adapter_model.safetensors")))
    if arm == "unified":
        assert initial == read(OUT / "initial_legacy.json"), "Adapter initial states differ"
        assert fingerprints == read(OUT / "stochastic_inputs_legacy.json"), "Stochastic training targets differ"
        assert read(destination / "split_sample_ids.json") == read(MODELS / "legacy/split_sample_ids.json")
    verify(data=True)
    print(f"{arm}: full epoch complete, 429 updates, input/weight checks passed", flush=True)


def load_pair(row):
    d, c, m = (image(ROOT / row[k], "L" if k == "mask_path" else "RGB")
               for k in ("degraded_path", "clean_path", "mask_path"))
    mask = np.asarray(m) > 0
    assert d.size == c.size == m.size and mask.any()
    assert set(np.unique(m)).issubset({0, 255})
    assert np.array_equal(np.asarray(d)[~mask], np.asarray(c)[~mask])
    return d, c, m


def infer(pipe, row, seed, embeddings):
    import torch
    from photo_revival import restoration_inputs as inputs
    d, _, m = load_pair(row)
    work, fitted = inputs.prepare_working_image(d, 256)
    generation = inputs.mask_to_working(m, fitted, work.size)
    steps, decodes = [], []
    def callback(_pipe, i, t, values):
        assert torch.isfinite(values["latents"]).all()
        steps.append(i)
        guard()
        return {}
    def hook(_module, _args, output):
        assert torch.isfinite(output).all()
        decodes.append(True)
    handle = pipe.vae.decoder.register_forward_hook(hook)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    try:
        with torch.no_grad():
            raw = pipe(image=work, mask_image=generation, height=work.height, width=work.width,
                       strength=.4, num_inference_steps=30, guidance_scale=7.5,
                       generator=torch.Generator("cuda").manual_seed(seed), callback_on_step_end=callback,
                       **embeddings).images[0].convert("RGB")
        assert len(steps) == 12 and decodes
    finally:
        handle.remove()
        pipe.maybe_free_model_hooks()
    working_result = inputs.composite_writeback(raw, work, generation)
    result = inputs.composite_writeback(inputs.to_original(working_result, fitted, d.size), d, m)
    stats = dict(seconds=time.monotonic()-start, peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30,
                 available_ram_GiB=psutil.virtual_memory().available/2**30, steps=len(steps), working_size=list(work.size))
    return result, stats


def cached_loader(arm):
    import torch
    from diffusers import UNet2DConditionModel, StableDiffusionXLInpaintPipeline
    unet = UNet2DConditionModel.from_pretrained(str(BASE / "unet"), torch_dtype=torch.float16,
        variant="fp16", local_files_only=True, low_cpu_mem_usage=True, use_safetensors=True)
    if arm != "base":
        from peft import PeftModel
        assert sha(MODELS / arm / "final/adapter_model.safetensors") == read(OUT / f"training_{arm}.json")["adapter_sha256"]
        unet = PeftModel.from_pretrained(unet, str(MODELS / arm / "final"), local_files_only=True)
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(str(BASE), unet=unet,
        text_encoder=None, text_encoder_2=None, tokenizer=None, tokenizer_2=None,
        torch_dtype=torch.float16, variant="fp16", local_files_only=True, low_cpu_mem_usage=True, use_safetensors=True)
    pipe.enable_model_cpu_offload(); pipe.enable_vae_tiling(); pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def standard_control():
    import torch
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline
    p = verify()
    setup()
    pipeline = TwoStageRestorationPipeline(str(BASE), device="cuda")
    pipeline.load_sdxl()
    pipeline.sdxl_pipe.set_progress_bar_config(disable=True)
    result, stats = infer(pipeline.sdxl_pipe, p["train_control"], 42, {"prompt":p["inference"]["prompt"]})
    result.save(OUT / "standard_control.png")
    with torch.no_grad():
        encoded = pipeline.sdxl_pipe.encode_prompt(prompt=p["inference"]["prompt"], device="cuda", do_classifier_free_guidance=True)
    torch.save({k:v.detach().cpu() for k,v in zip(("prompt_embeds", "negative_prompt_embeds", "pooled_prompt_embeds", "negative_pooled_prompt_embeds"), encoded)}, OUT / "prompt.pt")
    write(OUT / "standard_control.json", dict(stats=stats, image_sha256=sha(OUT/"standard_control.png"), prompt_sha256=sha(OUT/"prompt.pt")))
    pipeline.cleanup()


def metrics(d, c, m, output):
    from skimage.metrics import structural_similarity
    target = np.asarray(c, dtype=np.int64)
    restored = np.asarray(output, dtype=np.int64)
    support = np.asarray(m) > 0
    error = (target-restored)**2
    masked_mse = int(error[support].sum()) / (int(support.sum())*3)
    full_mse = float(error.mean())
    assert np.array_equal(restored[~support], np.asarray(d)[~support])
    return dict(masked_mse=masked_mse, mse=full_mse,
                psnr_db=10*math.log10(255**2/full_mse) if full_mse else None,
                psnr_infinite=not bool(full_mse), ssim=float(structural_similarity(target, restored, data_range=255, channel_axis=2)),
                outside_input_mae=0.)


def evaluate(arm):
    import torch
    p = verify()
    setup()
    assert sha(OUT/"prompt.pt") == read(OUT/"standard_control.json")["prompt_sha256"]
    embeddings = torch.load(OUT/"prompt.pt", map_location="cpu", weights_only=True)
    pipe = cached_loader(arm)
    control, _ = infer(pipe, p["train_control"], 42, embeddings)
    expected = image(OUT/"standard_control.png")
    if arm == "base":
        np.testing.assert_array_equal(np.asarray(control), np.asarray(expected))
    else:
        with pipe.unet.disable_adapter():
            disabled, _ = infer(pipe, p["train_control"], 42, embeddings)
        np.testing.assert_array_equal(np.asarray(disabled), np.asarray(expected))
        assert not np.array_equal(np.asarray(control), np.asarray(expected)), "Adapter has no visible effect on training control"
    write(OUT/f"control_{arm}.json", dict(passed=True, disabled_or_cached_base_exact=True))
    for index, row in enumerate(p["validation"]):
        d, c, m = load_pair(row)
        for seed in SEEDS:
            path = OUT / "predictions" / row["record_id"] / f"{arm}_{seed}.png"
            meta_path = path.with_suffix(".json")
            if meta_path.exists():
                meta = read(meta_path)
                assert meta["protocol_sha256"] == sha(OUT/"protocol.json") and meta["image_sha256"] == sha(path)
                continue
            result, stats = infer(pipe, row, seed, embeddings)
            path.parent.mkdir(parents=True, exist_ok=True)
            result.save(path)
            write(meta_path, dict(record_id=row["record_id"], dataset=row["source_dataset"], source_id=row["source_id"],
                level=row["level"], method=arm, seed=seed, scores=metrics(d,c,m,result), stats=stats,
                image_path=str(path.relative_to(ROOT)), image_sha256=sha(path), protocol_sha256=sha(OUT/"protocol.json")))
        write(OUT/"progress.json", dict(stage="validation", arm=arm, pairs=index+1, total_pairs=213))
        if (index+1)%10 == 0:
            print(f"{arm}: {index+1}/213 pairs, both inference seeds", flush=True)
    pipe.maybe_free_model_hooks(); pipe.remove_all_hooks()
    verify(data=True)


def report():
    import cv2
    p = verify(data=True, base=True)
    records = []
    for row in p["validation"]:
        d,c,m = load_pair(row)
        for method in ("input", "telea"):
            output = d if method == "input" else Image.fromarray(cv2.inpaint(np.asarray(d), np.asarray(m), 3, cv2.INPAINT_TELEA))
            path = OUT / "predictions" / row["record_id"] / f"{method}.png"
            output.save(path)
            records.append(dict(record_id=row["record_id"],dataset=row["source_dataset"],source_id=row["source_id"],
                level=row["level"],method=method,seed=None,scores=metrics(d,c,m,output), image_path=str(path.relative_to(ROOT))))
        for arm in ("base",)+ARMS:
            for seed in SEEDS:
                path = OUT/"predictions"/row["record_id"]/f"{arm}_{seed}.json"
                record = read(path)
                assert record["protocol_sha256"] == sha(OUT/"protocol.json")
                assert sha(ROOT/record["image_path"]) == record["image_sha256"]
                recomputed = metrics(d,c,m,image(ROOT/record["image_path"]))
                assert abs(recomputed["masked_mse"]-record["scores"]["masked_mse"]) < 1e-9
                records.append(record)
    grouped = defaultdict(list)
    for r in records:
        grouped[r["dataset"],r["source_id"],r["method"]].append(r)
    source = {key:{metric:float(np.mean([r["scores"][metric] for r in values]))
                   for metric in ("masked_mse","mse","psnr_db","ssim")} for key,values in grouped.items()}
    summary = {}
    for ds in sorted({r["dataset"] for r in records}):
        ids = sorted({r["source_id"] for r in records if r["dataset"]==ds})
        means = {method:{metric:float(np.mean([source[ds,s,method][metric] for s in ids]))
                         for metric in ("masked_mse","mse","psnr_db","ssim")} for method in METHODS}
        contrasts = {}
        for left,right in (("unified","legacy"),("unified","base"),("legacy","base"),("unified","input"),("unified","telea")):
            delta=np.array([source[ds,s,left]["masked_mse"]-source[ds,s,right]["masked_mse"] for s in ids])
            rng=np.random.default_rng(20260921)
            boot=delta[rng.integers(0,len(ids),(10000,len(ids)))].mean(axis=1)
            contrasts[f"{left}_minus_{right}"]=dict(delta=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                relative_reduction_percent=float(-delta.mean()/means[right]["masked_mse"]*100), source_wins=int((delta<0).sum()),sources=len(ids))
        per_seed={str(seed):{arm:float(np.mean([r["scores"]["masked_mse"] for r in records if r["dataset"]==ds and r["method"]==arm and r["seed"]==seed])) for arm in ("base",)+ARMS} for seed in SEEDS}
        summary[ds]=dict(sources=len(ids),means=means,contrasts=contrasts,per_seed_masked_mse=per_seed)
    training={arm:read(OUT/f"training_{arm}.json") for arm in ARMS}
    write(OUT/"records.json", records)
    write(OUT/"summary.json", dict(status="complete",domains=summary,training=training,limitations=p["limits"],
        diffusion_calls=1278,metric_records=len(records),matched_initialization=True,matched_stochastic_examples=1713))
    labels=dict(input="破损输入",telea="Telea",base="基础模型",legacy="旧规则重训",unified="统一规则重训")
    md=["# 统一处理后的完整训练对照", "", "两组均重新训练：v3 的 1713 对、571 个来源，256 分辨率、rank 4、种子 42、完整一轮 429 次更新。仅处理版本不同。验证覆盖两域 213 对、71 个来源，推理种子 42 和 817。", "",
        "初始化参数哈希相同，1713 次对应训练的噪声目标、带噪干净潜变量和时间步哈希全部一致。采用最终 checkpoint，没有按验证结果挑中间步骤。", ""]
    for ds,values in summary.items():
        md += [f"## {ds}（{values['sources']} 个来源）", "", "| 方法 | 破损区域 MSE↓ | PSNR↑ | SSIM↑ |", "|---|---:|---:|---:|"]
        for method in METHODS:
            s=values["means"][method]
            md.append(f"| {labels[method]} | {s['masked_mse']:.3f} | {s['psnr_db']:.3f} | {s['ssim']:.4f} |")
        for comparison in ("unified_minus_legacy","unified_minus_base"):
            c=values["contrasts"][comparison]
            md.append(f"\n{comparison}：MSE 降幅 {c['relative_reduction_percent']:.2f}%；差值 {c['delta']:.3f}，来源配对 bootstrap 95% 区间 {c['ci95']}；改善来源 {c['source_wins']}/{c['sources']}。")
    md += ["", "## 范围与限制", "", "来源内先平均三个等级与两个推理种子，再平均来源。来源置信区间不包含训练种子不确定性。"] + ["- "+s for s in p["limits"]]
    (OUT/"报告.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    cards=[]
    for row in p["validation"]:
        panels=[("干净参考",ROOT/row["clean_path"]),("破损输入",ROOT/row["degraded_path"]),("写回掩码",ROOT/row["mask_path"])]
        panels += [(labels[a]+(" · 42" if a!="telea" else ""),OUT/"predictions"/row["record_id"]/("telea.png" if a=="telea" else f"{a}_42.png")) for a in ("telea","base","legacy","unified")]
        panels += [(labels[a]+" · 817",OUT/"predictions"/row["record_id"]/f"{a}_817.png") for a in ("base","legacy","unified")]
        figures="".join(f'<figure><figcaption>{caption}</figcaption><a href="{os.path.relpath(path,OUT).replace(chr(92),"/")}"><img loading="lazy" src="{os.path.relpath(path,OUT).replace(chr(92),"/")}"></a></figure>' for caption,path in panels)
        cards.append(f'<section><h2>{html.escape(row["record_id"])}</h2><div class="grid">{figures}</div></section>')
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>统一处理训练对照</title><style>body{font:16px system-ui;margin:24px;background:#f5f3ee;color:#20332b}.grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}figure{margin:0;background:white;padding:8px}img{width:100%;height:240px;object-fit:contain}section{margin:36px 0}h2{font-size:17px;overflow-wrap:anywhere}@media(max-width:900px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}</style><h1>完整训练对照 · 213 对已有图片</h1><p>旧规则重训、统一规则重训与基础模型；同一 256 工作分辨率、原始掩码和两个推理种子。已观察验证集，非盲测。没有重新生成破损。</p><p><a href="报告.md">指标与限制</a></p>'+"".join(cards)+'</html>'
    (OUT/"index.html").write_text(page,encoding="utf-8")
    write(OUT/"status.json",dict(status="complete",diffusion_calls=1278,metric_records=len(records)))
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def run():
    verify(data=True,base=True)
    stages=[("train",a) for a in ARMS]+[("standard_control",None)]+[("evaluate",a) for a in ("base",)+ARMS]+[("report",None)]
    for action,arm in stages:
        label=action+("_"+arm if arm else "")
        done=OUT/f"done_{label}.json"
        if done.exists():
            assert read(done)["protocol_sha256"]==sha(OUT/"protocol.json")
            continue
        guard(start=True)
        write(OUT/"status.json",dict(status="running",stage=action,arm=arm,planned_diffusion=1278))
        command=[sys.executable,str(Path(__file__)),action]+(["--arm",arm] if arm else [])
        print(f"Starting {label}",flush=True)
        started=time.monotonic(); minimum=psutil.virtual_memory().available; low_count=0
        with (OUT/f"{label}.log").open("w",encoding="utf-8") as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    available=psutil.virtual_memory().available
                    minimum=min(minimum,available)
                    low_count=low_count+1 if available<6*2**30 else 0
                    if low_count>=3 or shutil.disk_usage(ROOT).free<5*2**30:
                        child.terminate(); child.wait(timeout=30)
                        raise RuntimeError("Resource guard stopped stage; inspect logs before any retry")
                    time.sleep(5)
                if child.returncode:
                    raise RuntimeError(f"{label} failed with exit {child.returncode}; see {label}.log")
            except BaseException:
                if child.poll() is None:
                    child.terminate(); child.wait(timeout=30)
                raise
        write(done,dict(protocol_sha256=sha(OUT/"protocol.json"),seconds=time.monotonic()-started,
                        min_available_ram_GiB=minimum/2**30))
        print(f"Finished {label}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run","train","standard_control","evaluate","report"))
    parser.add_argument("--arm",choices=("base",)+ARMS)
    args=parser.parse_args()
    try:
        if args.action in {"train","evaluate"}:
            assert args.arm in (ARMS if args.action=="train" else ("base",)+ARMS)
            globals()[args.action](args.arm)
        else:
            globals()[args.action]()
    except Exception as error:
        if OUT.exists():
            write(OUT/"error.json",dict(action=args.action,arm=args.arm,error=repr(error)))
        raise
