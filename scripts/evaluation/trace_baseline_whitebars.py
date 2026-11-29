"""Trace the baseline white-band failure without training or replacing weights."""
from __future__ import annotations

import argparse
import hashlib
import html
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from real_photo_diagnostic import BASE, ROOT, digest, opened, read_json, write_json
from real_damage_followup import OUT as PREVIOUS, generation_mask

OUT = ROOT / "artifacts/evaluations/baseline_whitebar_trace_20260910"
SID = "damaged_obvious_000197"
JOBS = {
    "capture": dict(size=512, crop=False, mask="fine"),
    "block": dict(size=512, crop=False, mask="block"),
    "crop512": dict(size=512, crop=True, mask="fine"),
    "crop1024": dict(size=1024, crop=True, mask="fine"),
}


def frozen():
    p = read_json(OUT / "protocol.json")
    if digest(OUT / "protocol.json") != (OUT / "protocol.sha256").read_text():
        raise ValueError("Trace protocol changed")
    for path, value in p["file_hashes"].items():
        if digest(path) != value:
            raise ValueError(f"Frozen input/config changed: {path}")
    return p


def save_tensor_image(tensor, path, mask=False):
    a = tensor.detach().float().cpu()
    if a.ndim == 4:
        a = a[0]
    a = a.numpy()
    if mask:
        image = Image.fromarray((a[0] * 255).clip(0, 255).round().astype(np.uint8))
    else:
        image = Image.fromarray(((a.transpose(1, 2, 0) / 2 + 0.5) * 255).clip(0, 255).round().astype(np.uint8))
    image.save(path)
    return image


def stats(tensor):
    import torch
    x = tensor.detach().float()
    finite = torch.isfinite(x)
    valid = x[finite]
    return dict(shape=list(x.shape), dtype=str(tensor.dtype), nonfinite_count=int((~finite).sum()),
                min=float(valid.min()) if valid.numel() else None, max=float(valid.max()) if valid.numel() else None,
                mean=float(valid.mean()) if valid.numel() else None, std=float(valid.std()) if valid.numel() > 1 else None)


def prepare():
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    from diffusers.image_processor import VaeImageProcessor
    if (OUT / "protocol.json").exists():
        raise FileExistsError("Trace protocol already exists")
    OUT.mkdir(parents=True, exist_ok=True)
    old = read_json(PREVIOUS / "protocol.json")
    sample = next(s for s in old["samples"] if s["sample_id"] == SID)
    hashes = {sample["input_path"]: sample["input_sha256"], sample["assistant_mask_path"]: sample["assistant_mask_sha256"]}
    for path in [BASE / "model_index.json", BASE / "unet/config.json", BASE / "vae/config.json", BASE / "scheduler/scheduler_config.json",
                 ROOT / "src/photo_revival/two_stage_restoration.py", PREVIOUS / "protocol.json"]:
        hashes[str(path)] = digest(path)
    im = opened(sample["input_path"])
    with Image.open(sample["assistant_mask_path"]) as m:
        output_mask = m.convert("L")
    gen_mask = generation_mask(output_mask, old["configs"]["context"])
    crop = [round(0.03 * im.width), round(0.51 * im.height), round(0.98 * im.width), round(0.88 * im.height)]
    p = dict(created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), sample_id=SID, input_path=sample["input_path"],
        output_mask_path=sample["assistant_mask_path"], file_hashes=hashes, jobs=JOBS, crop_box=crop,
        seed=42, steps=30, strength=0.75, guidance=7.5, prompt="restored old photo, repaired, clean, no scratches",
        lora=False, no_downloads=True, full_reference_available=False,
        original_generation_mask="Previous context setting: dilation by four full-image working pixels at 512.",
        block_test="Approximately equal generation-mask area, one rectangle centered on clothing; not a real damage annotation or repair score.",
        crop_test="Crop the original image and SAME original-coordinate generation mask before resizing; changes context and effective resolution together.",
        precision_test="Decode the identical final scaled latent with existing fp16 VAE weights promoted to fp32 vs fp16 arithmetic; no replacement model.",
        limits=dict(cuda_allocator_fraction=0.90, required_free_disk_GiB=5, required_available_ram_GiB=11),
        limitations=["One source image, one seed, diagnostic only.", "No empty-mask shortcut is used to claim the diffusion model works.",
                     "Mask-shape comparison changes spatial support; successful rectangle does not prove shape alone caused the fine-line failure."])
    write_json(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(digest(OUT / "protocol.json"), encoding="ascii")
    image_processor = VaeImageProcessor(vae_scale_factor=8, do_convert_rgb=True)
    mask_processor = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True)
    audits = []
    for name in JOBS:
        image, mask, writeback, work, workmask, fit, box = inputs(p, name)
        d = OUT / name
        d.mkdir(exist_ok=True)
        image.save(d / "source.png")
        mask.save(d / "generation_mask_original.png")
        writeback.save(d / "writeback_mask.png")
        work.save(d / "working_input.png")
        workmask.save(d / "working_mask.png")
        x = image_processor.preprocess(work, height=work.height, width=work.width)
        m = mask_processor.preprocess(workmask, height=work.height, width=work.width)
        masked = x * (m < 0.5)
        save_tensor_image(masked, d / "expected_masked_condition.png")
        expected = np.asarray(workmask) >= 128
        actual = m[0, 0].numpy() > 0.5
        if not np.array_equal(expected, actual):
            raise ValueError("Mask preprocess changed spatial support unexpectedly")
        a = dict(job=name, working_size=list(work.size), fitted_size=list(fit), crop_box=box,
                 input_tensor=stats(x), mask_tensor=stats(m), mask_unique=np.unique(m.numpy()).tolist(),
                 normalized_masked_condition=stats(masked), shape_alignment_passed=True,
                 original_generation_mask_pixels=int((np.asarray(mask) > 0).sum()))
        audits.append(a)
    write_json(OUT / "input_audit.json", audits)
    print("Input/mask audit saved; four predefined diagnostic conditions frozen", flush=True)


def inputs(p, job):
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    im = opened(p["input_path"])
    with Image.open(p["output_mask_path"]) as m:
        writeback = m.convert("L")
    gen = generation_mask(writeback, dict(context_radius=4, target_size=512))
    cfg = p["jobs"][job]
    box = [0, 0, im.width, im.height]
    if cfg["mask"] == "block":
        area = int((np.asarray(gen) > 0).sum())
        w = min(im.width, round(math.sqrt(area * 1.6)))
        h = min(im.height, max(1, round(area / w)))
        x = max(0, min(im.width - w, round(0.28 * im.width - w / 2)))
        y = max(0, min(im.height - h, round(0.69 * im.height - h / 2)))
        gen = Image.new("L", im.size, 0)
        ImageDraw.Draw(gen).rectangle((x, y, x + w - 1, y + h - 1), fill=255)
        writeback = gen.copy()
    if cfg["crop"]:
        box = p["crop_box"]
        im, gen, writeback = im.crop(box), gen.crop(box), writeback.crop(box)
    work, fit = Pipeline._prepare_working_image(im, cfg["size"])
    workmask = Pipeline._mask_to_working(gen, fit, work.size)
    return im, gen, writeback, work, workmask, fit, box


def infer(job):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import psutil
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    p = frozen()
    d = OUT / job
    if (d / "inference.json").exists():
        raise FileExistsError("Inference already captured; do not rerun implicitly")
    if shutil.disk_usage(OUT).free < 5 * 2**30 or psutil.virtual_memory().available < 11 * 2**30:
        raise RuntimeError("Insufficient disk or RAM headroom")
    torch.cuda.set_per_process_memory_fraction(0.9, 0)
    torch.cuda.reset_peak_memory_stats()
    pipeline = Pipeline(str(BASE), None, device="cuda")
    start = time.monotonic()
    try:
        pipeline.load_sdxl()
        pipe = pipeline.sdxl_pipe
        pipe.set_progress_bar_config(disable=True)
        image, mask, writeback, work, workmask, fit, box = inputs(p, job)
        traces = {"prepare_latents": [], "prepare_mask_latents": [], "unet": [], "steps": []}
        prepare_latents = pipe.prepare_latents
        prepare_mask = pipe.prepare_mask_latents
        def latents_hook(*args, **kwargs):
            x = kwargs["image"]
            traces["prepare_latents"].append(stats(x))
            save_tensor_image(x, d / "actual_init_image.png")
            result = prepare_latents(*args, **kwargs)
            for n, tensor in enumerate(result):
                traces[f"initial_latents_{n}"] = stats(tensor)
            return result
        def mask_hook(*args, **kwargs):
            m, masked = args[:2]
            save_tensor_image(m, d / "actual_mask.png", mask=True)
            save_tensor_image(masked, d / "actual_masked_condition.png")
            traces["prepare_mask_latents"].append(dict(mask=stats(m), condition=stats(masked)))
            result = prepare_mask(*args, **kwargs)
            traces["mask_latent"] = stats(result[0])
            traces["condition_latent"] = stats(result[1])
            np.save(d / "condition_latent.npy", result[1][:1].detach().cpu().numpy(), allow_pickle=False)
            np.save(d / "mask_latent.npy", result[0][:1].detach().cpu().numpy(), allow_pickle=False)
            return result
        def unet_hook(module, args, output):
            x = args[0]
            result = output[0]
            row = dict(input=stats(x), mask_channel=stats(x[:, 4:5]), noise=stats(result))
            traces["unet"].append(row)
            if row["input"]["nonfinite_count"] or row["noise"]["nonfinite_count"]:
                raise FloatingPointError("Nonfinite UNet input/output")
        def callback(pipe, index, timestep, kwargs):
            row = dict(step=index, timestep=float(timestep), latent=stats(kwargs["latents"]))
            traces["steps"].append(row)
            if row["latent"]["nonfinite_count"]:
                raise FloatingPointError("Nonfinite denoising latent")
            return {}
        pipe.prepare_latents, pipe.prepare_mask_latents = latents_hook, mask_hook
        hook = pipe.unet.register_forward_hook(unet_hook)
        try:
            final_latent = pipe(prompt=p["prompt"], image=work, mask_image=workmask,
                strength=p["strength"], guidance_scale=p["guidance"], num_inference_steps=p["steps"],
                width=work.width, height=work.height, generator=torch.Generator("cuda").manual_seed(p["seed"]),
                output_type="latent", callback_on_step_end=callback).images
            np.save(d / "final_latent.npy", final_latent.detach().cpu().numpy(), allow_pickle=False)
        finally:
            hook.remove()
            pipe.prepare_latents, pipe.prepare_mask_latents = prepare_latents, prepare_mask
            write_json(d / "tensor_trace.json", traces)
        expected_mask = np.asarray(workmask) >= 128
        actual_mask = np.asarray(Image.open(d / "actual_mask.png")) >= 128
        actual_input = np.asarray(opened(d / "actual_init_image.png"))
        input_equal = np.array_equal(np.asarray(work), actual_input)
        mask_equal = np.array_equal(expected_mask, actual_mask)
        if not input_equal or not mask_equal:
            raise ValueError("Actual pipeline image/mask differs from prepared input")
        write_json(d / "inference.json", dict(job=job, status="ok", lora=False,
            protocol_sha256=digest(OUT / "protocol.json"), latent_sha256=digest(d / "final_latent.npy"),
            unet_class=type(pipe.unet).__name__, unet_channels=int(pipe.unet.config.in_channels),
            effective_steps=int(pipe.num_timesteps), actual_input_matches=True, actual_mask_matches=True,
            nonfinite_unet_or_denoising=False, elapsed_seconds=time.monotonic() - start,
            peak_cuda_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
            peak_cuda_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30))
        print(f"{job}: captured {pipe.num_timesteps} steps, finite tensors, peak {torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
    except Exception as exc:
        write_json(d / "failure.json", dict(type=type(exc).__name__, message=str(exc)))
        raise
    finally:
        pipeline.cleanup()


def vae(job):
    """Use a separate process so the denoiser and VAE never compete for memory."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import gc
    import torch
    from diffusers import AutoencoderKL
    p = frozen()
    d = OUT / job
    inference = read_json(d / "inference.json")
    if digest(d / "final_latent.npy") != inference["latent_sha256"]:
        raise ValueError("Captured latent changed")
    if (d / "vae_audit.json").exists():
        raise FileExistsError("VAE comparison already completed")
    torch.cuda.set_per_process_memory_fraction(0.9, 0)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    model = None
    audit = dict(job=job, latent_sha256=inference["latent_sha256"], generated={}, roundtrip={},
                 arithmetic_comparison="Identical local fp16 weights; promoted to fp32 for fp32 arithmetic.")
    try:
        model = AutoencoderKL.from_pretrained(str(BASE / "vae"), variant="fp16", torch_dtype=torch.float32,
            local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True).to("cuda")
        model.enable_tiling()
        model.enable_slicing()
        audit["vae_config"] = dict(name=model.config._name_or_path,
            force_upcast=bool(model.config.force_upcast), scaling_factor=float(model.config.scaling_factor))
        im, gen, writeback, work, workmask, fit, box = inputs(p, job)
        original = opened(p["input_path"])
        full_mask = Image.new("L", original.size)
        full_mask.paste(writeback, (box[0], box[1]))
        x_np = np.asarray(work).astype(np.float32).transpose(2, 0, 1)[None] / 127.5 - 1
        final_np = np.load(d / "final_latent.npy", allow_pickle=False)
        with torch.inference_mode():
            for label, dtype in [("fp16", torch.float16), ("fp32", torch.float32)]:
                model.to(dtype=dtype)
                latent = torch.from_numpy(final_np).to(device="cuda", dtype=dtype)
                decoded = model.decode(latent / model.config.scaling_factor, return_dict=False)[0]
                ds = stats(decoded)
                audit["generated"][label] = ds
                if ds["nonfinite_count"]:
                    raise FloatingPointError(f"Nonfinite {label} VAE decode")
                raw = save_tensor_image(decoded, d / f"decoded_{label}.png")
                projected = raw.crop((0, 0, fit[0], fit[1])).resize(im.size, Image.Resampling.LANCZOS)
                repaired_crop = Image.composite(projected, im, writeback)
                final = original.copy()
                final.paste(repaired_crop, (box[0], box[1]))
                final.save(d / f"final_{label}.png")
                outside = np.asarray(full_mask) == 0
                unchanged = np.array_equal(np.asarray(final)[outside], np.asarray(original)[outside])
                audit["generated"][label]["outside_writeback_identical"] = unchanged
                if not unchanged:
                    raise AssertionError("Changed original pixels outside writeback mask")
                del decoded, latent
                source = torch.from_numpy(x_np).to(device="cuda", dtype=dtype)
                encoded = model.encode(source).latent_dist.mode()
                reconstructed = model.decode(encoded, return_dict=False)[0]
                audit["roundtrip"][label] = dict(encoded=stats(encoded), decoded=stats(reconstructed),
                    posterior="mode (deterministic)")
                if audit["roundtrip"][label]["encoded"]["nonfinite_count"] or audit["roundtrip"][label]["decoded"]["nonfinite_count"]:
                    raise FloatingPointError(f"Nonfinite {label} original roundtrip")
                save_tensor_image(reconstructed, d / f"original_roundtrip_{label}.png")
                del source, encoded, reconstructed
                print(f"{job}: {label} generated decode and original roundtrip finite", flush=True)
                torch.cuda.empty_cache()
            condition = torch.from_numpy(np.load(d / "condition_latent.npy", allow_pickle=False)).to("cuda", dtype=torch.float32)
            decoded = model.decode(condition / model.config.scaling_factor, return_dict=False)[0]
            audit["condition_reconstruction"] = stats(decoded)
            if audit["condition_reconstruction"]["nonfinite_count"]:
                raise FloatingPointError("Nonfinite condition reconstruction")
            save_tensor_image(decoded, d / "condition_vae_reconstruction.png")
            del decoded, condition
        a, b = [np.asarray(opened(d / f"decoded_{t}.png")).astype(np.int16) for t in ["fp16", "fp32"]]
        delta = np.abs(a - b)
        masked = np.asarray(workmask) >= 128
        audit["precision_pixel_difference_0_255"] = dict(mean=float(delta.mean()), max=int(delta.max()),
            p99=float(np.percentile(delta, 99)), generation_mask_mean=float(delta[masked].mean()),
            interpretation="Arithmetic consistency diagnostic, not a restoration quality metric.")
        if job == "capture":
            prior = PREVIOUS / "predictions/base/context" / f"{SID}_raw_working.png"
            if prior.exists():
                old = np.asarray(opened(prior)).astype(np.int16)
                if old.shape == a.shape:
                    audit["prior_raw_reproduction_MAE"] = float(np.abs(a - old).mean())
        audit.update(status="ok", elapsed_seconds=time.monotonic() - start,
            peak_cuda_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
            peak_cuda_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
            images={f.name: digest(f) for f in sorted(d.glob("*.png"))})
        write_json(d / "vae_audit.json", audit)
        print(f"{job}: precision MAE {delta.mean():.4f}/255; peak {audit['peak_cuda_allocated_GiB']:.2f}GiB", flush=True)
    except Exception as exc:
        write_json(d / "vae_failure.json", dict(type=type(exc).__name__, message=str(exc), partial_audit=audit))
        raise
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def report():
    """Build a static, auditable diagnostic viewer; never assign repair scores."""
    from PIL import ImageFont
    p = frozen()
    review = OUT / "review"
    review.mkdir(exist_ok=True)
    assets = review / "images"
    assets.mkdir(exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    common = []
    common_box = p["crop_box"]
    for job, title in [(None, "原图：同一片衣服"), ("capture", "全图 512：新增灰条"),
                       ("crop512", "局部 512：仍有异常结构"), ("crop1024", "局部 1024：宽灰条目视消失")]:
        path = Path(p["input_path"]) if job is None else OUT / job / "final_fp32.png"
        if not path.exists():
            continue
        pic = opened(path).crop(common_box)
        cell = Image.new("RGB", (640, 425), "#f5f5f5")
        ImageDraw.Draw(cell).text((14, 12), title, font=font, fill="#18202a")
        thumb = ImageOps.contain(pic, (620, 375))
        cell.paste(thumb, ((640 - thumb.width) // 2, 42 + (375 - thumb.height) // 2))
        common.append(cell)
    if len(common) == 4:
        comparison = Image.new("RGB", (1280, 850), "white")
        for n, cell in enumerate(common):
            comparison.paste(cell, ((n % 2) * 640, (n // 2) * 425))
        comparison.save(review / "common_region_comparison.jpg", quality=96)
    labels = {"capture": "全图 512 · 原细线掩码", "block": "全图 512 · 等面积矩形掩码", "crop512": "衣服局部 512 · 相同原图位置的掩码", "crop1024": "衣服局部 1024 · 相同原图位置的掩码"}
    steps = [("working_input.png", "① 模型输入原图"), ("actual_mask.png", "② 实际掩码：白色待修复"),
             ("actual_masked_condition.png", "③ 实际遮蔽条件：灰色属正常"),
             ("original_roundtrip_fp32.png", "④ 仅 VAE 原图往返，无扩散"),
             ("decoded_fp16.png", "⑤ 基线原始生成 · FP16 解码"),
             ("decoded_fp32.png", "⑥ 同一潜变量 · FP32 解码")]
    sections, rows = [], []
    for job in JOBS:
        d = OUT / job
        if not (d / "vae_audit.json").exists():
            continue
        audit, inf = read_json(d / "vae_audit.json"), read_json(d / "inference.json")
        figures = []
        cells = []
        for filename, title in steps:
            path = d / filename
            if not path.exists():
                continue
            target = assets / f"{job}_{filename}"
            shutil.copy2(path, target)
            figures.append(f'<figure><figcaption>{html.escape(title)}</figcaption><a href="images/{target.name}"><img src="images/{target.name}" loading="lazy"></a></figure>')
            pic = opened(path)
            cell = Image.new("RGB", (400, 550), "#f5f5f5")
            ImageDraw.Draw(cell).text((12, 10), title, font=font, fill="#18202a")
            thumb = ImageOps.contain(pic, (380, 505))
            cell.paste(thumb, ((400 - thumb.width) // 2, 40 + (505 - thumb.height) // 2))
            cells.append(cell)
        montage = Image.new("RGB", (1200, 1100), "white")
        for n, cell in enumerate(cells):
            montage.paste(cell, ((n % 3) * 400, (n // 3) * 550))
        montage.save(review / f"{job}_trace.jpg", quality=94)
        final_target = assets / f"{job}_final_fp32.png"
        shutil.copy2(d / "final_fp32.png", final_target)
        diff = audit["precision_pixel_difference_0_255"]
        sections.append(f'<section><h2>{labels[job]}</h2><p>实际去噪 {inf["effective_steps"]} 步；中间张量全部有限；FP16 / FP32 解码平均差 {diff["mean"]:.4f}/255。<a href="images/{final_target.name}">查看写回原图结果</a></p><div class="grid">{"".join(figures)}</div></section>')
        rows.append(dict(job=job, inference=inf, vae=audit))
    notes = (OUT / "findings.md").read_text(encoding="utf-8") if (OUT / "findings.md").exists() else "检查进行中；本页面不代表修复效果已经改善。"
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>灰条来源排查</title><style>body{font:16px/1.65 system-ui,sans-serif;margin:24px auto;max-width:1500px;padding:0 20px;color:#233043;background:#f4f6f9}h1,h2{line-height:1.3}section{background:white;padding:20px;margin:24px 0;border-radius:12px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0;background:#f4f6f9;padding:10px}figcaption{font-weight:600;margin-bottom:8px}img{width:100%;height:430px;object-fit:contain}pre{white-space:pre-wrap;font:inherit}a{color:#245ecc}@media(max-width:800px){.grid{grid-template-columns:1fr 1fr}img{height:320px}}</style>'
    page += '<h1>灰条来源排查</h1><p>同一张真实照片 · 基线模型 · 不加载 LoRA · 不训练 · 本地已有模型</p>'
    page += '<section><pre>' + html.escape(notes) + '</pre></section>'
    if len(common) == 4:
        page += '<section><h2>同一原图区域、同一最终写回掩码</h2><p>只比较衣服这一共同区域；没有把未处理的头部算作裁剪修复效果。宽灰条消失不等于所有划痕修复完成。</p><a href="common_region_comparison.jpg"><img style="height:auto" src="common_region_comparison.jpg"></a></section>'
    page += ''.join(sections)
    page += '<p>灰色遮蔽条件是模型正常输入约定。只有最终生成中残留灰条才是问题。单张图、单个种子的诊断不用于模型优劣排名；矩形对照改变了位置，裁剪对照同时改变上下文和有效分辨率。</p></html>'
    (review / "index.html").write_text(page, encoding="utf-8")
    write_json(OUT / "summary.json", dict(protocol_sha256=digest(OUT / "protocol.json"), jobs=rows))
    print(f"Report: {review / 'index.html'} ({len(rows)} completed conditions)", flush=True)


def verify():
    p = frozen()
    original = opened(p["input_path"])
    checks = []
    for job in JOBS:
        d = OUT / job
        inf, audit, trace = [read_json(d / filename) for filename in ["inference.json", "vae_audit.json", "tensor_trace.json"]]
        assert inf["protocol_sha256"] == digest(OUT / "protocol.json")
        assert digest(d / "final_latent.npy") == inf["latent_sha256"] == audit["latent_sha256"]
        assert inf["unet_class"] == "UNet2DConditionModel" and inf["unet_channels"] == 9 and not inf["lora"]
        assert inf["effective_steps"] == 22 == len(trace["steps"]) == len(trace["unet"])
        assert inf["actual_input_matches"] and inf["actual_mask_matches"]
        assert digest(d / "actual_masked_condition.png") == digest(d / "expected_masked_condition.png")
        def finite_tree(value):
            if isinstance(value, dict):
                if "nonfinite_count" in value:
                    assert value["nonfinite_count"] == 0
                for v in value.values(): finite_tree(v)
            elif isinstance(value, list):
                for v in value: finite_tree(v)
        finite_tree(trace)
        finite_tree(audit)
        for filename, sha in audit["images"].items():
            assert digest(d / filename) == sha
        im, gen, writeback, work, workmask, fit, box = inputs(p, job)
        m = Image.new("L", original.size)
        m.paste(writeback, box[:2])
        outside = np.asarray(m) == 0
        for precision in ["fp16", "fp32"]:
            result = opened(d / f"final_{precision}.png")
            assert result.size == original.size
            assert np.array_equal(np.asarray(original)[outside], np.asarray(result)[outside])
        checks.append(dict(job=job, files_intact=True, steps=22, all_tensors_finite=True,
            expected_condition_matches_actual=True, outside_writeback_identical=True))
    full_gen = Image.open(OUT / "capture/generation_mask_original.png").crop(p["crop_box"])
    full_writeback = Image.open(OUT / "capture/writeback_mask.png").crop(p["crop_box"])
    for job in ["crop512", "crop1024"]:
        assert np.array_equal(np.asarray(full_gen), np.asarray(Image.open(OUT / job / "generation_mask_original.png")))
        assert np.array_equal(np.asarray(full_writeback), np.asarray(Image.open(OUT / job / "writeback_mask.png")))
    import re
    page = (OUT / "review/index.html").read_text(encoding="utf-8")
    for link in re.findall(r'(?:src|href)="([^"]+)"', page):
        assert (OUT / "review" / link).is_file(), link
    write_json(OUT / "verification.json", dict(status="passed", protocol_sha256=digest(OUT / "protocol.json"),
        jobs=checks, common_crop_generation_and_writeback_masks_identical=True,
        review_links_exist=True, total_output_bytes=sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()),
        new_diffusion_calls=4, training_calls=0, new_model_or_dataset_downloads=0))
    print("Verified four runs, finite tensors, unchanged masks, output hashes, outside-mask preservation and viewer links", flush=True)


def serve():
    from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
    from functools import partial
    ThreadingHTTPServer(("127.0.0.1", 8876), partial(SimpleHTTPRequestHandler, directory=str(OUT / "review"))).serve_forever()


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "infer", "vae", "report", "verify", "serve"])
    parser.add_argument("--job", choices=list(JOBS), default="capture")
    args = parser.parse_args()
    if args.action == "prepare": prepare()
    elif args.action == "infer": infer(args.job)
    elif args.action == "vae": vae(args.job)
    elif args.action == "report": report()
    elif args.action == "verify": verify()
    else: serve()


if __name__ == "__main__":
    main()
