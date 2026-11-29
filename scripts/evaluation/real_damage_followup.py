"""Small, source-verified development diagnostic after the invalid 30-photo batch.

No new training, no downloads, no clean-reference or human-preference claims.
The pilot isolates resolution, step budget, noise strength and mask context.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from real_photo_diagnostic import BASE, LORA, ROOT, digest, opened, read_json, write_json

OLD = ROOT / "artifacts/evaluations/real_photo_mask_diagnostic_20260910"
OUT = ROOT / "artifacts/evaluations/real_damage_visible_followup_20260910"
IDS = ["000192", "001115", "000197", "000759", "000803"]
CONFIGS = {
    "resolution": dict(target_size=512, steps=10, strength=0.4, context_radius=0),
    "steps": dict(target_size=512, steps=30, strength=0.4, context_radius=0),
    "strength": dict(target_size=512, steps=30, strength=0.75, context_radius=0),
    "context": dict(target_size=512, steps=30, strength=0.75, context_radius=4),
}
LABELS = {"input": "Original", "legacy": "Old: 256 / 10 / 0.4", "telea": "Classical: Telea",
          "resolution": "512 / 10 / 0.4", "steps": "512 / 30 / 0.4",
          "strength": "512 / 30 / 0.75", "context": "512 / 30 / 0.75 + context",
          "lora": "Same settings + LoRA", "mask": "Assistant mask"}
LABELS_CN = {"input": "破损原图", "legacy": "上一轮：256 像素 / 10 步 / 0.4",
             "telea": "传统补洞参照（Telea）", "resolution": "仅提高工作分辨率",
             "steps": "再增加去噪步骤", "strength": "再提高修复强度",
             "context": "扩大生成上下文 · 基础模型", "lora": "同样设置 · 加入 LoRA"}


def protocol():
    value = read_json(OUT / "protocol.json")
    if digest(OUT / "protocol.json") != (OUT / "protocol.sha256").read_text():
        raise ValueError("Frozen follow-up protocol changed")
    if digest(ROOT / "src/photo_revival/two_stage_restoration.py") != value["pipeline_sha256"]:
        raise ValueError("Core pipeline changed")
    if digest(LORA / "adapter_model.safetensors") != value["lora_sha256"]:
        raise ValueError("LoRA changed")
    return value


def prepare():
    if (OUT / "protocol.json").exists():
        raise FileExistsError("Follow-up is already frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    old = read_json(OLD / "protocol.json")
    if digest(OLD / "protocol.json") != (OLD / "protocol.sha256").read_text():
        raise ValueError("Original protocol changed")
    audit = read_json(OLD / "selection_reassessment/audit.json")
    allowed = {r["sample_id"]: r for r in audit["items"] if r["decision"] == "visible_local_damage_candidate"}
    by_id = {r["sample_id"]: r for r in old["samples"]}
    legacy = {r["sample_id"]: r for r in read_json(OLD / "records_C.json")}
    samples = []
    for short_id in IDS:
        sid = "damaged_obvious_" + short_id
        sample = dict(by_id[sid])
        sample["eligibility_reason"] = allowed[sid]["reason"]
        if digest(sample["input_path"]) != sample["input_sha256"]:
            raise ValueError("Input changed")
        if digest(sample["assistant_mask_path"]) != sample["assistant_mask_sha256"]:
            raise ValueError("Assistant mask changed")
        record = legacy[sid]
        if digest(record["prediction_path"]) != record["prediction_sha256"]:
            raise ValueError("Legacy output changed")
        sample["legacy_prediction_path"] = record["prediction_path"]
        sample["legacy_prediction_sha256"] = record["prediction_sha256"]
        sample["pilot"] = short_id in IDS[:2]
        samples.append(sample)
    value = dict(created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), stage="development_after_selection_reassessment",
                 original_protocol_sha256=digest(OLD / "protocol.json"), selection_audit_sha256=digest(OLD / "selection_reassessment/audit.json"),
                 pipeline_sha256=old["pipeline_sha256"], lora_sha256=old["lora_sha256"], base_model_index_sha256=digest(BASE / "model_index.json"),
                 seed=42, guidance=7.5, configs=CONFIGS, samples=samples, pilot_sample_ids=[s["sample_id"] for s in samples if s["pilot"]],
                 final_composite="Original assistant mask for every setting; context expands ONLY the generation area by four working pixels per side.",
                 telea="OpenCV INPAINT_TELEA, original resolution, radius 3 pixels, original assistant mask.",
                 full_reference_available=False, annotation_origin="assistant_visual_not_human_ground_truth", human_ratings_received=0,
                 limitations=["Five post-hoc development photos; not an independent test set or a repaired 30-photo benchmark.",
                              "Only selected local defects are masked, not all visible damage.",
                              "The two pilot photos select a setting; the other three are extension examples, previously seen in the failed batch.",
                              "Extreme corrosion photo 000784 is excluded from local repair and remains a separate boundary case.",
                              "Input difference and mask visibility diagnose operation, not restoration quality.",
                              "Noise-strength comparison changes both starting noise and effective step count; it does not isolate these two mechanisms."])
    write_json(OUT / "protocol.json", value)
    (OUT / "protocol.sha256").write_text(digest(OUT / "protocol.json"), encoding="ascii")
    print("Frozen: five verified local-damage development photos, two pilot anchors", flush=True)


def generation_mask(original_mask, cfg):
    radius = math.ceil(cfg["context_radius"] * max(original_mask.size) / cfg["target_size"])
    return original_mask.filter(ImageFilter.MaxFilter(2 * radius + 1)) if radius else original_mask.copy()


def mask_diagnostic(mask, image, size, writeback_mask=None):
    import cv2
    import torch
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    work, fit = Pipeline._prepare_working_image(image, size)
    mask = Pipeline._mask_to_working(mask, fit, work.size)
    binary = np.asarray(mask) >= 128
    tensor = torch.from_numpy(binary.astype(np.float32))[None, None]
    latent = torch.nn.functional.interpolate(tensor, size=(work.height // 8, work.width // 8), mode="nearest")
    reconstructed = torch.nn.functional.interpolate(latent, size=(work.height, work.width), mode="nearest")[0, 0].numpy() > 0
    small = latent[0, 0].numpy().astype(np.uint8)
    fixed_support = np.asarray(Pipeline._mask_to_working(writeback_mask, fit, work.size)) >= 128 if writeback_mask is not None else binary
    return {"working_size": list(work.size), "latent_size": list(small.shape[::-1]),
            "working_mask_pixels": int(binary.sum()), "latent_mask_pixels": int(small.sum()),
            "latent_mask_components": int(cv2.connectedComponents(small)[0] - 1),
            "working_mask_fraction_covered_by_latent_cells": float(reconstructed[binary].mean()) if binary.any() else None,
            "fixed_writeback_mask_fraction_covered_by_generation_latent_cells": float(reconstructed[fixed_support].mean()) if fixed_support.any() else None,
            "not_a_quality_metric": True}, mask, Image.fromarray(small * 255)


def existing_records():
    path = OUT / "records.json"
    records = read_json(path) if path.exists() else []
    frozen_hash = digest(OUT / "protocol.json")
    for record in records:
        if record["protocol_sha256"] != frozen_hash or digest(record["prediction_path"]) != record["prediction_sha256"]:
            raise ValueError("Stored result failed integrity check")
    return records


def run(model, config, sample_set):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import cv2
    import psutil
    import torch
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    value = protocol()
    if config != "telea" and config not in value["configs"]:
        raise ValueError("Configuration is not frozen")
    if model == "lora":
        decision = read_json(OUT / "pilot_decision.json")
        if decision["selected_config"] != config or decision["protocol_sha256"] != digest(OUT / "protocol.json"):
            raise ValueError("LoRA comparison must match the documented pilot decision")
    records = existing_records()
    done = {(r["sample_id"], r["model"], r["config"]) for r in records}
    samples = [s for s in value["samples"] if sample_set == "all" or s["pilot"]]
    samples = [s for s in samples if (s["sample_id"], model, config) not in done]
    if not samples:
        print("Already complete", flush=True)
        return
    if shutil.disk_usage(OUT).free < 5 * 2**30:
        raise RuntimeError("Less than 5 GiB disk headroom")
    pipeline = None
    if config != "telea":
        if psutil.virtual_memory().available < 11 * 2**30:
            raise RuntimeError("Less than 11 GiB available RAM; do not load another model")
        if digest(BASE / "model_index.json") != value["base_model_index_sha256"]:
            raise ValueError("Base model index changed")
        pipeline = Pipeline(str(BASE), str(LORA) if model == "lora" else None, device="cuda")
        pipeline.load_sdxl()
        pipeline.sdxl_pipe.set_progress_bar_config(disable=True)
    try:
        for s in samples:
            if digest(s["input_path"]) != s["input_sha256"] or digest(s["assistant_mask_path"]) != s["assistant_mask_sha256"]:
                raise ValueError("Frozen input/mask changed")
            start = time.monotonic()
            im = opened(s["input_path"])
            with Image.open(s["assistant_mask_path"]) as m:
                output_mask = m.convert("L")
            directory = OUT / "predictions" / model / config
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{s['sample_id']}.png"
            extra = {}
            if config == "telea":
                result = Image.fromarray(cv2.inpaint(np.asarray(im), np.asarray(output_mask), 3, cv2.INPAINT_TELEA))
                steps, allocated, reserved = 0, 0, 0
                gen_mask = output_mask
            else:
                cfg = value["configs"][config]
                gen_mask = generation_mask(output_mask, cfg)
                diagnostic, working_mask, latent_mask = mask_diagnostic(gen_mask, im, cfg["target_size"], output_mask)
                diagnostic_dir = OUT / "mask_diagnostics" / config
                diagnostic_dir.mkdir(parents=True, exist_ok=True)
                working_mask.save(diagnostic_dir / f"{s['sample_id']}_working.png")
                latent_mask.save(diagnostic_dir / f"{s['sample_id']}_latent.png")
                torch.cuda.reset_peak_memory_stats()
                raw_call = pipeline._run_sdxl
                def trace_raw(*args, **kwargs):
                    raw = raw_call(*args, **kwargs)
                    raw.save(directory / f"{s['sample_id']}_raw_working.png")
                    return raw
                pipeline._run_sdxl = trace_raw
                try:
                    generated = pipeline.run(im, mode="restore", use_swinir=False,
                        stage1_strength=cfg["strength"], stage2_strength=0, seed=value["seed"],
                        guidance_scale=value["guidance"], num_inference_steps=cfg["steps"],
                        target_size=cfg["target_size"], blend_factor=1, external_mask=gen_mask)["final"]
                finally:
                    pipeline._run_sdxl = raw_call
                # Expanded context is only used for generation, never permission
                # to change more original pixels in the final output.
                result = Image.composite(generated, im, output_mask)
                steps = int(pipeline.sdxl_pipe.num_timesteps)
                allocated = torch.cuda.max_memory_allocated()
                reserved = torch.cuda.max_memory_reserved()
                extra = {"mask_diagnostic": diagnostic, "generation_context_radius_working_px": cfg["context_radius"]}
            if result.size != im.size:
                raise ValueError("Output size changed")
            difference = np.abs(np.asarray(result, dtype=np.int16) - np.asarray(im, dtype=np.int16))
            support = np.asarray(output_mask) > 0
            outside_max = int(difference[~support].max())
            if outside_max:
                raise ValueError("Pixels outside fixed output mask changed")
            result.save(path)
            record = dict(sample_id=s["sample_id"], model=model, config=config,
                prediction_path=str(path), prediction_sha256=digest(path), input_sha256=s["input_sha256"],
                output_mask_sha256=s["assistant_mask_sha256"], generation_mask_pixel_sha256=hashlib.sha256(gen_mask.tobytes()).hexdigest(),
                protocol_sha256=digest(OUT / "protocol.json"), seed=value["seed"], effective_denoising_steps=steps,
                elapsed_seconds=time.monotonic() - start, peak_cuda_allocated_GiB=allocated / 2**30,
                peak_cuda_reserved_GiB=reserved / 2**30, available_ram_GiB=psutil.virtual_memory().available / 2**30,
                outside_mask_max_change=outside_max, psnr=None, ssim=None, human_preference=None, **extra)
            if (OUT / "pilot_decision.json").exists():
                record["pilot_decision_sha256"] = digest(OUT / "pilot_decision.json")
            records.append(record)
            write_json(OUT / "records.json", records)
            print(f"{model}/{config} {s['sample_id']} steps={steps} {record['elapsed_seconds']:.1f}s peak={allocated/2**30:.2f}GiB", flush=True)
            del im, result, difference
    finally:
        if pipeline:
            pipeline.cleanup()


def queue(stage):
    import subprocess
    protocol()
    if stage == "pilot":
        jobs = [("base", "telea", "all")] + [("base", config, "pilot") for config in CONFIGS]
    else:
        decision = read_json(OUT / "pilot_decision.json")
        config = decision["selected_config"]
        jobs = [("base", config, "all"), ("lora", config, "all")]
    with (OUT / "inference.log").open("a", encoding="utf-8") as log:
        for model, config, sample_set in jobs:
            child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "run", "--model", model,
                "--config", config, "--sample-set", sample_set], cwd=ROOT, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1"))
            try:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
            except BaseException:
                child.terminate()
                child.wait()
                raise
            if child.wait():
                raise RuntimeError(f"{model}/{config} failed; completed outputs retained")


def report():
    value = protocol()
    records = existing_records()
    mask_audit = []
    for sample in value["samples"]:
        original = opened(sample["input_path"])
        with Image.open(sample["assistant_mask_path"]) as m:
            mask = m.convert("L")
        for name, cfg in {"legacy_256": dict(target_size=256, context_radius=0), **value["configs"]}.items():
            diagnostic, _, _ = mask_diagnostic(generation_mask(mask, cfg), original, cfg["target_size"], mask)
            mask_audit.append(dict(sample_id=sample["sample_id"], config=name, **diagnostic))
    write_json(OUT / "mask_sampling_audit.json", mask_audit)
    lookup = {(r["sample_id"], r["model"], r["config"]): r for r in records}
    destination = OUT / "review"
    images = destination / "images"
    images.mkdir(parents=True, exist_ok=True)
    cards = []
    crop_regions = {"000192": (0.22, 0.32, 0.76, 0.64), "001115": (0.63, 0.47, 1.0, 0.65),
                    "000197": (0.04, 0.52, 0.98, 0.88), "000759": (0.14, 0.44, 0.87, 0.85),
                    "000803": (0.12, 0.28, 0.78, 0.72)}
    decision = read_json(OUT / "pilot_decision.json") if (OUT / "pilot_decision.json").exists() else None
    checks = []
    for sample in value["samples"]:
        sid = sample["sample_id"]
        entries = [("input", sample["input_path"]), ("legacy", sample["legacy_prediction_path"])]
        for config in ("telea", *CONFIGS):
            record = lookup.get((sid, "base", config))
            if record:
                entries.append((config, record["prediction_path"]))
        if decision and (sid, "lora", decision["selected_config"]) in lookup:
            lora = lookup[sid, "lora", decision["selected_config"]]
            base = lookup[sid, "base", decision["selected_config"]]
            for key in ("input_sha256", "output_mask_sha256", "generation_mask_pixel_sha256", "seed", "effective_denoising_steps"):
                if base[key] != lora[key]:
                    raise ValueError(f"Unmatched model comparison {sid}: {key}")
            checks.append({"sample_id": sid, "matched": True})
            entries.append(("lora", lora["prediction_path"]))
            final_entries = [("input", sample["input_path"]), ("telea", lookup[sid, "base", "telea"]["prediction_path"]),
                             (decision["selected_config"], base["prediction_path"]), ("lora", lora["prediction_path"])]
            for detail in (False, True):
                panels = []
                for label, path in final_entries:
                    im = opened(path)
                    if detail:
                        region = crop_regions[sid.rsplit("_", 1)[1]]
                        box = tuple(round(v * (im.width if n % 2 == 0 else im.height)) for n, v in enumerate(region))
                        im = im.crop(box)
                    panels.append((label, ImageOps.contain(im, (345, 420), Image.Resampling.LANCZOS)))
                canvas = Image.new("RGB", (4 * 355, max(im.height for _, im in panels) + 38), "#eeeeee")
                for n, (label, im) in enumerate(panels):
                    ImageDraw.Draw(canvas).text((n * 355 + 6, 7), LABELS[label], fill="black")
                    canvas.paste(im, (n * 355 + (355 - im.width) // 2, 29))
                suffix = "detail" if detail else "full"
                canvas.save(destination / f"selected_{sid}_{suffix}.jpg", quality=96)
        options = []
        extra_options = []
        for label, path in entries:
            filename = f"{sid}_{label}.jpg"
            ImageOps.contain(opened(path), (1100, 1100), Image.Resampling.LANCZOS).save(images / filename, quality=95)
            card = f'<figure><figcaption>{html.escape(LABELS_CN[label])}</figcaption><a href="images/{filename}" target="_blank"><img loading="lazy" src="images/{filename}"></a></figure>'
            if decision and label not in {"input", "telea", "lora", decision["selected_config"]}:
                extra_options.append(card)
            else:
                options.append(card)
        extra_html = '<details><summary>展开旧设置与参数排查结果</summary><div class="grid">' + ''.join(extra_options) + '</div></details>' if extra_options else ''
        cards.append(f'<section><h2>{sid}</h2><p>{html.escape(sample["eligibility_reason"])}</p><div class="grid">' + ''.join(options) + '</div>' + extra_html + '</section>')
        short = sid.rsplit("_", 1)[1]
        if short in crop_regions:
            region = crop_regions[short]
            crops = []
            for label, path in entries:
                im = opened(path)
                box = tuple(round(v * (im.width if n % 2 == 0 else im.height)) for n, v in enumerate(region))
                cropped = ImageOps.contain(im.crop(box), (345, 270), Image.Resampling.LANCZOS)
                crops.append((label, cropped))
            h = max(im.height for _, im in crops) + 38
            canvas = Image.new("RGB", (4 * 355, math.ceil(len(crops) / 4) * h), "#eeeeee")
            for n, (label, im) in enumerate(crops):
                x, y = n % 4 * 355, n // 4 * h
                ImageDraw.Draw(canvas).text((x + 6, y + 7), LABELS[label], fill="black")
                canvas.paste(im, (x + (355 - im.width) // 2, y + 29))
            canvas.save(destination / f"{sid}_detail.jpg", quality=96)
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>明确破损：推理设置诊断</title><style>body{max-width:1500px;padding:22px;margin:auto;background:#f4f1eb;color:#282828;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}.note{background:#fff0d6;padding:18px;border-left:5px solid #a9601c}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:12px}figure{background:white;margin:0;padding:12px;border-radius:8px}img{width:100%;height:340px;object-fit:contain}figcaption{font-weight:600}section{margin:28px 0}</style><h1>明确破损照片 · 小样本推理诊断</h1><div class="note">这是重新核对后的 5 张开发照片，不是独立测试集。掩码为助手局部标注，不覆盖全部损伤，也不是人工金标准。首先在两张固定照片上排查设置，然后记录选择理由再比较 LoRA。所有原尺寸 PNG 保留；这里为统一显示预览，点击可放大。没有干净参考或真人盲评，不报告修复胜率。</div><p>参数依次为：工作边长 / 计划步数 / 强度；context 只扩大生成上下文，最终写回仍限制在同一个原始掩码内。Telea 为传统邻域补洞参照。实际去噪步数见逐张记录。</p>''' + ''.join(cards) + '</html>'
    (destination / "index.html").write_text(page, encoding="utf-8")
    write_json(OUT / "summary.json", dict(successful_new_outputs=len(records), matched_base_lora_pairs=checks,
        new_diffusion_calls=sum(r["config"] != "telea" for r in records), human_ratings_received=0,
        annotation_origin=value["annotation_origin"], full_reference_available=False,
        peak_cuda_allocated_GiB=max((r["peak_cuda_allocated_GiB"] for r in records), default=0)))
    print(f"Report ready: {len(records)} outputs, {len(checks)} matched base/LoRA pairs", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "pilot", "extend", "report", "serve"])
    parser.add_argument("--model", choices=["base", "lora"], default="base")
    parser.add_argument("--config", choices=["telea", *CONFIGS])
    parser.add_argument("--sample-set", choices=["pilot", "all"], default="pilot")
    args = parser.parse_args()
    if args.action == "prepare": prepare()
    elif args.action == "run":
        if not args.config: parser.error("--config is required")
        run(args.model, args.config, args.sample_set)
    elif args.action in {"pilot", "extend"}: queue(args.action)
    elif args.action == "report": report()
    else:
        import functools
        from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
        if not (OUT / "review/index.html").exists(): raise FileNotFoundError("Generate the report first")
        print("Read-only review at http://127.0.0.1:8875/index.html", flush=True)
        with ThreadingHTTPServer(("127.0.0.1", 8875), functools.partial(SimpleHTTPRequestHandler, directory=str(OUT / "review"))) as server:
            server.serve_forever()


if __name__ == "__main__":
    main()
