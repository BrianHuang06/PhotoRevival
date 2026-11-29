"""Fixed four-photo/two-seed replication of local high-resolution inpainting."""
from __future__ import annotations
import argparse
import gc
import hashlib
import html
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from real_photo_diagnostic import BASE, ROOT, digest, opened, read_json, write_json
from real_damage_followup import OUT as PREVIOUS, generation_mask

OUT = ROOT / "artifacts/evaluations/local1024_damage_replication_20260911"
TRACE = ROOT / "artifacts/evaluations/baseline_whitebar_trace_20260910"
SELECTION = {
    "000192": ([0.38, 0.26, 1.0, 0.71], "合照：穿过躯干的长弧形裂缝"),
    "001115": ([0.59, 0.40, 0.995, 0.71], "屋顶：明显的白色剥落线"),
    "000759": ([0.49, 0.35, 0.94, 0.83], "人像：右肩及背景的密集划伤"),
    "000803": ([0.08, 0.54, 0.90, 0.90], "重损人像：下部衣服及背景的磨损"),
}
CONFIGS = {"full512": dict(crop=False, size=512), "crop512": dict(crop=True, size=512), "crop1024": dict(crop=True, size=1024)}
LABELS = {"full512": "全图 512", "crop512": "局部 512", "crop1024": "局部 1024"}


def protocol():
    p = read_json(OUT / "protocol.json")
    assert digest(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text()
    for path, sha in p["file_hashes"].items():
        assert digest(path) == sha, f"Frozen file changed: {path}"
    return p


def masks_and_input(s, cfg):
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    original = opened(s["input_path"])
    with Image.open(s["assistant_mask_path"]) as m:
        mask = m.convert("L")
    # Dilation always has the same original-coordinate support across settings.
    gen = generation_mask(mask, dict(context_radius=4, target_size=512))
    box = s["crop_box"] if cfg["crop"] else [0, 0, *original.size]
    source, writeback, generation = [im.crop(box) for im in [original, mask, gen]]
    working, fitted = Pipeline._prepare_working_image(source, cfg["size"])
    workmask = Pipeline._mask_to_working(generation, fitted, working.size)
    return original, source, writeback, generation, working, workmask, fitted, box


def prepare():
    if (OUT / "protocol.json").exists():
        raise FileExistsError("Replication protocol already exists")
    OUT.mkdir(parents=True, exist_ok=True)
    previous = read_json(PREVIOUS / "protocol.json")
    samples, hashes = [], {}
    for short, (normalized_box, title) in SELECTION.items():
        s = dict(next(x for x in previous["samples"] if x["sample_id"] == "damaged_obvious_" + short))
        im = opened(s["input_path"])
        s.update(title=title, crop_box=[round(v * (im.width if i % 2 == 0 else im.height)) for i, v in enumerate(normalized_box)],
                 crop_selection_origin="assistant_source_visual_before_replication_inference", original_size=list(im.size))
        for path, sha in [(s["input_path"], s["input_sha256"]), (s["assistant_mask_path"], s["assistant_mask_sha256"])]:
            assert digest(path) == sha
            hashes[path] = sha
        samples.append(s)
    for path in [ROOT / "src/photo_revival/two_stage_restoration.py", PREVIOUS / "protocol.json", TRACE / "protocol.json",
                 BASE / "model_index.json", BASE / "unet/config.json", BASE / "vae/config.json", BASE / "scheduler/scheduler_config.json"]:
        hashes[str(path)] = digest(path)
    p = dict(created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), samples=samples, configs=CONFIGS, seeds=[42, 123],
        steps=30, strength=0.75, guidance=7.5, prompt="restored old photo, repaired, clean, no scratches", lora=False,
        planned_diffusion_calls=24, file_hashes=hashes, full_reference_available=False, human_ratings_received=0,
        annotation_origin="assistant_visual_not_human_ground_truth", selection="All other four source-verified local-damage development photos; excludes exploratory anchor 000197.",
        generation_mask="Previous context dilation: four full-image 512 working pixels, fixed in original coordinates before any crop.",
        output_mask="Unexpanded original assistant mask, clipped to crop only for local settings.",
        comparison="Judge the same predeclared crop in every setting; outside this crop full512 performs additional work which is not credited in ROI comparison.",
        stop_rule="Complete all 24 predefined cells. No post-result seed, crop, prompt or mask selection; a failure remains in the results. Do not retry OOM automatically.",
        limits=dict(allocator_fraction=0.9, start_ram_GiB=11, stop_available_ram_GiB=6, free_disk_GiB=5),
        limitations=["Four previously seen development photos, not an independent test set.", "Two seeds are a stability probe, not a confidence interval.",
            "Crop changes context, dimensions and random noise shape; crop512 vs crop1024 preserves original crop and masks but changes resolution and noise shape.",
            "Assistant masks cover selected damage only. Remaining unmasked damage is visible and is not automatically model failure.",
            "No clean target exists; input difference and mask preservation are operation checks, not PSNR/SSIM or restoration scores."])
    write_json(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(digest(OUT / "protocol.json"), encoding="ascii")
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    audits = []
    sheet = Image.new("RGB", (1200, 1600), "#f5f5f5")
    for n, s in enumerate(samples):
        d = OUT / "inputs" / s["sample_id"]
        d.mkdir(parents=True)
        original = opened(s["input_path"])
        original.crop(s["crop_box"]).save(d / "source_roi.png")
        crop = original.crop(s["crop_box"])
        with Image.open(s["assistant_mask_path"]) as m:
            mark = m.convert("L").crop(s["crop_box"])
        mark.save(d / "writeback_roi.png")
        overlay = Image.composite(Image.blend(crop, Image.new("RGB", crop.size, "#ef4255"), 0.65), crop, mark)
        overlay.save(d / "mask_overlay_roi.png")
        source_marked = original.copy()
        ImageDraw.Draw(source_marked).rectangle(s["crop_box"], outline="#f74251", width=max(3, round(original.width / 300)))
        for col, (im, caption) in enumerate([(source_marked, s["title"]), (overlay, "预先固定的局部 / 红色为助手掩码")]):
            thumb = ImageOps.contain(im, (570, 345))
            sheet.paste(thumb, (col * 600 + (600 - thumb.width) // 2, n * 400 + 45 + (345 - thumb.height) // 2))
            ImageDraw.Draw(sheet).text((col * 600 + 15, n * 400 + 10), caption, font=font, fill="#1d293b")
        for name, cfg in CONFIGS.items():
            original, source, writeback, generation, work, workmask, fit, box = masks_and_input(s, cfg)
            work.save(d / f"{name}_input.png")
            workmask.save(d / f"{name}_generation_mask.png")
            assert workmask.getbbox() and writeback.getbbox()
            audits.append(dict(sample_id=s["sample_id"], config=name, crop_box=box, working_size=list(work.size), fitted_size=list(fit),
                generation_original_pixel_sha256=hashlib.sha256(generation.tobytes()).hexdigest(),
                writeback_pixel_sha256=hashlib.sha256(writeback.tobytes()).hexdigest(),
                generation_working_pixels=int((np.asarray(workmask) > 0).sum()), writeback_original_pixels=int((np.asarray(writeback) > 0).sum())))
    sheet.save(OUT / "selection_before_inference.jpg", quality=95)
    write_json(OUT / "input_audit.json", audits)
    print("Frozen four damaged photos, three settings, two seeds: 24 planned calls", flush=True)


def records():
    result = read_json(OUT / "records.json") if (OUT / "records.json").exists() else []
    ph = digest(OUT / "protocol.json")
    for r in result:
        assert r["protocol_sha256"] == ph
        if r["status"] == "ok":
            for key in ["raw", "final", "roi"]:
                assert digest(r[f"{key}_path"]) == r[f"{key}_sha256"]
    return result


def run():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import threading
    import psutil
    import torch
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    p = protocol()
    results = records()
    planned_calls = p.get("planned_diffusion_calls", len(p["samples"]) * len(p["seeds"]) * len(p["configs"]))
    done = {(r["sample_id"], r["config"], r["seed"]) for r in results}
    pending = [(s, cfg, seed) for s in p["samples"] for seed in p["seeds"] for cfg in p["configs"] if (s["sample_id"], cfg, seed) not in done]
    if not pending:
        print("All predefined cells already recorded; no rerun", flush=True)
        return
    if psutil.virtual_memory().available < 11 * 2**30 or shutil.disk_usage(OUT).free < 5 * 2**30:
        raise RuntimeError("Insufficient RAM or disk headroom before model load")
    torch.cuda.set_per_process_memory_fraction(0.9, 0)
    torch.cuda.reset_peak_memory_stats()
    stop = threading.Event()
    resource = dict(min_available_ram_GiB=psutil.virtual_memory().available / 2**30, max_process_rss_GiB=0.0)
    process = psutil.Process()
    def sample_resources():
        while not stop.is_set():
            resource["min_available_ram_GiB"] = min(resource["min_available_ram_GiB"], psutil.virtual_memory().available / 2**30)
            resource["max_process_rss_GiB"] = max(resource["max_process_rss_GiB"], process.memory_info().rss / 2**30)
            stop.wait(0.5)
    monitor = threading.Thread(target=sample_resources, daemon=True)
    monitor.start()
    pipeline = Pipeline(str(BASE), None, device="cuda")
    try:
        pipeline.load_sdxl()
        pipe = pipeline.sdxl_pipe
        pipe.set_progress_bar_config(disable=True)
        assert type(pipe.unet).__name__ == "UNet2DConditionModel" and pipe.unet.config.in_channels == 9
        for s, name, seed in pending:
            if psutil.virtual_memory().available < 6 * 2**30 or shutil.disk_usage(OUT).free < 5 * 2**30:
                raise RuntimeError("Stopped for RAM or disk headroom")
            d = OUT / "predictions" / s["sample_id"] / f"{name}_seed{seed}"
            d.mkdir(parents=True, exist_ok=True)
            if any(d.iterdir()):
                raise FileExistsError(f"Unrecorded output exists; inspect before retry: {d}")
            started = time.monotonic()
            record = dict(sample_id=s["sample_id"], config=name, seed=seed, lora=False, status="running",
                protocol_sha256=digest(OUT / "protocol.json"), script_sha256=digest(__file__),
                input_sha256=s["input_sha256"], original_mask_sha256=s["assistant_mask_sha256"])
            try:
                original, source, writeback, generation, work, workmask, fit, box = masks_and_input(s, p["configs"][name])
                torch.cuda.reset_peak_memory_stats()
                step_rows, decode_rows = [], []
                def callback(_pipe, index, timestep, values):
                    finite = bool(torch.isfinite(values["latents"]).all())
                    step_rows.append(dict(index=index, timestep=float(timestep), finite=finite))
                    if not finite:
                        raise FloatingPointError("Nonfinite denoising latent")
                    return {}
                def decoder_hook(_module, _args, output):
                    finite = bool(torch.isfinite(output).all())
                    decode_rows.append(dict(shape=list(output.shape), finite=finite))
                    if not finite:
                        raise FloatingPointError("Nonfinite VAE decode")
                hook = pipe.vae.decoder.register_forward_hook(decoder_hook)
                try:
                    raw = pipe(image=work, mask_image=workmask, prompt=p["prompt"], strength=p["strength"],
                        guidance_scale=p["guidance"], num_inference_steps=p["steps"], generator=torch.Generator("cuda").manual_seed(seed),
                        width=work.width, height=work.height, callback_on_step_end=callback).images[0].convert("RGB")
                finally:
                    hook.remove()
                    pipe.maybe_free_model_hooks()
                    torch.cuda.empty_cache()
                assert len(step_rows) == 22 == pipe.num_timesteps and decode_rows
                assert raw.size == work.size
                projected = raw.crop((0, 0, *fit)).resize(source.size, Image.Resampling.LANCZOS)
                repaired = Image.composite(projected, source, writeback)
                final = original.copy()
                final.paste(repaired, box[:2])
                full_mask = Image.new("L", original.size)
                full_mask.paste(writeback, box[:2])
                outside = np.asarray(full_mask) == 0
                assert np.array_equal(np.asarray(final)[outside], np.asarray(original)[outside])
                roi = final.crop(s["crop_box"])
                for key, im in [("raw", raw), ("final", final), ("roi", roi)]:
                    path = d / f"{key}.png"
                    im.save(path)
                    record[f"{key}_path"], record[f"{key}_sha256"] = str(path), digest(path)
                record.update(status="ok", working_size=list(work.size), fitted_size=list(fit), crop_box=box,
                    effective_steps=len(step_rows), finite_denoising_steps=step_rows, finite_decode_tiles=decode_rows,
                    outside_writeback_identical=True, elapsed_seconds=time.monotonic() - started,
                    peak_cuda_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                    peak_cuda_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
                    available_ram_GiB=psutil.virtual_memory().available / 2**30,
                    psnr=None, ssim=None, human_preference=None)
                del original, source, writeback, generation, work, workmask, raw, projected, repaired, final, full_mask, outside, roi
                gc.collect()
            except Exception as exc:
                record.update(status="failed", error_type=type(exc).__name__, error=str(exc), elapsed_seconds=time.monotonic() - started)
                results.append(record)
                write_json(OUT / "records.json", results)
                raise
            results.append(record)
            write_json(OUT / "records.json", results)
            print(f"{len(results)}/{planned_calls} {s['sample_id']} {name} seed={seed}: {record['elapsed_seconds']:.1f}s, {record['peak_cuda_allocated_GiB']:.2f}GiB", flush=True)
    finally:
        pipeline.cleanup()
        stop.set()
        monitor.join(timeout=2)
        resource["recorded_cells"] = len(results)
        write_json(OUT / "resources.json", resource)


def report():
    p = protocol()
    rows = records()
    by_key = {(r["sample_id"], r["config"], r["seed"]): r for r in rows}
    review = OUT / "review"
    assets = review / "images"
    assets.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    notes = read_json(OUT / "assistant_review.json") if (OUT / "assistant_review.json").exists() else {}
    def asset(path, name):
        destination = assets / name
        shutil.copy2(path, destination)
        return "images/" + name
    def cell(pic, caption, size=(600, 450)):
        frame = Image.new("RGB", size, "#f4f6f8")
        ImageDraw.Draw(frame).text((12, 10), caption, font=font, fill="#1f2937")
        thumb = ImageOps.contain(pic, (size[0] - 20, size[1] - 52))
        frame.paste(thumb, ((size[0] - thumb.width) // 2, 44 + (size[1] - 52 - thumb.height) // 2))
        return frame
    sections = []
    overview = {seed: Image.new("RGB", (1200, 1440), "white") for seed in p["seeds"]}
    for index, s in enumerate(p["samples"]):
        sid = s["sample_id"]
        original = opened(OUT / "inputs" / sid / "source_roi.png")
        original_url = asset(OUT / "inputs" / sid / "source_roi.png", sid + "_original_roi.png")
        mask_url = asset(OUT / "inputs" / sid / "mask_overlay_roi.png", sid + "_mask_roi.png")
        full_source_url = asset(s["input_path"], sid + "_full_source.png")
        blocks = []
        for seed in p["seeds"]:
            selected = [by_key.get((sid, cfg, seed)) for cfg in CONFIGS]
            if any(not r or r["status"] != "ok" for r in selected):
                blocks.append(f'<div class="seed-panel" data-seed="{seed}"><p>种子 {seed}：尚未完成或有失败，保留该项。</p></div>')
                continue
            pictures = [original] + [opened(r["roi_path"]) for r in selected]
            titles = ["破损原图"] + [LABELS[r["config"]] for r in selected]
            montage = Image.new("RGB", (1200, 900), "white")
            for n, (pic, title) in enumerate(zip(pictures, titles)):
                montage.paste(cell(pic, title), ((n % 2) * 600, (n // 2) * 450))
            montage_name = f"{sid}_seed{seed}_comparison.jpg"
            montage.save(review / montage_name, quality=96)
            for col, n in enumerate([0, 1, 3]):
                title = f"{sid[-6:]} · {titles[n]}"
                overview[seed].paste(cell(pictures[n], title, (400, 360)), (col * 400, index * 360))
            image_links = []
            for r in selected:
                cfg = r["config"]
                url = asset(r["roi_path"], f"{sid}_{cfg}_seed{seed}_roi.png")
                full = asset(r["final_path"], f"{sid}_{cfg}_seed{seed}_full.png")
                raw = asset(r["raw_path"], f"{sid}_{cfg}_seed{seed}_raw.png")
                image_links.append(f'<span>{LABELS[cfg]}：<a href="{url}">局部原尺寸</a> / <a href="{full}">全图结果</a> / <a href="{raw}">合成前输出</a></span>')
            observations = notes.get("photos", {}).get(sid, {}).get("seeds", {}).get(str(seed), {})
            lines = ''.join(f'<li><b>{LABELS[cfg]}</b>：{html.escape(text)}</li>' for cfg, text in observations.items())
            blocks.append(f'<div class="seed-panel" data-seed="{seed}"><p>固定种子 {seed} · 相同原图区域、相同最终写回掩码</p><a href="{montage_name}"><img class="comparison" src="{montage_name}" loading="lazy"></a><ul>{lines}</ul><div class="links">{"".join(image_links)}</div></div>')
        conclusion = notes.get("photos", {}).get(sid, {}).get("conclusion", "目视核对待完成。")
        sections.append(f'<section><h2>{s["title"]} · {sid[-6:]}</h2><p>{html.escape(conclusion)}</p><p><a href="{full_source_url}">破损原图</a> · <a href="{original_url}">比较区域</a> · <a href="{mask_url}">助手标注掩码</a></p>{"".join(blocks)}</section>')
    for seed, picture in overview.items():
        picture.save(review / f"overview_seed{seed}.jpg", quality=95)
    findings = (OUT / "findings.md").read_text(encoding="utf-8") if (OUT / "findings.md").exists() else "复验进行中，完整结论需同时核对全部照片和两个种子。"
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>破损照片 · 局部 1024 复验</title><style>body{font:16px/1.7 system-ui,sans-serif;color:#253247;background:#f3f5f8;max-width:1300px;margin:24px auto;padding:0 18px}h1,h2{line-height:1.4}section{background:white;border-radius:12px;padding:22px;margin:24px 0}.comparison{width:100%;height:auto}a{color:#2258b7}pre{white-space:pre-wrap;font:inherit}.toolbar{position:sticky;top:0;z-index:2;background:#eff3f9ee;padding:12px;border:1px solid #cad4e3;border-radius:10px}button{font:inherit;padding:8px 18px;margin-right:12px;border:1px solid #6a819c;border-radius:8px;background:white;cursor:pointer}button[aria-pressed=true]{background:#245bbd;color:white}.links{display:flex;flex-wrap:wrap;gap:8px 24px}.seed-panel[data-seed="123"]{display:none}li{margin:8px 0}</style>'
    page += '<h1>破损照片 · 局部 1024 复验</h1><p>4 张明确破损照片 × 3 组设置 × 2 个固定种子；基线模型，不加载 LoRA。</p>'
    page += f'<section><pre>{html.escape(findings)}</pre></section><div class="toolbar">查看固定种子：<button data-select="42" aria-pressed="true">42</button><button data-select="123" aria-pressed="false">123</button></div>'
    page += ''.join(sections)
    page += '<section><h2>如何理解结果</h2><p>标注来源是助手目视判断，不是人工真值。只评估预先选定区域内、原有掩码覆盖的损伤；没有掩码的位置保持原图。全图 512 处理了裁剪区外的其他掩码，但这些变化不计入局部对照。放大画面不等于增加原图真实细节。</p><p>分别观察：原有裂痕是否减弱、是否新增白条或异常图案、补全纹理是否自然。不存在干净参考图，不报告 PSNR/SSIM，也不把 8 次局部 1024 输出当作 8 张独立照片。</p></section>'
    page += '<script>document.querySelectorAll("button[data-select]").forEach(b=>b.addEventListener("click",()=>{let seed=b.dataset.select;document.querySelectorAll(".seed-panel").forEach(p=>p.style.display=p.dataset.seed===seed?"block":"none");document.querySelectorAll("button[data-select]").forEach(x=>x.setAttribute("aria-pressed",String(x.dataset.select===seed)));}));</script></html>'
    (review / "index.html").write_text(page, encoding="utf-8")
    print(f"Review updated: {len(rows)}/24 cells recorded", flush=True)


def verify():
    import re
    p = protocol()
    rows = records()
    expected = {(s["sample_id"], cfg, seed) for s in p["samples"] for cfg in p["configs"] for seed in p["seeds"]}
    actual = {(r["sample_id"], r["config"], r["seed"]) for r in rows}
    assert len(rows) == 24 and expected == actual
    samples = {s["sample_id"]: s for s in p["samples"]}
    for r in rows:
        assert r["status"] == "ok" and not r["lora"]
        assert r["effective_steps"] == 22 and all(t["finite"] for t in r["finite_denoising_steps"])
        assert r["finite_decode_tiles"] and all(t["finite"] for t in r["finite_decode_tiles"])
        s = samples[r["sample_id"]]
        original, source, writeback, generation, working, workmask, fitted, box = masks_and_input(s, p["configs"][r["config"]])
        result = opened(r["final_path"])
        mask = Image.new("L", original.size)
        mask.paste(writeback, box[:2])
        outside = np.asarray(mask) == 0
        assert result.size == original.size and np.array_equal(np.asarray(original)[outside], np.asarray(result)[outside])
        assert np.array_equal(np.asarray(result.crop(s["crop_box"])), np.asarray(opened(r["roi_path"])))
    audits = read_json(OUT / "input_audit.json")
    for s in p["samples"]:
        a = [x for x in audits if x["sample_id"] == s["sample_id"] and x["config"].startswith("crop")]
        for key in ["crop_box", "generation_original_pixel_sha256", "writeback_pixel_sha256"]:
            assert a[0][key] == a[1][key]
    page = (OUT / "review/index.html").read_text(encoding="utf-8")
    for link in re.findall(r'(?:src|href)="([^"]+)"', page):
        assert (OUT / "review" / link).is_file(), link
    notes = read_json(OUT / "assistant_review.json")
    assert notes["origin"] == "assistant_visual_nonblind" and not notes["human_ground_truth"]
    for s in p["samples"]:
        for seed in p["seeds"]:
            assert set(notes["photos"][s["sample_id"]]["seeds"][str(seed)]) == set(CONFIGS)
    write_json(OUT / "verification.json", dict(status="passed", completed_cells=24, distinct_photos=4, seeds=p["seeds"],
        all_predeclared_cells_present=True, all_files_intact=True, all_denoising_and_decode_tensors_finite=True,
        outside_writeback_pixels_unchanged=True, roi_exports_match_full_results=True,
        same_original_coordinate_masks_for_local_resolutions=True, all_review_links_exist=True,
        assistant_observations_present_for_every_cell=True, protocol_sha256=digest(OUT / "protocol.json"),
        peak_cuda_allocated_GiB=max(r["peak_cuda_allocated_GiB"] for r in rows),
        peak_cuda_reserved_GiB=max(r["peak_cuda_reserved_GiB"] for r in rows),
        resources=read_json(OUT / "resources.json"),
        output_bytes=sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()),
        downloads=0, training_calls=0, human_ratings=0))
    print("Verified all 24 fixed cells, output hashes, finite tensors, masks, unchanged outside pixels and review records", flush=True)


def serve():
    from functools import partial
    from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
    ThreadingHTTPServer(("127.0.0.1", 8877), partial(SimpleHTTPRequestHandler, directory=str(OUT / "review"))).serve_forever()


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "report", "verify", "serve"])
    args = parser.parse_args()
    if args.action == "prepare": prepare()
    elif args.action == "run": run()
    elif args.action == "report": report()
    elif args.action == "verify": verify()
    else: serve()


if __name__ == "__main__":
    main()
