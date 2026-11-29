"""Add full-image 1024 to the frozen four-source, two-seed local experiment."""
from __future__ import annotations
import argparse
import hashlib
import html
import os
from pathlib import Path
import re
import shutil
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import verify_local1024_damage as engine
from real_photo_diagnostic import ROOT, digest, opened, read_json, write_json

PREVIOUS = engine.OUT
OUT = ROOT / "artifacts/evaluations/full_vs_local1024_20260911"
LABELS = {"full512": "全图 512", "full1024": "全图 1024", "crop1024": "局部 1024"}


def protocol():
    p = read_json(OUT / "protocol.json")
    assert digest(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text()
    for path, sha in p["file_hashes"].items():
        assert digest(path) == sha, path
    return p


def all_records():
    p = protocol()
    reused = p["reused_records"]
    added = read_json(OUT / "records.json") if (OUT / "records.json").exists() else []
    for r in reused + added:
        expected = p["previous_protocol_sha256"] if r["config"] != "full1024" else digest(OUT / "protocol.json")
        assert r["protocol_sha256"] == expected
        if r["status"] == "ok":
            for k in ["raw", "final", "roi"]:
                assert digest(r[k + "_path"]) == r[k + "_sha256"]
    return reused + added


def prepare():
    if (OUT / "protocol.json").exists():
        raise FileExistsError("Comparison already frozen")
    old = engine.protocol()
    previous = engine.records()
    assert read_json(PREVIOUS / "verification.json")["status"] == "passed"
    reused = [r for r in previous if r["config"] in ["full512", "crop1024"]]
    assert len(reused) == 16 and all(r["status"] == "ok" for r in reused)
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = dict(old["file_hashes"])
    for path in [PREVIOUS / "protocol.json", PREVIOUS / "records.json", PREVIOUS / "verification.json", Path(engine.__file__), Path(__file__)]:
        hashes[str(path.resolve())] = digest(path)
    p = {k: old[k] for k in ["samples", "seeds", "steps", "strength", "guidance", "prompt", "lora", "limits", "annotation_origin", "full_reference_available", "human_ratings_received"]}
    p.update(created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), file_hashes=hashes,
        configs={"full1024": dict(crop=False, size=1024)}, planned_diffusion_calls=8,
        previous_protocol_sha256=digest(PREVIOUS / "protocol.json"), reused_records=reused,
        generation_mask="Identical original-coordinate generation mask: expand by four full-image 512 working pixels before resizing. Do not halve dilation for full1024.",
        output_mask="Full1024 uses complete original assistant mask; crop1024 uses its crop intersection. Compare identical writeback support inside the unchanged previous ROI.",
        comparison_scope="Primary: the unchanged predeclared common ROI. Also inspect the whole full1024 result for artifacts elsewhere; do not rank whole images as if both methods edited identical areas.",
        stop_rule="Eight new full1024 calls, no seed/crop/mask retuning, no automatic OOM retry. Keep all reused and new outputs.",
        limitations=old["limitations"] + ["This tests full-image model input at 1024, not automatic repair of every defect.", "Different input dimensions change conditioning context, effective local scale and random noise tensor shape."])
    write_json(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(digest(OUT / "protocol.json"), encoding="ascii")
    shutil.copy2(engine.__file__, OUT / "inference_engine.py.txt")
    shutil.copy2(__file__, OUT / "comparison_entry.py.txt")
    old_audits = read_json(PREVIOUS / "input_audit.json")
    audits = []
    for s in p["samples"]:
        im, source, mask, generation, work, workmask, fit, box = engine.masks_and_input(s, p["configs"]["full1024"])
        d = OUT / "inputs" / s["sample_id"]
        d.mkdir(parents=True)
        work.save(d / "working_input.png")
        workmask.save(d / "generation_mask.png")
        overlay = Image.composite(Image.blend(im, Image.new("RGB", im.size, "#f34454"), 0.65), im, mask)
        overlay.save(d / "whole_mask_overlay.png")
        matching = next(r for r in old_audits if r["sample_id"] == s["sample_id"] and r["config"] == "crop1024")
        for arr, key in [(generation.crop(s["crop_box"]), "generation_original_pixel_sha256"), (mask.crop(s["crop_box"]), "writeback_pixel_sha256")]:
            assert hashlib.sha256(arr.tobytes()).hexdigest() == matching[key]
        audits.append(dict(sample_id=s["sample_id"], working_size=list(work.size), fitted_size=list(fit),
            original_size=list(im.size), common_roi=s["crop_box"], same_generation_and_writeback_in_common_roi=True,
            input_sha256=digest(d / "working_input.png"), mask_sha256=digest(d / "generation_mask.png")))
    write_json(OUT / "input_audit.json", audits)
    print("Frozen: 8 new full1024 calls; reuse 8 full512 and 8 crop1024 results", flush=True)


def run():
    protocol()
    old_out = engine.OUT
    try:
        engine.OUT = OUT
        engine.run()
    finally:
        engine.OUT = old_out


def report():
    p = protocol()
    rows = all_records()
    lookup = {(r["sample_id"], r["config"], r["seed"]): r for r in rows}
    review = OUT / "review"
    assets = review / "images"
    assets.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    observations = read_json(OUT / "assistant_review.json") if (OUT / "assistant_review.json").exists() else {}
    manifest = {}
    def asset(path, name):
        path = Path(path)
        target = assets / name
        # Reuse immutable PNG bytes on this volume without duplicate disk blocks.
        if not target.exists():
            try:
                os.link(path, target)
                method = "hardlink"
            except OSError:
                shutil.copy2(path, target)
                method = "copy"
        else:
            assert digest(path) == digest(target)
            method = "hardlink" if os.path.samefile(path, target) else "copy"
        manifest[name] = dict(source=str(path), method=method, sha256=digest(path))
        return "images/" + name
    def cell(im, title, size):
        canvas = Image.new("RGB", size, "#f4f6f8")
        ImageDraw.Draw(canvas).text((12, 10), title, font=font, fill="#1e293b")
        thumb = ImageOps.contain(im, (size[0] - 20, size[1] - 50))
        canvas.paste(thumb, ((size[0] - thumb.width) // 2, 42 + (size[1] - 50 - thumb.height) // 2))
        return canvas
    overviews = {seed: Image.new("RGB", (1200, 1440), "white") for seed in p["seeds"]}
    sections = []
    for index, s in enumerate(p["samples"]):
        sid = s["sample_id"]
        original = opened(s["input_path"])
        roi = original.crop(s["crop_box"])
        original_url = asset(s["input_path"], sid + "_original.png")
        mask_url = asset(OUT / "inputs" / sid / "whole_mask_overlay.png", sid + "_mask.png")
        panels = []
        for seed in p["seeds"]:
            rr = [lookup.get((sid, cfg, seed)) for cfg in LABELS]
            if any(r is None or r["status"] != "ok" for r in rr):
                panels.append(f'<div class="seed-panel" data-seed="{seed}">尚未完成或记录为失败，保留本项。</div>')
                continue
            pics = [roi] + [opened(r["roi_path"]) for r in rr]
            titles = ["破损原图"] + list(LABELS.values())
            montage = Image.new("RGB", (1200, 900), "white")
            for i, (im, title) in enumerate(zip(pics, titles)):
                montage.paste(cell(im, title, (600, 450)), ((i % 2) * 600, (i // 2) * 450))
            name = f"{sid}_seed{seed}_roi.jpg"
            montage.save(review / name, quality=96)
            for col, i in enumerate([0, 2, 3]):
                overviews[seed].paste(cell(pics[i], f"{sid[-6:]} · {titles[i]}", (400, 360)), (col * 400, index * 360))
            global_r = rr[1]
            whole = Image.new("RGB", (1200, 800), "white")
            whole.paste(cell(original, "破损原图", (600, 800)), (0, 0))
            whole.paste(cell(opened(global_r["final_path"]), "全图 1024：仅写回原有掩码", (600, 800)), (600, 0))
            whole_name = f"{sid}_seed{seed}_whole.jpg"
            whole.save(review / whole_name, quality=95)
            links = []
            for r in rr:
                cfg = r["config"]
                urls = {k: asset(r[k + "_path"], f"{sid}_{cfg}_seed{seed}_{k}.png") for k in ["roi", "final", "raw"]}
                links.append(f'<span>{LABELS[cfg]}：<a href="{urls["roi"]}">原尺寸局部</a> / <a href="{urls["final"]}">完整结果</a> / <a href="{urls["raw"]}">合成前输出</a></span>')
            obs = observations.get("photos", {}).get(sid, {}).get("seeds", {}).get(str(seed), {})
            comments = ''.join(f'<li>{html.escape(v)}</li>' for v in obs.values())
            panels.append(f'<div class="seed-panel" data-seed="{seed}"><p>种子 {seed} · 与上一轮相同的比较区域</p><a href="{name}"><img src="{name}" loading="lazy"></a><ul>{comments}</ul><div class="links">{"".join(links)}</div><details><summary>展开整张照片检查</summary><a href="{whole_name}"><img src="{whole_name}" loading="lazy"></a><p>整图展示用于检查全图 1024 在其他已标注区域的表现；局部 1024 未处理那些区域。</p></details></div>')
        summary = observations.get("photos", {}).get(sid, {}).get("conclusion", "目视核对待完成。")
        sections.append(f'<section><h2>{s["title"]} · {sid[-6:]}</h2><p>{html.escape(summary)}</p><p><a href="{original_url}">原图</a> · <a href="{mask_url}">全图助手掩码</a></p>{"".join(panels)}</section>')
    for seed, im in overviews.items():
        im.save(review / f"overview_seed{seed}.jpg", quality=95)
    findings = (OUT / "findings.md").read_text(encoding="utf-8") if (OUT / "findings.md").exists() else "实验进行中，尚未得出完整结论。"
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>全图 1024 与局部 1024</title><style>body{font:16px/1.7 system-ui,sans-serif;max-width:1300px;margin:24px auto;padding:0 18px;color:#243247;background:#f3f5f8}section{background:white;padding:22px;border-radius:12px;margin:24px 0}h1,h2{line-height:1.4}img{width:100%;height:auto}pre{white-space:pre-wrap;font:inherit}a{color:#245ac2}.toolbar{position:sticky;top:0;padding:12px;background:#eaf0f9ee;border-radius:10px;z-index:2}button{font:inherit;padding:8px 18px;margin-right:10px;border:1px solid #7a8da7;border-radius:8px;background:white;cursor:pointer}button[aria-pressed=true]{background:#245ab7;color:white}.seed-panel[data-seed="123"]{display:none}.links{display:flex;flex-wrap:wrap;gap:8px 24px}details{margin-top:18px}summary{cursor:pointer}</style>'
    page += '<h1>全图 1024 与局部 1024</h1><p>同四张照片 · 相同助手掩码 · 两个固定种子 · 本轮新增 8 次基线生成</p>'
    page += f'<section><pre>{html.escape(findings)}</pre></section><div class="toolbar">切换种子：<button data-select="42" aria-pressed="true">42</button><button data-select="123" aria-pressed="false">123</button></div>' + ''.join(sections)
    page += '<section><p>全图 1024 指整张图缩放到长边 1024 后输入模型，最终只写回已有掩码。它不会自动识别并修复所有未标注破损。主要比较区域沿用上一轮；四张开发照片和两个种子不足以推断所有照片的效果。</p></section>'
    page += '<script>document.querySelectorAll("button[data-select]").forEach(b=>b.addEventListener("click",()=>{const seed=b.dataset.select;document.querySelectorAll(".seed-panel").forEach(p=>p.style.display=p.dataset.seed===seed?"block":"none");document.querySelectorAll("button[data-select]").forEach(x=>x.setAttribute("aria-pressed",String(x.dataset.select===seed)));}));</script></html>'
    (review / "index.html").write_text(page, encoding="utf-8")
    write_json(OUT / "asset_manifest.json", manifest)
    print(f"Review saved: {sum(r['config']=='full1024' for r in rows)}/8 new records", flush=True)


def verify():
    p = protocol()
    rows = all_records()
    expected = {(s["sample_id"], cfg, seed) for s in p["samples"] for cfg in LABELS for seed in p["seeds"]}
    assert len(rows) == 24 and {(r["sample_id"],r["config"],r["seed"]) for r in rows} == expected
    samples = {s["sample_id"]: s for s in p["samples"]}
    for r in rows:
        assert r["status"] == "ok" and not r["lora"] and r["effective_steps"] == 22
        assert all(x["finite"] for x in r["finite_denoising_steps"]) and all(x["finite"] for x in r["finite_decode_tiles"])
        s = samples[r["sample_id"]]
        cfg = dict(crop=r["config"]=="crop1024", size=512 if r["config"]=="full512" else 1024)
        original, source, writeback, generation, work, workmask, fitted, box = engine.masks_and_input(s, cfg)
        result = opened(r["final_path"])
        mask = Image.new("L", original.size)
        mask.paste(writeback, box[:2])
        outside = np.asarray(mask) == 0
        assert result.size == original.size and np.array_equal(np.asarray(original)[outside], np.asarray(result)[outside])
        assert np.array_equal(np.asarray(result.crop(s["crop_box"])), np.asarray(opened(r["roi_path"])))
    for a in read_json(OUT / "input_audit.json"):
        assert a["same_generation_and_writeback_in_common_roi"]
    notes = read_json(OUT / "assistant_review.json")
    assert notes["origin"] == "assistant_visual_nonblind" and not notes["human_ground_truth"]
    for sid in samples:
        for seed in p["seeds"]:
            assert set(notes["photos"][sid]["seeds"][str(seed)]) == {"common_roi", "whole_image"}
    page = (OUT / "review/index.html").read_text(encoding="utf-8")
    for link in re.findall(r'(?:src|href)="([^"]+)"', page):
        assert (OUT / "review" / link).is_file(), link
    manifest = read_json(OUT / "asset_manifest.json")
    for name, item in manifest.items():
        assert digest(OUT / "review/images" / name) == item["sha256"]
    seen, unique_bytes, nominal_bytes, linked_external_bytes = set(), 0, 0, 0
    for f in OUT.rglob("*"):
        if f.is_file():
            stat = f.stat()
            nominal_bytes += stat.st_size
            identity = (stat.st_dev, stat.st_ino)
            if identity not in seen:
                seen.add(identity)
                unique_bytes += stat.st_size
    for name, item in manifest.items():
        if item["method"] == "hardlink" and not Path(item["source"]).is_relative_to(OUT):
            linked_external_bytes += Path(item["source"]).stat().st_size
    added = [r for r in rows if r["config"] == "full1024"]
    write_json(OUT / "verification.json", dict(status="passed", new_calls=8, reused_cells=16, comparison_cells=24,
        input_and_mask_hashes_intact=True, all_output_hashes_intact=True, all_steps_and_decode_finite=True,
        outside_mask_pixels_unchanged=True, roi_exports_match_full_results=True, common_roi_mask_support_identical=True,
        all_eight_new_results_visually_reviewed_in_roi_and_whole_image=True, review_links_exist=True,
        protocol_sha256=digest(OUT / "protocol.json"), resources=read_json(OUT / "resources.json"),
        peak_cuda_allocated_GiB=max(r["peak_cuda_allocated_GiB"] for r in added),
        peak_cuda_reserved_GiB=max(r["peak_cuda_reserved_GiB"] for r in added),
        total_new_call_seconds=sum(r["elapsed_seconds"] for r in added), nominal_file_bytes=nominal_bytes,
        unique_file_bytes=unique_bytes, estimated_new_content_bytes=unique_bytes-linked_external_bytes,
        downloads=0, training_calls=0, human_ratings=0))
    print("Verified 8 new and 16 reused results; fixed inputs, finite tensors, preserved pixels and complete observations", flush=True)


def serve():
    from functools import partial
    from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
    ThreadingHTTPServer(("127.0.0.1", 8878), partial(SimpleHTTPRequestHandler, directory=str(OUT / "review"))).serve_forever()


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "report", "verify", "serve"])
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "report": report, "verify": verify, "serve": serve}[args.action]()


if __name__ == "__main__":
    main()
