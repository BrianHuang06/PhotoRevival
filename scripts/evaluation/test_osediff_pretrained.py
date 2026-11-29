"""Fixed development-set screening of released OSEDiff restoration weights.

No training, new damage synthesis, or sealed-test selection. Raw whole-image
outputs are primary. Exact-mask composition is a separately labelled diagnostic.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import html
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/osediff_screen_20261016"
BASE = ROOT / "models/base/osediff_sd21_base"
WEIGHT = ROOT / "models/weights/osediff.pkl"
LABELS = {"input": "破损输入", "telea": "Telea（真值掩码）",
          "sdxl_lora_full": "现有 SDXL＋LoRA（整图重测）",
          "osediff": "OSEDiff 整图输出", "osediff_oracle_writeback": "OSEDiff＋真值掩码写回（诊断）",
          "osediff_no_color_fix": "OSEDiff 无颜色校正（诊断）"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def picture(path, mode="RGB"):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert(mode)


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def protocol():
    p = read(OUT / "protocol.json")
    assert len(p["samples"]) == 10
    assert len({x["id"] for x in p["samples"]}) == 10
    return p


def pair(row):
    d, c, m = [picture(ROOT / row[k], "L" if k == "mask_path" else "RGB")
               for k in ("degraded_path", "clean_path", "mask_path")]
    assert d.size == c.size == m.size, row["id"]
    return d, c, m


def psnr(mse):
    return 10 * math.log10(255**2 / mse) if mse > 0 else None


def metrics(clean, output, degraded, mask):
    c, o, d = [np.asarray(x, dtype=np.float64) for x in (clean, output, degraded)]
    m = np.asarray(mask) >= 128
    assert c.shape == o.shape == d.shape and c.shape[:2] == m.shape
    assert m.any() and np.isfinite(o).all()
    e = (c - o) ** 2
    mse, mmse = float(e.mean()), float(e[m].mean())
    return dict(full_mse=mse, full_psnr_db=psnr(mse), masked_mse=mmse,
                masked_psnr_db=psnr(mmse), perfect_full=mse == 0,
                perfect_masked=mmse == 0,
                full_ssim=float(structural_similarity(c, o, data_range=255, channel_axis=2)),
                outside_change_mae=float(np.abs(o - d)[~m].mean()) if (~m).any() else None,
                outside_reference_mae=float(np.abs(o - c)[~m].mean()) if (~m).any() else None,
                mask_fraction=float(m.mean()), damaged_pixels=int(m.sum()), outside_pixels=int((~m).sum()))


def predpath(row, method):
    return OUT / "predictions" / row["id"] / (method + ".png")


def save_output(row, method, output, stats=None):
    d, c, m = pair(row)
    assert output.size == d.size
    path = predpath(row, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    output.save(path)
    record = dict(id=row["id"], source_id=row["source_id"], group=row["group"], method=method,
                  image_path=path.relative_to(ROOT).as_posix(), image_sha256=sha(path),
                  **metrics(c, output, d, m), stats=stats or {})
    write(path.with_suffix(".json"), record)
    return record


def baselines():
    p = protocol()
    config = dict(created_at=stamp(), protocol_sha256=sha(OUT / "protocol.json"), seed=42,
                  scale=1, telea_radius=3,
                  primary="Original-size whole-image OSEDiff output, without mask composition",
                  color_alignment="Official default AdaIN; also retain pre-AdaIN output as diagnostic",
                  diagnostic="Compose OSEDiff output inside existing exact synthetic mask; not native OSEDiff",
                  metrics="RGB [0,255], same native dimensions, image-equal averages within each group",
                  evaluation_status="Previously observed development data; screening, not an independent test",
                  input_policy="Only degraded pixels and input-derived prompts enter OSEDiff; GT is scoring only",
                  baseline_mask_policy="Telea receives exact synthetic support; OSEDiff raw receives no mask",
                  historical_sdxl="Not pooled: historical SDXL repaired a 384px ROI at working size 1024",
                  input_hashes={row["id"]: {k: sha(ROOT / row[k]) for k in
                                           ("degraded_path", "clean_path", "mask_path")} for row in p["samples"]})
    cp = OUT / "run_config.json"
    if cp.exists():
        old = read(cp)
        assert old["protocol_sha256"] == config["protocol_sha256"]
        assert old["input_hashes"] == config["input_hashes"]
        if "color_alignment" not in old:
            assert not list((OUT / "predictions").glob("*/osediff.json"))
            old["color_alignment"] = config["color_alignment"]
            write(cp, old)
    else:
        write(cp, config)
    for row in p["samples"]:
        d, c, m = pair(row)
        save_output(row, "input", d)
        start = time.perf_counter()
        repaired = Image.fromarray(cv2.inpaint(np.array(d), np.array(m), 3, cv2.INPAINT_TELEA))
        save_output(row, "telea", repaired, {"seconds": time.perf_counter() - start})
    report()
    print("Baselines complete; sample/config hashes locked.", flush=True)


def caption(args):
    import torch
    from osediff_screen_backend import DAPEPromptGenerator
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.9)
    p = protocol()
    cache_path = OUT / "prompts.json"
    cache = read(cache_path) if cache_path.exists() else {}
    generator = DAPEPromptGenerator(ROOT / "third_party/OSEDiff", args.ram, args.dape, args.bert)
    cache_signature = dict(generator=generator.record,
                           backend_sha256=sha(Path(__file__).with_name("osediff_screen_backend.py")),
                           source_manifest_sha256=sha(ROOT / "third_party/OSEDiff/source_manifest.json"))
    try:
        for row in p["samples"] + p.get("real_samples", []):
            digest = sha(ROOT / row["degraded_path"])
            if row["id"] in cache:
                assert cache[row["id"]]["input_sha256"] == digest
                assert cache[row["id"]]["cache_signature"] == cache_signature, "Prompt generation changed"
                continue
            result = generator.generate(picture(ROOT / row["degraded_path"]))
            cache[row["id"]] = dict(result, input_path=row["degraded_path"], input_sha256=digest,
                                    target_used=False, generated_at=stamp(), cache_signature=cache_signature)
            write(cache_path, cache)
            print(json.dumps({"id": row["id"], "prompt": result["prompt"]}, ensure_ascii=False), flush=True)
    finally:
        generator.close()


def infer(limit=None):
    import torch
    from osediff_screen_backend import OSEDiffBackend
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.9)
    p, cfg = protocol(), read(OUT / "run_config.json")
    assert sha(OUT / "protocol.json") == cfg["protocol_sha256"]
    prompts = read(OUT / "prompts.json")
    prompts = prompts.get("prompts", prompts)
    model = OSEDiffBackend(BASE, WEIGHT, device="cuda")
    run = dict(started_at=stamp(), backend_sha256=sha(Path(__file__).with_name("osediff_screen_backend.py")),
               driver_sha256=sha(Path(__file__)), prompt_cache_sha256=sha(OUT / "prompts.json"),
               checkpoint_sha256=sha(WEIGHT), seed=42, completed=[], reused=[])
    signature = {key: run[key] for key in ("backend_sha256", "driver_sha256", "prompt_cache_sha256",
                                          "checkpoint_sha256", "seed")}
    signature.update(base_assets_manifest_sha256=sha(OUT / "assets_manifest.json"),
                     source_manifest_sha256=sha(ROOT / "third_party/OSEDiff/source_manifest.json"),
                     model_config=model.config_record, protocol_sha256=cfg["protocol_sha256"])
    run["inference_signature"] = signature
    write(OUT / "execution.json", run)
    try:
        for row in p["samples"][:limit]:
            for key, expected in cfg["input_hashes"][row["id"]].items():
                assert sha(ROOT / row[key]) == expected
            assert prompts[row["id"]]["input_sha256"] == cfg["input_hashes"][row["id"]]["degraded_path"]
            if predpath(row, "osediff").with_suffix(".json").exists():
                previous = read(predpath(row, "osediff").with_suffix(".json"))
                assert previous["stats"]["inference_signature"] == signature, "Refusing mixed-configuration resume"
                print(f"Reuse completed {row['id']}", flush=True)
                run["reused"].append(row["id"])
                continue
            d = picture(ROOT / row["degraded_path"])
            prompt = prompts[row["id"]]
            if isinstance(prompt, dict):
                prompt = prompt["prompt"]
            raw, stats = model.infer(d, prompt=prompt, seed=42)
            stats["inference_signature"] = signature
            save_output(row, "osediff", raw, stats)
            if hasattr(model, "last_pre_alignment_output"):
                save_output(row, "osediff_no_color_fix", model.last_pre_alignment_output,
                            dict(stats, align_method="nofix", diagnostic_only=True))
            m = picture(ROOT / row["mask_path"], "L")
            diagnostic = Image.composite(raw, d, m)
            save_output(row, "osediff_oracle_writeback", diagnostic, dict(stats, diagnostic_only=True))
            run["completed"].append(row["id"])
            write(OUT / "execution.json", run)
            print(json.dumps({"sample": row["id"], "stats": stats}, ensure_ascii=False), flush=True)
        if limit is None:
            for row in p.get("real_samples", []):
                path = OUT / "real" / (row["id"] + ".png")
                if path.exists():
                    previous = read(path.with_suffix(".json"))
                    assert previous["stats"]["inference_signature"] == signature, "Real-image configuration changed"
                    continue
                d = picture(ROOT / row["degraded_path"])
                assert prompts[row["id"]]["input_sha256"] == sha(ROOT / row["degraded_path"])
                prompt = prompts[row["id"]]
                if isinstance(prompt, dict):
                    prompt = prompt["prompt"]
                raw, stats = model.infer(d, prompt=prompt, seed=42)
                stats["inference_signature"] = signature
                path.parent.mkdir(parents=True, exist_ok=True)
                raw.save(path)
                write(path.with_suffix(".json"), dict(id=row["id"], input_path=row["degraded_path"],
                      output_path=path.relative_to(ROOT).as_posix(), stats=stats,
                      full_reference_metrics=None, reason="No aligned clean reference"))
        run["finished_at"] = stamp()
        run["status"] = "complete" if limit is None else "preflight_complete"
        write(OUT / "execution.json", run)
    except Exception:
        run["status"] = "failed"
        run["traceback"] = traceback.format_exc()
        write(OUT / "execution.json", run)
        raise
    finally:
        model.close()
        torch.cuda.empty_cache()
        report()


def comparison(row, records):
    d, c, m = pair(row)
    panels = [("破损输入", d), ("干净参考", c)]
    panels += [(LABELS[r["method"]], picture(ROOT / r["image_path"])) for r in records if r["method"] != "input"]
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    cw, ch = 360, 410
    sheet = Image.new("RGB", (cw * len(panels), ch), "#f4f5f7")
    draw = ImageDraw.Draw(sheet)
    for j, (label, im) in enumerate(panels):
        draw.text((j * cw + 10, 10), label, font=small if len(label) > 16 else font, fill="#172c3a")
        im = im.copy()
        im.thumbnail((cw - 16, ch - 60), Image.Resampling.LANCZOS)
        sheet.paste(im, (j * cw + (cw - im.width) // 2, 44 + (ch - 60 - im.height) // 2))
    path = OUT / "comparisons" / (row["id"] + ".jpg")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=95)
    return path


def report():
    p = protocol()
    records = []
    for row in p["samples"]:
        sample = []
        for method in LABELS:
            path = predpath(row, method).with_suffix(".json")
            if path.exists():
                r = read(path)
                assert sha(ROOT / r["image_path"]) == r["image_sha256"]
                records.append(r)
                sample.append(r)
        comparison(row, sample)
    groups = defaultdict(list)
    lookup = {(r["id"], r["method"]): r for r in records}
    for r in records:
        groups[(r["group"], r["method"])].append(r)
    summaries = []
    keys = ("full_psnr_db", "masked_mse", "masked_psnr_db", "full_ssim", "outside_change_mae", "mask_fraction")
    for (group, method), rows in groups.items():
        rec = dict(group=group, method=method, n=len(rows),
                   **{key: float(np.mean([r[key] for r in rows if r[key] is not None]))
                      if any(r[key] is not None for r in rows) else None for key in keys})
        rec["mask_wins_over_input"] = sum(r["masked_mse"] < lookup[(r["id"], "input")]["masked_mse"] for r in rows)
        rec["mask_wins_over_telea"] = sum(r["masked_mse"] < lookup[(r["id"], "telea")]["masked_mse"] for r in rows)
        rec["full_psnr_wins_over_input"] = sum(r["full_mse"] < lookup[(r["id"], "input")]["full_mse"] for r in rows)
        summaries.append(rec)
    result = dict(at=stamp(), complete=all((row["id"], "osediff") in lookup for row in p["samples"]),
                  protocol_sha256=sha(OUT / "protocol.json"), summary=summaries,
                  caveats=["10-image development screening; no population/significance claim",
                           "Telea has exact synthetic masks; native OSEDiff has no mask",
                           "OSEDiff oracle writeback is diagnostic only, not official native output",
                           "RGB native-size metrics, not directly comparable with paper Y-channel super-resolution scores",
                           "Historical SDXL ROI results excluded from this whole-image table"])
    write(OUT / "records.json", records)
    write(OUT / "summary.json", result)
    def fmt(x):
        return "—" if x is None else f"{x:.3f}"
    body = []
    for r in summaries:
        body.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in
                    (r["group"], LABELS[r["method"]], r["n"], fmt(r["full_psnr_db"]), fmt(r["masked_mse"]),
                     fmt(r["full_ssim"]), fmt(r["outside_change_mae"]),
                     f'{r["mask_wins_over_telea"]}/{r["n"]}',
                     f'{r["full_psnr_wins_over_input"]}/{r["n"]}')) + "</tr>")
    cards = []
    for row in p["samples"]:
        links = " · ".join(f'<a href="predictions/{row["id"]}/{method}.png">{label}原尺寸</a>'
                           for method, label in LABELS.items() if (row["id"], method) in lookup)
        cards.append(f'<article><h2>{html.escape(row["id"])} · {row["group"]}</h2>'
                     f'<p>{links}</p><a href="comparisons/{row["id"]}.jpg">'
                     f'<img src="comparisons/{row["id"]}.jpg"></a></article>')
    for row in p.get("real_samples", []):
        if (OUT / "real" / (row["id"] + ".png")).exists():
            cards.append(f'<article><h2>真实照片：{html.escape(row["id"])}</h2>'
                         f'<p>无干净参考，仅定性查看。</p><img src="real/{row["id"]}.png"></article>')
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OSEDiff 预训练权重实测</title><style>body{max-width:1450px;margin:32px auto;padding:0 24px;background:#f3f5f8;color:#172c3a;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}h1{font-size:30px}p{max-width:1050px}table{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}td,th{padding:12px;border-bottom:1px solid #dde4ec;text-align:left}article{margin:30px 0;background:white;padding:22px;border-radius:12px}img{width:100%;height:auto}h2{font-size:18px}a{color:#116bb0}.note{background:#fff2cf;padding:16px;border-radius:8px}.table{overflow:auto}</style>
<h1>OSEDiff：公开复原权重小样本实测</h1>
<p>固定 5 张划痕＋5 张做旧污渍开发样本，直接使用现有图像；不训练、不生成新退化。原尺寸输入与评价。结果只用于选择后续起点。</p>
<p class="note">Telea 使用真值掩码；OSEDiff 整图输出不使用掩码。“OSEDiff＋真值掩码写回”是额外诊断。正常区域改动 MAE 越小越好。旧 SDXL 结果使用局部裁剪，不混入这张整图表。</p>
<p>“干净参考”指未叠加本次纹理的源图，可能仍保留原有颗粒、模糊等特征；指标衡量对该源图的还原程度。</p>
<p>新增 SDXL＋LoRA 对照在相同输入上全图重测，使用已有实验 LoRA、工作长边 1024、真值掩码及区域写回。OSEDiff 使用官方最小边 512 的预处理。各方法最终都回原尺寸评分；这属于各自处理流程的对照，不是相同计算量或相同掩码条件的比较。</p>
<div class="table"><table><thead><tr><th>数据组</th><th>方法</th><th>张数</th><th>整图 PSNR ↑</th><th>损伤区 MSE ↓</th><th>整图 SSIM ↑</th><th>正常区改动 ↓</th><th>损伤区胜 Telea</th><th>整图胜原输入</th></tr></thead><tbody>'''
    document += "".join(body) + "</tbody></table></div>" + "".join(cards)
    document += '<p><a href="protocol.json">固定选样协议</a> · <a href="run_config.json">评测条件</a> · <a href="records.json">逐图指标</a> · <a href="summary.json">汇总数据</a></p></html>'
    (OUT / "index.html").write_text(document, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def check_imports():
    import importlib
    import torch
    import transformers.modeling_utils as modeling_utils
    import transformers.pytorch_utils as pytorch_utils
    sys.path[:0] = [str(ROOT / "third_party/OSEDiff"), str(ROOT / "third_party/osediff_runtime_deps")]
    for name in ("apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer"):
        if not hasattr(modeling_utils, name):
            setattr(modeling_utils, name, getattr(pytorch_utils, name))
    for name in ("ram.models.ram_lora", "my_utils.vaehook", "diffusers", "peft", "osediff_screen_backend"):
        importlib.import_module(name)
        print(f"Import OK: {name}", flush=True)
    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)


def preflight():
    """Runtime-only check; manual neutral prompt is never used for scored results."""
    import torch
    from osediff_screen_backend import OSEDiffBackend
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.9)
    row = protocol()["samples"][0]
    model = OSEDiffBackend(BASE, WEIGHT, device="cuda")
    try:
        result, stats = model.infer(picture(ROOT / row["degraded_path"]), "black and white photograph", seed=42)
        assert result.size == picture(ROOT / row["degraded_path"]).size
        write(OUT / "runtime_preflight.json", dict(status="passed", at=stamp(), id=row["id"],
              manual_prompt_runtime_check_only=True, scored=False, stats=stats,
              backend_sha256=sha(Path(__file__).with_name("osediff_screen_backend.py"))))
        print(json.dumps({"status": "passed", "seconds": stats["seconds"],
                          "peak_allocated_bytes": stats["peak_allocated_bytes"]}), flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["baselines", "caption", "infer", "report", "check_imports", "preflight"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ram", type=Path)
    ap.add_argument("--dape", type=Path)
    ap.add_argument("--bert", type=Path)
    args = ap.parse_args()
    if args.action == "infer":
        infer(args.limit)
    elif args.action == "caption":
        if any(x is None for x in (args.ram, args.dape, args.bert)):
            ap.error("caption requires --ram, --dape and --bert")
        caption(args)
    else:
        globals()[args.action]()
