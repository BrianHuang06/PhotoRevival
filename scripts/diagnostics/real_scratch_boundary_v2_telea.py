"""Revise six local scratch outlines, then compare fixed-radius Telea repairs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "artifacts/evaluations/real_mask_causal_check_20261022"
OUT = ROOT / "artifacts/evaluations/real_scratch_boundary_v2_telea_20261022"
IDS = ("R03", "R04", "R05", "R10", "R14", "R16")
RADIUS = 3


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def image(path, rgb=True):
    with Image.open(path) as loaded:
        return np.array(loaded.convert("RGB") if rgb else loaded)


def rel(path):
    return Path(os.path.relpath(path, OUT)).as_posix()


def asset(path):
    return {"path": rel(path), "sha256": sha(path)}


def core_for(sample, polygons):
    _, _, w, h = sample["roi"]
    core = np.zeros((h, w), np.uint8)
    require(bool(polygons), f"No outlines: {sample['id']}")
    for points in polygons:
        polygon = np.asarray(points, np.int32)
        require(polygon.ndim == 2 and polygon.shape[0] >= 3 and polygon.shape[1] == 2,
                f"Bad polygon: {sample['id']}")
        require(np.all(polygon[:, 0] >= 0) and np.all(polygon[:, 0] < w)
                and np.all(polygon[:, 1] >= 0) and np.all(polygon[:, 1] < h),
                f"Outline leaves viewing window: {sample['id']}")
        cv2.fillPoly(core, [polygon], 255)
    return core


def components(sample, old_row, outlines):
    sid = sample["id"]
    x, y, w, h = sample["roi"]
    orig = image(OLD / old_row["inputs"]["original"]["path"])
    old_mask = image(OLD / old_row["inputs"]["intervention_mask"]["path"], False)
    prior_ignore = image(OLD / "images" / sid / "ignore.png", False)
    core = core_for(sample, outlines["samples"][sid]["polygons"])
    guard = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    require(orig.shape[:2] == old_mask.shape and prior_ignore.shape == (h, w), sid)
    masks = {}
    for key, support in (("core", core), ("guard_1px", guard)):
        result = old_mask.copy()
        local = result[y:y + h, x:x + w]
        # Clear only the band that was reviewed in v1. Other pixels retain v1's
        # intervention mask, which already retains the auto mask where unknown.
        local[prior_ignore == 0] = 0
        local[support > 0] = 255
        masks[key] = result
    return orig, old_mask, core, guard, prior_ignore, masks


def draft():
    require(not (OUT / "protocol.json").exists(), "This version is frozen; create a new version to revise")
    OUT.mkdir(parents=True, exist_ok=True)
    old = {r["id"]: r for r in read(OLD / "protocol.json")["samples"]}
    outlines = read(OUT / "outlines.json")
    require(set(outlines["samples"]) == set(IDS), "Exactly six outlines required")
    rows = []
    for sid in IDS:
        sample = old[sid]
        x, y, w, h = sample["roi"]
        orig, old_mask, core, guard, old_ignore, masks = components(sample, sample, outlines)
        d = OUT / "images" / sid
        d.mkdir(parents=True, exist_ok=True)
        crop = orig[y:y + h, x:x + w]
        Image.fromarray(crop).save(d / "original_crop.png")
        Image.fromarray(core).save(d / "scratch_outline.png")
        Image.fromarray(guard).save(d / "telea_guard_1px.png")
        # A ternary label, not a dense training target: only the hand-traced
        # positive shape is classified. Background remains unknown (255).
        label = np.full((h, w), 255, np.uint8)
        label[core > 0] = 1
        Image.fromarray(label).save(d / "positive_and_unknown.png")
        for key, mask in masks.items():
            Image.fromarray(mask).save(d / f"mask_{key}.png")
        overlay = crop.copy()
        overlay[guard > 0] = np.rint(.60 * crop[guard > 0] + .40 * np.array([245, 158, 40])).astype(np.uint8)
        overlay[core > 0] = np.rint(.32 * crop[core > 0] + .68 * np.array([255, 36, 48])).astype(np.uint8)
        Image.fromarray(overlay).save(d / "outline_overlay.png")
        enlarged = Image.fromarray(overlay).resize((w * 4, h * 4), Image.Resampling.NEAREST)
        enlarged.save(d / "outline_overlay_4x.png")
        original_4x = Image.fromarray(crop).resize((w * 4, h * 4), Image.Resampling.NEAREST)
        canvas = Image.new("RGB", (w * 8, h * 4), (18, 24, 34))
        canvas.paste(original_4x, (0, 0))
        canvas.paste(enlarged, (w * 4, 0))
        canvas.save(d / "outline_audit.png")
        old_local = old_mask[y:y + h, x:x + w] > 0
        stats = {
            "id": sid, "roi": sample["roi"], "outline_pixels": int(np.count_nonzero(core)),
            "guard_pixels": int(np.count_nonzero(guard)),
            "prior_mask_pixels_in_roi": int(np.count_nonzero(old_local)),
            "core_added_vs_v1": int(np.count_nonzero((masks["core"][y:y + h, x:x + w] > 0) & ~old_local)),
            "core_removed_vs_v1": int(np.count_nonzero((masks["core"][y:y + h, x:x + w] == 0) & old_local)),
            "old_reviewed_pixels": int(np.count_nonzero(old_ignore == 0))
        }
        rows.append(stats)
    write(OUT / "draft_stats.json", rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


def freeze():
    old = {r["id"]: r for r in read(OLD / "protocol.json")["samples"]}
    inputs = []
    for sid in IDS:
        row = old[sid]
        d = OUT / "images" / sid
        refs = {key: asset(OLD / row["inputs"][key]["path"])
                for key in ("original", "mask", "telea", "intervention_mask")}
        old_output = {r["id"]: r for r in read(OLD / "records.json")}[sid]["outputs"]["review_telea"]
        refs["old_review_telea"] = asset(OLD / old_output["path"])
        for name in ("original_crop", "scratch_outline", "telea_guard_1px", "positive_and_unknown",
                     "outline_overlay", "mask_core", "mask_guard_1px"):
            refs[name] = asset(d / f"{name}.png")
        inputs.append({"id": sid, "roi": row["roi"], "description": row["description"],
                       "source": row["source"], "inputs": refs})
    return {
        "name": OUT.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources": inputs,
        "methods": ["auto_telea", "prior_v1_telea", "v2_core_telea", "v2_guard_1px_telea"],
        "repair": {"method": "OpenCV INPAINT_TELEA", "radius_native_pixels": RADIUS,
                   "full_native_original": True, "outside_binary_mask": "exact original pixels"},
        "mask_control": "Begin with frozen v1 full-image intervention mask; clear only v1's reviewed local band, paint new hand-traced core or core plus 1 px, retain v1 mask elsewhere.",
        "annotation": {"origin": "assistant visual tracing, source pixels inspected before new Telea outputs",
                       "independent_human_ground_truth": False, "not_training_labels": True,
                       "positive_and_unknown_values": {"1": "selected visible scratch", "255": "unreviewed"},
                       "uncertain_texture": "left unreviewed; existing auto mask retained outside v1 reviewed band and new positive shapes"},
        "fixed_files": {rel(Path(__file__)): sha(__file__), "outlines.json": sha(OUT / "outlines.json"),
                        "draft_stats.json": sha(OUT / "draft_stats.json"),
                        rel(OLD / "protocol.json"): sha(OLD / "protocol.json"),
                        rel(OLD / "records.json"): sha(OLD / "records.json")},
        "limitations": ["One native-resolution crop per six previously seen photos; not full-photo dense annotation",
                        "No pristine targets or independent annotator; visual residual judgments only",
                        "One-pixel guard is a repair support choice, not extra positive labels",
                        "No detector retraining or promotion; no P/R/PSNR claim"]
    }


def check_protocol():
    p = read(OUT / "protocol.json")
    for name, digest in p["fixed_files"].items():
        require(sha(OUT / name) == digest, f"Frozen file changed: {name}")
    for row in p["sources"]:
        for key, ref in row["inputs"].items():
            require(sha(OUT / ref["path"]) == ref["sha256"], f"Input changed: {row['id']} {key}")
        require(sha(ROOT / row["source"]["image_path"]) == row["source"]["export_sha256"],
                f"Original source changed: {row['id']}")
    return p


def run():
    require(not (OUT / "protocol.json").exists(), "This version is frozen; use render or verify")
    require((OUT / "draft_stats.json").exists(), "Run draft and visually inspect the six outline audits first")
    p = freeze()
    write(OUT / "protocol.json", p)
    check_protocol()
    cv2.setNumThreads(1)
    records = []
    for row in p["sources"]:
        sid = row["id"]
        x, y, w, h = row["roi"]
        orig = image(OUT / row["inputs"]["original"]["path"])
        d = OUT / "images" / sid
        outputs = {
            "auto_telea": row["inputs"]["telea"],
            "prior_v1_telea": row["inputs"]["old_review_telea"]
        }
        for key in ("core", "guard_1px"):
            mask = image(d / f"mask_{key}.png", False)
            repaired = cv2.inpaint(orig, mask, RADIUS, cv2.INPAINT_TELEA)
            repaired[mask == 0] = orig[mask == 0]
            output_name = f"v2_{key}_telea"
            path = d / f"{output_name}.png"
            Image.fromarray(repaired).save(path)
            outputs[output_name] = asset(path)
        for key, ref in outputs.items():
            crop = image(OUT / ref["path"])[y:y + h, x:x + w]
            Image.fromarray(crop).save(d / f"{key}_crop.png")
        records.append({"id": sid, "outputs": outputs})
        print(f"{sid}: fixed Telea complete", flush=True)
    write(OUT / "records.json", records)
    write(OUT / "complete.json", {"status": "complete", "sources": len(records),
                                  "conditions": 4, "protocol_sha256": sha(OUT / "protocol.json"),
                                  "records_sha256": sha(OUT / "records.json")})
    render()
    verify()


def render():
    p = check_protocol()
    records = {row["id"]: row for row in read(OUT / "records.json")}
    stats = {row["id"]: row for row in read(OUT / "draft_stats.json")}
    visual = read(OUT / "visual_review.json") if (OUT / "visual_review.json").exists() else {}
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    captions = ["原图", "完整划痕轮廓：红色损伤、橙色 1 像素修复保护边",
                "自动范围 + Telea", "上一版核查范围 + Telea",
                "新轮廓 + Telea", "新轮廓及 1 像素保护边 + Telea"]
    cards = []
    for row in p["sources"]:
        sid = row["id"]
        d = OUT / "images" / sid
        imgs = [image(d / "original_crop.png"), image(d / "outline_overlay.png")]
        imgs += [image(d / f"{name}_crop.png") for name in p["methods"]]
        w, h = row["roi"][2:]
        scale = 3
        board = Image.new("RGB", (w * scale * 2 + 28, (h * scale + 32) * 3 + 16), (19, 27, 38))
        painter = ImageDraw.Draw(board)
        for n, (item, caption) in enumerate(zip(imgs, captions)):
            px = (n % 2) * (w * scale + 28)
            py = (n // 2) * (h * scale + 32)
            painter.text((px + 4, py + 3), f"{sid} · {caption}", fill=(247, 250, 255), font=font)
            board.paste(Image.fromarray(item).resize((w * scale, h * scale), Image.Resampling.NEAREST), (px, py + 28))
        board.save(d / "comparison.png")
        pictures = "".join(
            f'<figure><figcaption>{html.escape(caption)}</figcaption><a href="images/{sid}/{filename}">'
            f'<img loading="lazy" src="images/{sid}/{filename}" alt="{sid} {html.escape(caption)}"></a></figure>'
            for caption, filename in zip(captions,
                                         ["original_crop.png", "outline_overlay.png"]
                                         + [f"{name}_crop.png" for name in p["methods"]]))
        note = html.escape(visual.get("notes", {}).get(sid, "划痕轮廓与修复对照待核看。"))
        changed = stats[sid]
        cards.append(
            f'<article id="{sid}"><h2>{sid} · {html.escape(row["description"])}</h2>'
            f'<p class="meta">原生局部 {w} × {h} 像素 · 新轮廓 {changed["outline_pixels"]:,} 像素 · '
            f'比上一版局部掩码新增 {changed["core_added_vs_v1"]:,} / 移除 {changed["core_removed_vs_v1"]:,} 像素，均非准确率指标。</p>'
            f'<div class="images">{pictures}</div><p class="judgment">{note}</p>'
            f'<p><a href="images/{sid}/comparison.png">打开整张六图对照</a> · '
            f'<a href="images/{sid}/outline_audit.png">看原图与新轮廓放大图</a> · '
            f'<a href="images/{sid}/mask_core.png">看完整尺寸检测掩码</a></p></article>')
    conclusion = html.escape(visual.get("conclusion_zh", "六处完整轮廓和 Telea 对照已经生成，待逐图检查。"))
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>真实划痕边界 · Telea 固定对照</title><style>
:root{color-scheme:dark;font-family:system-ui,"Microsoft YaHei",sans-serif;background:#0f1721;color:#e8eef5}
body{margin:0}main{max-width:1280px;margin:auto;padding:26px 22px 100px}h1{font-size:clamp(1.8rem,3vw,2.7rem);line-height:1.2;margin:.3em 0}
.lead{font-size:1.07rem;line-height:1.7;max-width:1050px}.meta{color:#a6b6c8}.alert{padding:17px 20px;background:#17303b;border-left:4px solid #62d1e1;line-height:1.7}
nav{display:flex;gap:10px;flex-wrap:wrap;margin:24px 0 16px}a{color:#80d9f4}nav a{padding:8px 12px;background:#213244;border-radius:8px}
article{border-top:1px solid #354354;margin-top:36px;padding-top:14px}.images{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
figure{margin:0;background:#172536;padding:12px;border-radius:9px}figcaption{font-weight:650;min-height:1.5em;margin-bottom:8px}figure img{display:block;width:100%;height:auto;image-rendering:pixelated}
.judgment{background:#1a303c;padding:14px 16px;line-height:1.8}details{line-height:1.7;margin-top:30px}footer{margin-top:30px;color:#a6b6c8}
@media(max-width:700px){.images{grid-template-columns:1fr}}</style>
<main><p class="meta">PHOTOREVIVAL · 六处原生像素划痕边界复核</p><h1>划痕边界与 Telea 固定对照</h1>
<p class="lead">同一原图、同一原生尺寸、同一 Telea 半径 3：比较自动范围、上一版核查范围、新描出的完整轮廓，以及仅给修复增加 1 像素保护边。下面展示每张照片被核查的一处局部；修复实际在完整照片上运行。</p>
<div class="alert"><b>标注范围：</b>红色是助手沿原图核查的选定划痕；橙色仅为修复保护边。未核查的颗粒、衣料纹理和照片其余区域没有变成正常样本。六张照片以前已看过，轮廓也不是独立人工真值；这里判断可见残留和模糊，不报告检出率或真实质量分数。</div>
<p class="lead">''' + conclusion + '''</p><nav>''' + ''.join(f'<a href="#{sid}">{sid}</a>' for sid in IDS) + '''</nav>''' + ''.join(cards) + '''
<details><summary>固定条件与可核验文件</summary><p>沿用六张原照片与自动检测结果。新轮廓只替换上一版已核查的局部区域，再补入描出的划痕；其他位置沿用上一版掩码，包括其未核查位置的自动范围。原图和修复图在完整原生分辨率下处理。1 像素保护边不属于划痕标注。所有结果在对应二值掩码以外与原图一致。</p>
<p><a href="outlines.json">轮廓坐标</a> · <a href="protocol.json">固定方案</a> · <a href="records.json">输出记录</a> · <a href="verification.json">检查结果</a> · <a href="../real_mask_causal_check_20261022/index.html">上一版六图报告</a></p>
<p>本轮不重新训练检测器，也不评估 A 模型。小区域助手标注及无干净参考照片限制了定量结论；不作为训练真值。</p></details>
<footer>原图 → 自动检测 → 修复的流程保持不变；核查轮廓只用于定位边界与修复关系。</footer></main></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"Rendered fixed-Telea comparison: {OUT / 'index.html'}")


def verify():
    p = check_protocol()
    require(len(p["sources"]) == 6, "Source count changed")
    records = {r["id"]: r for r in read(OUT / "records.json")}
    require(set(records) == set(IDS), "Results missing")
    summary = []
    replays = 0
    for row in p["sources"]:
        sid = row["id"]
        x, y, w, h = row["roi"]
        d = OUT / "images" / sid
        orig = image(OUT / row["inputs"]["original"]["path"])
        old_mask = image(OUT / row["inputs"]["intervention_mask"]["path"], False)
        old_ignore = image(OLD / "images" / sid / "ignore.png", False)
        core = image(d / "scratch_outline.png", False)
        guard = image(d / "telea_guard_1px.png", False)
        label = image(d / "positive_and_unknown.png", False)
        require(np.array_equal(label == 1, core > 0) and np.all(np.isin(label, [1, 255])), f"Label semantics: {sid}")
        require(np.all(guard[core > 0] > 0), f"Guard removed core: {sid}")
        require(np.array_equal(image(d / "original_crop.png"), orig[y:y + h, x:x + w]), f"Original crop: {sid}")
        frozen = np.zeros(orig.shape[:2], bool)
        frozen[y:y + h, x:x + w] = old_ignore > 0
        for key, support in (("core", core), ("guard_1px", guard)):
            mask = image(d / f"mask_{key}.png", False)
            require(mask.shape == orig.shape[:2] and np.all(np.isin(mask, [0, 255])), f"Mask format: {sid} {key}")
            mask_outside_window = mask.copy()
            mask_outside_window[y:y + h, x:x + w] = old_mask[y:y + h, x:x + w]
            require(np.array_equal(mask_outside_window, old_mask), f"Mask escaped ROI: {sid} {key}")
            require(np.all(mask[y:y + h, x:x + w][support > 0] == 255), f"Scratch missed: {sid} {key}")
            preserved = (old_ignore > 0) & (support == 0)
            require(np.array_equal(mask[y:y + h, x:x + w][preserved], old_mask[y:y + h, x:x + w][preserved]),
                    f"Unknown area changed: {sid} {key}")
            require(np.all(mask[y:y + h, x:x + w][(old_ignore == 0) & (support == 0)] == 0),
                    f"Old traced shape not cleared: {sid} {key}")
            output_key = f"v2_{key}_telea"
            ref = records[sid]["outputs"][output_key]
            require(sha(OUT / ref["path"]) == ref["sha256"], f"Output hash: {sid} {output_key}")
            repaired = image(OUT / ref["path"])
            require(repaired.shape == orig.shape and np.array_equal(repaired[mask == 0], orig[mask == 0]),
                    f"Original preservation: {sid} {output_key}")
            require(np.array_equal(image(d / f"{output_key}_crop.png"), repaired[y:y + h, x:x + w]),
                    f"Output crop: {sid} {output_key}")
            replay = cv2.inpaint(orig, mask, RADIUS, cv2.INPAINT_TELEA)
            replay[mask == 0] = orig[mask == 0]
            require(np.array_equal(replay, repaired), f"Telea replay: {sid} {output_key}")
            replays += 1
        m0 = image(d / "mask_core.png", False)
        m1 = image(d / "mask_guard_1px.png", False)
        require(np.all(m1[m0 > 0] == 255), f"Guard mask not monotone: {sid}")
        for key, ref in records[sid]["outputs"].items():
            require(sha(OUT / ref["path"]) == ref["sha256"], f"Record hash: {sid} {key}")
            require(np.array_equal(image(d / f"{key}_crop.png"),
                                   image(OUT / ref["path"])[y:y + h, x:x + w]), f"Crop: {sid} {key}")
        summary.append({"id": sid, "reviewed_outline_pixels": int(np.count_nonzero(core)),
                        "guard_extra_pixels": int(np.count_nonzero(guard > core)),
                        "core_added_vs_previous_mask": int(np.count_nonzero((m0 > 0) & (old_mask == 0))),
                        "core_removed_vs_previous_mask": int(np.count_nonzero((m0 == 0) & (old_mask > 0)))})
    page = (OUT / "index.html").read_text(encoding="utf-8")
    import re
    links = re.findall(r'(?:src|href)="([^"]+)"', page)
    for link in links:
        if link.startswith("#"):
            require(f'id="{link[1:]}"' in page, f"Bad anchor: {link}")
        else:
            require((OUT / link).is_file() or link == "verification.json", f"Missing page asset: {link}")
    complete = read(OUT / "complete.json")
    require(complete["status"] == "complete" and complete["sources"] == 6
            and complete["conditions"] == 4
            and complete["protocol_sha256"] == sha(OUT / "protocol.json")
            and complete["records_sha256"] == sha(OUT / "records.json"), "Incomplete run")
    result = {"status": "passed", "sources": 6, "telea_conditions": 4,
              "new_full_photo_outputs": 12, "independent_telea_replays": replays,
              "native_crop_checks": 30, "link_checks": len(links),
              "all_outputs_equal_original_outside_own_mask": True,
              "new_masks_unchanged_outside_selected_roi": True,
              "unreviewed_pixels_unchanged_unless_newly_traced": True,
              "no_independent_ground_truth": True,
              "samples": summary, "protocol_sha256": sha(OUT / "protocol.json"),
              "records_sha256": sha(OUT / "records.json"), "report_sha256": sha(OUT / "index.html"),
              "browser_render": "not attempted; prior local-file restriction respected"}
    write(OUT / "verification.json", result)
    print(f"Verification passed: 6 sources, 12 new full-photo Telea outputs, {replays} independent replays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("draft", "run", "render", "verify"))
    action = parser.parse_args().action
    {"draft": draft, "run": run, "render": render, "verify": verify}[action]()
