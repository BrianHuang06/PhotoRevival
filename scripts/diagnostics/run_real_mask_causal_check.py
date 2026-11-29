"""Freeze, run, display and verify six local mask interventions on real photos."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.evaluation import preview_real_photo_own_model as own
from scripts.diagnostics.real_mask_causal_check import OUT, read, write, sha, require

METHODS = ("auto_telea", "review_telea", "auto_A", "review_A")
LABELS = {"original": "原图", "review_scope": "核查标注：红色划痕 / 黄色未核查",
          "auto_telea": "自动范围 + Telea", "review_telea": "核查范围 + Telea",
          "auto_A": "自动范围 + A 模型", "review_A": "核查范围 + A 模型"}


def rel(path):
    return Path(os.path.relpath(path, OUT)).as_posix()


def array(path, rgb=True):
    with Image.open(path) as image:
        return np.array(image.convert("RGB") if rgb else image)


def asset(path):
    return dict(path=rel(path), sha256=sha(path))


def freeze():
    if (OUT / "protocol.json").exists():
        return check_protocol()
    selected = read(OUT / "selection.json")
    stats = {r["id"]: r for r in read(OUT / "mask_draft_stats.json")}
    previous = {r["sample_id"]: r for r in read(own.OUT / "records.json")}
    p_own = read(own.OUT / "protocol.json")
    rows = []
    for s in selected["samples"]:
        sid = s["id"]
        p = previous[sid]
        inputs = {key: asset(ROOT / p["inputs"][key]["path"]) for key in ("original", "mask", "telea")}
        inputs["auto_A"] = asset(own.OUT / p["outputs"]["A"]["path"])
        for name in ("intervention_mask", "reviewed_scratch", "ignore", "reviewed_overlay", "original_crop"):
            inputs[name] = asset(OUT / "images" / sid / f"{name}.png")
        rows.append(dict(id=sid, source=s["source"], roi=s["roi"], description=s["description"], inputs=inputs, mask_change=stats[sid]))
    protocol = dict(name=OUT.name, at=datetime.now(timezone.utc).isoformat(), samples=rows,
        checkpoint=p_own["checkpoint"], inference=p_own["inference"], telea_radius=3,
        methods=list(METHODS), mask_scope="replace only manually reviewed band within each selected native window; unreviewed pixels keep the exact automatic mask",
        fixed_files={rel(Path(__file__)): sha(__file__),
            rel(ROOT / "scripts/diagnostics/real_mask_causal_check.py"): sha(ROOT / "scripts/diagnostics/real_mask_causal_check.py"),
            rel(Path(own.__file__)): sha(own.__file__),
            rel(ROOT / "src/photo_revival/telea_residual_pilot.py"): sha(ROOT / "src/photo_revival/telea_residual_pilot.py"),
            "selection.json": sha(OUT / "selection.json"), "annotations.json": sha(OUT / "annotations.json"),
            rel(own.OUT / "records.json"): sha(own.OUT / "records.json"),
            rel(own.BASE / "records.json"): sha(own.BASE / "records.json")},
        annotation_review=dict(origin="assistant visual, six original crops and six final enlarged overlays inspected",
            independent_human_confirmation=False, labels_are_benchmark_truth=False, training_use=False,
            full_width=True, one_pixel_edge_margin=True, R01_excluded=True,
            prior_label_set_used=False, iterative_review="corrected draft coordinate offsets against original pixels before running intervention repairs"),
        planned_readout=dict(primary="side-by-side visible residual scratch and texture continuity on the preselected regions",
            compare_masks="auto vs review within Telea; auto vs review within A",
            compare_repairs="Telea vs A with the same automatic mask; Telea vs A with the same review intervention",
            uncertainty="Ambiguous residuals are inconclusive. No claim that these assistant masks are perfect.",
            metrics="source/mask identity and output-preservation invariants only; no true precision, recall, PSNR or improvement percentage",
            causality_limit="The changed input is mask choice; judgments of whether it is better remain qualitative and conditional on imperfect assistant review"),
        limitations=["Six previously viewed sources, five LOC portraits and one curtain portrait; not a representative blind test",
                     "Only selected local scratches reviewed, not complete full-photo dense labels",
                     "No clean photographs are available as fidelity references",
                     "Same model can change neighboring already-masked pixels when mask/Telea context changes; only mask identity is held fixed outside the reviewed region"])
    require(sha(ROOT / protocol["checkpoint"]["path"]) == protocol["checkpoint"]["sha256"], "A weights changed")
    write(OUT / "protocol.json", protocol)
    return check_protocol()


def check_protocol():
    p = read(OUT / "protocol.json")
    for name, digest in p["fixed_files"].items():
        require(sha(OUT / name) == digest, f"Frozen input/code changed: {name}")
    require(sha(ROOT / p["checkpoint"]["path"]) == p["checkpoint"]["sha256"], "Checkpoint changed")
    for row in p["samples"]:
        require(sha(ROOT / row["source"]["image_path"]) == row["source"]["export_sha256"], "Original source changed")
        for a in row["inputs"].values():
            require(sha(OUT / a["path"]) == a["sha256"], "Frozen preview input changed")
    return p


def predict():
    p = freeze()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    model = own.load_head(ROOT / p["checkpoint"]["path"], "cpu").requires_grad_(False)
    records = []
    for row in p["samples"]:
        sid = row["id"]
        directory = OUT / "images" / sid
        original = array(OUT / row["inputs"]["original"]["path"])
        mask = array(OUT / row["inputs"]["intervention_mask"]["path"], False)
        support = mask > 0
        telea = cv2.inpaint(original, mask, 3, cv2.INPAINT_TELEA)
        telea[~support] = original[~support]
        prediction, details = own.tiled_prediction(model, original, telea, mask)
        result = original.copy()
        result[support] = np.clip(np.rint(prediction[support] * 255), 0, 255).astype(np.uint8)
        require(np.array_equal(result[~support], original[~support]), "A escaped the intervention mask")
        outputs = dict(auto_telea=row["inputs"]["telea"], auto_A=row["inputs"]["auto_A"])
        for method, image in (("review_telea", telea), ("review_A", result)):
            path = directory / f"{method}.png"
            Image.fromarray(image).save(path)
            outputs[method] = asset(path)
        x, y, w, h = row["roi"]
        for method, a in outputs.items():
            crop = array(OUT / a["path"])[y:y + h, x:x + w]
            Image.fromarray(crop).save(directory / f"{method}_crop.png")
        records.append(dict(id=sid, protocol_sha256=sha(OUT / "protocol.json"), outputs=outputs, model_details=details))
        write(OUT / "records.json", records)
        print(f"{sid}: four conditions ready, reviewed A {details['network_calls']} full-photo native tiles", flush=True)
    write(OUT / "complete.json", dict(status="complete", sources=len(records), conditions=4,
        protocol_sha256=sha(OUT / "protocol.json"), records_sha256=sha(OUT / "records.json")))


def render():
    p = check_protocol()
    records = {r["id"]: r for r in read(OUT / "records.json")}
    review_path = OUT / "visual_review.json"
    observations = read(review_path) if review_path.exists() else {}
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    cards = []
    for row in p["samples"]:
        sid = row["id"]
        d = OUT / "images" / sid
        x, y, w, h = row["roi"]
        panels = [array(d / "original_crop.png"), array(d / "reviewed_overlay.png")]
        panels += [array(d / f"{method}_crop.png") for method in METHODS]
        names = ["original", "review_scope", *METHODS]
        cell_w, cell_h = max(w * 3, 420), h * 3 + 42
        board = Image.new("RGB", (2 * cell_w, 3 * cell_h), "#15202b")
        draw = ImageDraw.Draw(board)
        for i, (name, value) in enumerate(zip(names, panels)):
            px, py = (i % 2) * cell_w, (i // 2) * cell_h
            image = Image.fromarray(value).resize((w * 3, h * 3), Image.Resampling.NEAREST)
            board.paste(image, (px + (cell_w - w * 3) // 2, py + 42))
            draw.text((px + 8, py + 8), f"{sid} · {LABELS[name]}", font=font, fill="white")
        board.save(d / "comparison.png")
        automatic_mask = array(OUT / row["inputs"]["mask"]["path"], False)[y:y + h, x:x + w]
        intervention_mask = array(d / "intervention_mask.png", False)[y:y + h, x:x + w]
        for name, mask in (("automatic_overlay", automatic_mask), ("intervention_overlay", intervention_mask)):
            original = panels[0]
            overlay = original.copy()
            overlay[mask > 0] = np.rint(original[mask > 0] * .4 + np.array([255, 60, 50]) * .6).astype(np.uint8)
            Image.fromarray(overlay).save(d / f"{name}.png")
        note = observations.get("notes", {}).get(sid, "")
        s = row["mask_change"]
        stats = f"核查 {s['valid_pixels']:,} 像素 · 掩码新增 {s['added_pixels']:,} / 移除 {s['removed_pixels']:,} 像素（不是检出率）"
        top = ''.join(f'<figure><figcaption>{caption}</figcaption><a href="images/{sid}/{name}.png"><img loading="lazy" src="images/{sid}/{name}.png" alt="{sid} {caption}"></a></figure>' for name, caption in (("original_crop", "原生局部"), ("automatic_overlay", "原自动检测范围"), ("intervention_overlay", "局部核查后的检测范围"), ("reviewed_overlay", "核查依据：红色划痕，黄色未核查")))
        results = ''.join(f'<figure><figcaption>{LABELS[m]}</figcaption><a href="{html.escape(records[sid]["outputs"][m]["path"])}"><img loading="lazy" src="images/{sid}/{m}_crop.png" alt="{sid} {LABELS[m]}"></a></figure>' for m in METHODS)
        cards.append(f'<article id="{sid}"><h2>{sid} · {html.escape(row["description"])}</h2><p class="meta">局部坐标 {x}, {y} · {w} × {h} 原生像素 · {stats}</p><div class="top">{top}</div><div class="conditions">{results}</div><p class="observation">{html.escape(note)}</p><p><a href="images/{sid}/comparison.png">打开整张对照图</a> · <a href="images/{sid}/intervention_mask.png">打开完整干预掩码</a></p></article>')
    conclusion = html.escape(observations.get("conclusion_zh", "四组结果已经生成，待逐图检查。"))
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>六处真实划痕 · 检测范围与修复模型对照</title>
<style>:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#0e151d;color:#eef4f8;font:15px/1.75 'Microsoft YaHei',system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:30px}h1{font-size:29px;line-height:1.4}h2{font-size:21px}a{color:#93d7f1}.meta,footer{color:#b4c4d2;font-size:13px}.intro{max-width:1120px}.note{background:#1c2b37;border-left:3px solid #82cfca;padding:15px 20px;margin:20px 0}.top{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.conditions{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin-top:20px}figure{margin:0;background:#18232f;padding:12px;min-width:0}figcaption{font-weight:600;padding-bottom:10px}.top img{width:100%;height:210px;object-fit:contain;image-rendering:pixelated}.conditions img{width:100%;height:390px;object-fit:contain;image-rendering:pixelated}article{padding:24px 0;border-top:1px solid #354456}.observation{color:#f1d6a6}nav{display:flex;gap:18px;flex-wrap:wrap;margin:22px 0}details{margin:22px 0;color:#bccbd7}summary{cursor:pointer}footer{padding:25px 0}@media(max-width:800px){main{padding:18px}h1{font-size:24px}.top{grid-template-columns:repeat(2,minmax(0,1fr))}.conditions{grid-template-columns:1fr}.conditions img{height:330px}}</style>
<main><p class="meta">PHOTOREVIVAL · 局部范围干预诊断</p><h1>同一照片、同一修复模型，只改变核查区域的划痕范围</h1>
<p class="intro">6 张真实照片，各选一块原生像素区域。每块同时展示“自动范围 / 助手核查范围”与“Telea / 自有 A 模型”的四种组合。只改变已核查带内的掩码；黄色未核查区域和原图其他位置，继续使用原自动掩码。</p>
<div class="note"><b>这不是完整整图标注，也不是独立人工真值。</b>核查覆盖选定划痕的可见宽度及紧邻背景；细碎颗粒、歧义结构没有被默认标成正常。R01 争议亮斑不参加。全部修复仍在完整原尺寸照片上运行，图中只是同位置裁块。</div>
<p>''' + conclusion + '''</p><nav>''' + ''.join(f'<a href="#{r["id"]}">{r["id"]}</a>' for r in p["samples"]) + '''</nav>''' + ''.join(cards) + '''
<details><summary>处理和判断边界</summary><p>自动组直接复用上轮同图同掩码的 Telea 与 A 输出。核查组使用半径 3 的 Telea，以及同一 A seed42 最终权重、同一 512 窗口 / 64 上下文 / 384 保留区域的原尺寸处理。没有重新训练或调整阈值，未使用修复结果反过来修改核查掩码。</p><p>红色标注按原图视觉描绘，并用局部原始灰度定位修正初稿坐标；可见边缘统一加 1 像素。核查带由该范围向外 6 像素构成。模型的输入上下文会变化，因此核查范围附近、已经被自动掩码覆盖的像素也可能随之变化；掩码以外仍保持原图。</p><p>没有独立干净参考，不计算真实准确率、召回率、PSNR 或整体提升百分比。六张来源已在之前查看过，且主要是历史人像，这是一轮局部诊断，不能代替整体泛化评测。</p><p><a href="protocol.json">固定方案与文件记录</a> · <a href="annotations.json">可审查的描绘坐标</a> · <a href="records.json">四组输出记录</a> · <a href="verification.json">核验结果</a> · <a href="../real_photo_own_model_20261022/index.html">上轮 30 张对照</a></p></details><footer>原图 → 自动检测掩码 → 修复的正式流程保持不变；核查掩码仅用于定位瓶颈。</footer></main></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"Rendered six four-condition comparisons: {OUT / 'index.html'}")


def verify():
    from html.parser import HTMLParser
    p = check_protocol()
    records = {r["id"]: r for r in read(OUT / "records.json")}
    done = read(OUT / "complete.json")
    require(len(records) == done["sources"] == 6, "Incomplete six-source batch")
    require(done["protocol_sha256"] == sha(OUT / "protocol.json") and done["records_sha256"] == sha(OUT / "records.json"), "Completion changed")
    summaries = []
    for row in p["samples"]:
        sid, r = row["id"], records[row["id"]]
        require(r["protocol_sha256"] == sha(OUT / "protocol.json"), "Record protocol changed")
        original = array(OUT / row["inputs"]["original"]["path"])
        automatic = array(OUT / row["inputs"]["mask"]["path"], False)
        intervention = array(OUT / row["inputs"]["intervention_mask"]["path"], False)
        pos = array(OUT / row["inputs"]["reviewed_scratch"]["path"], False)
        ignore = array(OUT / row["inputs"]["ignore"]["path"], False)
        x, y, w, h = row["roi"]
        valid = np.zeros_like(automatic, dtype=bool)
        valid[y:y + h, x:x + w] = ignore == 0
        require(not np.any((automatic != intervention) & ~valid), "Mask changed outside reviewed valid band")
        require(np.array_equal(intervention[y:y + h, x:x + w][ignore == 0], pos[ignore == 0]), "Intervention differs from reviewed support")
        require(set(np.unique(intervention)).issubset({0, 255}), "Nonbinary intervention mask")
        require(np.array_equal(original[y:y + h, x:x + w], array(OUT / "images" / sid / "original_crop.png")), "Inspection crop differs")
        comparison_outside_review = {}
        for method, a in r["outputs"].items():
            require(sha(OUT / a["path"]) == a["sha256"], "Saved output changed")
            result = array(OUT / a["path"])
            support = (automatic if method.startswith("auto_") else intervention) > 0
            require(result.shape == original.shape and np.array_equal(result[~support], original[~support]), "Repair changes outside its own mask")
            require(np.array_equal(result[y:y + h, x:x + w], array(OUT / "images" / sid / f"{method}_crop.png")), "Output crop differs")
            if method.endswith("telea"):
                mask = automatic if method.startswith("auto_") else intervention
                expected = cv2.inpaint(original, mask, 3, cv2.INPAINT_TELEA)
                require(np.array_equal(result, expected), "Saved Telea differs from independent recomputation")
        for name in ("telea", "A"):
            before, after = (array(OUT / r["outputs"][f"{kind}_{name}"]["path"]) for kind in ("auto", "review"))
            comparison_outside_review[name] = int((np.any(before != after, axis=2) & ~valid).sum())
        a = array(OUT / r["outputs"]["review_A"]["path"])
        t = array(OUT / r["outputs"]["review_telea"]["path"])
        require(int(np.abs(a.astype(np.int16) - t.astype(np.int16)).max()) <= 64, "A residual bound differs")
        summaries.append(dict(id=sid, mask_changed_outside_valid_band=0, output_changed_outside_own_mask=0,
                              contextual_output_changes_outside_review_band=comparison_outside_review))
    class Links(HTMLParser):
        paths = []
        def handle_starttag(self, tag, attrs):
            self.paths.extend(v for k, v in attrs if k in ("href", "src") and v and not v.startswith("#"))
    links = Links()
    links.feed((OUT / "index.html").read_text(encoding="utf-8"))
    for path in links.paths:
        require(path == "verification.json" or (OUT / path).is_file(), f"Missing viewer link: {path}")
    write(OUT / "verification.json", dict(status="passed", sources=6, outputs=24, saved_output_hashes=24,
        exact_crop_checks=24, independent_telea_replays=12, original_files_unchanged=True,
        no_mask_changes_outside_reviewed_band=True, all_outputs_unchanged_outside_their_own_masks=True,
        samples=summaries, report_links_checked=len(links.paths), report_sha256=sha(OUT / "index.html"),
        protocol_sha256=sha(OUT / "protocol.json"), records_sha256=sha(OUT / "records.json"),
        browser_render="not attempted; prior local-file restriction respected",
        limitation="Assistant review is not independent truth; qualitative interpretation only"))
    print("Verification passed: 6 sources, 24 outputs, 12 Telea replays, local-mask containment and original-size crops.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "render", "verify"))
    action = parser.parse_args().action
    if action == "run":
        predict()
        render()
        verify()
    elif action == "render":
        render()
        verify()
    else:
        verify()
