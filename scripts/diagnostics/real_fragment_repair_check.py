"""Check two hand-reviewed fragment additions with Telea and Navier-Stokes."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/evaluations/real_scratch_boundary_v2_telea_20261022"
OUT = ROOT / "artifacts/evaluations/real_fragment_check_20261022"
IDS = ("R10", "R14")
INPAINT_RADIUS = 3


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


def img(path, rgb=True):
    with Image.open(path) as im:
        return np.array(im.convert("RGB") if rgb else im)


def asset(path):
    return {"path": Path(os.path.relpath(path, OUT)).as_posix(), "sha256": sha(path)}


def render_positive(sid, shape, polygons):
    h, w = shape
    positive = np.zeros((h, w), np.uint8)
    for points in polygons:
        poly = np.asarray(points, np.int32)
        require(poly.ndim == 2 and poly.shape[1] == 2 and len(poly) >= 3, f"Bad polygon: {sid}")
        require(np.all((poly[:, 0] >= 0) & (poly[:, 0] < w))
                and np.all((poly[:, 1] >= 0) & (poly[:, 1] < h)), f"Polygon outside crop: {sid}")
        cv2.fillPoly(positive, [poly], 255)
    return positive


def prepare():
    require(not (OUT / "protocol.json").exists(), "Frozen check cannot be prepared again")
    annotations = read(OUT / "fragment_review.json")
    require(set(annotations["samples"]) == set(IDS), "Exactly two case reviews required")
    prior = {r["id"]: r for r in read(BASE / "protocol.json")["sources"]}
    outputs = {r["id"]: r for r in read(BASE / "records.json")}
    stats = []
    for sid in IDS:
        row = prior[sid]
        x, y, w, h = row["roi"]
        original = img(BASE / row["inputs"]["original"]["path"])
        baseline = img(BASE / row["inputs"]["mask_guard_1px"]["path"], False)
        old_core = img(BASE / row["inputs"]["scratch_outline"]["path"], False)
        added = render_positive(sid, (h, w), annotations["samples"][sid]["positive_polygons"])
        guard = cv2.dilate(added, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        require(original.shape[:2] == baseline.shape and old_core.shape == added.shape, sid)
        target = baseline.copy()
        target[y:y + h, x:x + w][guard > 0] = 255
        d = OUT / "images" / sid
        d.mkdir(parents=True, exist_ok=True)
        crop = original[y:y + h, x:x + w]
        Image.fromarray(crop).save(d / "original_crop.png")
        Image.fromarray(added).save(d / "new_fragment_positive.png")
        Image.fromarray(guard).save(d / "new_fragment_repair_guard.png")
        label = np.full((h, w), 255, np.uint8)
        label[added > 0] = 1
        Image.fromarray(label).save(d / "new_positive_and_unknown.png")
        Image.fromarray(target).save(d / "target_full_mask.png")
        overlay = crop.copy()
        on_guard = (guard > 0) & (added == 0)
        overlay[on_guard] = np.rint(.48 * crop[on_guard] + .52 * np.array([255, 166, 42])).astype(np.uint8)
        overlay[old_core > 0] = np.rint(.42 * crop[old_core > 0] + .58 * np.array([250, 62, 71])).astype(np.uint8)
        overlay[added > 0] = np.rint(.30 * crop[added > 0] + .70 * np.array([31, 233, 229])).astype(np.uint8)
        for entry in annotations["samples"][sid].get("unreviewed_regions", []):
            x0, y0, x1, y1 = entry["box"]
            cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (249, 216, 92), 1)
        Image.fromarray(overlay).save(d / "fragment_overlay.png")
        qa = Image.new("RGB", (w * 8, h * 4), (18, 27, 39))
        qa.paste(Image.fromarray(crop).resize((w * 4, h * 4), Image.Resampling.NEAREST))
        qa.paste(Image.fromarray(overlay).resize((w * 4, h * 4), Image.Resampling.NEAREST), (w * 4, 0))
        qa.save(d / "source_annotation_audit.png")
        stats.append({"id": sid, "new_positive_pixels": int(np.count_nonzero(added)),
                      "new_positive_outside_baseline": int(np.count_nonzero((added > 0) &
                                                                       (baseline[y:y + h, x:x + w] == 0))),
                      "repair_guard_added_mask_pixels": int(np.count_nonzero((target > 0) & (baseline == 0)))})
    write(OUT / "draft_stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def freeze():
    old = {r["id"]: r for r in read(BASE / "protocol.json")["sources"]}
    old_outputs = {r["id"]: r for r in read(BASE / "records.json")}
    rows = []
    for sid in IDS:
        row = old[sid]
        d = OUT / "images" / sid
        inputs = {key: asset(BASE / row["inputs"][key]["path"])
                  for key in ("original", "scratch_outline", "mask_guard_1px")}
        inputs["baseline_telea"] = asset(BASE / old_outputs[sid]["outputs"]["v2_guard_1px_telea"]["path"])
        for name in ("original_crop", "new_fragment_positive", "new_fragment_repair_guard",
                     "new_positive_and_unknown", "target_full_mask", "fragment_overlay"):
            inputs[name] = asset(d / f"{name}.png")
        rows.append({"id": sid, "roi": row["roi"], "source": row["source"],
                     "description": row["description"], "inputs": inputs})
    return {
        "name": OUT.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "samples": rows,
        "methods": ["baseline_telea", "target_telea", "baseline_ns", "target_ns"],
        "repair": {"radius_native_pixels": INPAINT_RADIUS,
                   "methods": {"telea": "OpenCV INPAINT_TELEA", "ns": "OpenCV INPAINT_NS"},
                   "full_native_original": True, "outside_binary_mask": "exact original RGB"},
        "mask_composition": "Frozen v2 one-pixel-guard full mask OR one-pixel guard around new hand-reviewed fragment positives; all other pixels are identical.",
        "review_scope": "R10 two white islands between scratch branches; R14 one bright upper-line endpoint; other ambiguous flecks explicitly unreviewed.",
        "label_status": "Assistant exploratory review after prior repairs were seen; neither independent ground truth nor training labels.",
        "fixed_files": {
            "../../../scripts/diagnostics/real_fragment_repair_check.py": sha(__file__),
            "fragment_review.json": sha(OUT / "fragment_review.json"),
            "draft_stats.json": sha(OUT / "draft_stats.json"),
            "../real_scratch_boundary_v2_telea_20261022/protocol.json": sha(BASE / "protocol.json"),
            "../real_scratch_boundary_v2_telea_20261022/records.json": sha(BASE / "records.json")},
        "limitations": ["Two previously viewed local crops; selected additions are not comprehensive full-image labels",
                        "No clean target and no independent human confirmation",
                        "NS and Telea are compared on identical masks to isolate repair-method differences",
                        "No detector retraining or performance metrics"]
    }


def check_protocol():
    p = read(OUT / "protocol.json")
    for name, digest in p["fixed_files"].items():
        require(sha(OUT / name) == digest, f"Frozen file changed: {name}")
    for row in p["samples"]:
        require(sha(ROOT / row["source"]["image_path"]) == row["source"]["export_sha256"],
                f"Source changed: {row['id']}")
        for key, a in row["inputs"].items():
            require(sha(OUT / a["path"]) == a["sha256"], f"Input changed: {row['id']} {key}")
    return p


def repaired(original, mask, method):
    result = cv2.inpaint(original, mask, INPAINT_RADIUS, method)
    result[mask == 0] = original[mask == 0]
    return result


def run():
    require(not (OUT / "protocol.json").exists(), "Frozen check already exists")
    require((OUT / "draft_stats.json").exists(), "Prepare and visually inspect annotations first")
    write(OUT / "protocol.json", freeze())
    p = check_protocol()
    cv2.setNumThreads(1)
    records = []
    for row in p["samples"]:
        sid = row["id"]
        x, y, w, h = row["roi"]
        original = img(OUT / row["inputs"]["original"]["path"])
        baseline = img(OUT / row["inputs"]["mask_guard_1px"]["path"], False)
        target = img(OUT / row["inputs"]["target_full_mask"]["path"], False)
        d = OUT / "images" / sid
        outputs = {"baseline_telea": row["inputs"]["baseline_telea"]}
        for name, mask, method in (("target_telea", target, cv2.INPAINT_TELEA),
                                   ("baseline_ns", baseline, cv2.INPAINT_NS),
                                   ("target_ns", target, cv2.INPAINT_NS)):
            result = repaired(original, mask, method)
            path = d / f"{name}.png"
            Image.fromarray(result).save(path)
            outputs[name] = asset(path)
        for name, a in outputs.items():
            crop = img(OUT / a["path"])[y:y + h, x:x + w]
            Image.fromarray(crop).save(d / f"{name}_crop.png")
        records.append({"id": sid, "outputs": outputs})
        print(f"{sid}: same-mask Telea / Navier-Stokes ready", flush=True)
    write(OUT / "records.json", records)
    write(OUT / "complete.json", {"status": "complete", "sources": len(records),
                                  "conditions": 4, "new_full_photo_outputs": 3 * len(records),
                                  "protocol_sha256": sha(OUT / "protocol.json"),
                                  "records_sha256": sha(OUT / "records.json")})
    render()
    verify()


def render():
    p = check_protocol()
    records = {r["id"]: r for r in read(OUT / "records.json")}
    visual = read(OUT / "visual_review.json") if (OUT / "visual_review.json").exists() else {}
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    captions = ["原图", "红色原范围 / 青色补画 / 黄色未核查",
                "原范围 + Telea", "补画范围 + Telea",
                "原范围 + Navier–Stokes", "补画范围 + Navier–Stokes"]
    cards = []
    for row in p["samples"]:
        sid = row["id"]
        d = OUT / "images" / sid
        x, y, w, h = row["roi"]
        files = (["original_crop.png", "fragment_overlay.png"]
                 + [f"{name}_crop.png" for name in p["methods"]])
        pictures = [img(d / filename) for filename in files]
        scale = 3
        panel_w, panel_h = w * scale + 26, h * scale + 32
        board = Image.new("RGB", (panel_w * 2, panel_h * 3), (18, 27, 38))
        painter = ImageDraw.Draw(board)
        for n, (picture, caption) in enumerate(zip(pictures, captions)):
            px, py = (n % 2) * panel_w, (n // 2) * panel_h
            painter.text((px + 3, py + 3), f"{sid} · {caption}", font=font, fill=(245, 249, 255))
            board.paste(Image.fromarray(picture).resize((w * scale, h * scale), Image.Resampling.NEAREST),
                        (px, py + 28))
        board.save(d / "comparison.png")
        figures = "".join(f'<figure><figcaption>{html.escape(caption)}</figcaption>'
                          f'<a href="images/{sid}/{filename}"><img loading="lazy" src="images/{sid}/{filename}" '
                          f'alt="{sid} {html.escape(caption)}"></a></figure>'
                          for caption, filename in zip(captions, files))
        note = html.escape(visual.get("notes", {}).get(sid, "待逐图核查亮点、平滑与结构连续性。"))
        stats = {r["id"]: r for r in read(OUT / "draft_stats.json")}[sid]
        cards.append(f'<article id="{sid}"><h2>{sid} · {html.escape(row["description"])}</h2>'
                     f'<p class="meta">原生局部 {w} × {h} 像素 · 手工补画 {stats["new_positive_pixels"]:,} 像素；'
                     f'补画及 1 像素保护边让原修复掩码新增 {stats["repair_guard_added_mask_pixels"]:,} 像素。'
                     f'这是局部修复范围差异，不是检测准确率。</p><div class="figures">{figures}</div>'
                     f'<p class="judgment">{note}</p><p><a href="images/{sid}/comparison.png">打开六图对照</a> · '
                     f'<a href="images/{sid}/source_annotation_audit.png">查看原图与补画放大图</a> · '
                     f'<a href="images/{sid}/target_full_mask.png">查看完整修复掩码</a></p></article>')
    conclusion = html.escape(visual.get("conclusion_zh", "两处补画与同掩码修复对照已经生成，待检查。"))
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>真实碎裂亮点 · 手工补画与同掩码修复</title><style>
:root{font-family:system-ui,"Microsoft YaHei",sans-serif;color-scheme:dark;background:#111925;color:#e7eef6}body{margin:0}main{max-width:1320px;margin:auto;padding:28px 24px 90px}
h1{font-size:clamp(1.8rem,3vw,2.65rem)}.lead{font-size:1.08rem;line-height:1.75;max-width:1100px}.meta{color:#a8b9c9}
.notice{padding:16px 18px;background:#19323d;border-left:4px solid #68d2e5;line-height:1.7}a{color:#87def3}
nav{display:flex;gap:10px;margin:24px 0}nav a{background:#243747;padding:9px 13px;border-radius:7px}
article{border-top:1px solid #364556;padding:24px 0}.figures{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
figure{margin:0;padding:12px;background:#192839;border-radius:8px}figcaption{font-weight:650;margin-bottom:8px}img{display:block;width:100%;height:auto;image-rendering:pixelated}
.judgment{padding:14px 16px;background:#1c313e;line-height:1.8}details{line-height:1.7}@media(max-width:720px){.figures{grid-template-columns:1fr}}</style>
<main><p class="meta">PHOTOREVIVAL · 原生分辨率局部诊断</p><h1>碎裂亮点：范围问题还是修复问题？</h1>
<p class="lead">在 R10、R14 原图中，只补画能够沿现有划痕追踪的亮色碎片。用相同的原生照片、相同的半径 3 和各自完全相同的修复掩码，分别比较 Telea 与 Navier–Stokes；原范围也作为对照。</p>
<div class="notice"><b>青色是助手补画，黄色框是刻意未核查的区域。</b>这一轮已见过前面的修复结果，属于探索性修正，不是盲标或独立人工真值。青色外 1 像素只为填补留边，不是新增划痕标签；其余颗粒没有被默认当作正常样本。</div>
<p class="lead">''' + conclusion + '''</p><nav>''' + ''.join(f'<a href="#{sid}">{sid}</a>' for sid in IDS) + '''</nav>''' + ''.join(cards) + '''
<details><summary>固定条件和核验</summary><p>原图及原范围复用 <a href="../real_scratch_boundary_v2_telea_20261022/index.html">六张边界对照</a>。补画组仅将手工确认的小片及其 1 像素边缘并入已有完整照片掩码；其他像素维持原范围。两种填补方法使用完全相同的输入和掩码，且输出在各自掩码以外保留原图。照片没有干净参考，视觉判断不等于真实还原精度。</p>
<p><a href="fragment_review.json">补画坐标和未核查区域</a> · <a href="protocol.json">固定方案</a> · <a href="records.json">输出记录</a> · <a href="verification.json">检查结果</a></p></details></main></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"Rendered: {OUT / 'index.html'}")


def verify():
    p = check_protocol()
    records = {r["id"]: r for r in read(OUT / "records.json")}
    require(set(records) == set(IDS), "Missing result")
    reviewed = read(OUT / "fragment_review.json")
    replay_count = 0
    summary = []
    for row in p["samples"]:
        sid = row["id"]
        x, y, w, h = row["roi"]
        d = OUT / "images" / sid
        original = img(OUT / row["inputs"]["original"]["path"])
        baseline = img(OUT / row["inputs"]["mask_guard_1px"]["path"], False)
        target = img(OUT / row["inputs"]["target_full_mask"]["path"], False)
        positive = img(d / "new_fragment_positive.png", False)
        guard = img(d / "new_fragment_repair_guard.png", False)
        label = img(d / "new_positive_and_unknown.png", False)
        expected_positive = render_positive(sid, (h, w), reviewed["samples"][sid]["positive_polygons"])
        require(np.array_equal(positive, expected_positive), f"Positive mismatch: {sid}")
        require(np.array_equal(guard, cv2.dilate(positive, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))),
                f"Guard mismatch: {sid}")
        require(np.all(np.isin(label, [1, 255])) and np.array_equal(label == 1, positive > 0),
                f"Label semantics: {sid}")
        expected_target = baseline.copy()
        expected_target[y:y + h, x:x + w][guard > 0] = 255
        require(np.array_equal(target, expected_target) and np.all(target[baseline > 0] == 255),
                f"Target mask composition: {sid}")
        require(np.array_equal(img(d / "original_crop.png"), original[y:y + h, x:x + w]),
                f"Original crop: {sid}")
        for name, mask, method in (("baseline_telea", baseline, cv2.INPAINT_TELEA),
                                   ("target_telea", target, cv2.INPAINT_TELEA),
                                   ("baseline_ns", baseline, cv2.INPAINT_NS),
                                   ("target_ns", target, cv2.INPAINT_NS)):
            output_ref = records[sid]["outputs"][name]
            require(sha(OUT / output_ref["path"]) == output_ref["sha256"], f"Output hash: {sid} {name}")
            result = img(OUT / output_ref["path"])
            require(result.shape == original.shape and np.array_equal(result[mask == 0], original[mask == 0]),
                    f"Outside-mask modification: {sid} {name}")
            require(np.array_equal(img(d / f"{name}_crop.png"), result[y:y + h, x:x + w]),
                    f"Crop mismatch: {sid} {name}")
            require(np.array_equal(repaired(original, mask, method), result),
                    f"Independent replay mismatch: {sid} {name}")
            replay_count += 1
        summary.append({"id": sid, "new_positive_pixels": int(np.count_nonzero(positive)),
                        "added_repair_mask_pixels": int(np.count_nonzero((target > 0) & (baseline == 0))),
                        "all_methods_preserve_original_outside_their_mask": True})
    complete = read(OUT / "complete.json")
    require(complete["status"] == "complete" and complete["sources"] == 2
            and complete["conditions"] == 4 and complete["new_full_photo_outputs"] == 6
            and complete["protocol_sha256"] == sha(OUT / "protocol.json")
            and complete["records_sha256"] == sha(OUT / "records.json"), "Incomplete run")
    page = (OUT / "index.html").read_text(encoding="utf-8")
    links = re.findall(r'(?:href|src)="([^"]+)"', page)
    for link in links:
        if link.startswith("#"):
            require(f'id="{link[1:]}"' in page, f"Broken anchor: {link}")
        else:
            require((OUT / link).is_file() or link == "verification.json", f"Broken link: {link}")
    result = {"status": "passed", "sources": 2, "conditions_per_source": 4,
              "new_full_photo_outputs": 6, "independent_full_photo_replays": replay_count,
              "native_crop_checks": 8, "links_checked": len(links),
              "source_images_unchanged": True, "mask_difference_confined_to_new_fragments": True,
              "same_masks_for_both_repair_methods": True, "outside_mask_original_preserved": True,
              "positive_labels_are_not_independent_truth": True,
              "samples": summary, "protocol_sha256": sha(OUT / "protocol.json"),
              "records_sha256": sha(OUT / "records.json"), "report_sha256": sha(OUT / "index.html"),
              "browser_render": "not attempted; prior local-file restriction respected"}
    write(OUT / "verification.json", result)
    print(f"Verification passed: 2 sources, {replay_count} full-image repair replays, same-mask comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "render", "verify"))
    {"prepare": prepare, "run": run, "render": render, "verify": verify}[parser.parse_args().action]()
