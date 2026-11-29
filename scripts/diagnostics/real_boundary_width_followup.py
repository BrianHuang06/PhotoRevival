"""Diagnose whether a wider scratch repair support helps three difficult real crops."""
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
OUT = ROOT / "artifacts/evaluations/real_boundary_width_followup_20261022"
IDS = ("R03", "R10", "R14")
RADII = (2, 4)
TELEA_RADIUS = 3


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def img(path, rgb=True):
    with Image.open(path) as im:
        return np.array(im.convert("RGB") if rgb else im)


def asset(path):
    return {"path": Path(os.path.relpath(path, OUT)).as_posix(), "sha256": sha(path)}


def ref(path, record):
    return BASE / record["path"]


def expanded(core, radius):
    return cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                      (2 * radius + 1, 2 * radius + 1)))


def prepare():
    require(not (OUT / "protocol.json").exists(), "Frozen follow-up cannot be prepared again")
    OUT.mkdir(parents=True, exist_ok=True)
    p0 = {r["id"]: r for r in read(BASE / "protocol.json")["sources"]}
    records0 = {r["id"]: r for r in read(BASE / "records.json")}
    sample_records = []
    for sid in IDS:
        row = p0[sid]
        x, y, w, h = row["roi"]
        d = OUT / "images" / sid
        d.mkdir(parents=True, exist_ok=True)
        core = img(ref(None, row["inputs"]["scratch_outline"]), False)
        full_base = img(ref(None, row["inputs"]["mask_core"]), False)
        orig = img(ref(None, row["inputs"]["original"]))
        require(core.shape == (h, w) and orig.shape[:2] == full_base.shape, sid)
        Image.fromarray(orig[y:y + h, x:x + w]).save(d / "original_crop.png")
        Input = {"original": asset(ref(None, row["inputs"]["original"])),
                 "core": asset(ref(None, row["inputs"]["scratch_outline"])),
                 "full_base_mask": asset(ref(None, row["inputs"]["mask_core"])),
                 "auto_telea": asset(ref(None, row["inputs"]["telea"])),
                 "core_telea": asset(ref(None, records0[sid]["outputs"]["v2_core_telea"])),
                 "guard_1px_telea": asset(ref(None, records0[sid]["outputs"]["v2_guard_1px_telea"]))}
        masks = {}
        for radius in RADII:
            local = expanded(core, radius)
            full = full_base.copy()
            full[y:y + h, x:x + w][local > 0] = 255
            path = d / f"mask_plus{radius}.png"
            Image.fromarray(full).save(path)
            masks[f"plus{radius}"] = asset(path)
            overlay = orig[y:y + h, x:x + w].copy()
            added = (local > 0) & (core == 0)
            overlay[added] = np.rint(.45 * overlay[added] + .55 * np.array([251, 164, 45])).astype(np.uint8)
            overlay[core > 0] = np.rint(.35 * overlay[core > 0] + .65 * np.array([253, 51, 69])).astype(np.uint8)
            Image.fromarray(overlay).save(d / f"overlay_plus{radius}.png")
        sample_records.append({"id": sid, "source": row["source"], "roi": row["roi"],
                               "description": row["description"], "inputs": Input, "masks": masks})
    p = {
        "name": OUT.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "samples": sample_records,
        "method": {"repair": "OpenCV INPAINT_TELEA", "telea_radius_native_pixels": TELEA_RADIUS,
                   "all_repairs_on_full_native_photo": True,
                   "source_scratch_outline": "unchanged frozen v2 assistant polygons",
                   "support_dilation_native_pixels": list(RADII),
                   "mask_definition": "v2 full-image core intervention mask OR dilation of only the selected local scratch outline"},
        "purpose": "Separate residual due to insufficient repair support from residual that remains even when support grows; inspect smoothing and nearby normal texture as guardrails.",
        "status_of_expanded_masks": "diagnostic repair-support hypotheses, not revised damage labels or training ground truth",
        "limitations": ["Three previously viewed photos and only one preselected native crop each",
                        "No pristine reference or independent labels; results are visual diagnostics",
                        "Added support may erase real texture; fewer bright pixels alone is not success"],
        "fixed_files": {"../../../scripts/diagnostics/real_boundary_width_followup.py": sha(__file__),
                        "../real_scratch_boundary_v2_telea_20261022/protocol.json": sha(BASE / "protocol.json"),
                        "../real_scratch_boundary_v2_telea_20261022/records.json": sha(BASE / "records.json")}
    }
    write(OUT / "protocol.json", p)
    check_protocol()
    print("Prepared frozen width hypotheses for R03, R10 and R14.")


def check_protocol():
    p = read(OUT / "protocol.json")
    for name, digest in p["fixed_files"].items():
        require(sha(OUT / name) == digest, f"Frozen file changed: {name}")
    for row in p["samples"]:
        require(sha(ROOT / row["source"]["image_path"]) == row["source"]["export_sha256"],
                f"Source changed: {row['id']}")
        for key, a in {**row["inputs"], **row["masks"]}.items():
            require(sha(OUT / a["path"]) == a["sha256"], f"Input changed: {row['id']} {key}")
    return p


def run():
    p = check_protocol()
    require(not (OUT / "records.json").exists(), "This run is already recorded")
    cv2.setNumThreads(1)
    records = []
    for row in p["samples"]:
        sid = row["id"]
        x, y, w, h = row["roi"]
        orig = img(OUT / row["inputs"]["original"]["path"])
        d = OUT / "images" / sid
        outputs = {}
        for radius in RADII:
            key = f"plus{radius}"
            mask = img(OUT / row["masks"][key]["path"], False)
            result = cv2.inpaint(orig, mask, TELEA_RADIUS, cv2.INPAINT_TELEA)
            result[mask == 0] = orig[mask == 0]
            path = d / f"telea_{key}.png"
            Image.fromarray(result).save(path)
            Image.fromarray(result[y:y + h, x:x + w]).save(d / f"telea_{key}_crop.png")
            outputs[key] = asset(path)
        records.append({"id": sid, "outputs": outputs})
        print(f"{sid}: plus2 and plus4 full-photo Telea complete", flush=True)
    write(OUT / "records.json", records)
    write(OUT / "complete.json", {"status": "complete", "sources": len(records),
                                  "new_outputs": 2 * len(records),
                                  "protocol_sha256": sha(OUT / "protocol.json"),
                                  "records_sha256": sha(OUT / "records.json")})
    render()
    verify()


def render():
    p = check_protocol()
    records = {r["id"]: r for r in read(OUT / "records.json")}
    visual = read(OUT / "visual_review.json") if (OUT / "visual_review.json").exists() else {}
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    items = [
        ("原图", "original_crop.png"),
        ("红色原划痕，橙色扩 4 像素", "overlay_plus4.png"),
        ("原轮廓 + Telea", "core_telea_crop.png"),
        ("扩 1 像素 + Telea", "guard_1px_telea_crop.png"),
        ("扩 2 像素 + Telea", "telea_plus2_crop.png"),
        ("扩 4 像素 + Telea", "telea_plus4_crop.png")
    ]
    cards = []
    for row in p["samples"]:
        sid = row["id"]
        d = OUT / "images" / sid
        x, y, w, h = row["roi"]
        for key, filename in (("core_telea", "core_telea_crop.png"),
                              ("guard_1px_telea", "guard_1px_telea_crop.png")):
            ref0 = row["inputs"][key]
            Image.fromarray(img(OUT / ref0["path"])[y:y + h, x:x + w]).save(d / filename)
        imgs = [img(d / filename) for _, filename in items]
        scale = 3
        panel_w = w * scale + 20
        panel_h = h * scale + 30
        board = Image.new("RGB", (panel_w * 2, panel_h * 3), (19, 27, 38))
        painter = ImageDraw.Draw(board)
        for n, (picture, (caption, _)) in enumerate(zip(imgs, items)):
            px, py = (n % 2) * panel_w, (n // 2) * panel_h
            painter.text((px + 4, py + 2), f"{sid} · {caption}", font=font, fill=(245, 250, 255))
            board.paste(Image.fromarray(picture).resize((w * scale, h * scale), Image.Resampling.NEAREST),
                        (px, py + 26))
        board.save(d / "comparison.png")
        figures = "".join(
            f'<figure><figcaption>{html.escape(caption)}</figcaption><a href="images/{sid}/{filename}">'
            f'<img loading="lazy" src="images/{sid}/{filename}" alt="{sid} {html.escape(caption)}"></a></figure>'
            for caption, filename in items)
        core = img(OUT / row["inputs"]["core"]["path"], False)
        p2 = img(OUT / row["masks"]["plus2"]["path"], False)[y:y + h, x:x + w]
        p4 = img(OUT / row["masks"]["plus4"]["path"], False)[y:y + h, x:x + w]
        old = img(OUT / row["inputs"]["full_base_mask"]["path"], False)[y:y + h, x:x + w]
        note = html.escape(visual.get("notes", {}).get(sid, "待逐图核查残留和背景纹理。"))
        cards.append(f'<article id="{sid}"><h2>{sid} · {html.escape(row["description"])}</h2>'
                     f'<p class="meta">原生局部 {w} × {h} 像素 · 相对上一版修复掩码新增：'
                     f'扩 2 像素 {int(np.count_nonzero((p2 > 0) & (old == 0))):,}；'
                     f'扩 4 像素 {int(np.count_nonzero((p4 > 0) & (old == 0))):,} 像素。'
                     f'原划痕标注 {int(np.count_nonzero(core)):,} 像素，始终未变。</p>'
                     f'<div class="figures">{figures}</div><p class="judgment">{note}</p>'
                     f'<p><a href="images/{sid}/comparison.png">打开六图对照</a> · '
                     f'<a href="images/{sid}/mask_plus2.png">扩 2 像素掩码</a> · '
                     f'<a href="images/{sid}/mask_plus4.png">扩 4 像素掩码</a></p></article>')
    conclusion = html.escape(visual.get("conclusion_zh", "四组固定参数 Telea 结果已经生成，待检查。"))
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>划痕修复范围宽度诊断 · R03/R10/R14</title><style>
:root{font-family:system-ui,"Microsoft YaHei",sans-serif;color-scheme:dark;background:#101823;color:#e8eff7}body{margin:0}main{max-width:1300px;margin:auto;padding:28px 24px 90px}
h1{font-size:clamp(1.8rem,3vw,2.65rem)}h2{margin-top:0}.lead{font-size:1.08rem;line-height:1.75}.meta{color:#a8b9c9}
.notice{padding:16px 18px;background:#19323d;border-left:4px solid #62d3e8;line-height:1.7}a{color:#88def4}nav{display:flex;gap:10px;margin:24px 0}nav a{background:#253849;padding:9px 13px;border-radius:7px}
article{border-top:1px solid #364556;padding:25px 0}.figures{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
figure{margin:0;padding:12px;background:#182638;border-radius:8px}figcaption{font-weight:650;margin-bottom:8px}img{display:block;width:100%;height:auto;image-rendering:pixelated}
.judgment{padding:14px 16px;background:#1c313d;line-height:1.8}details{line-height:1.7}@media(max-width:720px){.figures{grid-template-columns:1fr}}</style>
<main><p class="meta">PHOTOREVIVAL · 固定 Telea 的掩码宽度诊断</p><h1>划痕再扩宽，残留会消失吗？</h1>
<p class="lead">同一张完整原生照片、同一个 Telea 半径 3，保持已经描出的划痕轮廓不变；只让修复范围沿轮廓外扩 0、1、2、4 像素。比较 R03、R10、R14 的亮点与暗斑，也观察周围纹理被抹平多少。</p>
<div class="notice"><b>扩宽只是假设。</b>原轮廓与额外修复范围分别保存；扩出的像素不是新划痕标注，不用于训练。照片没有干净原件，残线变少不能单独证明修得更真实。R10 和 R14 的碎裂区域仍有不确定部分。</div>
<p class="lead">''' + conclusion + '''</p><nav>''' + ''.join(f'<a href="#{sid}">{sid}</a>' for sid in IDS) + '''</nav>''' + ''.join(cards) + '''
<details><summary>来源与核验</summary><p>原图、新划痕轮廓、0/1 像素 Telea 输出来自 <a href="../real_scratch_boundary_v2_telea_20261022/index.html">上一轮六处核查</a>。本轮只新增 2/4 像素两种修复范围，原尺寸运行；二值掩码以外严格保留原图。所有其他掩码像素沿用冻结的上一轮。</p><p><a href="protocol.json">固定方案</a> · <a href="records.json">输出记录</a> · <a href="verification.json">检查结果</a></p></details></main></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"Rendered: {OUT / 'index.html'}")


def verify():
    p = check_protocol()
    records = {r["id"]: r for r in read(OUT / "records.json")}
    require(set(records) == set(IDS), "Missing records")
    summary = []
    replay_count = 0
    for row in p["samples"]:
        sid = row["id"]
        x, y, w, h = row["roi"]
        d = OUT / "images" / sid
        orig = img(OUT / row["inputs"]["original"]["path"])
        core = img(OUT / row["inputs"]["core"]["path"], False)
        m0 = img(OUT / row["inputs"]["full_base_mask"]["path"], False)
        previous = m0
        row_summary = {"id": sid, "source_outline_pixels_unchanged": int(np.count_nonzero(core))}
        for radius in RADII:
            key = f"plus{radius}"
            m = img(OUT / row["masks"][key]["path"], False)
            expected = m0.copy()
            expected[y:y + h, x:x + w][expanded(core, radius) > 0] = 255
            require(np.array_equal(m, expected) and m.shape == orig.shape[:2], f"Mask recomposition: {sid} {key}")
            require(np.all(m[previous > 0] == 255), f"Mask not nested: {sid} {key}")
            previous = m
            output_ref = records[sid]["outputs"][key]
            require(sha(OUT / output_ref["path"]) == output_ref["sha256"], f"Output hash: {sid} {key}")
            result = img(OUT / output_ref["path"])
            require(result.shape == orig.shape and np.array_equal(result[m == 0], orig[m == 0]),
                    f"Outside-mask write: {sid} {key}")
            require(np.array_equal(img(d / f"telea_{key}_crop.png"), result[y:y + h, x:x + w]),
                    f"Crop mismatch: {sid} {key}")
            replay = cv2.inpaint(orig, m, TELEA_RADIUS, cv2.INPAINT_TELEA)
            replay[m == 0] = orig[m == 0]
            require(np.array_equal(replay, result), f"Telea replay mismatch: {sid} {key}")
            replay_count += 1
            row_summary[f"{key}_added_mask_pixels"] = int(np.count_nonzero((m > 0) & (m0 == 0)))
        summary.append(row_summary)
    complete = read(OUT / "complete.json")
    require(complete["status"] == "complete" and complete["sources"] == 3
            and complete["new_outputs"] == 6 and complete["protocol_sha256"] == sha(OUT / "protocol.json")
            and complete["records_sha256"] == sha(OUT / "records.json"), "Incomplete run")
    page = (OUT / "index.html").read_text(encoding="utf-8")
    links = re.findall(r'(?:src|href)="([^"]+)"', page)
    for link in links:
        if link.startswith("#"):
            require(f'id="{link[1:]}"' in page, f"Broken anchor: {link}")
        else:
            require((OUT / link).is_file() or link == "verification.json", f"Broken asset: {link}")
    result = {"status": "passed", "sources": 3, "new_full_photo_telea_outputs": 6,
              "independent_full_photo_replays": replay_count, "nested_mask_checks": 6,
              "outside_mask_preserved": True, "source_outlines_unmodified": True,
              "link_checks": len(links), "samples": summary,
              "protocol_sha256": sha(OUT / "protocol.json"), "records_sha256": sha(OUT / "records.json"),
              "report_sha256": sha(OUT / "index.html"),
              "browser_render": "not attempted; prior local-file restriction respected",
              "interpretation_limit": "No independent annotations or pristine reference; expansion is not a scratch label"}
    write(OUT / "verification.json", result)
    print(f"Verification passed: 3 sources and {replay_count} independently replayed full-photo Telea outputs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "render", "verify"))
    {"prepare": prepare, "run": run, "render": render, "verify": verify}[parser.parse_args().action]()
