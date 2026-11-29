"""Replay fixed automatic-mask thresholds on six previously viewed real photos."""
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
EVAL = ROOT / "artifacts/evaluations"
AUTO = EVAL / "real_photo_auto_repair_20261022"
REVIEW = EVAL / "real_scratch_boundary_v2_telea_20261022"
FRAG = EVAL / "real_fragment_check_20261022"
OUT = EVAL / "real_auto_mask_threshold_audit_20261022"
IDS = ("R03", "R04", "R05", "R10", "R14", "R16")
THRESHOLDS = (0.4, 0.6, 0.8)
RADIUS = 3


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset(path):
    return {"path": Path(os.path.relpath(path, OUT)).as_posix(), "sha256": digest(path)}


def actual(ref):
    path = OUT / ref["path"]
    assert path.is_file() and digest(path) == ref["sha256"], f"Input changed: {path}"
    return path


def image(path, mode="RGB"):
    with Image.open(path) as im:
        return np.asarray(im.convert(mode)).copy()


def response(path):
    with np.load(path) as archive:
        assert archive.files == ["response"]
        arr = archive["response"].copy()
    assert arr.dtype == np.float32 and arr.ndim == 2 and np.isfinite(arr).all()
    return arr


def repair(original, mask):
    result = cv2.inpaint(original, mask, RADIUS, cv2.INPAINT_TELEA)
    result[mask == 0] = original[mask == 0]
    return result


def score(mask, roi, old, new):
    x, y, w, h = roi
    crop = mask[y:y + h, x:x + w] > 0
    novel = new & ~old if new is not None else None
    return {
        "full_candidate_pixels": int(np.count_nonzero(mask)),
        "crop_candidate_pixels": int(np.count_nonzero(crop)),
        "crop_pixels": w * h,
        "reviewed_core_pixels": int(np.count_nonzero(old)),
        "reviewed_core_covered": int(np.count_nonzero(crop & old)),
        "new_fragment_pixels": None if new is None else int(np.count_nonzero(new)),
        "new_fragment_covered": None if new is None else int(np.count_nonzero(crop & new)),
        "fragment_outside_old_core_pixels": None if novel is None else int(np.count_nonzero(novel)),
        "fragment_outside_old_core_covered": None if novel is None else int(np.count_nonzero(crop & novel)),
    }


def check_protocol():
    p = read(OUT / "protocol.json")
    assert p["ids"] == list(IDS) and p["thresholds"] == list(THRESHOLDS)
    assert p["radius"] == RADIUS and digest(__file__) == p["script_sha256"]
    for row in p["cases"]:
        for ref in row["inputs"].values():
            actual(ref)
    return p


def plan():
    v2 = {r["id"]: r for r in read(REVIEW / "protocol.json")["sources"]}
    rows = []
    for sid in IDS:
        ar = read(AUTO / "images" / sid / "record.json")
        dr = AUTO / "images" / sid
        vr = REVIEW / "images" / sid
        inputs = {name: asset(dr / filename) for name, filename in (
            ("original", "original.png"), ("response", "response.npz"),
            ("automatic_mask_04", "mask.png"), ("automatic_telea_04", "repaired.png"))}
        inputs["reviewed_core"] = asset(vr / "positive_and_unknown.png")
        inputs["reviewed_outline"] = asset(vr / "scratch_outline.png")
        if sid in ("R10", "R14"):
            inputs["new_fragments"] = asset(FRAG / "images" / sid / "new_fragment_positive.png")
        rows.append({"id": sid, "roi": v2[sid]["roi"], "source": ar["source"],
                     "inputs": inputs})
    return {
        "name": OUT.name, "created_at": datetime.now(timezone.utc).isoformat(),
        "ids": list(IDS), "thresholds": list(THRESHOLDS), "radius": RADIUS,
        "script_sha256": digest(__file__), "cases": rows,
        "detector": "Archived local-unet-overlap-v1 float32 response on complete native RGB photographs; no new inference or training",
        "repair": "OpenCV INPAINT_TELEA, radius 3 native pixels, hard original writeback outside each predicted binary mask",
        "scope": "Already viewed cases only. Assistant-reviewed core and later additions are exploratory positive supports, not independent ground truth. Unreviewed pixels are unknown, not negatives. No threshold selection or deployment.",
    }


def render():
    p = check_protocol()
    records = {r["id"]: r for r in read(OUT / "records.json")}
    visual_path = OUT / "visual_review.json"
    visual = read(visual_path) if visual_path.exists() else {}
    cards = []
    for row in p["cases"]:
        sid = row["id"]
        rec = records[sid]
        stat = rec["thresholds"]
        trs = []
        for t in THRESHOLDS:
            key = str(t)
            s = stat[key]["stats"]
            crop_pct = 100 * s["crop_candidate_pixels"] / s["crop_pixels"]
            core_pct = 100 * s["reviewed_core_covered"] / s["reviewed_core_pixels"]
            new_pct = ("—" if s["new_fragment_pixels"] is None else
                       f'{100 * s["new_fragment_covered"] / s["new_fragment_pixels"]:.1f}%')
            trs.append(f'<tr><td>{t:.1f}</td><td>{crop_pct:.1f}%</td><td>{core_pct:.1f}%</td><td>{new_pct}</td></tr>')
        figures = [f'<figure><figcaption>原图</figcaption><a href="images/{sid}/original_crop.png"><img src="images/{sid}/original_crop.png" alt="{sid} 原图"></a></figure>']
        for t in THRESHOLDS:
            key = str(t).replace(".", "")
            figures.append(f'<figure><figcaption>阈值 {t:.1f} · 自动掩码</figcaption><a href="images/{sid}/overlay_{key}.png"><img loading="lazy" src="images/{sid}/overlay_{key}.png" alt="{sid} {t:.1f} 掩码"></a></figure>')
            figures.append(f'<figure><figcaption>阈值 {t:.1f} · Telea 修复</figcaption><a href="images/{sid}/repaired_{key}_crop.png"><img loading="lazy" src="images/{sid}/repaired_{key}_crop.png" alt="{sid} {t:.1f} 修复"></a></figure>')
        note = html.escape(visual.get("notes", {}).get(sid, "待核查：划痕保留、涂抹和正常结构。"))
        links = " · ".join(f'<a href="{stat[str(t)]["repaired"]["path"]}">{t:.1f} 整张修复</a>' for t in THRESHOLDS)
        cards.append(f'<article id="{sid}"><h2>{sid}</h2><p><a href="images/{sid}/comparison.png">四图放大对照</a> · {links}</p>'
                     f'<table><thead><tr><th>阈值</th><th>局部候选面积</th><th>既有助手标记覆盖</th><th>新增碎片覆盖</th></tr></thead><tbody>{"".join(trs)}</tbody></table>'
                     f'<div class="gallery">{"".join(figures)}</div><p class="note">{note}</p></article>')
    conclusion = html.escape(visual.get("conclusion_zh", "已生成固定阈值对照，等待逐图视觉核查。"))
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>真实照片自动掩码阈值诊断</title><style>
:root{font-family:system-ui,"Microsoft YaHei",sans-serif;color-scheme:dark;background:#111925;color:#e9f1f7}body{margin:0}main{max-width:1250px;margin:auto;padding:24px 22px 75px}
h1{font-size:clamp(1.8rem,3vw,2.5rem)}p{line-height:1.7}a{color:#8ce0f4}nav{display:flex;flex-wrap:wrap;gap:12px;padding:15px 0}nav a{background:#263a49;padding:8px 12px;border-radius:7px}
article{border-top:1px solid #3b5062;margin-top:25px;padding-top:16px}table{border-collapse:collapse;margin:15px 0;min-width:min(100%,700px)}th,td{text-align:left;border-bottom:1px solid #3c4f60;padding:9px 12px}
.gallery{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.gallery figure{margin:0;padding:10px;background:#192a39;border-radius:8px}.gallery img{display:block;width:100%;image-rendering:pixelated}
.note,.lead{padding:13px 15px;background:#1b3441;border-radius:7px}@media(max-width:740px){.gallery{grid-template-columns:1fr}}
</style><main><h1>自动掩码：收窄能减少涂抹吗？</h1>
<p>六张此前已查看的真实照片，复用保存的自动检测响应；阈值固定为 0.4、0.6、0.8。每档都用相同原图和 Telea 半径 3 做完整照片修复，没有新训练或手工改自动掩码。</p>
<p class="lead">''' + conclusion + '''</p>
<p>“助手标记覆盖”只描述自动掩码与此前手绘正区域的重合，不是独立划痕召回率；其他像素未被确认为正常，候选面积不是误检率。所有照片和标记此前已被查看，不能用这六张选择正式阈值。</p>
<nav>''' + ''.join(f'<a href="#{sid}">{sid}</a>' for sid in IDS) + '''</nav>''' + ''.join(cards) + '''
<p><a href="protocol.json">固定方案</a> · <a href="records.json">逐图数据</a> · <a href="verification.json">回放核验</a></p></main></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"Rendered: {OUT / 'index.html'}")


def run():
    assert not (OUT / "protocol.json").exists(), "Experiment already frozen"
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "protocol.json", plan())
    p = check_protocol()
    cv2.setNumThreads(1)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    records = []
    for row in p["cases"]:
        sid = row["id"]
        x, y, w, h = row["roi"]
        inp = {k: actual(v) for k, v in row["inputs"].items()}
        original = image(inp["original"])
        resp = response(inp["response"])
        baseline = image(inp["automatic_mask_04"], "L")
        baseline_repair = image(inp["automatic_telea_04"])
        old = image(inp["reviewed_core"], "L") == 1
        old_outline = image(inp["reviewed_outline"], "L") > 0
        new = image(inp["new_fragments"], "L") > 0 if "new_fragments" in inp else None
        assert original.shape[:2] == resp.shape == baseline.shape
        assert old.shape == (h, w) and np.array_equal(old_outline, old)
        assert new is None or new.shape == (h, w)
        assert np.array_equal((resp >= THRESHOLDS[0]).astype(np.uint8) * 255, baseline)
        assert np.array_equal(repair(original, baseline), baseline_repair)
        d = OUT / "images" / sid
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(original[y:y + h, x:x + w]).save(d / "original_crop.png")
        rec = {"id": sid, "thresholds": {}}
        repairs = []
        last_mask = None
        for t in THRESHOLDS:
            key = str(t).replace(".", "")
            mask = ((resp >= t).astype(np.uint8) * 255)
            assert last_mask is None or np.all(mask <= last_mask)
            last_mask = mask
            result = repair(original, mask)
            if t == 0.4:
                assert np.array_equal(mask, baseline) and np.array_equal(result, baseline_repair)
                mask_path, repair_path = inp["automatic_mask_04"], inp["automatic_telea_04"]
            else:
                mask_path, repair_path = d / f"mask_{key}.png", d / f"repaired_{key}.png"
                Image.fromarray(mask).save(mask_path)
                Image.fromarray(result).save(repair_path)
            crop = original[y:y + h, x:x + w]
            mcrop = mask[y:y + h, x:x + w] > 0
            overlay = crop.copy()
            overlay[mcrop] = np.rint(0.43 * crop[mcrop] + 0.57 * np.array([250, 55, 70])).astype(np.uint8)
            Image.fromarray(overlay).save(d / f"overlay_{key}.png")
            Image.fromarray(result[y:y + h, x:x + w]).save(d / f"repaired_{key}_crop.png")
            repairs.append((t, result[y:y + h, x:x + w]))
            rec["thresholds"][str(t)] = {"mask": asset(mask_path), "repaired": asset(repair_path),
                                           "stats": score(mask, row["roi"], old, new),
                                           "changed_full_pixels": int(np.count_nonzero(np.any(result != original, axis=2)))}
        z = 3
        cw, ch = w * z + 12, h * z + 27
        board = Image.new("RGB", (cw * 2, ch * 2), (16, 27, 38))
        draw = ImageDraw.Draw(board)
        panels = [("原图", original[y:y + h, x:x + w])] + [(f"自动阈值 {t:.1f}", a) for t, a in repairs]
        for i, (label, im) in enumerate(panels):
            bx, by = (i % 2) * cw, (i // 2) * ch
            draw.text((bx + 2, by + 2), f"{sid} {label}", font=font, fill=(245, 249, 255))
            board.paste(Image.fromarray(im).resize((w * z, h * z), Image.Resampling.NEAREST), (bx, by + 24))
        board.save(d / "comparison.png")
        records.append(rec)
        a, b = rec["thresholds"]["0.4"]["stats"], rec["thresholds"]["0.8"]["stats"]
        print(f'{sid}: crop candidate {a["crop_candidate_pixels"]} -> {b["crop_candidate_pixels"]}; '
              f'core overlap {a["reviewed_core_covered"]} -> {b["reviewed_core_covered"]}', flush=True)
    write(OUT / "records.json", records)
    render()
    verify()


def verify():
    p = check_protocol()
    recs = {r["id"]: r for r in read(OUT / "records.json")}
    assert set(recs) == set(IDS)
    replays = 0
    for row in p["cases"]:
        sid = row["id"]
        x, y, w, h = row["roi"]
        inp = {k: actual(v) for k, v in row["inputs"].items()}
        original = image(inp["original"])
        resp = response(inp["response"])
        old = image(inp["reviewed_core"], "L") == 1
        new = image(inp["new_fragments"], "L") > 0 if "new_fragments" in inp else None
        assert np.array_equal(image(OUT / "images" / sid / "original_crop.png"), original[y:y + h, x:x + w])
        masks = []
        for t in THRESHOLDS:
            key = str(t).replace(".", "")
            entry = recs[sid]["thresholds"][str(t)]
            mask = image(actual(entry["mask"]), "L")
            result = image(actual(entry["repaired"]))
            assert np.array_equal(mask, (resp >= t).astype(np.uint8) * 255)
            assert np.array_equal(result, repair(original, mask))
            assert np.array_equal(result[mask == 0], original[mask == 0])
            assert entry["stats"] == score(mask, row["roi"], old, new)
            assert entry["changed_full_pixels"] == int(np.count_nonzero(np.any(result != original, axis=2)))
            assert np.array_equal(image(OUT / "images" / sid / f"repaired_{key}_crop.png"), result[y:y + h, x:x + w])
            masks.append(mask)
            replays += 1
        assert np.all(masks[2] <= masks[1]) and np.all(masks[1] <= masks[0])
    page = (OUT / "index.html").read_text(encoding="utf-8")
    links = re.findall(r'(?:href|src)="([^"]+)"', page)
    for link in links:
        if link.startswith("#"):
            assert f'id="{link[1:]}"' in page
        else:
            assert (OUT / link).is_file() or link == "verification.json", link
    result = {"status": "passed", "sources": len(IDS), "thresholds": list(THRESHOLDS),
              "independent_full_photo_replays": replays, "new_full_photo_repairs": 12,
              "saved_response_reused": True, "baseline_mask_and_telea_exact": True,
              "nested_masks": True, "outside_mask_original_preserved": True,
              "assistant_support_is_not_ground_truth": True, "links_checked": len(links),
              "protocol_sha256": digest(OUT / "protocol.json"),
              "records_sha256": digest(OUT / "records.json"),
              "report_sha256": digest(OUT / "index.html")}
    write(OUT / "verification.json", result)
    print(f"Verification passed: {len(IDS)} sources, {replays} full-photo repair replays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "render", "verify"))
    {"run": run, "render": render, "verify": verify}[parser.parse_args().action]()
