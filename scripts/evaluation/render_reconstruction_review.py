"""Render preregistered reconstruction-LoRA review sheets after evaluation.

CPU only. The original images and frozen experiment files are never rewritten.
Each sheet contains six whole images and the same mask-selected96x96 detail.
No prediction scores influence image selection or crop coordinates.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/reconstruction_lora_pilot_20261017"
DESTINATION = OUT / "visual_review"
METHODS = ("old", "noise", "reconstruction")
SEEDS = (42, 817)
CROP_SIDE = 96
PANEL_SIDE = 288
LABELS = ("配对参考", "破损输入", "Telea", "旧 LoRA · 429步", "A · 继续噪声训练", "B · 增加重建监督")
RULE = "Among all native-coordinate96x96 windows, maximize original binary-mask support pixels; ties choose smallest y then smallest x. Same crop for all six columns; no output/metric-based selection."


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def local(value):
    path = (ROOT / value).resolve()
    path.relative_to(ROOT.resolve())
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def record_path(row, method, seed):
    suffix = method if seed is None else f"{method}__seed{seed}"
    return OUT / "predictions" / row["id"] / suffix / "record.json"


def load_plan():
    p = read(OUT / "protocol.json")
    if sha(OUT / "protocol.json") != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Frozen protocol hash mismatch")
    rows = [row for row in p["samples"] if row["group"] == "dev"]
    if len(rows) != 36 or len({row["source_id"] for row in rows}) != 12:
        raise ValueError("Unexpected development scope")
    missing = [relative(record_path(row, method, seed)) for row in rows
               for method, seeds in [("input", (None,)), ("telea", (None,)), *[(method, SEEDS) for method in METHODS]]
               for seed in seeds if not record_path(row, method, seed).is_file()]
    if missing:
        raise RuntimeError(f"Wait for all216 model records and72 references before rendering; missing{len(missing)}, first={missing[0]}")
    selection = p["preselected_visual_review"]
    if not selection["selection_before_training"] or len(selection["samples"]) != 3:
        raise ValueError("Three preregistered examples are required")
    lookup = {row["id"]: row for row in rows}
    chosen = []
    for item in selection["samples"]:
        row = lookup[item["id"]]
        if item["seed"] != 42 or item["level"] != "medium" or row["level"] != "medium" or item["source_id"] != row["source_id"]:
            raise ValueError("Visual preselection mismatch")
        chosen.append(row)
    if len({row["source_id"] for row in chosen}) != 3:
        raise ValueError("Repeated preselected source")
    return p, chosen


def load_picture(path, mode="RGB"):
    from PIL import Image
    with Image.open(path) as image:
        return image.convert(mode)


def fonts():
    from PIL import ImageFont
    choices = (Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/msyh.ttf"),
               Path("C:/Windows/Fonts/simhei.ttf"), Path("C:/Windows/Fonts/simsun.ttc"))
    font = next((path for path in choices if path.is_file()), None)
    if font is None:
        raise FileNotFoundError("A Chinese-capable local font is required for legible review labels")
    return font, {size: ImageFont.truetype(str(font), size) for size in (16, 18, 21, 26, 30)}


def selected_crop(mask):
    import numpy as np
    values = np.asarray(mask)
    if values.ndim != 2 or not np.isin(values, [0, 255]).all():
        raise ValueError("Crop selection requires the frozen original binary mask")
    h, w = values.shape
    if min(w, h) < CROP_SIDE:
        raise ValueError("Native images must fit a96x96 crop")
    binary = (values > 0).astype(np.int64)
    summed = np.pad(binary, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    counts = (summed[CROP_SIDE:, CROP_SIDE:] - summed[:-CROP_SIDE, CROP_SIDE:]
              - summed[CROP_SIDE:, :-CROP_SIDE] + summed[:-CROP_SIDE, :-CROP_SIDE])
    y, x = np.unravel_index(int(np.argmax(counts)), counts.shape)
    coordinates = [int(x), int(y), int(x + CROP_SIDE), int(y + CROP_SIDE)]
    return coordinates, int(counts[y, x])


def checked_inputs(row):
    metadata = []
    for role in ("clean", "degraded", "mask"):
        path = local(row[role + "_path"])
        digest = sha(path)
        if digest != row[role + "_sha256"]:
            raise ValueError(f"Original input changed: {row['id']} {role}")
        metadata.append(dict(role=role, path=relative(path), sha256=digest))
    images = [load_picture(local(row[role + "_path"])) for role in ("clean", "degraded")]
    mask = load_picture(local(row["mask_path"]), "L")
    for method in ("telea", *METHODS):
        path = record_path(row, method, None if method == "telea" else 42)
        record = read(path)
        if (record["id"], record["source_id"], record["method"], record["seed"]) != (
                row["id"], row["source_id"], method, None if method == "telea" else 42):
            raise ValueError("Prediction record identity differs from preregistration")
        output = record["outputs"]["writeback"]
        image_path = local(output["path"])
        if sha(image_path) != output["sha256"]:
            raise ValueError(f"Prediction image changed: {image_path}")
        images.append(load_picture(image_path))
        metadata.append(dict(role=method, path=relative(image_path), sha256=output["sha256"],
                             record_path=relative(path), record_sha256=sha(path)))
    if any(image.size != mask.size for image in images):
        raise ValueError("Native-coordinate images are not aligned")
    return images, mask, metadata


def render_sheet(row, images, mask, selected, font_set):
    from PIL import Image, ImageDraw
    crop, support_pixels = selected
    margin, gutter = 24, 12
    width = margin * 2 + len(images) * PANEL_SIDE + (len(images) - 1) * gutter
    canvas = Image.new("RGB", (width, 890), "#f3f5f8")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 16), "SDXL＋LoRA 重建监督小试 · 训练前预选样本", font=font_set[30], fill="#17212d")
    draw.text((margin, 60), f"{row['source_id']} / {row['id']} / seed42", font=font_set[21], fill="#435369")
    draw.text((margin, 95), "全图：蓝框标出下排使用的相同原图坐标；所有列使用相同显示缩放。", font=font_set[18], fill="#435369")
    whole_y, detail_y = 158, 535
    native_w, native_h = mask.size
    fit = min(PANEL_SIDE / native_w, PANEL_SIDE / native_h)
    preview_size = (round(native_w * fit), round(native_h * fit))
    for index, (label, image) in enumerate(zip(LABELS, images)):
        x = margin + index * (PANEL_SIDE + gutter)
        draw.text((x, 126), label, font=font_set[21], fill="#17212d")
        draw.rectangle((x, whole_y, x + PANEL_SIDE - 1, whole_y + PANEL_SIDE - 1), fill="white", outline="#ccd3dd")
        preview = image.resize(preview_size, Image.Resampling.LANCZOS)
        offset_x = x + (PANEL_SIDE - preview.width) // 2
        offset_y = whole_y + (PANEL_SIDE - preview.height) // 2
        canvas.paste(preview, (offset_x, offset_y))
        box = [offset_x + round(crop[0] * preview.width / native_w), offset_y + round(crop[1] * preview.height / native_h),
               offset_x + round(crop[2] * preview.width / native_w) - 1, offset_y + round(crop[3] * preview.height / native_h) - 1]
        draw.rectangle(box, outline="#147cdb", width=2)
        draw.text((x, detail_y - 32), label, font=font_set[21], fill="#17212d")
        detail = image.crop(tuple(crop)).resize((PANEL_SIDE, PANEL_SIDE), Image.Resampling.NEAREST)
        canvas.paste(detail, (x, detail_y))
        draw.rectangle((x, detail_y, x + PANEL_SIDE - 1, detail_y + PANEL_SIDE - 1), outline="#147cdb", width=1)
    draw.text((margin, 463), f"同坐标细节：原图96×96窗口 [x0,y0,x1,y1) = {crop}，按像素最近邻放大3倍。", font=font_set[21], fill="#17212d")
    draw.text((margin, 837), "选框仅依据原始二值mask：取覆盖破损像素最多的96×96窗口，平局取最上、最左。未按输出效果或指标选图。", font=font_set[18], fill="#435369")
    draw.text((margin, 863), "仅用于目视检查；全图预览使用LANCZOS缩放。配对参考、输入和所有模型原始文件均保持不变。", font=font_set[16], fill="#435369")
    return canvas


def render():
    p, chosen = load_plan()
    font_path, font_set = fonts()
    # Resolve and verify every selected input before writing any review output.
    prepared = []
    for row in chosen:
        images, mask, metadata = checked_inputs(row)
        prepared.append((row, images, mask, selected_crop(mask), metadata))
    DESTINATION.mkdir(parents=True, exist_ok=True)
    results = []
    for row, images, mask, selected, metadata in prepared:
        output = DESTINATION / (row["id"] + "__seed42.png")
        sheet = render_sheet(row, images, mask, selected, font_set)
        temporary = output.with_suffix(".tmp")
        sheet.save(temporary, "PNG")
        temporary.replace(output)
        results.append(dict(id=row["id"], source_id=row["source_id"], seed=42, crop_box_xyxy_half_open=selected[0],
                            crop_side=CROP_SIDE, original_mask_pixels_inside_crop=selected[1], crop_selection_rule=RULE,
                            native_size=list(mask.size), sources=metadata,
                            output=dict(path=relative(output), sha256=sha(output), size=list(sheet.size))))
    manifest = dict(status="complete", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                    protocol_sha256=sha(OUT / "protocol.json"), renderer_sha256=sha(Path(__file__)),
                    font=dict(path=str(font_path), sha256=sha(font_path)), required_record_presence=dict(models=216, references=72),
                    preselection=p["preselected_visual_review"], columns=list(LABELS), crop_rule=RULE,
                    display=dict(whole_image="LANCZOS fit to288px panel; blue crop outline", detail="96px native crop enlarged3x with nearest-neighbor"),
                    prediction_metrics_used=False, originals_rewritten=False, sheets=results)
    write(DESTINATION / "manifest.json", manifest)
    cards = []
    for item in results:
        name = local(item["output"]["path"]).name
        cards.append(f'<section><h2>{html.escape(item["id"])}</h2><a href="{quote(name)}"><img src="{quote(name)}" alt="{html.escape(item["id"])}"></a></section>')
    document = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>预选目视对照</title>'
                '<style>body{font:16px/1.6 system-ui,sans-serif;margin:28px;color:#17212d;background:#f3f5f8}img{width:100%;height:auto}section{margin:28px 0}</style>'
                '<h1>预选三例 · 全图与相同坐标细节</h1><p>选图来自训练前冻结协议；细节位置只由原始破损mask决定，没有使用模型分数。</p>'
                '<p><a href="manifest.json">文件与坐标审计</a> · <a href="../index.html">完整实验报告</a></p>'
                + ''.join(cards) + '</html>')
    (DESTINATION / "index.html").write_text(document, encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    manifest = render()
    print(json.dumps(dict(status=manifest["status"], sheets=len(manifest["sheets"]), directory=relative(DESTINATION)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
