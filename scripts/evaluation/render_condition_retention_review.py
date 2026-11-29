"""Render the preregistered condition-retention review from saved images only.

No inference, enhancement or metric calculation. Figures are display resizes;
the original prediction files and recorded metrics are never modified.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/condition_retention_pilot_20261017"
FIGURES = OUT / "comparisons/preregistered_review"
PLAN_SHA = "6188431d2b831367c333544ca5e38048b1152f7411b541072eefbb178d2b8018"
PRIMARY_COLUMNS = (
    ("reference", "Reference source"), ("input", "Degraded input"),
    ("resize_only", "Resize only (256)"),
    ("lora_masked", "A: LoRA / masked condition"),
    ("lora_retained", "B: LoRA / retained condition"),
)
MEDIUM_COLUMNS = (
    *PRIMARY_COLUMNS[:3], ("base_masked", "Base / masked condition"),
    ("base_retained", "Base / retained condition"), *PRIMARY_COLUMNS[3:],
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {x}")))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local(value):
    path = (ROOT / value).resolve()
    path.relative_to(ROOT.resolve())
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def selection():
    plan_path = OUT / "preregistered_inference_plan.json"
    if sha(plan_path) != PLAN_SHA:
        raise ValueError("Preregistered review plan changed")
    plan = read(plan_path)
    protocol_path = OUT / "protocol.json"
    if sha(protocol_path) != plan["protocol_sha256"]:
        raise ValueError("Protocol changed")
    review = plan["visual_review_preselection"]
    if review != {
        "group": "pilot_holdout", "source_ids": ["lrp_img47", "lrp_img196", "lrp_img90"],
        "selection_reason": "First3 sources in previously frozen split SHA ranking",
        "levels": ["light", "medium", "heavy"], "seed": 42,
    }:
        raise ValueError("Unexpected visual selection; never select on output quality")
    rows = read(protocol_path)["samples"]
    selected = []
    for source in review["source_ids"]:
        for level in review["levels"]:
            matches = [r for r in rows if r["source_id"] == source and r["level"] == level
                       and r["group"] == review["group"]]
            if len(matches) != 1:
                raise ValueError(f"Expected one preselected sample: {source}/{level}")
            selected.append(matches[0])
    return plan, review, selected


def panel(row, method, seed):
    if method == "reference":
        path = local(row["clean_path"])
        expected = row["clean_sha256"]
        metrics = None
        record_info = None
    else:
        record_seed = None if method in {"input", "resize_only"} else seed
        name = method if record_seed is None else f"{method}__seed{record_seed}"
        record_path = OUT / "predictions" / row["group"] / row["id"] / name / "record.json"
        record = read(record_path)
        if (record["id"], record["source_id"], record["group"], record["level"], record["method"], record["seed"]) != (
            row["id"], row["source_id"], row["group"], row["level"], method, record_seed
        ):
            raise ValueError(f"Wrong record identity: {record_path}")
        output = record["outputs"]["writeback"]
        if output["size"] != row["original_size"]:
            raise ValueError(f"Expected native-size writeback: {record_path}")
        path, expected = local(output["path"]), output["sha256"]
        metrics = record["primary_metrics"]
        for key in ("full_psnr_db", "masked_mse", "full_ssim"):
            value = metrics[key]
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Invalid stored metric: {record_path}")
        record_info = dict(path=relative(record_path), sha256=sha(record_path))
    if sha(path) != expected:
        raise ValueError(f"Image hash mismatch: {path}")
    return dict(method=method, image_path=relative(path), image_sha256=expected,
                original_size=row["original_size"], metrics=metrics, record=record_info)


def font(size, bold=False):
    from PIL import ImageFont
    names = (["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/arialbd.ttf"] if bold else
             ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arial.ttf"])
    for name in names:
        if Path(name).is_file():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default(size=size)


def open_picture(panel_data):
    from PIL import Image, ImageOps
    with Image.open(local(panel_data["image_path"])) as image:
        result = ImageOps.exif_transpose(image).convert("RGB")
    if list(result.size) != panel_data["original_size"]:
        raise ValueError("Decoded image dimensions differ from the record")
    return result


def fitted_text(draw, xy, text, max_width, size=18, bold=False, fill="#253549"):
    while size > 11:
        f = font(size, bold)
        if draw.textbbox((0, 0), text, font=f)[2] <= max_width:
            break
        size -= 1
    draw.text(xy, text, font=f, fill=fill)


def render_job(job):
    from PIL import Image, ImageDraw, ImageOps
    width = job["width"]
    margin, gutter = 24, 12
    columns = job["columns"]
    cell_width = (width - 2 * margin - (len(columns) - 1) * gutter) // len(columns)
    image_width = cell_width - 2
    row_sizes = []
    for row in job["rows"]:
        w, h = row["original_size"]
        row_sizes.append(max(120, min(360, round(image_width * h / w))))
    title_height, column_height, row_label_height, caption_height, row_gap, footer_height = 112, 42, 34, 57, 20, 64
    height = title_height + column_height + sum(row_label_height + h + caption_height + row_gap for h in row_sizes) + footer_height
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 18), job["title"], font=font(29, True), fill="#172b3a")
    draw.text((margin, 60), "Preregistered visual review | seed 42 | native original-support writeback", font=font(18), fill="#33485a")
    draw.text((margin, 87), "Displayed metrics: full-image RGB PSNR (higher is better), damaged-support MSE (lower is better).", font=font(16), fill="#536779")
    for i, (_, title) in enumerate(columns):
        x = margin + i * (cell_width + gutter)
        draw.rectangle((x, title_height, x + cell_width, title_height + column_height - 7), fill="#eaf0f5")
        fitted_text(draw, (x + 7, title_height + 5), title, cell_width - 14, 18, True)
    y = title_height + column_height
    for row, image_height in zip(job["rows"], row_sizes):
        draw.text((margin, y + 3), row["label"], font=font(20, True), fill="#172b3a")
        y += row_label_height
        for i, data in enumerate(row["panels"]):
            x = margin + i * (cell_width + gutter)
            image = open_picture(data)
            shown = ImageOps.contain(image, (image_width, image_height), Image.Resampling.LANCZOS)
            draw.rectangle((x, y, x + cell_width - 1, y + image_height - 1), fill="#f0f1f2", outline="#d8dfe5")
            canvas.paste(shown, (x + (cell_width - shown.width) // 2, y + (image_height - shown.height) // 2))
            score = data["metrics"]
            if score is None:
                caption = "Reference source; not a generated image"
                detail = f'Native size: {image.width} x {image.height}'
            else:
                psnr = "perfect" if score["full_psnr_db"] is None else f'{score["full_psnr_db"]:.2f} dB'
                caption = f'PSNR {psnr} | mask MSE {score["masked_mse"]:.2f}'
                detail = f'SSIM {score["full_ssim"]:.4f}'
            fitted_text(draw, (x + 2, y + image_height + 5), caption, cell_width - 4, 16)
            fitted_text(draw, (x + 2, y + image_height + 29), detail, cell_width - 4, 15, fill="#576a79")
        y += image_height + caption_height + row_gap
    draw.line((margin, y, width - margin, y), fill="#cbd6df", width=1)
    draw.text((margin, y + 9), "A/B both use the full degraded image for initialization; only the extra image-condition branch differs.", font=font(16), fill="#33485a")
    draw.text((margin, y + 34), "No new inference, enhancement or scoring. Display resizes preserve aspect ratio; full-resolution files remain unchanged.", font=font(15), fill="#536779")
    FIGURES.mkdir(parents=True, exist_ok=True)
    target = FIGURES / job["filename"]
    canvas.save(target)
    return dict(path=relative(target), sha256=sha(target), size=list(canvas.size),
                columns=[m for m, _ in columns], rows=job["rows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-only", action="store_true", help="Skip the additional three-source medium-level 2x2 comparison")
    args = parser.parse_args()
    plan, review, selected = selection()
    jobs = []
    # Validate every needed record before writing any output figure.
    for source in review["source_ids"]:
        rows = []
        for row in selected:
            if row["source_id"] != source:
                continue
            rows.append(dict(id=row["id"], source_id=source, level=row["level"],
                             original_size=row["original_size"], label=row["level"].upper(),
                             panels=[panel(row, method, review["seed"]) for method, _ in PRIMARY_COLUMNS]))
        jobs.append(dict(title=f'{source} | Light / medium / heavy', filename=source + "__seed42.png",
                         width=1800, columns=PRIMARY_COLUMNS, rows=rows))
    if not args.main_only:
        rows = []
        for row in selected:
            if row["level"] == "medium":
                rows.append(dict(id=row["id"], source_id=row["source_id"], level=row["level"],
                                 original_size=row["original_size"], label=row["source_id"] + " | MEDIUM",
                                 panels=[panel(row, method, review["seed"]) for method, _ in MEDIUM_COLUMNS]))
        jobs.append(dict(title="Three preregistered sources | Medium level | Base and LoRA conditions",
                         filename="medium_three_sources__2x2__seed42.png", width=2240, columns=MEDIUM_COLUMNS, rows=rows))
    figures = [render_job(job) for job in jobs]
    manifest = dict(at=datetime.now().astimezone().isoformat(timespec="seconds"),
                    preregistered_plan_sha256=PLAN_SHA, protocol_sha256=plan["protocol_sha256"],
                    renderer_sha256=sha(Path(__file__)), selection=review, figures=figures,
                    display_only=True, metrics_recomputed=False, models_loaded=False,
                    note="Reference images only displayed. Source/output/record hashes checked; source files and metrics unchanged.")
    (FIGURES / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(figures=[f["path"] for f in figures], model_inference=False), ensure_ascii=False))


if __name__ == "__main__":
    main()
