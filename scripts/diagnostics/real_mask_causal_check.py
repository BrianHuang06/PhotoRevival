"""Six real-photo local mask interventions, keeping both repair models frozen."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.evaluation import preview_real_photo_own_model as own

OUT = ROOT / "artifacts/evaluations/real_mask_causal_check_20261022"
SELECTION = [
    {"id": "R03", "roi": [540, 720, 128, 128], "description": "斜向亮划痕穿过深色衣料"},
    {"id": "R04", "roi": [143, 104, 128, 160], "description": "背景上的深色细划痕，避开头发与脸"},
    {"id": "R05", "roi": [430, 535, 128, 128], "description": "右侧衣料上的细亮划痕，衣缝另外核查"},
    {"id": "R10", "roi": [100, 760, 128, 128], "description": "裙摆及背景上的局部线状破损"},
    {"id": "R14", "roi": [280, 748, 160, 150], "description": "下部衣料上交叉的亮划痕"},
    {"id": "R16", "roi": [0, 360, 160, 160], "description": "窗帘上的横向亮划痕"},
]


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    require(not (OUT / "protocol.json").exists(), "Frozen experiment cannot be prepared again")
    prior = {r["sample_id"]: r for r in read(own.BASE / "records.json")}
    selection = []
    for row in SELECTION:
        original = own.rgb(ROOT / prior[row["id"]]["source"]["image_path"])
        x, y, w, h = row["roi"]
        crop = original[y:y + h, x:x + w]
        require(crop.shape == (h, w, 3), "Invalid viewing window")
        directory = OUT / "images" / row["id"]
        directory.mkdir(parents=True, exist_ok=True)
        Image.fromarray(crop).save(directory / "original_crop.png")
        # Inspection magnification only; all masks and repair inputs remain native resolution.
        enlarged = Image.fromarray(crop).resize((w * 4, h * 4), Image.Resampling.NEAREST)
        enlarged.save(directory / "inspection_4x.png")
        grid = enlarged.copy()
        draw = ImageDraw.Draw(grid)
        for xx in range(0, w, 16):
            draw.line((xx * 4, 0, xx * 4, h * 4), fill=(65, 145, 180), width=1)
            draw.text((xx * 4 + 2, 1), str(xx), fill=(255, 230, 90))
        for yy in range(0, h, 16):
            draw.line((0, yy * 4, w * 4, yy * 4), fill=(65, 145, 180), width=1)
            draw.text((1, yy * 4 + 2), str(yy), fill=(255, 230, 90))
        grid.save(directory / "coordinate_grid.png")
        selection.append(dict(row, source=prior[row["id"]]["source"],
                              original_crop_sha256=sha(directory / "original_crop.png")))
    write(OUT / "selection.json", dict(
        selected_at=datetime.now(timezone.utc).isoformat(), samples=selection,
        scope="Six unique photos; one complete local viewing window per photo, not full-image ground truth",
        provenance="Original pixels inspected; all sources were exposed in previous experiments; not a blind benchmark",
        annotation="assistant visual review, not independently confirmed human ground truth",
        uncertainty="ambiguous structures and non-target dust/texture may be ignored; ignore pixels retain the same auto mask in both conditions",
        intervention="replace the automatic mask only inside the reviewed valid part of each window; keep all other mask pixels identical",
        repairs="same radius-3 Telea and same final A seed42 checkpoint, native-resolution full-photo processing",
        R01="excluded because upper-chest bright spot remains unresolved"))
    print(f"Prepared six native inspection windows: {OUT}")


def build_masks():
    require(not (OUT / "protocol.json").exists(), "Frozen masks cannot be edited")
    selection = read(OUT / "selection.json")
    annotations = read(OUT / "annotations.json")
    baseline = {r["sample_id"]: r for r in read(own.BASE / "records.json")}
    stats = []
    for sample in selection["samples"]:
        sid = sample["id"]
        x, y, w, h = sample["roi"]
        ann = annotations["samples"][sid]
        positive = np.zeros((h, w), np.uint8)
        for poly in ann.get("scratch_polygons", []):
            cv2.fillPoly(positive, [np.array(poly, np.int32)], 255)
        for stroke in ann.get("scratch_strokes", []):
            points = np.array(stroke["points"], np.int32)
            cv2.polylines(positive, [points], False, 255, int(stroke["width"]), lineType=cv2.LINE_8)
        boundary_margin = int(annotations.get("boundary_margin_px", 0))
        if boundary_margin:
            positive = cv2.dilate(positive, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (boundary_margin * 2 + 1, boundary_margin * 2 + 1)))
        radius = int(ann.get("review_margin_px", 6))
        reviewed_band = cv2.dilate(positive, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)))
        ignored = np.where(reviewed_band > 0, 0, 255).astype(np.uint8)
        for poly in ann.get("ignore_polygons", []):
            cv2.fillPoly(ignored, [np.array(poly, np.int32)], 255)
        require(not np.any((positive > 0) & (ignored > 0)), f"Scratch/ignore overlap: {sid}")
        valid = ignored == 0
        with Image.open(own.BASE / baseline[sid]["assets"]["mask"]["path"]) as image:
            automatic = np.array(image)
        adjusted = automatic.copy()
        adjusted[y:y + h, x:x + w][valid] = positive[valid]
        directory = OUT / "images" / sid
        for name, array in (("reviewed_scratch", positive), ("ignore", ignored),
                            ("automatic_crop", automatic[y:y + h, x:x + w]), ("intervention_mask", adjusted)):
            Image.fromarray(array).save(directory / f"{name}.png")
        original = own.rgb(directory / "original_crop.png")
        overlay = original.copy()
        overlay[positive > 0] = np.rint(original[positive > 0] * .4 + np.array([255, 60, 50]) * .6).astype(np.uint8)
        overlay[ignored > 0] = np.rint(original[ignored > 0] * .5 + np.array([255, 200, 30]) * .5).astype(np.uint8)
        Image.fromarray(overlay).save(directory / "reviewed_overlay.png")
        Image.fromarray(overlay).resize((w * 4, h * 4), Image.Resampling.NEAREST).save(directory / "reviewed_overlay_4x.png")
        positive_pixels = int((positive > 0).sum())
        prior_mask = automatic[y:y + h, x:x + w] > 0
        stats.append(dict(id=sid, scratch_pixels=positive_pixels, ignore_pixels=int((ignored > 0).sum()),
                          valid_pixels=int(valid.sum()), auto_pixels=int(prior_mask.sum()),
                          added_pixels=int(((positive > 0) & ~prior_mask & valid).sum()),
                          removed_pixels=int(((positive == 0) & prior_mask & valid).sum())))
    write(OUT / "mask_draft_stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "masks"))
    action = p.parse_args().action
    prepare() if action == "prepare" else build_masks()
