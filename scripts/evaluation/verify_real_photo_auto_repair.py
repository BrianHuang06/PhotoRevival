"""Independently check saved image-only predictions and bounded Telea results."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/real_photo_auto_repair_20261022"


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def check(value, message):
    if not value:
        raise ValueError(message)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attributes):
        for key, value in attributes:
            if key in ("src", "href") and value:
                self.paths.append(value)


def main():
    cv2.setNumThreads(1)
    protocol = read(OUT / "protocol.json")
    records = read(OUT / "records.json")
    complete = read(OUT / "complete.json")
    check(len(records) == complete["source_count"] == 30, "Incomplete batch")
    check(complete["protocol_sha256"] == sha(OUT / "protocol.json"), "Changed protocol")
    check(complete["records_sha256"] == sha(OUT / "records.json"), "Changed records")
    check(sha(ROOT / protocol["selection_path"]) == protocol["selection_sha256"], "Selection changed")
    check(sha(ROOT / protocol["detector"]["checkpoint"]) == protocol["detector"]["checkpoint_sha256"], "Weights changed")
    check(sha(ROOT / "src/photo_revival/learned_scratch_detection.py") == protocol["detector_code_sha256"], "Detector changed")
    check(sha(ROOT / "scripts/evaluation/preview_real_photo_auto_repair.py") == protocol["runner_sha256"], "Runner changed")
    check(len({r["source"]["export_sha256"] for r in records}) == 30, "Duplicate sources")
    expected_sources = {r["sample_id"]: r for r in protocol["items"]}
    asset_count = 0
    for r in records:
        sample = r["sample_id"]
        source = r["source"]
        check(source == expected_sources[sample], "Record source differs from frozen input")
        check(r["protocol_sha256"] == sha(OUT / "protocol.json"), "Record protocol differs")
        check(source["split"] != "test", "Unexpected original test sample")
        check(sha(ROOT / source["image_path"]) == source["export_sha256"], "Original file changed")
        for asset in r["assets"].values():
            check(sha(OUT / asset["path"]) == asset["sha256"], "Output hash differs")
            asset_count += 1
        original = rgb(ROOT / source["image_path"])
        saved_original = rgb(OUT / r["assets"]["original"]["path"])
        check(np.array_equal(original, saved_original), "Saved original differs pixelwise")
        with Image.open(OUT / r["assets"]["mask"]["path"]) as image:
            mask = np.asarray(image)
        check(mask.shape == original.shape[:2], "Mask not original size")
        check(mask.dtype == np.uint8 and set(np.unique(mask)).issubset({0, 255}), "Nonbinary mask")
        with np.load(OUT / r["assets"]["response"]["path"]) as archive:
            response = archive["response"]
        check(response.shape == mask.shape and np.isfinite(response).all(), "Invalid response")
        support = response >= protocol["detector"]["threshold"]
        check(np.array_equal(mask == 255, support), "Mask differs from frozen threshold response")
        check(int(support.sum()) == r["mask_pixels"], "Wrong mask pixel count")
        check(abs(support.mean() - r["detector"]["coverage"]) < 1e-12, "Wrong coverage")
        repaired = rgb(OUT / r["assets"]["repaired"]["path"])
        check(repaired.shape == original.shape, "Repair not original size")
        changed = np.any(repaired != original, axis=2)
        check(not np.any(changed & ~support), "Changed pixels outside mask")
        check(int(changed.sum()) == r["changed_pixels"], "Wrong changed pixel count")
        telea = cv2.inpaint(original, mask, 3, cv2.INPAINT_TELEA) if support.any() else original
        check(np.array_equal(repaired[support], telea[support]), "Repair differs from recomputed Telea")
        x, y, w, h = source["display_roi"]
        directory = OUT / "images" / sample
        for key in ("original", "overlay", "repaired"):
            full = rgb(directory / f"{key}.png")
            crop = rgb(directory / f"crop_{key}.png")
            check(np.array_equal(crop, full[y:y + h, x:x + w]), "Viewer crop differs from full pixels")
        print(f"{sample}: source, response/mask, repair boundary, Telea replay and viewing crops passed", flush=True)
    page = (OUT / "index.html").read_text(encoding="utf-8")
    parser = Links()
    parser.feed(page)
    viewer = read(OUT / "viewer_data.json")
    for r in viewer:
        parser.paths.extend([r["mask"], r["thumb"]])
        parser.paths.extend(r["full"].values())
        parser.paths.extend(r["crop"].values())
    for relative in parser.paths:
        if relative != "verification.json":
            check((OUT / relative).is_file(), f"Missing linked file {relative}")
    scripts = re.findall(r"<script>(.*?)</script>", page, re.S)
    check(len(scripts) == 1, "Expected one executable viewer script")
    result = subprocess.run(["C:/Program Files/nodejs/node.exe", "--check", "-"],
                            input=scripts[0], text=True, capture_output=True)
    check(result.returncode == 0, result.stderr)
    summary = dict(status="passed", at=datetime.now(timezone.utc).isoformat(),
        sources=30, source_files_unchanged=True, original_size_outputs=True,
        output_assets_hash_verified=asset_count, response_threshold_replays=30,
        telea_replays_equal=30, original_preview_pixel_checks=30, view_crop_pixel_checks=90,
        outside_prediction_changed_pixels=0, linked_paths_checked=len(parser.paths),
        javascript_syntax="passed", browser_layout_and_interaction="not executed: prior local-file access restriction respected",
        verification_script_sha256=sha(__file__), report_sha256=sha(OUT / "index.html"),
        protocol_sha256=sha(OUT / "protocol.json"), records_sha256=sha(OUT / "records.json"),
        limitations=["Not a detector precision/recall evaluation", "No clean-reference restoration score",
                     "All selected predictions are now visually exposed; no blind heldout claim"])
    (OUT / "verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
