"""Independent saved-output checks and full-image replay for the A-head preview."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/real_photo_own_model_20261022"
BASE = ROOT / "artifacts/evaluations/real_photo_auto_repair_20261022"
sys.path.insert(0, str(ROOT / "src"))
from photo_revival.telea_residual_pilot import load_head


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rgb(path):
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"))


def check(value, message):
    if not value:
        raise ValueError(message)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        self.paths.extend(value for key, value in attrs if key in ("href", "src") and value)


def whole_replay(protocol, record):
    """Full padded forward pass, with no use of the new tile/compositor helper."""
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = load_head(ROOT / protocol["checkpoint"]["path"], "cpu").requires_grad_(False)
    original, telea = (rgb(ROOT / record["inputs"][key]["path"]) for key in ("original", "telea"))
    with Image.open(ROOT / record["inputs"]["mask"]["path"]) as image:
        mask = np.array(image)
    h, w = mask.shape
    # One whole padded tensor: independent of the new tiled-prediction function.
    ph, pw = int(np.ceil(h / 384)) * 384, int(np.ceil(w / 384)) * 384
    pad = ((64, ph - h + 64), (64, pw - w + 64))
    o = np.pad(original, (*pad, (0, 0)), mode="reflect").astype(np.float32) / 127.5 - 1
    t = np.pad(telea, (*pad, (0, 0)), mode="reflect").astype(np.float32) / 127.5 - 1
    m = np.pad(mask > 0, pad, mode="reflect").astype(np.float32)
    value = np.concatenate((o, t, m[..., None], np.zeros((*m.shape, 7), np.float32)), axis=2)
    tensor = torch.from_numpy(value).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        prediction = model(tensor)[0, :, 64:64 + h, 64:64 + w].permute(1, 2, 0).numpy()
    expected = original.copy()
    expected[mask > 0] = np.clip(np.rint(prediction[mask > 0] * 255), 0, 255).astype(np.uint8)
    actual = rgb(OUT / record["outputs"]["A"]["path"])
    difference = np.abs(expected.astype(np.int16) - actual.astype(np.int16))
    maximum = int(difference.max())
    check(maximum <= 1, "Saved tiled result differs from independent whole-image replay")
    return dict(source=record["sample_id"], original_size=[w, h], network_input=[pw + 128, ph + 128],
                tiled_network_calls=record["model_details"]["network_calls"],
                comparison="all saved pixels, including tile junctions and image borders",
                max_uint8_difference=maximum, unequal_pixels=int(np.any(difference > 0, axis=2).sum()),
                tolerance="at most 1/255 from float32 convolution/rounding; no resizing")


def main():
    p, records, completion = (read(OUT / name) for name in ("protocol.json", "records.json", "complete.json"))
    check(completion["source_count"] == len(records) == 30, "Incomplete A batch")
    check(completion["protocol_sha256"] == sha(OUT / "protocol.json"), "Changed protocol")
    check(completion["records_sha256"] == sha(OUT / "records.json"), "Changed records")
    check(completion["adapter_verification_sha256"] == sha(OUT / "adapter_verification.json"), "Changed adapter checks")
    check(sha(BASE / "records.json") == p["prior_preview_records_sha256"], "Prior result records changed")
    check(sha(BASE / "protocol.json") == p["prior_preview_protocol_sha256"], "Prior protocol changed")
    check(sha(ROOT / p["checkpoint"]["path"]) == p["checkpoint"]["sha256"], "Model weights changed")
    check(sha(ROOT / "src/photo_revival/telea_residual_pilot.py") == p["head_code_sha256"], "Head code changed")
    check(sha(ROOT / "scripts/evaluation/preview_real_photo_own_model.py") == p["runner_sha256"], "Runner changed")
    items = {r["sample_id"]: r for r in p["items"]}
    baselines = {r["sample_id"]: r for r in read(BASE / "records.json")}
    check(set(items) == {r["sample_id"] for r in records} and len({r["source"]["export_sha256"] for r in records}) == 30, "Source set differs")
    for r in records:
        sample = r["sample_id"]
        check(r["protocol_sha256"] == sha(OUT / "protocol.json"), "Record protocol differs")
        check(r["source"] == items[sample]["source"] and r["inputs"] == items[sample]["inputs"], "Record identity differs")
        check(sha(ROOT / r["source"]["image_path"]) == r["source"]["export_sha256"], "Source file changed")
        for asset in r["inputs"].values():
            check(sha(ROOT / asset["path"]) == asset["sha256"], "Frozen input changed")
        for asset in r["outputs"].values():
            check(sha(OUT / asset["path"]) == asset["sha256"], "Saved A output changed")
        check(r["inputs"]["mask"]["sha256"] == baselines[sample]["assets"]["mask"]["sha256"], "Mask differs from Telea baseline")
        original = rgb(ROOT / r["inputs"]["original"]["path"])
        check(np.array_equal(original, rgb(ROOT / r["source"]["image_path"])), "Cached original differs")
        telea = rgb(ROOT / r["inputs"]["telea"]["path"])
        own = rgb(OUT / r["outputs"]["A"]["path"])
        with Image.open(ROOT / r["inputs"]["mask"]["path"]) as image:
            mask = np.array(image)
        check(own.shape == telea.shape == original.shape and own.shape[:2] == mask.shape, "Original size not preserved")
        check(set(np.unique(mask)).issubset({0, 255}), "Mask not binary")
        support = mask > 0
        changed = np.any(own != original, axis=2)
        check(not np.any(changed & ~support), "Own model changes outside automatic mask")
        check(int(support.sum()) == r["mask_pixels"] == items[sample]["mask_pixels"], "Wrong mask pixel count")
        delta = np.abs(own.astype(np.int16) - telea.astype(np.int16))
        check(int(delta.max()) == r["maximum_difference_from_telea"] <= 64, "Correction bound differs")
        check(int(changed.sum()) == r["changed_from_original_pixels"], "Wrong changed pixel count")
        check(int(np.any(delta > 0, axis=2).sum()) == r["different_from_telea_pixels"], "Wrong difference pixel count")
        check(abs(float(delta[support].mean()) - r["mean_absolute_difference_from_telea_on_mask"]) < 1e-12, "Wrong descriptive difference")
        check(np.array_equal(np.clip(delta * 4, 0, 255).astype(np.uint8), rgb(OUT / r["outputs"]["difference_x4"]["path"])), "Difference visual differs")
        coverage = np.zeros(mask.shape, np.uint8)
        for x, y, w, h in r["model_details"]["predicted_core_rectangles"]:
            check(x % 384 == y % 384 == 0 and 0 < w <= 384 and 0 < h <= 384, "Invalid tile geometry")
            coverage[y:y + h, x:x + w] += 1
        check(np.all(coverage[support] == 1), "Mask pixels skipped or written by overlapping cores")
        x, y, w, h = r["source"]["display_roi"]
        check(np.array_equal(own[y:y + h, x:x + w], rgb(OUT / "images" / sample / "crop_A.png")), "A viewing crop differs")
        print(f"{sample}: fixed mask, native output, bounded writeback and viewing crop passed", flush=True)
    replay = whole_replay(p, next(r for r in records if r["sample_id"] == "R03"))
    page = (OUT / "index.html").read_text(encoding="utf-8")
    parser = Links()
    parser.feed(page)
    for r in read(OUT / "viewer_data.json"):
        parser.paths.extend((r["mask"], r["diff"], r["thumb"]))
        parser.paths.extend(r["full"].values())
        parser.paths.extend(r["crop"].values())
    for path in parser.paths:
        if path != "verification.json":
            check((OUT / path).is_file(), f"Missing report link: {path}")
    js = re.findall(r"<script>(.*?)</script>", page, re.S)
    check(len(js) == 1, "Expected one viewer script")
    result = subprocess.run(["C:/Program Files/nodejs/node.exe", "--check", "-"], input=js[0], text=True, capture_output=True)
    check(result.returncode == 0, result.stderr)
    summary = dict(status="passed", at=datetime.now(timezone.utc).isoformat(), sources=30,
        original_sources_unchanged=True, original_size_outputs=True, same_automatic_masks_as_Telea=30,
        input_hashes_checked=90, output_hashes_checked=60, outside_prediction_changed_pixels=0,
        mask_pixels_each_written_by_exactly_one_core=True, correction_bound_64_passed=True,
        native_crop_pixel_checks=30, independent_full_image_replay=replay, linked_paths_checked=len(parser.paths),
        javascript_syntax="passed", browser_layout_and_interaction="not executed: prior local-file access restriction respected",
        protocol_sha256=sha(OUT / "protocol.json"), records_sha256=sha(OUT / "records.json"), report_sha256=sha(OUT / "index.html"),
        verifier_sha256=sha(__file__), limitations=["No independent clean reference; output differences do not measure quality", "R01 chest spot remains uncertain"])
    (OUT / "verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
