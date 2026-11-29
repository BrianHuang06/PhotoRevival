"""Existing A repair head on the same 30 full photos and frozen automatic masks."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival import telea_residual_pilot as head_module
from photo_revival.telea_residual_pilot import load_head

BASE = ROOT / "artifacts/evaluations/real_photo_auto_repair_20261022"
OUT = ROOT / "artifacts/evaluations/real_photo_own_model_20261022"
PRIOR = ROOT / "artifacts/evaluations/telea_residual_a_auto_masks_20261019/protocol.json"
TILE, HALO, CORE = 512, 64, 384


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def require(value, message):
    if not value:
        raise ValueError(message)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def tensor_input(original, telea, mask):
    h, w = mask.shape
    require(original.shape == telea.shape == (h, w, 3), "Input geometry differs")
    return torch.cat((
        torch.from_numpy(original.astype(np.float32) / 127.5 - 1).permute(2, 0, 1),
        torch.from_numpy(telea.astype(np.float32) / 127.5 - 1).permute(2, 0, 1),
        torch.from_numpy((mask > 0).astype(np.float32))[None],
        torch.zeros((7, h, w), dtype=torch.float32)), 0)[None]


def predict_patch(model, original, telea, mask):
    with torch.inference_mode():
        prediction, delta = model(tensor_input(original, telea, mask), return_delta=True)
    require(bool(torch.isfinite(prediction).all() and torch.isfinite(delta).all()), "Nonfinite model output")
    maximum = float(delta.abs().max())
    require(maximum <= 64 / 255 + 1e-7, "Model residual bound differs")
    return prediction[0].permute(1, 2, 0).numpy(), maximum


def pad_inputs(original, telea, mask):
    h, w = mask.shape
    end_h, end_w = ((h + CORE - 1) // CORE) * CORE, ((w + CORE - 1) // CORE) * CORE
    pad = ((HALO, end_h - h + HALO), (HALO, end_w - w + HALO))
    return (np.pad(original, (*pad, (0, 0)), mode="reflect"),
            np.pad(telea, (*pad, (0, 0)), mode="reflect"),
            np.pad(mask, pad, mode="reflect"))


def tiled_prediction(model, original, telea, mask):
    h, w = mask.shape
    padded_original, padded_telea, padded_mask = pad_inputs(original, telea, mask)
    result = telea.astype(np.float32) / 255
    patches, skipped, maximum = [], 0, 0.0
    for y in range(0, h, CORE):
        for x in range(0, w, CORE):
            rh, rw = min(CORE, h - y), min(CORE, w - x)
            if not np.any(mask[y:y + rh, x:x + rw]):
                skipped += 1
                continue
            region = np.s_[y:y + TILE, x:x + TILE]
            pred, delta_max = predict_patch(model, padded_original[region], padded_telea[region], padded_mask[region])
            result[y:y + rh, x:x + rw] = pred[HALO:HALO + rh, HALO:HALO + rw]
            maximum = max(maximum, delta_max)
            patches.append([x, y, rw, rh])
    return result, dict(predicted_core_rectangles=patches, network_calls=len(patches),
                        empty_core_skips=skipped, maximum_absolute_delta_0_1=maximum)


def prepare():
    completion = read(BASE / "complete.json")
    require(completion["records_sha256"] == sha(BASE / "records.json"), "Prior records changed")
    require(completion["protocol_sha256"] == sha(BASE / "protocol.json"), "Prior protocol changed")
    previous = read(BASE / "records.json")
    require(len(previous) == 30, "Expected all 30 photos")
    checkpoint = read(PRIOR)["checkpoints"]["42"]
    require(sha(ROOT / checkpoint["path"]) == checkpoint["sha256"], "A checkpoint differs from earlier frozen experiment")
    items = []
    for r in previous:
        inputs = {}
        for key, old_key in (("original", "original"), ("mask", "mask"), ("telea", "repaired")):
            path = BASE / r["assets"][old_key]["path"]
            expected = r["assets"][old_key]["sha256"]
            require(sha(path) == expected, f"Prior {old_key} changed: {r['sample_id']}")
            inputs[key] = dict(path=path.relative_to(ROOT).as_posix(), sha256=expected)
        source = r["source"]
        require(sha(ROOT / source["image_path"]) == source["export_sha256"], "Original source changed")
        items.append(dict(sample_id=r["sample_id"], source=source, inputs=inputs,
                          mask_pixels=r["mask_pixels"], coverage=r["detector"]["coverage"]))
    protocol = dict(name=OUT.name, frozen_at=stamp(), items=items, model="Telea residual A, training seed 42",
        checkpoint=checkpoint, checkpoint_selection="original A seed42 final, fixed before this run; no seed selection",
        prior_preview_records_sha256=sha(BASE / "records.json"), prior_preview_protocol_sha256=sha(BASE / "protocol.json"),
        runner_sha256=sha(__file__), head_code_sha256=sha(head_module.__file__),
        inference=dict(device="cpu", dtype="float32", torch_threads=4, deterministic=True,
            model_input="original RGB, cached Telea RGB, exact cached predicted mask, seven zero SD feature channels",
            normalization="RGB / 127.5 - 1; mask 0 or 1; no further feature normalization for arm A",
            native_resolution=True, resize=False, tile=TILE, context_margin=HALO, retained_core=CORE,
            padding="reflect full-image RGB, Telea and mask to the regular grid plus context",
            stitching="discard 64-pixel context; nonoverlapping 384-pixel retained cores; grid aligned to pooling factor 4",
            empty_core="skip inference if original-size retained core has no predicted pixels",
            compositor="round model RGB to uint8; copy only original automatic-mask pixels into original RGB",
            maximum_correction_from_telea_8bit=64),
        scope=dict(sources=30, masks_unchanged=True, reran_detector=False, manual_label_pixels_used=False,
                   training=False, blind_benchmark=False, full_reference_metrics=False,
                   extension="A was trained/previously evaluated on native512 crops; this run extends it to full photos by context tiling",
                   limitation="A cannot repair missed pixels or prevent changes to normal structures already included in the fixed mask",
                   R01="upper-chest bright region remains uncertain: damage or accessory, not a confirmed false positive"),
        runtime=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__))
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "protocol.json").exists():
        previous_protocol = read(OUT / "protocol.json")
        protocol["frozen_at"] = previous_protocol["frozen_at"]
        require(previous_protocol == protocol, "Output protocol changed; choose a fresh output directory")
    else:
        write(OUT / "protocol.json", protocol)
    return protocol


def verify_adapter(model, item):
    """Check the new tiling adapter against the existing head and full padded inference."""
    original, telea = (rgb(ROOT / item["inputs"][key]["path"]) for key in ("original", "telea"))
    with Image.open(ROOT / item["inputs"]["mask"]["path"]) as image:
        mask = np.array(image)
    # Fixed origin, no annotations or post-output crop selection.
    original, telea, mask = original[:512, :512], telea[:512, :512], mask[:512, :512]
    sys.path.insert(0, str(ROOT))
    from scripts.evaluation.confirm_telea_residual_a import head_prediction
    legacy_result, legacy_raw, _ = head_prediction(model, original, telea, mask)
    direct, _ = predict_patch(model, original, telea, mask)
    direct8 = np.clip(np.rint(direct * 255), 0, 255).astype(np.uint8)
    require(np.array_equal(direct8, legacy_raw), "512 adapter differs from prior A implementation")
    composed = original.copy()
    composed[mask > 0] = direct8[mask > 0]
    require(np.array_equal(composed, legacy_result), "512 composition differs from prior A implementation")
    tiled, stats = tiled_prediction(model, original, telea, mask)
    padded = pad_inputs(original, telea, mask)
    whole, _ = predict_patch(model, *padded)
    expected = whole[HALO:HALO + 512, HALO:HALO + 512]
    support = mask > 0
    difference = float(np.max(np.abs(tiled[support] - expected[support]))) if support.any() else 0.0
    quantized_difference = int(np.max(np.abs(np.rint(tiled[support] * 255) - np.rint(expected[support] * 255)))) if support.any() else 0
    require(difference <= 1e-5 and quantized_difference <= 1, "Context tiling differs from full padded inference")
    return dict(status="passed", source=item["sample_id"], crop=[0, 0, 512, 512],
                legacy_native512_raw_and_composed_pixel_equal=True,
                tile_vs_whole_max_absolute_float_difference=difference,
                tile_vs_whole_max_uint8_difference=quantized_difference,
                tiles=stats["network_calls"], comparison_region="all predicted-mask pixels in fixed 512 crop",
                note="Full padded inference and tiled inference use the same reflected image boundary context")


def run():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    protocol = prepare()
    model = load_head(ROOT / protocol["checkpoint"]["path"], "cpu").requires_grad_(False)
    parity = verify_adapter(model, protocol["items"][0])
    write(OUT / "adapter_verification.json", parity)
    print(f"Adapter checks passed: {parity}", flush=True)
    records = []
    for index, item in enumerate(protocol["items"], 1):
        sample = item["sample_id"]
        directory = OUT / "images" / sample
        record_path = directory / "record.json"
        if record_path.exists():
            r = read(record_path)
            require(r["protocol_sha256"] == sha(OUT / "protocol.json"), "Stale per-photo record")
            for asset in r["outputs"].values():
                require(sha(OUT / asset["path"]) == asset["sha256"], "Saved A output changed")
            records.append(r)
            print(f"{index}/30 {sample}: resumed verified files", flush=True)
            continue
        started = time.perf_counter()
        original, telea = (rgb(ROOT / item["inputs"][key]["path"]) for key in ("original", "telea"))
        with Image.open(ROOT / item["inputs"]["mask"]["path"]) as image:
            mask = np.array(image)
        require(mask.shape == original.shape[:2] and set(np.unique(mask)).issubset({0, 255}), "Invalid automatic mask")
        prediction, details = tiled_prediction(model, original, telea, mask)
        raw = np.clip(np.rint(prediction * 255), 0, 255).astype(np.uint8)
        support = mask > 0
        result = original.copy()
        result[support] = raw[support]
        changed = np.any(result != original, axis=2)
        diff = np.abs(result.astype(np.int16) - telea.astype(np.int16))
        require(not np.any(changed & ~support), "A writeback escaped the automatic mask")
        require(int(diff.max()) <= 64, "Final A correction exceeds 64-level bound")
        directory.mkdir(parents=True, exist_ok=True)
        outputs = {}
        for name, value in (("A", result), ("difference_x4", np.clip(diff * 4, 0, 255).astype(np.uint8))):
            path = directory / f"{name}.png"
            Image.fromarray(value).save(path)
            outputs[name] = dict(path=path.relative_to(OUT).as_posix(), sha256=sha(path))
        r = dict(sample_id=sample, protocol_sha256=sha(OUT / "protocol.json"), source=item["source"],
                 inputs=item["inputs"], outputs=outputs, mask_pixels=int(support.sum()),
                 model_details=details, outside_mask_changed_pixels=0, changed_from_original_pixels=int(changed.sum()),
                 different_from_telea_pixels=int(np.any(diff > 0, axis=2).sum()),
                 mean_absolute_difference_from_telea_on_mask=float(diff[support].mean()) if support.any() else 0.0,
                 maximum_difference_from_telea=int(diff.max()),
                 statistics_meaning="output difference, not restoration quality or accuracy",
                 seconds=time.perf_counter() - started, completed_at=stamp())
        write(record_path, r)
        records.append(r)
        write(OUT / "records.json", records)
        print(f"{index}/30 {sample}: A repair complete; {details['network_calls']} tiles; "
              f"{r['different_from_telea_pixels']} pixels differ from Telea; {r['seconds']:.1f}s", flush=True)
    write(OUT / "records.json", records)
    write(OUT / "complete.json", dict(status="complete", at=stamp(), source_count=len(records),
          protocol_sha256=sha(OUT / "protocol.json"), records_sha256=sha(OUT / "records.json"),
          adapter_verification_sha256=sha(OUT / "adapter_verification.json")))


if __name__ == "__main__":
    run()
