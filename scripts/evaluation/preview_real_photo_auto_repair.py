"""Full-source automatic scratch masks and Telea previews; no label pixels used."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival import learned_scratch_detection as detector_module
from photo_revival.learned_scratch_detection import CHECKPOINT, LearnedScratchDetector

DEFAULT_OUTPUT = ROOT / "artifacts/evaluations/real_photo_auto_repair_20261022"
SELECTION = ROOT / "data/work/real_scratch_assistant_v1_20261022/dataset.json"


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stamp():
    return datetime.now(timezone.utc).isoformat()


def prepare(output):
    """Read only identity/provenance and display ROI from the selection metadata."""
    items = []
    for source in read(SELECTION)["items"]:
        item = {key: source[key] for key in (
            "sample_id", "image_path", "export_sha256", "native_width", "native_height",
            "source_id", "provider", "source_url", "split", "partition")}
        item["display_roi"] = source["roi"]
        if sha(ROOT / item["image_path"]) != item["export_sha256"]:
            raise ValueError(f"Source changed: {item['sample_id']}")
        items.append(item)
    if len(items) != 30 or len({item["export_sha256"] for item in items}) != 30:
        raise ValueError("Expected 30 unique selected full-source photographs")
    protocol = dict(
        schema="real_photo_auto_repair_v1", frozen_at=stamp(), items=items,
        selection_path=SELECTION.relative_to(ROOT).as_posix(), selection_sha256=sha(SELECTION),
        runner_sha256=sha(__file__), detector_code_sha256=sha(detector_module.__file__),
        detector=dict(name=LearnedScratchDetector.VERSION, sensitivity=0.5, max_side=1600,
                      threshold=0.7 - 0.6 * 0.5, checkpoint=CHECKPOINT.relative_to(ROOT).as_posix(),
                      checkpoint_sha256=sha(CHECKPOINT), device="cpu", torch_threads=4,
                      input="complete original RGB photo only", output="original-size binary mask",
                      resizing="existing detector: max side 1600, whole context plus overlapping tiles",
                      score="uncalibrated sigmoid response"),
        repair=dict(name="OpenCV Telea", radius=3, mask="unmodified automatic binary prediction",
                    color="original RGB bytes", writeback="predicted mask only", dilation=0),
        scope=dict(manual_label_or_mask_pixels_loaded=False, training_started=False,
                   production_model_changed=False, reference_metrics_computed=False,
                   display_roi="previous viewing crop only; never used in detector or repair",
                   evaluation="qualitative preview on all 30 selected sources; not a blind benchmark",
                   future_exposure="all 30 detector outputs now exposed, including current-round heldout sources"),
        runtime=dict(python=sys.version, torch=torch.__version__, opencv=cv2.__version__, numpy=np.__version__),
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists():
        previous = read(path)
        for key in ("frozen_at",):
            protocol[key] = previous[key]
        if previous != protocol:
            raise ValueError("Output protocol changed; use a fresh output directory")
    else:
        write(path, protocol)
    return protocol


def run(output):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    protocol = prepare(output)
    protocol_hash = sha(output / "protocol.json")
    detector = LearnedScratchDetector(sensitivity=0.5, max_side=1600)
    records = []
    for index, item in enumerate(protocol["items"], 1):
        sample = item["sample_id"]
        directory = output / "images" / sample
        record_path = directory / "record.json"
        if record_path.exists():
            record = read(record_path)
            if record["protocol_sha256"] != protocol_hash:
                raise ValueError(f"Stale protocol: {sample}")
            for asset in record["assets"].values():
                if sha(output / asset["path"]) != asset["sha256"]:
                    raise ValueError(f"Changed output: {sample}")
            records.append(record)
            print(f"{index}/30 {sample}: resumed verified files", flush=True)
            continue
        started = time.perf_counter()
        path = ROOT / item["image_path"]
        with Image.open(path) as image:
            original = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        h, w = original.shape[:2]
        if (w, h) != (item["native_width"], item["native_height"]):
            raise ValueError(f"Source dimensions changed: {sample}")
        detection = detector.detect_with_details(original)
        if detection.metadata["weights_sha256"] != protocol["detector"]["checkpoint_sha256"]:
            raise ValueError("Detector checkpoint changed")
        mask = detection.mask
        support = mask == 255
        if mask.shape != (h, w) or not set(np.unique(mask)).issubset({0, 255}):
            raise ValueError("Invalid prediction shape or values")
        raw = cv2.inpaint(original, mask, 3, cv2.INPAINT_TELEA) if support.any() else original.copy()
        repaired = original.copy()
        repaired[support] = raw[support]
        changed = np.any(repaired != original, axis=2)
        if np.any(changed & ~support):
            raise ValueError("Repair changed pixels outside the prediction")
        overlay = original.copy()
        overlay[support] = np.rint(original[support] * 0.4 + np.array([255, 40, 45]) * 0.6).astype(np.uint8)
        directory.mkdir(parents=True, exist_ok=True)
        assets = {}
        for name, array in (("original", original), ("mask", mask), ("overlay", overlay), ("repaired", repaired)):
            target = directory / f"{name}.png"
            Image.fromarray(array).save(target)
            assets[name] = dict(path=target.relative_to(output).as_posix(), sha256=sha(target))
        target = directory / "response.npz"
        np.savez_compressed(target, response=detection.score)
        assets["response"] = dict(path=target.relative_to(output).as_posix(), sha256=sha(target))
        if sha(path) != item["export_sha256"]:
            raise ValueError("Source changed during inference")
        record = dict(sample_id=sample, protocol_sha256=protocol_hash, source=item,
                      detector=detection.metadata, assets=assets, mask_pixels=int(support.sum()),
                      changed_pixels=int(changed.sum()), outside_mask_changed_pixels=0,
                      total_seconds=time.perf_counter() - started, completed_at=stamp())
        write(record_path, record)
        records.append(record)
        write(output / "records.json", records)
        print(f"{index}/30 {sample}: {w}x{h}; automatic mask {support.mean():.3%}; "
              f"changed {changed.sum()} pixels; {record['total_seconds']:.1f}s", flush=True)
    write(output / "records.json", records)
    write(output / "complete.json", dict(status="complete", at=stamp(), source_count=len(records),
          protocol_sha256=protocol_hash, records_sha256=sha(output / "records.json"),
          outside_mask_changed_pixels=sum(r["outside_mask_changed_pixels"] for r in records)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().output.resolve())
