"""Frozen synthetic injection benchmark; no assistant masks are loaded."""
from __future__ import annotations
import ast
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival.scratch_detection import ScratchDetector
import photo_revival.scratch_detection as implementation

OUT = ROOT / "artifacts/evaluations/automatic_scratch_v1_20260911"
RELEASE = ROOT / "data/work/markedimages_v1/releases/texture_v3_512"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measures(pred, truth):
    pred, truth = pred > 0, truth > 0
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / max(tp+fp, 1),
                recall=tp / max(tp+fn, 1), f1=2*tp / max(2*tp+fp+fn, 1))


def inject(clean, seed, index):
    rng = np.random.default_rng(seed)
    h, w = clean.shape[:2]
    alpha = np.zeros((h, w), np.uint8)
    width = (1, 2, 3, 5, 7)[index % 5]
    for _ in range(3):
        start = rng.uniform([.08*w, .08*h], [.92*w, .92*h])
        end = rng.uniform([.08*w, .08*h], [.92*w, .92*h])
        if np.linalg.norm(end-start) < min(h, w)*.3:
            end = np.array([w, h]) - start
        ts = np.linspace(0, 1, 40)[:, None]
        points = start*(1-ts) + end*ts
        if index % 3:
            perpendicular = np.array([-(end-start)[1], (end-start)[0]])
            perpendicular /= max(np.linalg.norm(perpendicular), 1)
            points += np.sin(ts*np.pi) * perpendicular * rng.uniform(-35, 35)
        cv2.polylines(alpha, [np.round(points).astype(np.int32)], False, 255, width)
    opacity = (0.6, 0.8, 1.0)[(index//2) % 3]
    color = 245 if index % 2 == 0 else 10
    blend = alpha[..., None].astype(np.float32) / 255 * opacity
    damaged = np.rint(clean * (1-blend) + color*blend).astype(np.uint8)
    # Only actually visible injected pixels count; no manual labels involved.
    visible = np.max(np.abs(damaged.astype(np.int16)-clean.astype(np.int16)), axis=2) >= 8
    truth = ((alpha > 0) & visible).astype(np.uint8)*255
    return damaged, truth, dict(width=width, polarity="bright" if color == 245 else "dark", opacity=opacity)


def preview(clean, damaged, truth, mask, target):
    panels = [Image.fromarray(clean), Image.fromarray(damaged), Image.fromarray(truth).convert("RGB")]
    overlay = damaged.copy()
    selected = mask > 0
    overlay[selected] = (overlay[selected]*.45 + np.array([255, 0, 0])*.55).astype(np.uint8)
    panels.append(Image.fromarray(overlay))
    board = Image.new("RGB", (512*4, 544), "#22272e")
    draw = ImageDraw.Draw(board)
    for i, (panel, label) in enumerate(zip(panels, ["Source", "Injected scratches", "Generated ground truth", "Automatic output"])):
        board.paste(ImageOps.contain(panel, (512, 512)), (512*i, 32))
        draw.text((512*i+8, 8), label, fill="white")
    board.save(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "validation"], default="validation")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--run-name", default="validation")
    parser.add_argument("--real-results", default="results")
    parser.add_argument("--backend", choices=["ridge", "learned"], default="ridge")
    args = parser.parse_args()
    directory = OUT / args.run_name
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "report.json").exists():
        raise RuntimeError("Validation results already exist; do not overwrite or tune on them")
    with (RELEASE / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    splits = ("val", "validation") if args.split == "validation" else ("train",)
    by_source = {r["source_id"]: r for r in rows if r["split"] in splits}
    selected = [by_source[k] for k in sorted(by_source)[args.offset:args.offset+args.count]]
    if len(selected) != args.count or args.count < 1 or args.offset < 0:
        raise RuntimeError("Invalid count/offset or insufficient independent sources")
    snapshot = OUT / "source_snapshot/two_stage_restoration_before.py.txt"
    tree = ast.parse(snapshot.read_text(encoding="utf-8-sig"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ScratchDetector")
    namespace = {"np": np, "cv2": cv2}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(snapshot), "exec"), namespace)
    old = namespace["ScratchDetector"](.5)
    detector, module = ScratchDetector(.5), implementation
    if args.backend == "learned":
        import torch
        torch.set_num_threads(4)
        from photo_revival.learned_scratch_detection import LearnedScratchDetector
        import photo_revival.learned_scratch_detection as learned_implementation
        detector, module = LearnedScratchDetector(.5), learned_implementation
    protocol = dict(seed=20260911, count=args.count, split=args.split, offset=args.offset,
                    selection="sorted independent source IDs, sliced by offset/count",
                    detector_sha256=digest(module.__file__), legacy_sha256=digest(snapshot),
                    manifest_sha256=digest(RELEASE / "manifest.csv"), annotations_used=False,
                    parameters=dict(sensitivity=.5, max_side=1600),
                    purpose="Synthetic injected thin scratches; not real-photo accuracy; train split is development",
                    limitations=["Source photos are near-clean candidates and can contain pre-existing defects.",
                                 "Metrics use only injected visible pixels as truth; other selected pixels count as false positives.",
                                 "No thresholds are tuned on this validation output."])
    (directory / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (directory / "detector_source.py.txt").write_bytes(Path(module.__file__).read_bytes())
    records = []
    for index, row in enumerate(selected):
        source = RELEASE / row["clean_path"]
        clean = np.asarray(Image.open(source).convert("RGB"))
        damaged, truth, params = inject(clean, 20260911+args.offset+index, args.offset+index)
        for name, method in (("legacy", old), (detector.VERSION, detector)):
            started = time.perf_counter()
            mask = (method.detect(damaged) >= 128).astype(np.uint8)*255
            clean_mask = method.detect(clean) >= 128
            record = dict(source_id=row["source_id"], source_sha256=digest(source), algorithm=name,
                          **params, **measures(mask, truth),
                          source_candidate_coverage=float(clean_mask.mean()),
                          seconds_two_images=time.perf_counter()-started)
            records.append(record)
            if name == detector.VERSION and index < 6:
                preview(clean, damaged, truth, mask, directory / f"case_{index:02d}.jpg")
        print(f"Validated {index+1}/{args.count}: {row['source_id']}", flush=True)
    summary = {}
    for name in ("legacy", detector.VERSION):
        part = [r for r in records if r["algorithm"] == name]
        tp, fp, fn = (sum(r[key] for r in part) for key in ("tp", "fp", "fn"))
        summary[name] = dict(precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1),
                             f1=2*tp/max(2*tp+fp+fn,1),
                             mean_source_candidate_coverage=float(np.mean([r["source_candidate_coverage"] for r in part])))
    report = dict(protocol=protocol, summary=summary, records=records)
    (directory / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    # Real-photo contact sheets only render the saved algorithm masks.
    results = OUT / args.real_results
    if not (results / "records.json").exists():
        return
    for r in json.loads((results / "records.json").read_text(encoding="utf-8")):
        prefix = r["output_prefix"]
        original = Image.open(r["source"]).convert("RGB")
        mask = np.asarray(Image.open(results / f"{prefix}_mask.png"))
        rgb = np.asarray(original).copy()
        rgb[mask > 0] = (rgb[mask > 0]*.45 + np.array([255, 0, 0])*.55).astype(np.uint8)
        panels = [original, Image.fromarray(rgb), Image.fromarray(mask).convert("RGB")]
        size = ImageOps.contain(original, (600, 720)).size
        board = Image.new("RGB", (size[0]*3, size[1]+28), "#22272e")
        draw = ImageDraw.Draw(board)
        for i, (panel, label) in enumerate(zip(panels, ["Source", "Automatic candidates", "Binary mask"])):
            board.paste(panel.resize(size), (i*size[0], 28))
            draw.text((i*size[0]+6, 6), label, fill="white")
        board.save(results / f"{prefix}_comparison.jpg", quality=94)


if __name__ == "__main__":
    main()
