"""Frozen CPU ablation of scratch detector scale, without training or annotation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival.learned_scratch_detection import LearnedScratchDetector as Detector, _load_model, CHECKPOINT, MODEL_DIR
import photo_revival.learned_scratch_detection as implementation

OUT = ROOT / "artifacts/evaluations/scratch_scale_ablation_20260912"
RELEASE = ROOT / "data/work/markedimages_v1/releases/texture_v3_512"
PREVIOUS = ROOT / "artifacts/evaluations/automatic_scratch_v1_20260911"
MODES = ("global256", "hybrid512", "hybrid256")
THRESHOLDS = (.2, .4, .6)
SEED = 20260912


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fit(source):
    with Image.open(source) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    original = rgb.size
    scale = min(1., 1024 / max(rgb.size))
    values = np.asarray(rgb)
    if scale < 1:
        values = cv2.resize(values, (round(rgb.width*scale), round(rgb.height*scale)), interpolation=cv2.INTER_AREA)
    return values, original


def inject(clean, seed, width, polarity):
    rng = np.random.default_rng(seed)
    h, w = clean.shape[:2]
    support = np.zeros((h, w), np.uint8)
    curves = []
    for _ in range(3):
        start = rng.uniform([.08*w, .08*h], [.92*w, .92*h])
        end = rng.uniform([.08*w, .08*h], [.92*w, .92*h])
        if np.linalg.norm(end-start) < min(h, w)*.35:
            end = np.array([w, h]) - start
        ts = np.linspace(0, 1, 70)[:, None]
        normal = np.array([-(end-start)[1], (end-start)[0]])
        normal /= max(float(np.linalg.norm(normal)), 1)
        curve = start*(1-ts) + end*ts + np.sin(ts*np.pi)*normal*rng.uniform(-.07, .07)*min(h, w)
        points = np.rint(curve).astype(np.int32)
        cv2.polylines(support, [points], False, 255, width, lineType=cv2.LINE_8)
        curves.append(points.tolist())
    alpha = (support > 0).astype(np.uint8)*191
    a = alpha[..., None].astype(np.float32)/255
    color = 245 if polarity == "bright" else 10
    degraded = np.rint(clean*(1-a)+color*a).astype(np.uint8)
    before = np.asarray(Image.fromarray(clean).convert("L")).astype(np.int16)
    after = np.asarray(Image.fromarray(degraded).convert("L")).astype(np.int16)
    visible = np.abs(after-before) >= 8
    truth = ((support > 0) & visible).astype(np.uint8)*255
    ignore = ((support > 0) & ~visible).astype(np.uint8)*255
    assert np.array_equal(degraded[support == 0], clean[support == 0])
    return degraded, truth, alpha, ignore, {
        "seed": seed, "nominal_stroke_width_px": width, "polarity": polarity,
        "opacity_uint8": 191, "color": color, "curves": curves,
        "truth_rule": "injected support with grayscale change >= 8; lower-contrast injected pixels ignored",
        "outside_alpha_changed_pixels": 0,
    }


def tile_probability(model, gray, tile, stride, predict=Detector._predict):
    h, w = gray.shape
    total = np.zeros((h, w), np.float32)
    weight = np.zeros((h, w), np.float32)
    boxes = []
    for y in Detector._positions(h, tile, stride):
        for x in Detector._positions(w, tile, stride):
            crop = gray[y:y+tile, x:x+tile]
            p = predict(model, crop)
            ch, cw = crop.shape
            window = np.maximum(np.outer(np.hanning(ch), np.hanning(cw)), .05).astype(np.float32)
            total[y:y+ch, x:x+cw] += p*window
            weight[y:y+ch, x:x+cw] += window
            boxes.append([x, y, x+cw, y+ch])
    assert np.all(weight > 0), "Tile coverage has a hole"
    return total / weight, boxes


def self_check():
    y, x = np.mgrid[:800, :1024]
    gray = ((x+y) % 256).astype(np.uint8)
    for tile, stride in ((512, 384), (256, 192)):
        p, boxes = tile_probability(None, gray, tile, stride, lambda _, image: image.astype(np.float32)/255)
        np.testing.assert_allclose(p, gray.astype(np.float32)/255, atol=2e-7)
        assert len(boxes) > 1
    clean = np.repeat(gray[..., None], 3, axis=2)
    a = inject(clean, SEED, 2, "bright")
    b = inject(clean, SEED, 2, "bright")
    for first, second in zip(a[:4], b[:4]):
        np.testing.assert_array_equal(first, second)
    assert a[1].any() and not np.any((a[1] > 0) & (a[3] > 0))


def prepare():
    self_check()
    if OUT.exists():
        raise RuntimeError(f"Preserve existing experiment: {OUT}")
    with (RELEASE / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    unique = {r["source_id"]: r for r in rows if r["split"] == "validation"}
    eligible = []
    for source_id, row in unique.items():
        metadata = read(RELEASE / row["metadata_path"])
        source = ROOT / "MarkedImages" / metadata["source_export_path"]
        rgb, original = fit(source)
        if max(original) >= 1024 and min(rgb.shape[:2]) >= 512:
            eligible.append((hashlib.sha256(f"{SEED}:{source_id}".encode()).hexdigest(), row, source, metadata))
    selected = sorted(eligible, key=lambda v: v[0])[:8]
    assert len(selected) == 8
    assert len({x[1]["content_group"] for x in selected}) == 8
    OUT.mkdir(parents=True)
    (OUT / "inputs").mkdir()
    (OUT / "masks").mkdir()
    inputs = []

    def save_input(sample_id, source, rgb, kind, source_id, **extra):
        path = OUT / "inputs" / f"{sample_id}.png"
        Image.fromarray(rgb).save(path)
        row = dict(sample_id=sample_id, source_id=source_id, kind=kind,
                   source_path=str(source), source_sha256=sha(source), input_path=str(path.relative_to(OUT)),
                   input_sha256=sha(path), working_size=[rgb.shape[1], rgb.shape[0]], **extra)
        inputs.append(row)
        return row

    for index, (_, row, source, metadata) in enumerate(selected):
        clean, original = fit(source)
        common = dict(original_size=list(original), content_group=row["content_group"],
                      metadata_sha256=sha(RELEASE / row["metadata_path"]))
        save_input(f"s{index:02d}_source", source, clean, "source_control", row["source_id"], **common)
        for width_label, width in (("thin", 2), ("thick", 6)):
            for polarity in ("bright", "dark"):
                sample_id = f"s{index:02d}_{width_label}_{polarity}"
                damaged, truth, alpha, ignore, params = inject(clean, SEED+index, width, polarity)
                item = save_input(sample_id, source, damaged, "synthetic", row["source_id"],
                                  width_class=width_label, polarity=polarity, generation=params, **common)
                for name, value in (("truth", truth), ("alpha", alpha), ("ignore", ignore)):
                    path = OUT / "inputs" / f"{sample_id}_{name}.png"
                    Image.fromarray(value).save(path)
                    item[name+"_path"] = str(path.relative_to(OUT))
                    item[name+"_sha256"] = sha(path)
    for record in read(PREVIOUS / "results_learned/records.json"):
        source = Path(record["source"])
        assert sha(source) == record["source_sha256"]
        rgb, original = fit(source)
        save_input(source.stem, source, rgb, "real", source.stem, original_size=list(original))
    dependencies = [Path(__file__), Path(implementation.__file__), CHECKPOINT,
                    MODEL_DIR / "detection_models/networks.py", MODEL_DIR / "detection_models/antialiasing.py",
                    RELEASE / "manifest.csv"]
    protocol = dict(experiment="scratch_scale_ablation_20260912", seed=SEED, inputs=inputs,
                    file_hashes={str(p): sha(p) for p in dependencies}, device="cpu", torch_threads=4,
                    modes={"global256": "whole image, short side 256, max long side 512",
                           "hybrid512": "max(global, 512 tiles/384 stride; tiles resized to 256)",
                           "hybrid256": "max(global, 256 tiles/192 stride; no tile downscale)"},
                    primary_threshold=.4, secondary_thresholds=[.2, .6], working_max_side=1024,
                    selected_sources=8, synthetic_images=32, source_controls=8, real_images=7,
                    tile_blend="Hann window floored at 0.05, normalized overlap; maximum with whole-image map",
                    model_trained_this_run=False, annotations_used=False, per_image_tuning=False,
                    selection=f"SHA256(seed:source_id) order; native longest side >=1024, fitted short side >=512; {len(eligible)} eligible",
                    limitations=["Reused validation sources: paired diagnostic, not a new untouched test set.",
                                 "Sources are near-clean candidates; control coverage is not a true false-positive rate.",
                                 "Synthetic truth contains only visible injected scratches; existing damage outside is scored as false positives.",
                                 "Real photos have no pixel truth; output inspection cannot establish real accuracy.",
                                 "Global maximum fusion cannot reduce selected pixels compared with global alone at the same threshold.",
                                 "Model pretraining overlap with these photos is unknown.",
                                 "All output masks use the shared standardized working coordinates, not original full-resolution coordinates."])
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    shutil.copyfile(__file__, OUT / "inference_source.py.txt")
    shutil.copyfile(implementation.__file__, OUT / "production_detector_source.py.txt")
    print(json.dumps({k: protocol[k] for k in ("selected_sources", "synthetic_images", "source_controls", "real_images", "selection")}), flush=True)


def metrics(pred, truth, ignore):
    pred, truth, valid = pred > 0, truth > 0, ignore == 0
    tp = int(np.count_nonzero(pred & truth & valid))
    fp = int(np.count_nonzero(pred & ~truth & valid))
    fn = int(np.count_nonzero(~pred & truth & valid))
    kernel = np.ones((5, 5), np.uint8)
    truth_near = cv2.dilate(truth.astype(np.uint8), kernel) > 0
    pred_near = cv2.dilate(pred.astype(np.uint8), kernel) > 0
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                f1=2*tp/max(2*tp+fp+fn, 1),
                precision_within_2px=float(np.count_nonzero(pred & truth_near & valid)/max(np.count_nonzero(pred & valid), 1)),
                recall_within_2px=float(np.count_nonzero(truth & pred_near & valid)/max(np.count_nonzero(truth & valid), 1)))


def run():
    import torch
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    protocol = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(encoding="ascii")
    for path, expected in protocol["file_hashes"].items():
        assert sha(path) == expected, f"Frozen dependency changed: {path}"
    for item in protocol["inputs"]:
        assert sha(item["source_path"]) == item["source_sha256"]
        for field in ("input", "truth", "alpha", "ignore"):
            if field+"_path" in item:
                assert sha(OUT / item[field+"_path"]) == item[field+"_sha256"]
    self_check()
    started = time.perf_counter()
    model, provenance = _load_model()
    Detector._predict(model, np.full((256, 256), 128, np.uint8))
    setup_seconds = time.perf_counter()-started
    records = read(OUT / "records.json") if (OUT / "records.json").exists() else []
    done = {r["sample_id"] for r in records}
    for record in records:
        for output in record["outputs"].values():
            assert sha(OUT / output["mask_path"]) == output["mask_sha256"]
    for index, item in enumerate(protocol["inputs"]):
        if item["sample_id"] in done:
            continue
        rgb = np.asarray(Image.open(OUT / item["input_path"]).convert("RGB"))
        gray = np.asarray(Image.fromarray(rgb).convert("L"))
        t = time.perf_counter()
        global_p = Detector._predict(model, gray)
        global_seconds = time.perf_counter()-t
        probabilities = {"global256": global_p}
        costs = {"global256": dict(seconds=global_seconds, network_calls=1, tiles=[])}
        for mode, tile, stride in (("hybrid512", 512, 384), ("hybrid256", 256, 192)):
            t = time.perf_counter()
            tiled, boxes = tile_probability(model, gray, tile, stride)
            probabilities[mode] = np.maximum(global_p, tiled)
            costs[mode] = dict(seconds=global_seconds+time.perf_counter()-t, network_calls=1+len(boxes), tiles=boxes)
        if index == 0:
            current = Detector(.5, max_side=1024).detect(rgb)
            np.testing.assert_array_equal(current, (probabilities["hybrid512"] >= .4).astype(np.uint8)*255)
            write(OUT / "implementation_check.json", dict(production_hybrid512_exact_mask_match=True,
                    tile_coverage_and_coordinate_self_check=True, setup_seconds=setup_seconds,
                    model_provenance=provenance, torch_version=torch.__version__))
        truth = np.asarray(Image.open(OUT / item["truth_path"])) if item["kind"] == "synthetic" else None
        ignore = np.asarray(Image.open(OUT / item["ignore_path"])) if truth is not None else None
        outputs = {}
        for mode, probability in probabilities.items():
            assert probability.shape == gray.shape and np.isfinite(probability).all()
            result = dict(costs[mode], thresholds={})
            for threshold in THRESHOLDS:
                mask = (probability >= threshold).astype(np.uint8)*255
                values = dict(coverage=float(np.mean(mask > 0)))
                if truth is not None:
                    values.update(metrics(mask, truth, ignore))
                result["thresholds"][str(threshold)] = values
                if threshold == .4:
                    path = OUT / "masks" / f"{item['sample_id']}_{mode}.png"
                    Image.fromarray(mask).save(path)
                    result.update(mask_path=str(path.relative_to(OUT)), mask_sha256=sha(path))
            outputs[mode] = result
            if mode != "global256":
                assert np.all(probability >= global_p), "Maximum fusion invariant broken"
        records.append(dict(sample_id=item["sample_id"], source_id=item["source_id"], kind=item["kind"],
                            width_class=item.get("width_class"), polarity=item.get("polarity"), outputs=outputs))
        write(OUT / "records.json", records)
        write(OUT / "status.json", dict(completed=len(records), total=len(protocol["inputs"]), status="running"))
        print(f"[{len(records)}/{len(protocol['inputs'])}] {item['sample_id']}: " + ", ".join(
            f"{m} {outputs[m]['seconds']:.2f}s, area {outputs[m]['thresholds']['0.4']['coverage']:.2%}" for m in MODES), flush=True)
    write(OUT / "status.json", dict(completed=len(records), total=len(protocol["inputs"]), status="complete"))
    print("All frozen inputs completed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    args = parser.parse_args()
    prepare() if args.action == "prepare" else run()
