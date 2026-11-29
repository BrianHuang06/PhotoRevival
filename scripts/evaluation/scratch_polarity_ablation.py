"""Frozen, paired grayscale inversion experiment. No training or manual masks."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image

import scratch_scale_ablation as prior

ROOT = prior.ROOT
PREVIOUS = prior.OUT
OUT = ROOT / "artifacts/evaluations/scratch_polarity_ablation_20260912"
MODES = ("original", "inverted", "union")
THRESHOLDS = (.2, .4, .6)
read, write, sha, metrics = prior.read, prior.write, prior.sha, prior.metrics


def invert(gray):
    assert gray.dtype == np.uint8 and gray.ndim == 2
    return 255 - gray


def self_check():
    # Intensity inversion preserves spatial coordinates, including image corners.
    gray = np.arange(256, dtype=np.uint8).reshape(16, 16)
    np.testing.assert_array_equal(invert(invert(gray)), gray)
    assert invert(gray)[0, 0] == 255 and invert(gray)[-1, -1] == 0
    p = gray.astype(np.float32) / 255
    q = invert(gray).astype(np.float32) / 255
    for threshold in THRESHOLDS:
        np.testing.assert_array_equal(np.maximum(p, q) >= threshold,
                                      (p >= threshold) | (q >= threshold))
    truth = np.array([[255, 0], [255, 0]], np.uint8)
    pred = np.array([[255, 255], [0, 255]], np.uint8)
    ignore = np.array([[0, 0], [0, 255]], np.uint8)
    result = metrics(pred, truth, ignore)
    assert (result["tp"], result["fp"], result["fn"], result["f1"]) == (1, 1, 1, .5)


def prepare():
    self_check()
    if OUT.exists():
        raise RuntimeError(f"Preserve existing experiment: {OUT}")
    old = read(PREVIOUS / "protocol.json")
    assert sha(PREVIOUS / "protocol.json") == (PREVIOUS / "protocol.sha256").read_text(encoding="ascii")
    assert read(PREVIOUS / "status.json")["status"] == "complete"
    records = {r["sample_id"]: r for r in read(PREVIOUS / "records.json")}
    inputs = copy.deepcopy(old["inputs"])
    assert len(inputs) == len(records) == 47
    # Validate everything before writing the new frozen protocol.
    for item in inputs:
        assert sha(item["source_path"]) == item["source_sha256"]
        for name in ("input", "truth", "ignore", "alpha"):
            if name + "_path" in item:
                assert sha(PREVIOUS / item[name + "_path"]) == item[name + "_sha256"]
        baseline = records[item["sample_id"]]["outputs"]["global256"]
        item["baseline_mask_path"] = str(PREVIOUS / baseline["mask_path"])
        item["baseline_mask_sha256"] = baseline["mask_sha256"]
        assert sha(item["baseline_mask_path"]) == item["baseline_mask_sha256"]
    (OUT / "inputs").mkdir(parents=True)
    (OUT / "masks").mkdir()
    for item in inputs:
        for name in ("input", "truth", "ignore", "alpha"):
            if name + "_path" in item:
                shutil.copyfile(PREVIOUS / item[name + "_path"], OUT / item[name + "_path"])
    dependencies = [Path(__file__), Path(prior.__file__), Path(prior.implementation.__file__),
                    prior.CHECKPOINT, prior.MODEL_DIR / "detection_models/networks.py",
                    prior.MODEL_DIR / "detection_models/antialiasing.py",
                    PREVIOUS / "protocol.json", PREVIOUS / "records.json"]
    protocol = dict(
        experiment=OUT.name, seed=prior.SEED, inputs=inputs,
        parent_experiment=str(PREVIOUS), file_hashes={str(p): sha(p) for p in dependencies},
        device="cpu", torch_threads=4, model_trained_this_run=False,
        manual_annotations_used=False, per_image_tuning=False,
        working_max_side=1024, coordinate_system="same frozen working image pixels as previous experiment",
        input_transform="PIL RGB to L; inverted branch is uint8 255-gray, no spatial flip",
        scale="both branches use whole image short side 256, max long side 512, then resize scores back",
        scale_selection="prior global256 baseline; fixed scale isolates inversion without a tile-scale confound",
        primary_threshold=.4, secondary_thresholds=[.2, .6],
        modes={"original": "predict(gray)", "inverted": "predict(255-gray)",
               "union": "maximum(original score, inverted score), then apply same threshold"},
        thresholds_selected_before_inference=True,
        predicted_scores="uncalibrated sigmoid responses, not calibrated damage probabilities",
        primary_outputs="save binary masks at 0.4; all three fixed thresholds measured without selection",
        primary_metrics=["pooled pixel precision, recall, F1 on injected visible scratch truth",
                         "bright/dark and 2px/6px stratified metrics",
                         "incremental TP and outside-injection selected pixels of union vs original",
                         "source-control candidate area, not true false-positive rate"],
        baseline_reproduction="compare original mask against all 47 previous global256 masks pixel for pixel",
        limitations=[
            "Same eight development sources reused; diagnostic paired experiment, not untouched test data.",
            "Source controls can contain existing damage; candidate area is not a true false-positive rate.",
            "Synthetic truth labels only visible newly injected scratches. Existing damage outside it counts as FP.",
            "Seven real photos have no pixel ground truth; visual output inspection cannot establish accuracy.",
            "Union cannot remove any original candidate at the same threshold and may add false positives.",
            "No per-image human masks, parameter tuning, training, restoration or LoRA changes.",
            "Pretrained model overlap with these images is unknown.",
            "Global-only study does not establish the outcome of inversion with the production tiled detector.",
        ],
    )
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    shutil.copyfile(__file__, OUT / "inference_source.py.txt")
    shutil.copyfile(prior.implementation.__file__, OUT / "production_detector_source.py.txt")
    write(OUT / "status.json", dict(status="prepared", completed=0, total=47))
    print(f"Frozen {len(inputs)} identical inputs; 3 modes; threshold 0.4 (secondary 0.2, 0.6).", flush=True)


def verify_protocol():
    protocol = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(encoding="ascii")
    for path, digest in protocol["file_hashes"].items():
        assert sha(path) == digest, f"Frozen dependency changed: {path}"
    for item in protocol["inputs"]:
        assert sha(item["source_path"]) == item["source_sha256"]
        assert sha(item["baseline_mask_path"]) == item["baseline_mask_sha256"]
        for name in ("input", "truth", "ignore", "alpha"):
            if name + "_path" in item:
                assert sha(OUT / item[name + "_path"]) == item[name + "_sha256"]
    return protocol


def run():
    import torch
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    protocol = verify_protocol()
    self_check()
    setup_start = time.perf_counter()
    model, provenance = prior._load_model()
    prior.Detector._predict(model, np.full((256, 256), 128, np.uint8))
    setup_seconds = time.perf_counter() - setup_start
    records = read(OUT / "records.json") if (OUT / "records.json").exists() else []
    done = {r["sample_id"] for r in records}
    assert len(done) == len(records)
    assert done.issubset({r["sample_id"] for r in protocol["inputs"]})
    for record in records:
        for output in record["outputs"].values():
            assert sha(OUT / output["mask_path"]) == output["mask_sha256"]
    run_start = time.perf_counter()
    for item in protocol["inputs"]:
        if item["sample_id"] in done:
            continue
        with Image.open(OUT / item["input_path"]) as input_image:
            gray = np.asarray(input_image.convert("RGB").convert("L"))
        probabilities, costs = {}, {}
        for mode, values in (("original", gray), ("inverted", invert(gray))):
            start = time.perf_counter()
            probabilities[mode] = prior.Detector._predict(model, values)
            costs[mode] = dict(seconds=time.perf_counter() - start, network_calls=1)
        start = time.perf_counter()
        probabilities["union"] = np.maximum(probabilities["original"], probabilities["inverted"])
        costs["union"] = dict(seconds=costs["original"]["seconds"] + costs["inverted"]["seconds"]
                              + time.perf_counter() - start, network_calls=2)
        truth = np.asarray(Image.open(OUT / item["truth_path"])) if item["kind"] == "synthetic" else None
        ignore = np.asarray(Image.open(OUT / item["ignore_path"])) if truth is not None else None
        outputs = {}
        for mode in MODES:
            probability = probabilities[mode]
            assert probability.shape == gray.shape and np.isfinite(probability).all()
            assert probability.min() >= 0 and probability.max() <= 1
            result = dict(costs[mode], thresholds={})
            for threshold in THRESHOLDS:
                mask = (probability >= threshold).astype(np.uint8) * 255
                score = dict(coverage=float(np.mean(mask > 0)))
                if truth is not None:
                    score.update(metrics(mask, truth, ignore))
                result["thresholds"][str(threshold)] = score
                if threshold == .4:
                    path = OUT / "masks" / f"{item['sample_id']}_{mode}.png"
                    Image.fromarray(mask).save(path)
                    result.update(mask_path=str(path.relative_to(OUT)), mask_sha256=sha(path))
                    if mode == "original":
                        np.testing.assert_array_equal(mask, np.asarray(Image.open(item["baseline_mask_path"])))
            outputs[mode] = result
        added = {}
        for threshold in THRESHOLDS:
            original = probabilities["original"] >= threshold
            inverse = probabilities["inverted"] >= threshold
            union = probabilities["union"] >= threshold
            np.testing.assert_array_equal(union, original | inverse)
            extra = union & ~original
            stats = dict(selected_pixels=int(extra.sum()), area_fraction=float(extra.mean()))
            if truth is not None:
                valid, target = ignore == 0, truth > 0
                stats.update(tp=int((extra & target & valid).sum()),
                             outside_truth=int((extra & ~target & valid).sum()),
                             ignored_pixels=int((extra & ~valid).sum()))
                assert outputs["union"]["thresholds"][str(threshold)]["tp"] == outputs["original"]["thresholds"][str(threshold)]["tp"] + stats["tp"]
            added[str(threshold)] = stats
        records.append(dict(sample_id=item["sample_id"], source_id=item["source_id"], kind=item["kind"],
                            width_class=item.get("width_class"), polarity=item.get("polarity"),
                            baseline_exact_match=True, outputs=outputs, union_added=added))
        write(OUT / "records.json", records)
        write(OUT / "status.json", dict(status="running", completed=len(records), total=len(protocol["inputs"])))
        print(f"[{len(records)}/47] {item['sample_id']}: " + ", ".join(
            f"{m} area {outputs[m]['thresholds']['0.4']['coverage']:.2%}" for m in MODES), flush=True)
    write(OUT / "runtime.json", dict(model_provenance=provenance, torch_version=torch.__version__,
                                      setup_seconds=setup_seconds, run_seconds=time.perf_counter() - run_start,
                                      runtime_scope="this invocation; per-image times persisted in records",
                                      device="cpu", torch_threads=4, inference_cuda_used=False))
    write(OUT / "status.json", dict(status="complete", completed=len(records), total=len(protocol["inputs"])))
    print("All 47 pairs complete; every original mask matches previous global256 baseline.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "check"])
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "check": self_check}[args.action]()
