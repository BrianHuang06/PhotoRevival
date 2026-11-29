"""Compare original scratch detectors on frozen images without retraining."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
import warnings
import multiprocessing
import shutil

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival import learn_scratch_detector as v1
from photo_revival import learn_scratch_v2 as v2
from photo_revival.paths import CLASSIFIERS_DIR

OUT = ROOT / "artifacts/evaluations/scratch_legacy_comparison_20260912"
SCALE = ROOT / "artifacts/evaluations/scratch_scale_ablation_20260912"
POLARITY = ROOT / "artifacts/evaluations/scratch_polarity_ablation_20260912"
MODES = ("rf_v1", "rf_v2", "legacy_rules", "texture_rules", "ridge_v3",
         "bopbtl_global", "bopbtl_hybrid", "bopbtl_union")
NEW_MODES = MODES[:5]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def metrics(mask, truth, ignore):
    pred, target, valid = mask > 0, truth > 0, ignore == 0
    tp, fp, fn = (int(x.sum()) for x in (pred & target & valid, pred & ~target & valid, ~pred & target & valid))
    kernel = np.ones((5, 5), np.uint8)
    p_near = cv2.dilate(pred.astype(np.uint8), kernel) > 0
    t_near = cv2.dilate(target.astype(np.uint8), kernel) > 0
    # Two-pixel tolerance is in common working-image coordinates.
    p_boundary = pred & ~(cv2.erode(pred.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & valid
    t_boundary = target & ~(cv2.erode(target.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & valid
    bp = float((p_boundary & (cv2.dilate(t_boundary.astype(np.uint8), kernel) > 0)).sum() / max(p_boundary.sum(), 1))
    br = float((t_boundary & (cv2.dilate(p_boundary.astype(np.uint8), kernel) > 0)).sum() / max(t_boundary.sum(), 1))
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1), f1=2*tp/max(2*tp+fp+fn, 1),
                precision_within_2px=float((pred & t_near & valid).sum()/max((pred & valid).sum(), 1)),
                recall_within_2px=float((target & p_near & valid).sum()/max((target & valid).sum(), 1)),
                boundary_precision_2px=bp, boundary_recall_2px=br, boundary_f1_2px=2*bp*br/max(bp+br, 1e-15))


def init_worker():
    global WORKER_V1, WORKER_V2
    cv2.setNumThreads(1)
    WORKER_V1, WORKER_V2 = v1.FeatureExtractor(32), v2.FeatureExtractor(32)


def compute_batch(jobs):
    results = []
    for index, y, x, digest, patch in jobs:
        feature = WORKER_V2.extract(patch)
        frequency = np.asarray(WORKER_V1._frequency_features(patch), np.float32) if y % 8 == 0 and x % 8 == 0 else None
        results.append((index, y, x, digest, feature, frequency))
    return results


def load_forests():
    import sklearn
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = v1.LearnedMaskDetector(str(CLASSIFIERS_DIR / "scratch_classifier.pkl"))
        second = v2.ImprovedMaskDetector(str(CLASSIFIERS_DIR / "scratch_classifier_v2.pkl"))
    first.trainer.classifier.n_jobs = 1
    second.classifier.n_jobs = 1
    assert first.patch_size == second.patch_size == 32
    assert first.trainer.classifier.classes_.tolist() == second.classifier.classes_.tolist() == [0, 1]
    info = dict(sklearn=sklearn.__version__, numpy=np.__version__, opencv=cv2.__version__,
                warnings=[str(w.message) for w in caught],
                dimensions=[int(first.trainer.classifier.n_features_in_), int(second.classifier.n_features_in_)],
                patch_size=32, rf_prediction_threads=1)
    return first, second, info


def extract_shared(gray, first, second, pool, cache=None, processes=False):
    cache = {} if cache is None else cache
    coords = [(y, x) for y in range(0, gray.shape[0] - 31, 4) for x in range(0, gray.shape[1] - 31, 4)]
    features = np.empty((len(coords), second.classifier.n_features_in_), np.float32)
    extra = np.zeros((len(coords), 3), np.float32)
    reused = 0
    start = time.perf_counter()
    last_report = start

    def compute(job):
        index, y, x, digest = job
        patch = gray[y:y+32, x:x+32]
        feature = second.extractor.extract(patch)
        frequency = np.asarray(first.trainer.feature_extractor._frequency_features(patch), np.float32) if y % 8 == 0 and x % 8 == 0 else None
        return index, y, x, digest, feature, frequency

    for begin in range(0, len(coords), 256):
        jobs = []
        for index in range(begin, min(begin + 256, len(coords))):
            y, x = coords[index]
            digest = hashlib.blake2b(gray[y:y+32, x:x+32].tobytes(), digest_size=16).digest()
            saved = cache.get((y, x))
            if saved is not None and saved[0] == digest:
                features[index] = saved[1]
                if saved[2] is not None:
                    extra[index] = saved[2]
                reused += 1
            else:
                jobs.append((index, y, x, digest))
        if processes:
            expanded = [(i, y, x, digest, gray[y:y+32, x:x+32].copy()) for i, y, x, digest in jobs]
            batches = [expanded[i:i+64] for i in range(0, len(expanded), 64)]
            results = (value for batch in pool.map(compute_batch, batches) for value in batch)
        else:
            results = pool.map(compute, jobs)
        for index, y, x, digest, feature, frequency in results:
            features[index] = feature
            if frequency is not None:
                extra[index] = frequency
            cache[(y, x)] = (digest, feature, frequency)
        if time.perf_counter() - last_report > 30:
            print(f"  features {min(begin+256, len(coords))}/{len(coords)}; reused {reused}", flush=True)
            last_report = time.perf_counter()
    return features, extra, coords, dict(seconds=time.perf_counter()-start, patches=len(coords), computed=len(coords)-reused, reused=reused)


def forest_outputs(gray, first, second, pool, cache=None, processes=False):
    features, extra, coords, timing = extract_shared(gray, first, second, pool, cache, processes)
    outputs = {}
    for name, detector, stride, threshold in (("rf_v1", first.trainer, 8, .5), ("rf_v2", second, 4, .3)):
        start = time.perf_counter()
        indices = [i for i, (y, x) in enumerate(coords) if y % stride == 0 and x % stride == 0]
        values = features[indices]
        if name == "rf_v1":
            values = np.concatenate((values, extra[indices]), axis=1)
        normalized = (values - detector.scaler_mean) / detector.scaler_std
        assert np.isfinite(normalized).all()
        probabilities = detector.classifier.predict_proba(normalized)[:, 1]
        total = np.zeros(gray.shape, np.float32)
        count = np.zeros(gray.shape, np.float32)
        for i, probability in zip(indices, probabilities):
            y, x = coords[i]
            total[y:y+32, x:x+32] += probability
            count[y:y+32, x:x+32] += 1
        response = total / np.maximum(count, 1)
        raw = (response > threshold).astype(np.uint8) * 255
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        raw = cv2.GaussianBlur(raw, (5, 5), 0)
        outputs[name] = (raw, dict(classify_merge_seconds=time.perf_counter()-start, patches=len(indices),
                                  stride=stride, score_threshold=threshold, uncovered_pixels=int((count == 0).sum())))
    return outputs, timing


def probe():
    cv2.setNumThreads(1)
    first, second, info = load_forests()
    rng = np.random.default_rng(20260912)
    samples = [rng.integers(0, 256, (32, 32), dtype=np.uint8), np.zeros((32, 32), np.uint8), np.full((32, 32), 255, np.uint8)]
    for patch in samples:
        a = first.trainer.feature_extractor.extract(patch)
        b = np.concatenate((second.extractor.extract(patch), np.asarray(first.trainer.feature_extractor._frequency_features(patch), np.float32)))
        np.testing.assert_array_equal(a, b)
    small = rng.integers(0, 256, (65, 71), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs, _ = forest_outputs(small, first, second, pool)
        np.testing.assert_array_equal(outputs["rf_v1"][0], first.detect(small, stride=8, threshold=.5))
        np.testing.assert_array_equal(outputs["rf_v2"][0], second.detect(small, stride=4, threshold=.3))
        benchmark = rng.integers(0, 256, (160, 192), dtype=np.uint8)
        _, timing = forest_outputs(benchmark, first, second, pool)
    info.update(feature_sharing_exact=True, original_methods_exact_on_probe=True,
                benchmark=timing, patches_per_second=timing["patches"] / timing["seconds"])
    print(json.dumps(info, indent=2), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "preflight.json").exists():
        raise RuntimeError("Existing preflight is preserved")
    (OUT / "preflight.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def probe_processes():
    cv2.setNumThreads(1)
    first, second, info = load_forests()
    rng = np.random.default_rng(20260912)
    small = rng.integers(0, 256, (65, 71), dtype=np.uint8)
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker) as pool:
        outputs, _ = forest_outputs(small, first, second, pool, processes=True)
        np.testing.assert_array_equal(outputs["rf_v1"][0], first.detect(small, stride=8, threshold=.5))
        np.testing.assert_array_equal(outputs["rf_v2"][0], second.detect(small, stride=4, threshold=.3))
        benchmark = rng.integers(0, 256, (256, 256), dtype=np.uint8)
        cache = {}
        a, timing = forest_outputs(benchmark, first, second, pool, cache, processes=True)
        b, cached_timing = forest_outputs(benchmark, first, second, pool, cache, processes=True)
        for mode in a:
            np.testing.assert_array_equal(a[mode][0], b[mode][0])
        assert cached_timing["computed"] == 0
    info.update(process_workers=4, original_methods_exact_on_probe=True, cache_exact_on_probe=True,
                benchmark=timing, cached_benchmark=cached_timing,
                patches_per_second=timing["patches"] / timing["seconds"])
    print(json.dumps(info, indent=2), flush=True)
    path = OUT / "preflight_processes.json"
    if path.exists():
        raise RuntimeError("Existing process preflight is preserved")
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")


def prepare():
    if (OUT / "protocol.json").exists():
        raise RuntimeError("Preserve frozen experiment")
    preflight = read(OUT / "preflight_processes.json")
    assert preflight["original_methods_exact_on_probe"] and preflight["cache_exact_on_probe"]
    old = read(SCALE / "protocol.json")
    assert read(SCALE / "status.json")["status"] == read(POLARITY / "status.json")["status"] == "complete"
    scale_records = {r["sample_id"]: r for r in read(SCALE / "records.json")}
    polarity_records = {r["sample_id"]: r for r in read(POLARITY / "records.json")}
    polarity_inputs = {r["sample_id"]: r for r in read(POLARITY / "protocol.json")["inputs"]}
    inputs = old["inputs"]
    assert len(inputs) == len(scale_records) == len(polarity_records) == 47
    for directory in ("inputs", "masks", "raw_masks"):
        (OUT / directory).mkdir(exist_ok=True)
    for item in inputs:
        assert item["input_sha256"] == polarity_inputs[item["sample_id"]]["input_sha256"]
        assert sha(item["source_path"]) == item["source_sha256"]
        for name in ("input", "truth", "alpha", "ignore"):
            if name + "_path" in item:
                source = SCALE / item[name + "_path"]
                assert sha(source) == item[name + "_sha256"]
                shutil.copyfile(source, OUT / item[name + "_path"])
        item["references"] = {}
        for mode, base, records, old_mode in (
            ("bopbtl_global", POLARITY, polarity_records, "original"),
            ("bopbtl_union", POLARITY, polarity_records, "union"),
            ("bopbtl_hybrid", SCALE, scale_records, "hybrid512"),
        ):
            output = records[item["sample_id"]]["outputs"][old_mode]
            source = base / output["mask_path"]
            assert sha(source) == output["mask_sha256"]
            item["references"][mode] = dict(path=str(source), sha256=output["mask_sha256"],
                                           seconds=output["seconds"], recorded_scores=output["thresholds"]["0.4"])
    dependencies = [Path(__file__), Path(v1.__file__), Path(v2.__file__),
                    CLASSIFIERS_DIR / "scratch_classifier.pkl", CLASSIFIERS_DIR / "scratch_classifier_v2.pkl"]
    dependencies += [ROOT / "src/photo_revival" / n for n in ("precise_mask_detector.py", "texture_mask_detector.py", "scratch_detection.py", "learned_scratch_detection.py")]
    for base in (SCALE, POLARITY):
        assert sha(base / "protocol.json") == (base / "protocol.sha256").read_text(encoding="ascii")
        dependencies.extend([base / "protocol.json", base / "records.json"])
    inputs = [r for r in inputs if r["kind"] == "real"] + [r for r in inputs if r["kind"] != "real"]
    protocol = dict(experiment=OUT.name, inputs=inputs, source_count=8, synthetic=32, controls=8, real=7,
                    file_hashes={str(p): sha(p) for p in dependencies},
                    working_geometry="exact previous 47 PNG inputs, unchanged, longest side <=1024; same injected truth/ignore",
                    manual_masks_used=False, model_trained=False, downloads=False, device="cpu",
                    process_workers=4, opencv_threads_per_worker=1, rf_predict_threads=1,
                    methods={
                        "rf_v1": "saved v1 forest; original 32px window, stride 8, probability >0.5, original close + GaussianBlur",
                        "rf_v2": "saved v2 forest; original 32px window, stride 4, probability >0.3, original close + GaussianBlur",
                        "legacy_rules": "original PreciseMaskDetector at sensitivity=0.5, same rule body as former pipeline",
                        "texture_rules": "original TextureBasedMaskDetector at sensitivity=0.5; texture statistics are unused by detect, no texture loading required",
                        "ridge_v3": "subsequent bilateral-ridge-v3, sensitivity=0.5, max_side=1600",
                        "bopbtl_global": "reused previous original global256, threshold >=0.4",
                        "bopbtl_hybrid": "reused previous production-style global + overlapping512 tiles, threshold >=0.4 on same working image",
                        "bopbtl_union": "reused previous global original/inverted max fusion, threshold >=0.4 (not tiled inversion)",
                    },
                    mask_standardization="raw uint8 outputs saved; primary mask raw>=128, secondary raw>0 to disclose blurred-edge sensitivity",
                    optimizations="v1/v2 common features shared exactly; 4 CPU processes; reuse only identical gray 32px patches at same coordinates within one source, checked by 128-bit digest",
                    timing="RF joint extraction and each classifier/merge measured separately; standalone RF timing measured on fixed 256x256 crop of first real input; historic neural timings labeled reused",
                    rf_patch_border_policy="preserve original range(0,length-32+1,stride); uncovered edge pixels recorded, not silently fixed",
                    limitations=[
                        "Development cohort reused, not unseen test evidence; previous model training overlap unknown.",
                        "Legacy RF training origins were not stored in its pickle, so independence from these photos cannot be certified.",
                        "Synthetic truth contains only newly injected visible scratches, not all existing damage.",
                        "Source controls are not verified damage-free; their candidate coverage is not a false-positive rate.",
                        "Real photos lack pixel truth; qualitative inspection cannot establish real segmentation accuracy.",
                        "Default operating points differ between algorithms and scores are not calibrated to a common threshold.",
                        "RF outputs are block classification aggregates, not learned pixel boundaries. Their training scripts resized to512; this common1024 evaluation tests this transfer too.",
                        "Rule methods detect other damage as well, while quantitative labels cover only injected scratches.",
                        "TextureBasedMaskDetector stores texture statistics but does not use them in detect; this is a rule method, not a trained classifier.",
                    ])
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    snapshots = OUT / "source_snapshot"
    snapshots.mkdir(exist_ok=True)
    for p in dependencies:
        if p.suffix == ".py":
            shutil.copyfile(p, snapshots / (p.name + ".txt"))
    write(OUT / "status.json", dict(status="prepared", inputs=47, modes=len(MODES), outputs_complete=0))
    print("Frozen 47 unchanged inputs, 8 methods, 376 outputs; no training.", flush=True)


def verify_protocol():
    protocol = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(encoding="ascii")
    for path, digest in protocol["file_hashes"].items():
        assert sha(path) == digest, path
    for item in protocol["inputs"]:
        assert sha(item["source_path"]) == item["source_sha256"]
        for name in ("input", "truth", "ignore", "alpha"):
            if name + "_path" in item:
                assert sha(OUT / item[name + "_path"]) == item[name + "_sha256"]
        for ref in item["references"].values():
            assert sha(ref["path"]) == ref["sha256"]
    return protocol


def measured_output(raw, item, mode, cost):
    assert raw.dtype == np.uint8 and raw.ndim == 2 and list(raw.shape[::-1]) == item["working_size"]
    raw_path = OUT / "raw_masks" / f"{item['sample_id']}_{mode}.png"
    mask_path = OUT / "masks" / f"{item['sample_id']}_{mode}.png"
    Image.fromarray(raw).save(raw_path)
    mask = (raw >= 128).astype(np.uint8) * 255
    Image.fromarray(mask).save(mask_path)
    values = dict(coverage=float(np.mean(mask > 0)))
    positive = dict(coverage=float(np.mean(raw > 0)))
    if item["kind"] == "synthetic":
        truth, ignore = (np.asarray(Image.open(OUT / item[k+"_path"])) for k in ("truth", "ignore"))
        values.update(metrics(mask, truth, ignore))
        positive.update(metrics(raw, truth, ignore))
    return dict(raw_path=str(raw_path.relative_to(OUT)), raw_sha256=sha(raw_path),
                mask_path=str(mask_path.relative_to(OUT)), mask_sha256=sha(mask_path),
                scores=values, raw_positive_scores=positive, cost=cost)


def run():
    from photo_revival.precise_mask_detector import PreciseMaskDetector
    from photo_revival.texture_mask_detector import TextureBasedMaskDetector
    from photo_revival.scratch_detection import ScratchDetector
    import psutil
    cv2.setNumThreads(1)
    protocol = verify_protocol()
    started = time.perf_counter()
    records = read(OUT / "records.json") if (OUT / "records.json").exists() else [dict(sample_id=i["sample_id"], source_id=i["source_id"], kind=i["kind"], width_class=i.get("width_class"), polarity=i.get("polarity"), outputs={}) for i in protocol["inputs"]]
    by_id = {r["sample_id"]: r for r in records}
    assert len(records) == len(by_id) == 47
    for record in records:
        for output in record["outputs"].values():
            for name in ("mask", "raw"):
                assert sha(OUT / output[name+"_path"]) == output[name+"_sha256"]

    def persist(current, phase):
        write(OUT / "records.json", records)
        write(OUT / "status.json", dict(status="running", inputs=47, modes=len(MODES), current=current,
                                       phase=phase, outputs_complete=sum(len(r["outputs"]) for r in records)))

    rules = {"legacy_rules": PreciseMaskDetector(.5), "texture_rules": TextureBasedMaskDetector(sensitivity=.5), "ridge_v3": ScratchDetector(.5, max_side=1600)}
    for item in protocol["inputs"]:
        record = by_id[item["sample_id"]]
        rgb = np.asarray(Image.open(OUT / item["input_path"]).convert("RGB"))
        for mode, ref in item["references"].items():
            if mode not in record["outputs"]:
                raw = np.asarray(Image.open(ref["path"]))
                result = measured_output(raw, item, mode, dict(seconds=ref["seconds"], reused=True, source=ref["path"]))
                for key, value in ref["recorded_scores"].items():
                    assert result["scores"][key] == value, (item["sample_id"], mode, key)
                record["outputs"][mode] = result
        for mode, detector in rules.items():
            if mode not in record["outputs"]:
                start = time.perf_counter()
                raw = detector.detect(rgb)
                elapsed = time.perf_counter() - start
                record["outputs"][mode] = measured_output(raw, item, mode, dict(seconds=elapsed, reused=False))
        persist(item["sample_id"], "rules_and_references")
        print(f"Rules/reference ready {item['sample_id']}", flush=True)
    first, second, runtime = load_forests()
    # A fixed small real crop verifies optimized inference against both full old methods.
    sample = np.asarray(Image.open(OUT / protocol["inputs"][0]["input_path"]).convert("RGB"))[:256, :256]
    gold, benchmark_times = {}, {}
    for mode, detector in (("rf_v1", first), ("rf_v2", second)):
        start = time.perf_counter()
        gold[mode] = detector.detect(sample)
        benchmark_times[mode] = time.perf_counter() - start
    cache, current_source = {}, None
    peak_rss, min_available = 0, psutil.virtual_memory().available
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker) as pool:
        checked, _ = forest_outputs(cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY), first, second, pool, processes=True)
        for mode in gold:
            np.testing.assert_array_equal(gold[mode], checked[mode][0])
        write(OUT / "implementation_check.json", dict(full_old_methods_equal_on_fixed_real_crop=True,
                  small_crop_size=[256, 256], sample_id=protocol["inputs"][0]["sample_id"],
                  standalone_crop_seconds=benchmark_times, feature_shared_exact=True, cache_exact=True, runtime=runtime))
        for item in protocol["inputs"]:
            record = by_id[item["sample_id"]]
            if all(m in record["outputs"] for m in ("rf_v1", "rf_v2")):
                continue
            if current_source != item["source_id"]:
                cache.clear()
                current_source = item["source_id"]
            rgb = np.asarray(Image.open(OUT / item["input_path"]).convert("RGB"))
            persist(item["sample_id"], "random_forests")
            print(f"RF starting {item['sample_id']}", flush=True)
            output, extraction = forest_outputs(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), first, second, pool, cache, processes=True)
            record["joint_feature_extraction"] = extraction
            for mode, (raw, cost) in output.items():
                record["outputs"][mode] = measured_output(raw, item, mode, cost)
            process = psutil.Process()
            rss = process.memory_info().rss + sum(p.memory_info().rss for p in process.children() if p.is_running())
            peak_rss = max(peak_rss, rss)
            min_available = min(min_available, psutil.virtual_memory().available)
            persist(item["sample_id"], "random_forests")
            print(f"RF complete {item['sample_id']}: {extraction}; areas " + ", ".join(f"{m} {record['outputs'][m]['scores']['coverage']:.2%}" for m in ("rf_v1", "rf_v2")), flush=True)
    write(OUT / "runtime.json", dict(seconds=time.perf_counter()-started, measured_scope="this invocation",
               peak_sampled_parent_children_rss_bytes=peak_rss, minimum_sampled_available_ram_bytes=min_available,
               memory_sampling="after each RF image, not continuous peak measurement", device="cpu", model_downloaded=False))
    assert all(set(r["outputs"]) == set(MODES) for r in records)
    write(OUT / "status.json", dict(status="complete", inputs=47, modes=len(MODES), outputs_complete=376))
    print("Complete: 47 images x 8 methods = 376 masks.", flush=True)


def report():
    from report_legacy_scratch import main
    main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["probe", "probe_processes", "prepare", "run", "report"])
    args = parser.parse_args()
    {"probe": probe, "probe_processes": probe_processes, "prepare": prepare, "run": run, "report": report}[args.action]()
