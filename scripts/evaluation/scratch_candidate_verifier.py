"""Candidate-only second-stage classifier with source-disjoint calibration.

Frozen original BOPBTL + inversion supplies candidates. A small tree classifier
scores connected candidate fragments using image-only geometry/context features.
Synthetic alpha labels are used only for training/calibration/scoring, never as
input features or to position candidates. No downloads or production changes.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/training"))
import pilot_bopbtl_detector as prior
from photo_revival import learned_scratch_detection as detector

OUT = ROOT / "artifacts/evaluations/scratch_candidate_verifier_20260914"
PREV = prior.OUT
SEED = 2026091402
GATES = (0., .005, .01, .02, .03, .05, .075, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9)
CONFIDENCES = (.4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95)
MODES = ("baseline", "conservative", "balanced", "confidence_only")
read, write, sha, image, link = prior.read, prior.write, prior.sha, prior.image, prior.link


def seed_for(value):
    return int.from_bytes(hashlib.sha256(f"{SEED}:{value}".encode()).digest()[:8], "little")


def prepare():
    if OUT.exists():
        raise RuntimeError(f"Preserve existing output: {OUT}")
    parent = read(PREV / "protocol.json")
    prior.verify(parent)
    assert read(PREV / "audit.json")["status"] == "passed"
    by_source = {}
    for row in parent["training"]:
        by_source.setdefault(row["source_id"], []).append(row)
    selected = sorted(by_source, key=seed_for)[:80]
    training, calibration = [], []
    for i, source in enumerate(selected):
        row = sorted(by_source[source], key=lambda r: seed_for(r["sample_id"]))[0]
        target = training if i < 64 else calibration
        target.append(row)
    assert len(training) == 64 and len(calibration) == 16
    assert not ({r['content_group'] for r in training} & {r['content_group'] for r in calibration})
    records = {r["sample_id"]: r for r in read(PREV / "records.json")}
    evaluation = []
    for row in parent["evaluation"]:
        row = json.loads(json.dumps(row))
        baseline = records[row["sample_id"]]["outputs"]["base_union"]
        row["baseline"] = dict(path=str(PREV / baseline["mask_path"]), sha256=baseline["mask_sha256"])
        assert sha(row["baseline"]["path"]) == row["baseline"]["sha256"]
        evaluation.append(row)
    # Existing source/content/decoded-hash and evaluation-texture exclusion is
    # inherited from the audited parent pool. Calibration separates source IDs.
    jobs = []
    for split, rows in (("train", training), ("calibration", calibration)):
        for row in rows:
            for kind in ("texture", "lines", "control"):
                jobs.append(dict(id=f"{split}_{row['sample_id']}_{kind}", split=split, kind=kind,
                                 source_id=row["source_id"], row=row, seed=seed_for(row['sample_id']+kind)))
    deps = [Path(__file__), Path(detector.__file__), Path(prior.__file__), detector.CHECKPOINT,
            detector.MODEL_DIR / "detection_models/networks.py", detector.MODEL_DIR / "detection_models/antialiasing.py",
            PREV / "protocol.json", PREV / "records.json", PREV / "audit.json"]
    protocol = dict(experiment=OUT.name, seed=SEED, jobs=jobs, evaluation=evaluation,
        dependencies={str(p): sha(p) for p in deps},
        selection=dict(train_sources=64, calibration_sources=16, train_images=192, calibration_images=48,
                       evaluation_images=109, evaluation_new_texture_sources=24, evaluation_texture_files_excluded=True,
                       source_disjoint=True, source_selection="Seeded SHA256 rank of prior eligible training pool, one existing texture pair per source",
                       calibration_texture_caveat="Calibration and train may share texture files; evaluation's 34 texture files excluded from both. Calibration photo sources do not overlap training."),
        candidates=dict(checkpoint="original unchanged BOPBTL", inference="CPU float32, 4 threads, same PIL gray and global short256/maxlong512 as frozen parent",
                        threshold=.4, union="max(p(gray),p(255-gray))", regions="8-connected components within uniform cells spanning 32 network-input pixels; no annotation-dependent ROI",
                        gate="Keep or remove whole candidate fragment; final mask always subset of baseline. All-keep must reconstruct baseline exactly."),
        synthetic_lines=dict(count=8, width_px=[1, 2, 3, 4], polarity="four bright and four dark, shuffled",
                             opacity_range=[.55, .95], geometry="independent mildly curved polylines; fixed per-source seed; training/calibration only",
                             truth="compositing alpha >0 with grayscale difference >=3; lower-contrast injected pixels ignored"),
        classifier=dict(type="HistGradientBoostingClassifier", max_iter=120, max_leaf_nodes=15,
                        learning_rate=.06, min_samples_leaf=30, l2_regularization=1., max_bins=128,
                        early_stopping=False, random_state=SEED,
                        labels="Each candidate feature has positive/negative weighted rows equal to its injected TP/FP pixels; equal total weight per training image, no class balancing",
                        negative_caveat="Existing assistant_visual target images supply weak normal examples, not verified clean gold",
                        inputs="geometry, grayscale context, local contrast, gradients/coherence, BOPBTL original/inverted confidence; never clean reference, truth or image ID"),
        thresholds=dict(gates=list(GATES), confidences=list(CONFIDENCES),
                        conservative="Largest gate retaining >=95% of calibration detected TP overall and >=90% separately on texture and lines; optimize on synthetic calibration only",
                        balanced="Gate maximizing pooled calibration synthetic F1; ties choose lower threshold; exploratory tradeoff",
                        confidence_only="Largest first-stage confidence threshold satisfying same TP-retention conditions",
                        frozen_before_evaluation=True, real_images_never_used_for_selection=True),
        limitations=["Candidate filtering cannot recover first-stage misses", "Mixed true/false pixels inside a fragment get the same decision",
                     "Previously viewed evaluation is a development benchmark, not a new blind test", "Real photos have no pixel ground truth",
                     "Synthetic alpha masks include texture blobs/abrasions, not only narrow scratches", "Base model pretraining overlap unknown"])
    OUT.mkdir(parents=True)
    (OUT / "features").mkdir()
    (OUT / "training_examples").mkdir()
    shutil.copyfile(__file__, OUT / "experiment_script_snapshot.py")
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    write(OUT / "status.json", dict(status="prepared"))
    print(json.dumps(protocol["selection"], indent=2), flush=True)


def verify(protocol):
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    for path, digest in protocol["dependencies"].items():
        assert sha(path) == digest, f"Changed dependency: {path}"
    seen = set()
    for row in [j["row"] for j in protocol["jobs"]] + protocol["evaluation"]:
        for f in list(row["files"].values()) + ([row["baseline"]] if "baseline" in row else []):
            if f["path"] not in seen:
                assert sha(f["path"]) == f["sha256"]
                seen.add(f["path"])


def line_pair(clean, seed):
    rng = np.random.default_rng(seed)
    h, w = clean.shape
    damaged = clean.astype(np.float32).copy()
    support = np.zeros_like(clean, dtype=bool)
    polarities = np.array([0, 1]*4)
    rng.shuffle(polarities)
    for polarity in polarities:
        center = rng.uniform(.12, .88, 2) * [w, h]
        theta = rng.uniform(0, np.pi)
        direction = np.array([np.cos(theta), np.sin(theta)])
        perpendicular = np.array([-direction[1], direction[0]])
        length = rng.uniform(.12, .6) * min(h, w)
        bend = rng.uniform(-.06, .06) * min(h, w)
        points = [tuple(center + direction*t*length + perpendicular*bend*np.sin((t+.5)*np.pi))
                  for t in np.linspace(-.5, .5, 21)]
        layer = Image.new("L", (w, h))
        ImageDraw.Draw(layer).line(points, fill=255, width=int(rng.choice([1, 2, 3, 4])), joint="curve")
        alpha = np.asarray(layer, dtype=np.float32)/255 * rng.uniform(.55, .95)
        color = int(rng.integers(220, 251) if polarity else rng.integers(5, 36))
        damaged = damaged*(1-alpha)+color*alpha
        support |= alpha > 0
    damaged = np.rint(damaged).clip(0, 255).astype(np.uint8)
    visible = np.abs(damaged.astype(float)-clean) >= 3
    truth, ignore = support & visible, support & ~visible
    assert np.array_equal(damaged[~support], clean[~support])
    return damaged, truth, ignore


def load_job(job):
    files = job["row"]["files"]
    clean = image(files["clean"]["path"])
    if job["kind"] == "lines":
        return line_pair(clean, job["seed"])
    if job["kind"] == "texture":
        return image(files["input"]["path"]), image(files["truth"]["path"]) > 0, np.zeros_like(clean, bool)
    return clean, np.zeros_like(clean, bool), np.zeros_like(clean, bool)


def predict(model, gray):
    p = detector.LearnedScratchDetector._predict(model, gray)
    q = detector.LearnedScratchDetector._predict(model, 255-gray)
    return p, q


def features(gray, p, q, baseline):
    """No labels/reference input; candidate coordinates depend on mask only."""
    h, w = gray.shape
    scale = min(256/min(h, w), 512/max(h, w))
    edge = max(8, round(32/scale))
    g = gray.astype(np.float32)/255
    sigma = max(.5, .6/scale)
    smooth = cv2.GaussianBlur(g, (0, 0), sigma)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)/8/scale
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)/8/scale
    grad = np.hypot(gx, gy)
    jxx, jyy, jxy = [cv2.GaussianBlur(a, (0, 0), 2/scale) for a in (gx*gx, gy*gy, gx*gy)]
    coherence = np.sqrt((jxx-jyy)**2+4*jxy*jxy)/(jxx+jyy+1e-8)
    maps, names = [g, grad, coherence, p, q, np.maximum(p, q), np.minimum(p, q)], ["gray", "gradient", "coherence", "original_score", "inverted_score", "union_score", "min_score"]
    for s in (1., 2., 4.):
        local = cv2.GaussianBlur(g, (0, 0), s/scale)
        maps.append(np.abs(g-local)); names.append(f"abs_contrast_{s}")
    local = cv2.GaussianBlur(g, (0, 0), 4/scale)
    variance = np.maximum(0, cv2.GaussianBlur(g*g, (0, 0), 4/scale)-local*local)
    maps.extend([np.sqrt(variance), cv2.GaussianBlur(baseline.astype(np.float32), (0, 0), 8/scale)])
    names.extend(["context_std", "candidate_density"])
    feature_names = [f"{n}_{s}" for n in names for s in ("mean", "std")]
    feature_names += ["log_area_network", "bbox_width_network", "bbox_height_network", "fill_ratio", "aspect_ratio", "eccentricity", "border_distance_network", "mean_width_network", "max_width_network", "p10_gray", "p90_gray", "pmax", "pmin"]
    labelmap = np.zeros((h, w), np.int32)
    rows, next_id = [], 1
    # Components are split at a uniform grid to avoid rejecting an entire image
    # when candidates connect through many unrelated structures.
    for y in range(0, h, edge):
        for x in range(0, w, edge):
            crop = baseline[y:y+edge, x:x+edge].astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(crop, 8)
            for c in range(1, count):
                cy, cx = np.nonzero(labels == c)
                yy, xx = cy+y, cx+x
                labelmap[yy, xx] = next_id
                bx, by, bw, bh, area = stats[c]
                values = [v for a in maps for v in (float(a[yy, xx].mean()), float(a[yy, xx].std()))]
                if area > 1:
                    xx0, yy0 = xx-xx.mean(), yy-yy.mean()
                    vx, vy, cov = np.mean(xx0*xx0), np.mean(yy0*yy0), np.mean(xx0*yy0)
                    eig_diff = ((vx-vy)**2+4*cov*cov)**.5
                    eccentricity = eig_diff/(vx+vy+1e-8)
                else:
                    eccentricity = 0.
                component = (labels[by:by+bh, bx:bx+bw] == c).astype(np.uint8)
                distance = cv2.distanceTransform(np.pad(component, 1), cv2.DIST_L2, 3)[1:-1, 1:-1][component > 0]
                values += [float(np.log1p(area*scale**2)), bw*scale, bh*scale, area/(bw*bh), max(bw,bh)/min(bw,bh),
                           eccentricity, min(xx.min(), yy.min(), w-1-xx.max(), h-1-yy.max())*scale,
                           float(distance.mean()*2*scale), float(distance.max()*2*scale),
                           float(np.quantile(g[yy, xx], .1)), float(np.quantile(g[yy, xx], .9)),
                           float(maps[5][yy,xx].max()), float(maps[5][yy,xx].min())]
                rows.append(values)
                next_id += 1
    values = np.asarray(rows, np.float32).reshape(-1, len(feature_names))
    assert np.isfinite(values).all()
    np.testing.assert_array_equal(labelmap > 0, baseline)
    # ID 0 represents background; even the all-keep gate cannot add pixels.
    if len(rows):
        keep = np.r_[False, np.ones(len(rows), bool)]
        np.testing.assert_array_equal(keep[labelmap], baseline)
    return values, labelmap, feature_names


def region_counts(labels, truth, ignore):
    n = int(labels.max())+1
    valid = ~ignore
    return (np.bincount(labels[truth & valid], minlength=n)[1:].astype(np.int64),
            np.bincount(labels[~truth & valid], minlength=n)[1:].astype(np.int64))


def pixel_counts(mask, truth, ignore):
    valid = ~ignore
    return dict(tp=int((mask & truth & valid).sum()), fp=int((mask & ~truth & valid).sum()), fn=int((~mask & truth & valid).sum()))


def extract():
    import torch
    import psutil
    protocol = read(OUT / "protocol.json")
    verify(protocol)
    assert read(OUT / "status.json")["status"] == "prepared"
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    model, provenance = detector._load_model()
    records = []
    start = time.perf_counter()
    rss_peak = 0
    for index, job in enumerate(protocol["jobs"]):
        gray, truth, ignore = load_job(job)
        p, q = predict(model, gray)
        probability = np.maximum(p, q)
        baseline = probability >= .4
        x, labels, names = features(gray, p, q, baseline)
        tp, fp = region_counts(labels, truth, ignore)
        assert tp.sum() == np.count_nonzero(baseline & truth & ~ignore)
        assert fp.sum() == np.count_nonzero(baseline & ~truth & ~ignore)
        filename = OUT / "features" / (job["id"]+".npz")
        np.savez_compressed(filename, x=x, tp=tp, fp=fp, area=np.bincount(labels.ravel())[1:])
        records.append(dict(id=job["id"], split=job["split"], kind=job["kind"], source_id=job["source_id"],
                            feature_path=str(filename.relative_to(OUT)), feature_sha256=sha(filename), candidates=len(x),
                            input_decoded_sha256=hashlib.sha256(gray.tobytes()).hexdigest(), truth_pixels=int((truth & ~ignore).sum()),
                            baseline=pixel_counts(baseline, truth, ignore),
                            confidence={str(t):pixel_counts(probability >= t, truth, ignore) for t in CONFIDENCES}))
        if index < 6 or 192 <= index < 195:
            Image.fromarray(gray).save(OUT / "training_examples" / (job["id"]+"_input.png"))
            Image.fromarray(truth.astype(np.uint8)*255).save(OUT / "training_examples" / (job["id"]+"_truth.png"))
            Image.fromarray(baseline.astype(np.uint8)*255).save(OUT / "training_examples" / (job["id"]+"_candidate.png"))
        rss_peak = max(rss_peak, psutil.Process().memory_info().rss)
        if index == 0 or (index+1) % 10 == 0 or index+1 == len(protocol["jobs"]):
            write(OUT / "feature_records.json", records)
            write(OUT / "status.json", dict(status="extracting", completed=index+1, total=len(protocol["jobs"])))
            print(f"Candidates [{index+1}/{len(protocol['jobs'])}] {time.perf_counter()-start:.1f}s, regions {sum(r['candidates'] for r in records)}", flush=True)
    write(OUT / "feature_names.json", names)
    write(OUT / "feature_runtime.json", dict(seconds=time.perf_counter()-start, sampled_peak_rss_bytes=rss_peak,
                                             model=provenance, gpu_used=False, images=len(records), candidates=sum(r['candidates'] for r in records)))
    write(OUT / "status.json", dict(status="features_complete"))


def totals(tp, fp, truth):
    tp, fp, truth = int(tp), int(fp), int(truth)
    assert tp <= truth
    fn = truth-tp
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp, 1), recall=tp/max(truth, 1), f1=2*tp/max(2*tp+fp+fn, 1))


def train():
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    import sklearn
    protocol = read(OUT / "protocol.json")
    verify(protocol)
    assert read(OUT / "status.json")["status"] == "features_complete"
    records = read(OUT / "feature_records.json")
    xs, ys, weights = [], [], []
    calibration = []
    for row in records:
        path = OUT / row["feature_path"]
        assert sha(path) == row["feature_sha256"]
        with np.load(path) as arrays:
            x, tp, fp = [arrays[k].copy() for k in ("x", "tp", "fp")]
        if row["split"] == "calibration":
            calibration.append((row, x, tp, fp))
            continue
        normalizer = max(float((tp+fp).sum()), 1.)/1000
        for label, counts in ((1, tp), (0, fp)):
            valid = counts > 0
            xs.append(x[valid]); ys.append(np.full(int(valid.sum()), label, np.int64)); weights.append(counts[valid]/normalizer)
    x, y, weight = np.concatenate(xs), np.concatenate(ys), np.concatenate(weights)
    assert len(np.unique(y)) == 2 and np.isfinite(x).all()
    model = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, learning_rate=.06,
        min_samples_leaf=30, l2_regularization=1., max_bins=128, early_stopping=False, random_state=SEED)
    started = time.perf_counter()
    model.fit(x, y, sample_weight=weight)
    calibrated_scores = {row["id"]: model.predict_proba(x0)[:,1] if len(x0) else np.zeros(0)
                         for row, x0, *_ in calibration}
    curves = {}
    base = {kind: totals(sum(r["baseline"]["tp"] for r, *_ in calibration if r["kind"] == kind),
                        sum(r["baseline"]["fp"] for r, *_ in calibration if r["kind"] == kind),
                        sum(r["truth_pixels"] for r, *_ in calibration if r["kind"] == kind)) for kind in ("texture", "lines")}
    for gate in GATES:
        grouped = {kind:[0,0,0] for kind in ("texture", "lines")}
        for row, x0, tp, fp in calibration:
            if row["kind"] not in grouped:
                continue
            probs = calibrated_scores[row["id"]]
            keep = probs >= gate
            v = grouped[row["kind"]]
            v[0] += int(tp[keep].sum()); v[1] += int(fp[keep].sum()); v[2] += row["truth_pixels"]
        curves[str(gate)] = {kind:totals(*v) for kind,v in grouped.items()}
        curves[str(gate)]["all"] = totals(*np.sum(list(grouped.values()),axis=0))
    def feasible(scores):
        retained = scores["all"]["tp"] / max(sum(v["tp"] for v in base.values()), 1)
        return retained >= .95 and all(scores[k]["tp"]/max(base[k]["tp"],1) >= .90 for k in base)
    conservative = max(t for t in GATES if feasible(curves[str(t)]))
    balanced = max(GATES, key=lambda t:(curves[str(t)]["all"]["f1"], -t))
    confidence_curves = {}
    for t in CONFIDENCES:
        grouped = {}
        for kind in ("texture", "lines"):
            rr = [r for r,*_ in calibration if r["kind"] == kind]
            grouped[kind] = totals(sum(r["confidence"][str(t)]["tp"] for r in rr), sum(r["confidence"][str(t)]["fp"] for r in rr), sum(r["truth_pixels"] for r in rr))
        grouped["all"] = totals(sum(v["tp"] for v in grouped.values()), sum(v["fp"] for v in grouped.values()), sum(v["tp"]+v["fn"] for v in grouped.values()))
        confidence_curves[str(t)] = grouped
    confidence = max(t for t in CONFIDENCES if feasible(confidence_curves[str(t)]))
    model_path = OUT / "candidate_classifier.joblib"
    joblib.dump(model, model_path, compress=3)
    selection = dict(conservative=conservative, balanced=balanced, confidence_only=confidence,
        calibration_curves=curves, confidence_curves=confidence_curves, calibration_baseline=base,
        model_path=str(model_path), model_sha256=sha(model_path), feature_records_sha256=sha(OUT / "feature_records.json"),
        protocol_sha256=sha(OUT / "protocol.json"), selected_without_evaluation=True)
    write(OUT / "selection.json", selection)
    (OUT / "selection.sha256").write_text(sha(OUT / "selection.json"), encoding="ascii")
    write(OUT / "training_runtime.json", dict(seconds=time.perf_counter()-started, training_rows=len(y), feature_count=x.shape[1],
        sklearn=sklearn.__version__, model_bytes=model_path.stat().st_size, gpu_used=False,
        positive_weight=float(weight[y==1].sum()), negative_weight=float(weight[y==0].sum())))
    write(OUT / "status.json", dict(status="trained"))
    print(json.dumps({k:selection[k] for k in ("conservative", "balanced", "confidence_only")}), flush=True)


def evaluate():
    import torch
    import joblib
    protocol = read(OUT / "protocol.json")
    verify(protocol)
    assert read(OUT / "status.json")["status"] == "trained"
    selection = read(OUT / "selection.json")
    assert sha(OUT / "selection.json") == (OUT / "selection.sha256").read_text().strip()
    assert sha(selection["model_path"]) == selection["model_sha256"]
    classifier = joblib.load(selection["model_path"])
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    model, _ = detector._load_model()
    names = read(OUT / "feature_names.json")
    for name in ("masks", "inputs", "region_scores"):
        (OUT / name).mkdir(exist_ok=True)
    records = []
    started = time.perf_counter()
    for i, row in enumerate(protocol["evaluation"]):
        sid = row["sample_id"]
        gray = image(row["files"]["input"]["path"])
        p, q = predict(model, gray)
        probability = np.maximum(p, q)
        baseline = probability >= .4
        np.testing.assert_array_equal(baseline, image(row["baseline"]["path"]) > 0)
        x, labels, actual_names = features(gray, p, q, baseline)
        assert names == actual_names
        scores = classifier.predict_proba(x)[:,1] if len(x) else np.zeros(0)
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT / "region_scores" / f"{sid}.npz", labels=labels, scores=scores)
        masks = dict(baseline=baseline, confidence_only=baseline & (probability >= selection["confidence_only"]))
        for mode in ("conservative", "balanced"):
            keep = np.r_[False, scores >= selection[mode]]
            masks[mode] = baseline & keep[labels]
        outputs = {}
        truth = image(row["files"]["truth"]["path"]) > 0 if "truth" in row["files"] else None
        ignore = image(row["files"]["ignore"]["path"]) > 0 if "ignore" in row["files"] else np.zeros_like(baseline)
        for mode, mask in masks.items():
            assert not np.any(mask & ~baseline)
            path = OUT / "masks" / f"{sid}_{mode}.png"
            Image.fromarray(mask.astype(np.uint8)*255).save(path)
            stats = dict(coverage=float(mask.mean()), removed_candidate_pixels=int((baseline & ~mask).sum()), baseline_candidate_pixels=int(baseline.sum()))
            if truth is not None:
                counts = pixel_counts(mask, truth, ignore)
                stats.update(totals(counts["tp"], counts["fp"], counts["tp"]+counts["fn"]))
            outputs[mode] = dict(mask_path=str(path.relative_to(OUT)), mask_sha256=sha(path), scores=stats)
        link(row["files"]["input"]["path"], OUT / "inputs" / f"{sid}.png")
        records.append(dict(sample_id=sid, source_id=row["source_id"], kind=row["kind"], polarity=row.get("polarity"),
                            style=row.get("style"), width_class=row.get("width_class"), regions=len(x), baseline_exact=True, outputs=outputs))
        if i == 0 or (i+1) % 10 == 0 or i+1 == len(protocol["evaluation"]):
            write(OUT / "records.json", records)
            write(OUT / "status.json", dict(status="evaluating", completed=i+1, total=len(protocol["evaluation"])))
            print(f"Verify [{i+1}/{len(protocol['evaluation'])}] {time.perf_counter()-started:.1f}s", flush=True)
    write(OUT / "evaluation_runtime.json", dict(seconds=time.perf_counter()-started, images=len(records), masks=len(records)*len(MODES), baseline_exact=len(records), gpu_used=False))
    write(OUT / "status.json", dict(status="complete", images=len(records), masks=len(records)*len(MODES)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "extract", "train", "evaluate"))
    args = parser.parse_args()
    {"prepare":prepare, "extract":extract, "train":train, "evaluate":evaluate}[args.action]()
