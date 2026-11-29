"""One source-separated pilot: refine archived scratch responses with sparse real labels."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import HistGradientBoostingClassifier


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/work/real_scratch_reviewed_v2_20261022"
BASE = ROOT / "artifacts/evaluations/real_sparse_review_baseline_20261022"
AUTO = ROOT / "artifacts/evaluations/real_photo_auto_repair_20261022"
OUT = ROOT / "artifacts/evaluations/real_sparse_response_refiner_20261022"
SEED = 20261022
GRID = tuple(round(i * .05, 2) for i in range(1, 20))
FEATURES = ("response", "gray", "chroma", "highpass5", "highpass17",
            "highpass41", "std9", "std31", "gradient", "response_delta9",
            "response_mean9", "response_max9", "response_mean31")
RADIUS = 3


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image(path, mode="RGB"):
    with Image.open(path) as im:
        return np.asarray(im.convert(mode)).copy()


def probability(path, key):
    with np.load(path) as z:
        assert z.files == [key], (path, z.files)
        result = z[key].copy()
    assert result.dtype == np.float32 and result.ndim == 2 and np.isfinite(result).all()
    return result


def features(original, response):
    assert original.shape[:2] == response.shape and original.dtype == np.uint8
    gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    color = original.astype(np.float32) / 255
    chroma = color.max(axis=2) - color.min(axis=2)
    g5 = cv2.GaussianBlur(gray, (5, 5), 0)
    g17 = cv2.GaussianBlur(gray, (17, 17), 0)
    g41 = cv2.GaussianBlur(gray, (41, 41), 0)
    mean9 = cv2.boxFilter(gray, -1, (9, 9), normalize=True)
    mean31 = cv2.boxFilter(gray, -1, (31, 31), normalize=True)
    sq9 = cv2.boxFilter(gray * gray, -1, (9, 9), normalize=True)
    sq31 = cv2.boxFilter(gray * gray, -1, (31, 31), normalize=True)
    std9 = np.sqrt(np.maximum(sq9 - mean9 * mean9, 0))
    std31 = np.sqrt(np.maximum(sq31 - mean31 * mean31, 0))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    pm9 = cv2.boxFilter(response, -1, (9, 9), normalize=True)
    pm31 = cv2.boxFilter(response, -1, (31, 31), normalize=True)
    px9 = cv2.dilate(response, np.ones((9, 9), np.uint8))
    result = np.stack((response, gray, chroma, gray - g5, gray - g17,
                       gray - g41, std9, std31, grad, response - pm9,
                       pm9, px9, pm31), axis=2)
    assert result.shape[2] == len(FEATURES) and np.isfinite(result).all()
    return result


def inputs(row):
    for key, sha_key in (("source", "source_sha256"), ("label", "label_sha256"),
                         ("response", "response_sha256"), ("automatic_mask", "automatic_mask_sha256")):
        assert digest(ROOT / row[key]) == row[sha_key], (row["id"], key)
    original = image(ROOT / row["source"])
    response = probability(ROOT / row["response"], "response")
    labels = image(ROOT / row["label"], "L")
    x, y, w, h = row["roi"]
    assert response.shape == original.shape[:2] and labels.shape == (h, w)
    return original, response, labels


def metric(labels, scores, threshold):
    positive, normal = labels == 1, labels == 0
    selected = scores >= threshold
    return {"core_pixels": int(positive.sum()), "core_detected": int((positive & selected).sum()),
            "normal_pixels": int(normal.sum()), "normal_selected": int((normal & selected).sum())}


def pooled(rows):
    return {key: sum(row[key] for row in rows) for key in
            ("core_pixels", "core_detected", "normal_pixels", "normal_selected")}


def rates(s):
    return {"core": s["core_detected"] / s["core_pixels"] if s["core_pixels"] else None,
            "normal": s["normal_selected"] / s["normal_pixels"] if s["normal_pixels"] else None}


def select_threshold(curves, baseline):
    base = pooled(list(baseline.values()))
    base_rate = rates(base)
    ranked = []
    for threshold in GRID:
        key = str(threshold)
        cases = {sid: series[key] for sid, series in curves.items()}
        total = pooled(list(cases.values()))
        r = rates(total)
        positive_ok = all(
            rates(cases[sid])["core"] >= rates(baseline[sid])["core"] - .05
            for sid in cases if cases[sid]["core_pixels"] > 0)
        pooled_ok = r["core"] >= base_rate["core"] - .02
        ranked.append({"threshold": threshold, "stats": total, "rates": r,
                       "positive_source_guard": positive_ok, "pooled_core_guard": pooled_ok,
                       "eligible": positive_ok and pooled_ok})
    eligible = [r for r in ranked if r["eligible"]]
    if eligible:
        chosen = min(eligible, key=lambda r: (r["stats"]["normal_selected"],
                                               -r["stats"]["core_detected"], r["threshold"]))
        reason = "minimum marked-normal selections subject to core retention guards"
    else:
        chosen = min(ranked, key=lambda r: (max(0, base_rate["core"] - .02 - r["rates"]["core"]),
                                           r["stats"]["normal_selected"], r["threshold"]))
        reason = "diagnostic fallback: no threshold met core retention guards"
    gate = (chosen["eligible"] and
            chosen["stats"]["normal_selected"] <= .75 * base["normal_selected"])
    return {"selected": chosen["threshold"], "reason": reason, "calibration_gate": gate,
            "baseline": base, "baseline_rates": base_rate, "curve": ranked}


def protocol():
    dataset = read(DATA / "dataset.json")
    check = read(BASE / "verification.json")
    assert check["status"] == "passed" and check["dataset_sha256"] == digest(DATA / "dataset.json")
    groups = {part: [r["id"] for r in dataset["items"] if r["partition"] == part]
              for part in ("train", "calibration", "heldout_current_round")}
    assert [len(groups[k]) for k in groups] == [18, 6, 6]
    assert len(set(sum(groups.values(), []))) == 30
    return {
        "schema": "real_sparse_response_refiner_v1", "created_at": datetime.now(timezone.utc).isoformat(),
        "script_sha256": digest(__file__), "dataset_sha256": digest(DATA / "dataset.json"),
        "baseline_sha256": digest(BASE / "baseline.json"), "groups": groups,
        "features": list(FEATURES), "seed": SEED, "threshold_grid": list(GRID),
        "sampler": "all marked core pixels, up to 1600 marked normals with archived response >=0.25, and up to 1600 additional marked normals per training source",
        "model": {"kind": "HistGradientBoostingClassifier", "loss": "log_loss",
                  "learning_rate": .05, "max_iter": 120, "max_leaf_nodes": 15,
                  "min_samples_leaf": 80, "l2_regularization": 2,
                  "early_stopping": False, "random_state": SEED},
        "calibration_selection": "Minimum marked-normal selections on calibration among grid thresholds with pooled core detection rate no more than 2 percentage points below baseline and each positive source no more than 5 points below baseline; if none, diagnostic fallback.",
        "calibration_gate": "Selected threshold retains the stated core guards and cuts pooled marked-normal selections by at least 25%.",
        "confirmation_gate": "Same frozen threshold; pooled core rate at most 2 points below baseline, each positive source at most 10 points below baseline, marked-normal selections at least 25% lower. Visual repair review is additionally required.",
        "repair": "predicted full-photo mask -> Telea radius 3 -> write original pixels outside mask",
        "limitations": ["Assistant partial labels are not independent ground truth",
                        "All 30 photos have been viewed earlier; confirmation is source-separated only",
                        "One fixed model/seed; no model search on confirmation",
                        "No clean real-photo repair reference"],
    }


def check_protocol():
    p = read(OUT / "protocol.json")
    assert p["script_sha256"] == digest(__file__)
    assert p["dataset_sha256"] == digest(DATA / "dataset.json")
    assert p["baseline_sha256"] == digest(BASE / "baseline.json")
    return p


def prepare():
    assert not (OUT / "protocol.json").exists()
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "protocol.json", protocol())
    print("Frozen:", OUT / "protocol.json")


def sample_training(row, ordinal):
    original, response, labels = inputs(row)
    x, y, w, h = row["roi"]
    local_features = features(original, response)[y:y + h, x:x + w].reshape(-1, len(FEATURES))
    yflat = labels.ravel()
    pflat = response[y:y + h, x:x + w].ravel()
    rng = np.random.default_rng(SEED + ordinal)
    positive = np.flatnonzero(yflat == 1)
    hard = np.flatnonzero((yflat == 0) & (pflat >= .25))
    if len(hard) > 1600:
        hard = rng.choice(hard, 1600, replace=False)
    pool = np.setdiff1d(np.flatnonzero(yflat == 0), hard, assume_unique=False)
    rest = rng.choice(pool, min(1600, len(pool)), replace=False) if len(pool) else np.empty(0, np.int64)
    indices = np.concatenate((positive, hard, rest)).astype(np.int64)
    return local_features[indices], (yflat[indices] == 1).astype(np.uint8), {
        "id": row["id"], "positive": len(positive), "hard_normal": len(hard),
        "additional_normal": len(rest), "sample_indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest()}


def score_crop(model, row):
    original, response, labels = inputs(row)
    x, y, w, h = row["roi"]
    local = features(original, response)[y:y + h, x:x + w]
    scores = model.predict_proba(local.reshape(-1, len(FEATURES)))[:, 1].astype(np.float32).reshape(h, w)
    return labels, scores


def train():
    p = check_protocol()
    assert not (OUT / "model.joblib").exists()
    rows = {r["id"]: r for r in read(DATA / "dataset.json")["items"]}
    xparts, yparts, sampled = [], [], []
    for ordinal, sid in enumerate(p["groups"]["train"]):
        x, y, rec = sample_training(rows[sid], ordinal)
        xparts.append(x)
        yparts.append(y)
        sampled.append(rec)
        print("sampled", sid, rec["positive"], rec["hard_normal"], rec["additional_normal"], flush=True)
    X = np.concatenate(xparts)
    y = np.concatenate(yparts)
    positives, negatives = int(y.sum()), int((y == 0).sum())
    assert positives > 0 and negatives > 0
    weights = np.where(y == 1, negatives / positives, 1).astype(np.float64)
    model = HistGradientBoostingClassifier(**{k: v for k, v in p["model"].items() if k != "kind"})
    model.fit(X, y, sample_weight=weights)
    joblib.dump(model, OUT / "model.joblib", compress=3)
    write(OUT / "training.json", {"sources": len(sampled), "samples": len(y),
                                  "positive": positives, "normal": negatives,
                                  "positive_weight": negatives / positives,
                                  "sampled": sampled, "model_sha256": digest(OUT / "model.joblib")})
    curves, baseline = {}, {}
    for sid in p["groups"]["calibration"]:
        label, scores = score_crop(model, rows[sid])
        path = OUT / "calibration_scores" / f"{sid}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, score=scores)
        curves[sid] = {str(t): metric(label, scores, t) for t in GRID}
        b = rows[sid]["stats"]
        baseline[sid] = {key: b[key] for key in
                         ("core_pixels", "core_detected", "normal_pixels", "normal_selected")}
        print("calibration", sid, flush=True)
    selection = select_threshold(curves, baseline)
    selection["per_source"] = curves
    selection["baseline_per_source"] = baseline
    selection["model_sha256"] = digest(OUT / "model.joblib")
    write(OUT / "selection.json", selection)
    print("Selected", selection["selected"], "calibration_gate", selection["calibration_gate"])


def score_full(model, original, response):
    tensor = features(original, response).reshape(-1, len(FEATURES))
    scores = np.empty(len(tensor), np.float32)
    for start in range(0, len(tensor), 200_000):
        end = min(start + 200_000, len(tensor))
        scores[start:end] = model.predict_proba(tensor[start:end])[:, 1].astype(np.float32)
    return scores.reshape(response.shape)


def repaired(original, mask):
    result = cv2.inpaint(original, mask, RADIUS, cv2.INPAINT_TELEA)
    result[mask == 0] = original[mask == 0]
    return result


def overlay_mask(original, mask):
    out = original.copy()
    selected = mask > 0
    out[selected] = np.rint(.40 * out[selected] + .60 * np.array([252, 55, 67])).astype(np.uint8)
    return out


def confirm():
    p = check_protocol()
    assert not (OUT / "confirmation.json").exists()
    selection = read(OUT / "selection.json")
    assert digest(OUT / "model.joblib") == selection["model_sha256"]
    model = joblib.load(OUT / "model.joblib")
    rows = {r["id"]: r for r in read(DATA / "dataset.json")["items"]}
    threshold = selection["selected"]
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    cases = []
    for sid in p["groups"]["heldout_current_round"]:
        row = rows[sid]
        original, response, labels = inputs(row)
        scores = score_full(model, original, response)
        mask = ((scores >= threshold).astype(np.uint8) * 255)
        result = repaired(original, mask)
        x, y, w, h = row["roi"]
        d = OUT / "images" / sid
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "score.npz", score=scores)
        Image.fromarray(mask).save(d / "mask.png")
        Image.fromarray(result).save(d / "repaired.png")
        old_mask = image(ROOT / row["automatic_mask"], "L")
        old_repair = image(AUTO / "images" / sid / "repaired.png")
        crop = original[y:y + h, x:x + w]
        panels = [("原图", crop), ("原检测掩码", overlay_mask(crop, old_mask[y:y + h, x:x + w])),
                  ("新检测掩码", overlay_mask(crop, mask[y:y + h, x:x + w])),
                  ("原掩码 + Telea", old_repair[y:y + h, x:x + w]),
                  ("新掩码 + Telea", result[y:y + h, x:x + w])]
        z = 2
        cw, ch = w * z + 12, h * z + 26
        board = Image.new("RGB", (cw * 3, ch * 2), (16, 28, 39))
        draw = ImageDraw.Draw(board)
        for i, (label, picture) in enumerate(panels):
            bx, by = (i % 3) * cw, (i // 3) * ch
            draw.text((bx + 2, by + 2), sid + " " + label, font=font, fill=(247, 250, 255))
            board.paste(Image.fromarray(picture).resize((w * z, h * z), Image.Resampling.NEAREST),
                        (bx, by + 22))
        board.save(d / "comparison.png")
        stats = metric(labels, scores[y:y + h, x:x + w], threshold)
        cases.append({"id": sid, "stats": stats, "baseline": {k: row["stats"][k] for k in stats},
                      "candidate_mask_pixels": int(np.count_nonzero(mask)),
                      "baseline_mask_pixels": int(np.count_nonzero(old_mask)),
                      "score_sha256": digest(d / "score.npz"),
                      "mask_sha256": digest(d / "mask.png"),
                      "repair_sha256": digest(d / "repaired.png")})
        print("confirmation", sid, stats["core_detected"], "/", stats["core_pixels"],
              stats["normal_selected"], "/", stats["normal_pixels"], flush=True)
    candidate, baseline = pooled([r["stats"] for r in cases]), pooled([r["baseline"] for r in cases])
    base_rate, new_rate = rates(baseline), rates(candidate)
    source_guard = all(
        rates(c["stats"])["core"] >= rates(c["baseline"])["core"] - .10
        for c in cases if c["stats"]["core_pixels"])
    gate = (new_rate["core"] >= base_rate["core"] - .02 and
            candidate["normal_selected"] <= .75 * baseline["normal_selected"] and source_guard)
    write(OUT / "confirmation.json", {
        "selected_threshold": threshold, "calibration_gate": selection["calibration_gate"],
        "confirmation_numeric_gate": gate, "source_core_guard": source_guard,
        "baseline": baseline, "candidate": candidate,
        "baseline_rates": base_rate, "candidate_rates": new_rate, "cases": cases,
        "model_sha256": digest(OUT / "model.joblib"),
        "interpretation": "Assistant sparse labels, source-separated but previously viewed; no human ground truth or clean repair reference."})
    render()
    verify()


def render():
    p = check_protocol()
    sel = read(OUT / "selection.json")
    conf = read(OUT / "confirmation.json")
    visual = read(OUT / "visual_review.json") if (OUT / "visual_review.json").exists() else {}
    cards = []
    for case in conf["cases"]:
        sid = case["id"]
        a, b = case["baseline"], case["stats"]
        note = html.escape(visual.get("notes", {}).get(sid, "待检查完整照片与局部修复。"))
        cards.append(f'<article id="{sid}"><h2>{sid}</h2><p>划痕中心 {a["core_detected"]}/{a["core_pixels"]} → {b["core_detected"]}/{b["core_pixels"]}；'
                     f'已标正常误选 {a["normal_selected"]}/{a["normal_pixels"]} → {b["normal_selected"]}/{b["normal_pixels"]}。</p>'
                     f'<a href="images/{sid}/comparison.png"><img src="images/{sid}/comparison.png" alt="{sid} 对照"></a><p>{note}</p>'
                     f'<p><a href="images/{sid}/repaired.png">完整照片修复</a> · <a href="images/{sid}/mask.png">完整检测掩码</a></p></article>')
    b, n = conf["baseline"], conf["candidate"]
    conclusion = html.escape(visual.get("conclusion_zh", "训练和固定来源组评估已完成，待视觉检查。"))
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>真实稀疏标注检测精修试验</title><style>
:root{font-family:system-ui,"Microsoft YaHei",sans-serif;color-scheme:dark;background:#101a25;color:#e9f0f6}body{margin:0}main{max-width:1250px;margin:auto;padding:25px 22px 90px}h1{font-size:clamp(1.8rem,3vw,2.5rem)}p{line-height:1.75}a{color:#88e0f3}article{border-top:1px solid #405466;padding:20px 0}article img{display:block;width:100%;max-width:1220px;image-rendering:pixelated;border-radius:8px}.lead{background:#1a3440;padding:15px;border-radius:7px}nav{display:flex;gap:10px;flex-wrap:wrap;margin:20px 0}nav a{padding:8px 12px;background:#264052;border-radius:7px}
</style><main><h1>真实稀疏标注：检测精修试验</h1>
<p>复用当前自动检测器完整照片响应，用 18 个来源的助手标注训练一个局部精修器；6 来源调参组只选阈值，另 6 来源仅作固定确认。预测完整照片掩码后，仍用 Telea 半径 3 修复。</p>
<p class="lead">''' + conclusion + '''</p>
<p>调参阈值 ''' + str(sel["selected"]) + '''；调参门槛 ''' + str(sel["calibration_gate"]) + '''；确认数值门槛 ''' + str(conf["confirmation_numeric_gate"]) + '''。已标划痕中心检出 ''' + f'{b["core_detected"]}/{b["core_pixels"]} → {n["core_detected"]}/{n["core_pixels"]}' + '''；已标正常误选 ''' + f'{b["normal_selected"]}/{b["normal_pixels"]} → {n["normal_selected"]}/{n["normal_pixels"]}' + '''。</p>
<p>这些是助手的稀疏中心和正常区域，其他位置未知；不能换算完整划痕召回率、全图误检率或真实修复质量。照片此前已被查看，确认组只保证本轮训练来源不重叠。</p>
<p><a href="../real_sparse_review_baseline_20261022/index.html">标注与基线错误页</a> · <a href="protocol.json">固定方案</a> · <a href="training.json">训练记录</a> · <a href="selection.json">调参曲线</a> · <a href="confirmation.json">固定组计数</a> · <a href="verification.json">核验</a></p>
<nav>''' + ''.join(f'<a href="#{r["id"]}">{r["id"]}</a>' for r in conf["cases"]) + '''</nav>''' + ''.join(cards) + '''</main></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print("Rendered:", OUT / "index.html")


def verify():
    p = check_protocol()
    rows = {r["id"]: r for r in read(DATA / "dataset.json")["items"]}
    training, sel, conf = (read(OUT / name) for name in
                           ("training.json", "selection.json", "confirmation.json"))
    assert digest(OUT / "model.joblib") == training["model_sha256"] == sel["model_sha256"] == conf["model_sha256"]
    assert set(p["groups"]["train"]).isdisjoint(p["groups"]["heldout_current_round"])
    curves = {}
    for sid in p["groups"]["calibration"]:
        labels = image(ROOT / rows[sid]["label"], "L")
        scores = probability(OUT / "calibration_scores" / f"{sid}.npz", "score")
        curves[sid] = {str(t): metric(labels, scores, t) for t in GRID}
    assert curves == sel["per_source"]
    expected = select_threshold(curves, sel["baseline_per_source"])
    for key in ("selected", "reason", "calibration_gate", "curve", "baseline"):
        assert expected[key] == sel[key], key
    replayed = 0
    for case in conf["cases"]:
        sid = case["id"]
        row = rows[sid]
        original, response, label = inputs(row)
        score = probability(OUT / "images" / sid / "score.npz", "score")
        mask = image(OUT / "images" / sid / "mask.png", "L")
        result = image(OUT / "images" / sid / "repaired.png")
        assert score.shape == response.shape
        assert np.array_equal(mask, (score >= sel["selected"]).astype(np.uint8) * 255)
        assert np.array_equal(result, repaired(original, mask))
        assert np.array_equal(result[mask == 0], original[mask == 0])
        x, y, w, h = row["roi"]
        assert metric(label, score[y:y + h, x:x + w], sel["selected"]) == case["stats"]
        assert case["score_sha256"] == digest(OUT / "images" / sid / "score.npz")
        assert case["mask_sha256"] == digest(OUT / "images" / sid / "mask.png")
        assert case["repair_sha256"] == digest(OUT / "images" / sid / "repaired.png")
        replayed += 1
    assert pooled([c["stats"] for c in conf["cases"]]) == conf["candidate"]
    assert pooled([c["baseline"] for c in conf["cases"]]) == conf["baseline"]
    first = conf["cases"][0]["id"]
    original, response, _ = inputs(rows[first])
    model = joblib.load(OUT / "model.joblib")
    assert np.array_equal(score_full(model, original, response),
                          probability(OUT / "images" / first / "score.npz", "score"))
    page = (OUT / "index.html").read_text(encoding="utf-8")
    links = re.findall(r'(?:href|src)="([^"]+)"', page)
    for link in links:
        if link.startswith("#"):
            assert f'id="{link[1:]}"' in page
        elif link != "verification.json":
            assert (OUT / link).is_file(), link
    write(OUT / "verification.json", {
        "status": "passed", "train_sources": len(p["groups"]["train"]),
        "calibration_sources": len(p["groups"]["calibration"]),
        "confirmation_sources": replayed, "full_photo_repair_replays": replayed,
        "calibration_curve_recomputed": True, "one_full_model_inference_replayed": first,
        "source_separation": True,
        "mask_and_outside_pixels_checked": True, "links_checked": len(links),
        "protocol_sha256": digest(OUT / "protocol.json"),
        "model_sha256": digest(OUT / "model.joblib"),
        "report_sha256": digest(OUT / "index.html")})
    print("Verification passed:", replayed, "full-photo repairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "confirm", "render", "verify"))
    {"prepare": prepare, "train": train, "confirm": confirm, "render": render,
     "verify": verify}[parser.parse_args().action]()
