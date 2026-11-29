"""Replay the current real-photo detector on existing source-separated synthetic pairs."""
from __future__ import annotations

import csv
import hashlib
import html
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival.learned_scratch_detection import CHECKPOINT, LearnedScratchDetector
import photo_revival.learned_scratch_detection as detector_module

RELEASE = ROOT / "data/work/markedimages_v1/releases/texture_v3_512"
PREVIOUS = ROOT / "artifacts/evaluations/scratch_detector_development_20261019/confirmation"
OUT = ROOT / "artifacts/evaluations/existing_synthetic_current_detector_20261022"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).copy()


def gray(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L")).copy()


def counts(pred, truth):
    pred, truth = pred > 0, truth > 0
    return {"tp": int((pred & truth).sum()), "fp": int((pred & ~truth).sum()),
            "fn": int((~pred & truth).sum()), "tn": int((~pred & ~truth).sum())}


def metrics(c):
    tp, fp, fn, tn = (c[k] for k in ("tp", "fp", "fn", "tn"))
    return {"precision": tp / (tp + fp) if tp + fp else 0.,
            "recall": tp / (tp + fn) if tp + fn else 0.,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
            "normal_selection": fp / (fp + tn) if fp + tn else 0.}


def cohort():
    with (RELEASE / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    previous = read(PREVIOUS / "records.json")
    prior = {r["id"]: r for r in previous if r["method"] == "production" and not r["control"]}
    rows = [r for r in manifest if r["sample_id"] in prior]
    train = [r for r in manifest if r["split"] == "train"]
    assert len(rows) == len(prior) == 162 and len({r["source_id"] for r in rows}) == 54
    assert all(r["split"] == "validation" for r in rows)
    assert not {r["source_id"] for r in rows} & {r["source_id"] for r in train}
    assert not {r["content_group"] for r in rows} & {r["content_group"] for r in train}
    assert set(prior) == {r["sample_id"] for r in rows}
    return sorted(rows, key=lambda r: r["sample_id"]), prior


def mask_path(sample_id):
    return OUT / "masks" / f"{sample_id}.png"


def overlay(im, selected, color):
    result = im.copy()
    result[selected] = np.rint(.45 * result[selected] + .55 * np.asarray(color)).astype(np.uint8)
    return result


def board(row):
    sid = row["sample_id"]
    damaged = rgb(RELEASE / row["degraded_path"])
    truth = gray(RELEASE / row["mask_path"]) > 0
    pred = gray(mask_path(sid)) > 0
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    panels = [("合成受损图", damaged), ("已知合成位置", overlay(damaged, truth, (50, 218, 83))),
              ("当前检测器", overlay(damaged, pred, (255, 54, 65)))]
    canvas = Image.new("RGB", (1536, 545), (18, 30, 43))
    pen = ImageDraw.Draw(canvas)
    for i, (label, picture) in enumerate(panels):
        pen.text((512 * i + 9, 5), label, font=font, fill="white")
        canvas.paste(Image.fromarray(picture), (512 * i, 33))
    canvas.save(OUT / "examples" / f"{sid}.png")


def run():
    import torch
    torch.set_num_threads(4)
    assert not (OUT / "summary.json").exists(), "Existing completed evaluation must not be overwritten"
    rows, prior = cohort()
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "protocol.json", {
        "schema": "existing_synthetic_current_detector_v1",
        "purpose": "Re-run the same detector used on 30 real photos, without training or threshold changes",
        "release_manifest_sha256": sha(RELEASE / "manifest.csv"),
        "frozen_54_source_cohort_sha256": sha(PREVIOUS / "records.json"),
        "detector_code_sha256": sha(detector_module.__file__),
        "checkpoint_sha256": sha(CHECKPOINT),
        "sensitivity": .5, "max_side": 1600, "expected_threshold": .4,
        "no_new_synthesis": True, "no_label_in_inference": True,
        "known_label": "Saved compositor support; can include wear and speckles and pixels with no visible RGB change",
        "limits": "Previously observed confirmation sources; upstream pretrained source overlap unknown; synthetic scores cannot certify real-photo performance",
    })
    detector = LearnedScratchDetector(.5, 1600)
    records, controls = [], []
    prior_equal = 0
    seen_control = set()
    for i, row in enumerate(rows, 1):
        sid, source = row["sample_id"], row["source_id"]
        damaged = rgb(RELEASE / row["degraded_path"])
        clean = rgb(RELEASE / row["clean_path"])
        truth = gray(RELEASE / row["mask_path"]) > 0
        assert damaged.shape == clean.shape == (512, 512, 3) and truth.shape == (512, 512)
        assert np.array_equal(damaged[~truth], clean[~truth]), sid
        pred = detector.detect(damaged)
        path = mask_path(sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pred).save(path)
        c = counts(pred, truth)
        assert {k: prior[sid][k] for k in c} == c, (sid, "historical detector mismatch")
        prior_equal += 1
        records.append({"id": sid, "source_id": source, "level": sid.rsplit("_", 1)[-1],
                        "input_sha256": sha(RELEASE / row["degraded_path"]),
                        "truth_sha256": sha(RELEASE / row["mask_path"]),
                        "prediction_sha256": sha(path), "counts": c})
        if source not in seen_control:
            control_pred = detector.detect(clean)
            control_path = OUT / "controls" / f"{source}.png"
            control_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(control_pred).save(control_path)
            controls.append({"source_id": source, "reference_sha256": sha(RELEASE / row["clean_path"]),
                             "mask_sha256": sha(control_path),
                             "selected": int(np.count_nonzero(control_pred)),
                             "pixels": int(control_pred.size)})
            seen_control.add(source)
        if i % 18 == 0:
            print("Detected", i, "/", len(rows), flush=True)
    total = {k: sum(r["counts"][k] for r in records) for k in ("tp", "fp", "fn", "tn")}
    by_source = {}
    for source in sorted(seen_control):
        group = [r for r in records if r["source_id"] == source]
        c = {k: sum(r["counts"][k] for r in group) for k in total}
        by_source[source] = {"counts": c, "metrics": metrics(c)}
    write(OUT / "records.json", {"damaged": records, "controls": controls})
    write(OUT / "summary.json", {
        "status": "complete", "detector": "local-unet-overlap-v1",
        "sources": len(seen_control), "pairs": len(rows), "source_disjoint_from_release_train": True,
        "historical_production_record_matches": prior_equal,
        "pooled_counts": total, "pooled_metrics": metrics(total),
        "source_mean_recall": float(np.mean([x["metrics"]["recall"] for x in by_source.values()])),
        "source_mean_f1": float(np.mean([x["metrics"]["f1"] for x in by_source.values()])),
        "zero_recall_pairs": sum(r["counts"]["tp"] == 0 for r in records),
        "reference_control_selected_fraction": sum(x["selected"] for x in controls) / sum(x["pixels"] for x in controls),
        "by_source": by_source,
        "conclusion": "Synthetic support detection recall is too low for acceptance; real-photo performance is not established."
    })
    chosen = sorted(records, key=lambda r: (metrics(r["counts"])["recall"], -r["counts"]["fn"]))[:3]
    chosen += sorted(records, key=lambda r: (-r["counts"]["fp"], r["id"]))[:3]
    chosen_ids = list(dict.fromkeys(r["id"] for r in chosen))
    OUT.joinpath("examples").mkdir(exist_ok=True)
    index = {r["sample_id"]: r for r in rows}
    for sid in chosen_ids:
        board(index[sid])
    m = metrics(total)
    cards = "".join(f'<article><h2>{html.escape(sid)}</h2><img src="examples/{sid}.png" alt="合成真值和检测输出"></article>' for sid in chosen_ids)
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>已有合成划痕检测复核</title>
<style>body{{font:17px system-ui,"Microsoft YaHei",sans-serif;background:#10202a;color:#ecf6f8;margin:0}}main{{max-width:1300px;margin:auto;padding:30px}}a{{color:#89e4fa}}p{{line-height:1.7}}article{{padding:24px 0;border-top:1px solid #536875}}img{{width:100%;max-width:1280px}}.lead{{background:#22424a;padding:16px;border-radius:8px}}</style>
<main><h1>已有合成划痕：当前检测器复核</h1><p class="lead">现有 54 个来源、162 张 512×512 合成图，直接输入当前真实照片所用检测器。像素合并精确率 {m['precision']:.1%}、召回率 {m['recall']:.1%}、F1 {m['f1']:.1%}。漏掉的已标位置 {total['fn']:,} 个；不能据此验收。</p>
<p>来源与合成数据训练部分分开；阈值固定为 0.4，不重新训练、合成或调参。绿色为保存的合成位置，红色为自动检测。保存掩码表示合成层作用区域，可能包含斑点和磨损，不能当成纯划痕人工真值。此前已观察这批照片，也不能由合成得分推断真实老照片效果。</p>
<p><a href="summary.json">逐来源数据</a> · <a href="records.json">逐图计数</a> · <a href="protocol.json">固定方案</a> · <a href="../native512_threshold_refinement_20261020/index.html">原生 512 候选对照</a></p>{cards}</main></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print("Summary", {k: round(v, 4) for k, v in m.items()}, "zero_recall_pairs", sum(r["counts"]["tp"] == 0 for r in records), flush=True)
    verify()


def verify():
    p, s, bundle = (read(OUT / name) for name in ("protocol.json", "summary.json", "records.json"))
    rows, prior = cohort()
    assert p["release_manifest_sha256"] == sha(RELEASE / "manifest.csv")
    assert p["detector_code_sha256"] == sha(detector_module.__file__)
    assert p["checkpoint_sha256"] == sha(CHECKPOINT)
    assert len(bundle["damaged"]) == len(rows) == 162 and len(bundle["controls"]) == 54
    indexed = {r["sample_id"]: r for r in rows}
    for rec in bundle["damaged"]:
        row = indexed[rec["id"]]
        assert rec["input_sha256"] == sha(RELEASE / row["degraded_path"])
        assert rec["truth_sha256"] == sha(RELEASE / row["mask_path"])
        mask = mask_path(rec["id"])
        assert rec["prediction_sha256"] == sha(mask)
        c = counts(gray(mask), gray(RELEASE / row["mask_path"]))
        assert c == rec["counts"] == {k: prior[rec["id"]][k] for k in c}
    total = {k: sum(r["counts"][k] for r in bundle["damaged"]) for k in ("tp", "fp", "fn", "tn")}
    assert total == s["pooled_counts"] and metrics(total) == s["pooled_metrics"]
    for c in bundle["controls"]:
        path = OUT / "controls" / f"{c['source_id']}.png"
        assert c["mask_sha256"] == sha(path)
        assert c["selected"] == int(np.count_nonzero(gray(path)))
    write(OUT / "verification.json", {"status": "passed", "pairs": 162, "sources": 54,
                                      "historical_counts_exact": True, "source_separation": True,
                                      "saved_masks_rescored": True, "summary_sha256": sha(OUT / "summary.json")})
    print("Verified 162 saved masks and 54 sources.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    {"run": run, "verify": verify}[parser.parse_args().action]()
