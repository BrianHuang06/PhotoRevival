"""Re-run the real-photo scratch detector on 32 previously saved thin-line injections."""
from __future__ import annotations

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

OLD = ROOT / "artifacts/evaluations/scratch_scale_ablation_20260912"
OUT = ROOT / "artifacts/evaluations/existing_line_injection_current_detector_20261022"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def path_from_old(value):
    return OLD.joinpath(*value.replace("\\", "/").split("/"))


def img(path, mode):
    with Image.open(path) as im:
        return np.asarray(im.convert(mode)).copy()


def counts(pred, truth, ignore):
    pred, truth, valid = pred > 0, truth > 0, ignore == 0
    assert not np.any((truth > 0) & ~valid)
    return {"tp": int((pred & truth & valid).sum()),
            "fp": int((pred & ~truth & valid).sum()),
            "fn": int((~pred & truth & valid).sum()),
            "tn": int((~pred & ~truth & valid).sum())}


def metrics(c):
    tp, fp, fn, tn = (c[k] for k in ("tp", "fp", "fn", "tn"))
    return {"precision": tp / (tp + fp) if tp + fp else 0.,
            "recall": tp / (tp + fn) if tp + fn else 0.,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
            "normal_selection": fp / (fp + tn) if fp + tn else 0.}


def overlay(original, mask, color):
    result = original.copy()
    chosen = mask > 0
    result[chosen] = np.rint(.45 * result[chosen] + .55 * np.asarray(color)).astype(np.uint8)
    return result


def board(row):
    sid = row["sample_id"]
    original = img(path_from_old(row["input_path"]), "RGB")
    truth = img(path_from_old(row["truth_path"]), "L")
    predicted = img(OUT / "masks" / f"{sid}.png", "L")
    images = [("合成细线", original), ("可见新增划痕", overlay(original, truth, (46, 218, 77))),
              ("当前检测器", overlay(original, predicted, (253, 51, 62)))]
    h, w = original.shape[:2]
    scale = min(1., 640 / w)
    width, height = round(w * scale), round(h * scale)
    page = Image.new("RGB", (3 * width, height + 34), (16, 30, 41))
    pen = ImageDraw.Draw(page)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    for i, (label, array) in enumerate(images):
        pen.text((i * width + 8, 5), label, fill="white", font=font)
        piece = Image.fromarray(array)
        if scale < 1:
            piece = piece.resize((width, height), Image.Resampling.LANCZOS)
        page.paste(piece, (i * width, 32))
    page.save(OUT / "examples" / f"{sid}.png")


def run():
    import torch
    torch.set_num_threads(4)
    assert not (OUT / "summary.json").exists(), "Existing completed run must not be overwritten"
    protocol = read(OLD / "protocol.json")
    rows = [r for r in protocol["inputs"] if r["kind"] in ("synthetic", "source_control")]
    synthetic = [r for r in rows if r["kind"] == "synthetic"]
    controls = [r for r in rows if r["kind"] == "source_control"]
    assert len(synthetic) == 32 and len(controls) == 8
    assert len({r["source_id"] for r in synthetic}) == len({r["source_id"] for r in controls}) == 8
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "protocol.json", {
        "schema": "existing_line_injection_current_detector_v1",
        "origin_protocol_sha256": sha(OLD / "protocol.json"),
        "detector_code_sha256": sha(detector_module.__file__),
        "checkpoint_sha256": sha(CHECKPOINT),
        "detector": "local-unet-overlap-v1", "sensitivity": .5,
        "max_side": 1600, "threshold": .4,
        "selection": "All 32 previously saved synthetic line images and 8 source controls",
        "label": "Visible injected stroke with grayscale change >=8; lower contrast stroke pixels ignored",
        "no_new_synthesis_or_training": True, "no_truth_or_control_in_inference": True,
        "limits": "Eight previously observed source photos; original photos may contain old damage; pretrained source overlap unknown; cannot certify real-photo accuracy",
    })
    detector = LearnedScratchDetector(.5, 1600)
    records = []
    for i, row in enumerate(rows, 1):
        sid = row["sample_id"]
        input_path = path_from_old(row["input_path"])
        assert sha(input_path) == row["input_sha256"]
        original = img(input_path, "RGB")
        pred = detector.detect(original)
        output = OUT / "masks" / f"{sid}.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pred).save(output)
        old = img(OLD / "masks" / f"{sid}_hybrid512.png", "L")
        assert np.array_equal(pred, old), (sid, "current detector differs from archived hybrid512")
        rec = {"id": sid, "source_id": row["source_id"], "kind": row["kind"],
               "input_sha256": row["input_sha256"], "prediction_sha256": sha(output),
               "historical_mask_identical": True}
        if row["kind"] == "synthetic":
            truth = path_from_old(row["truth_path"])
            ignore = path_from_old(row["ignore_path"])
            assert sha(truth) == row["truth_sha256"] and sha(ignore) == row["ignore_sha256"]
            rec.update({"width_class": row["width_class"], "polarity": row["polarity"],
                        "truth_sha256": row["truth_sha256"], "ignore_sha256": row["ignore_sha256"],
                        "counts": counts(pred, img(truth, "L"), img(ignore, "L"))})
        else:
            rec.update({"selected_pixels": int(np.count_nonzero(pred)), "pixels": int(pred.size)})
        records.append(rec)
        if i % 8 == 0:
            print("Detected", i, "/", len(rows), flush=True)
    write(OUT / "records.json", records)
    overall = {k: sum(r["counts"][k] for r in records if r["kind"] == "synthetic")
               for k in ("tp", "fp", "fn", "tn")}
    groups = {}
    for width in ("thin", "thick"):
        for polarity in ("bright", "dark"):
            part = [r for r in records if r.get("width_class") == width and r.get("polarity") == polarity]
            c = {k: sum(r["counts"][k] for r in part) for k in overall}
            groups[f"{width}_{polarity}"] = {"images": len(part), "counts": c, "metrics": metrics(c)}
    score = metrics(overall)
    summary = {"status": "complete", "images": len(synthetic), "sources": len(controls),
               "pooled_counts": overall, "pooled_metrics": score,
               "groups": groups, "zero_recall_images": sum(r["counts"]["tp"] == 0 for r in records if r["kind"] == "synthetic"),
               "reference_control_selected_fraction": sum(r["selected_pixels"] for r in records if r["kind"] == "source_control") / sum(r["pixels"] for r in records if r["kind"] == "source_control"),
               "historical_masks_identical": len(rows),
               "conclusion": "Pure-line synthetic marks are exact, but current detector recall and precision do not meet an acceptance standard; real-photo transfer remains unproven."}
    write(OUT / "summary.json", summary)
    render()
    verify()


def render():
    origin = read(OLD / "protocol.json")
    synthetic = [r for r in origin["inputs"] if r["kind"] == "synthetic"]
    summary = read(OUT / "summary.json")
    groups, score = summary["groups"], summary["pooled_metrics"]
    choices = [next(r for r in synthetic if r["width_class"] == width and r["polarity"] == polarity)
               for width in ("thin", "thick") for polarity in ("bright", "dark")]
    (OUT / "examples").mkdir(parents=True, exist_ok=True)
    for row in choices:
        board(row)
    cards = "".join(f'<article><h2>{html.escape(row["sample_id"])}</h2><img src="examples/{row["sample_id"]}.png" alt="合成线、真值、检测"></article>' for row in choices)
    table = "".join(f'<tr><td>{k}</td><td>{v["metrics"]["precision"]:.1%}</td><td>{v["metrics"]["recall"]:.1%}</td><td>{v["metrics"]["f1"]:.1%}</td></tr>' for k, v in groups.items())
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>已有合成细线检测复核</title>
<style>body{{font:17px system-ui,"Microsoft YaHei",sans-serif;background:#10202a;color:#ecf6f8;margin:0}}main{{max-width:1300px;margin:auto;padding:30px}}a{{color:#89e4fa}}p{{line-height:1.7}}article{{padding:24px 0;border-top:1px solid #536875}}img{{width:100%}}td,th{{padding:7px 14px;text-align:left;border-bottom:1px solid #536875}}.lead{{background:#22424a;padding:16px;border-radius:8px}}</style>
<main><h1>已有合成细线：当前检测器复核</h1><p class="lead">32 张已保存的亮/暗、粗/细线图，8 个来源。固定真实照片所用检测器：精确率 {score['precision']:.1%}，召回率 {score['recall']:.1%}，F1 {score['f1']:.1%}。这项合成检测未达到“已完成”。</p>
<p>绿色是确实注入且可见的线条，红色为自动检测。低对比到不可见的笔画像素不计分。原始照片可能自带损伤，真值只覆盖本次增加的线。所有输入来自 2026-09-12 保存的实验，没有新合成；这些照片此前已被查看，不是新盲测。</p>
<table><tr><th>类别</th><th>精确率</th><th>召回率</th><th>F1</th></tr>{table}</table>
<p><a href="summary.json">汇总</a> · <a href="records.json">逐图计数</a> · <a href="protocol.json">固定方案</a> · <a href="../existing_synthetic_current_detector_20261022/index.html">纹理做旧数据复核</a></p>{cards}</main></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print("Summary", {k: round(v, 4) for k, v in score.items()}, flush=True)


def verify():
    protocol, summary, records = (read(OUT / name) for name in ("protocol.json", "summary.json", "records.json"))
    origin = read(OLD / "protocol.json")
    assert protocol["origin_protocol_sha256"] == sha(OLD / "protocol.json")
    assert protocol["detector_code_sha256"] == sha(detector_module.__file__)
    assert protocol["checkpoint_sha256"] == sha(CHECKPOINT)
    rows = {r["sample_id"]: r for r in origin["inputs"]
            if r["kind"] in ("synthetic", "source_control")}
    assert len(records) == len(rows) == 40
    for r in records:
        row = rows[r["id"]]
        assert r["input_sha256"] == sha(path_from_old(row["input_path"]))
        path = OUT / "masks" / f"{r['id']}.png"
        assert r["prediction_sha256"] == sha(path)
        pred = img(path, "L")
        assert np.array_equal(pred, img(OLD / "masks" / f"{r['id']}_hybrid512.png", "L"))
        if r["kind"] == "synthetic":
            truth, ignore = path_from_old(row["truth_path"]), path_from_old(row["ignore_path"])
            assert r["truth_sha256"] == sha(truth) and r["ignore_sha256"] == sha(ignore)
            assert r["counts"] == counts(pred, img(truth, "L"), img(ignore, "L"))
    total = {k: sum(r["counts"][k] for r in records if r["kind"] == "synthetic")
             for k in ("tp", "fp", "fn", "tn")}
    assert total == summary["pooled_counts"] and metrics(total) == summary["pooled_metrics"]
    write(OUT / "verification.json", {"status": "passed", "saved_masks": 40,
                                      "synthetic_images": 32, "sources": 8,
                                      "old_hybrid512_masks_exact": True,
                                      "summary_sha256": sha(OUT / "summary.json")})
    print("Verified 40 saved masks against historical outputs and exact injected labels.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "render", "verify"))
    {"run": run, "render": render, "verify": verify}[parser.parse_args().action]()
