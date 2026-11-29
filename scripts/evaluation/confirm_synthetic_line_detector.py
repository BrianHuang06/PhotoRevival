"""Source-separated calibration and confirmation of an archived line-trained detector."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival.learned_scratch_detection import CHECKPOINT as BASE_CHECKPOINT, LearnedScratchDetector
import photo_revival.learned_scratch_detection as base_module
from photo_revival.synthetic_line_scratch_detection import LINE_CHECKPOINT, SyntheticLineScratchDetector
import photo_revival.synthetic_line_scratch_detection as candidate_module

SOURCE = ROOT / "artifacts/evaluations/mixed_scratch_pilot_20260915"
OUT = ROOT / "artifacts/evaluations/synthetic_line_detector_confirmation_20261022"
GRID = tuple(round(i * .05, 2) for i in range(8, 17))
GROUPS = ("thin_bright", "thin_dark", "thick_bright", "thick_dark")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def image(path, mode="RGB"):
    with Image.open(path) as im:
        return np.asarray(im.convert(mode)).copy()


def input_path(row, key):
    asset = row["files"][key]
    path = Path(asset["path"])
    assert digest(path) == asset["sha256"], (row["sample_id"], key)
    return path


def count(pred, truth, ignore):
    pred, truth, valid = pred > 0, truth > 0, ignore == 0
    assert not np.any(truth & ~valid)
    return {"tp": int((pred & truth & valid).sum()),
            "fp": int((pred & ~truth & valid).sum()),
            "fn": int((~pred & truth & valid).sum()),
            "tn": int((~pred & ~truth & valid).sum())}


def total(rows):
    return {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn")}


def rate(c):
    tp, fp, fn, tn = (c[k] for k in ("tp", "fp", "fn", "tn"))
    return {"precision": tp / (tp + fp) if tp + fp else 0.,
            "recall": tp / (tp + fn) if tp + fn else 0.,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
            "normal_selection": fp / (fp + tn) if fp + tn else 0.}


def part_metrics(cases, kind):
    counts = total([c[kind] for c in cases])
    by_group = {}
    for group in GROUPS:
        c = total([r[kind] for r in cases if r["group"] == group])
        by_group[group] = {"counts": c, "rates": rate(c)}
    return {"counts": counts, "rates": rate(counts), "groups": by_group}


def select(curves, controls):
    baseline = curves[str(.4)]
    ranked = []
    for threshold in GRID:
        item = curves[str(threshold)]
        recall_guard = item["rates"]["recall"] >= baseline["rates"]["recall"] - .04
        group_guard = all(item["groups"][g]["rates"]["recall"] >=
                          baseline["groups"][g]["rates"]["recall"] - .06 for g in GROUPS)
        control_guard = controls[str(threshold)] <= controls[str(.4)] + .002
        ranked.append({"threshold": threshold, "eligible": recall_guard and group_guard and control_guard,
                       "pooled_recall_guard": recall_guard, "group_recall_guard": group_guard,
                       "control_guard": control_guard, "rates": item["rates"],
                       "control_fraction": controls[str(threshold)]})
    eligible = [r for r in ranked if r["eligible"]]
    assert eligible, "The original 0.4 threshold must remain eligible"
    winner = max(eligible, key=lambda r: (r["rates"]["f1"], r["threshold"]))
    return {"selected_threshold": winner["threshold"], "curve": ranked,
            "rule": "Highest calibration pooled F1 on thresholds 0.40..0.80, retaining pooled recall within 4 points and each width/polarity group within 6 points of 0.40; reference-control selected fraction at most 0.2 points above 0.40.",
            "calibration_f1_gain": winner["rates"]["f1"] - baseline["rates"]["f1"]}


def protocol():
    source = read(SOURCE / "protocol.json")
    lines = [r for r in source["evaluation"] if r["kind"] == "new_lines"]
    controls = [r for r in source["evaluation"] if r["kind"] == "texture_control"]
    train_sources = {r["source_id"] for r in source["training"]}
    sources = sorted({r["source_id"] for r in lines},
                     key=lambda s: hashlib.sha256(f"20261022:{s}".encode()).hexdigest())
    assert len(sources) == len(controls) == 24 and len(lines) == 96
    assert not set(sources) & train_sources
    assert {r["source_id"] for r in controls} == set(sources)
    assert all(sum(r["source_id"] == s for r in lines) == 4 for s in sources)
    return {"schema": "synthetic_line_detector_confirmation_v1",
            "source_protocol_sha256": digest(SOURCE / "protocol.json"),
            "base_detector_sha256": digest(base_module.__file__),
            "candidate_detector_sha256": digest(candidate_module.__file__),
            "base_checkpoint_sha256": digest(BASE_CHECKPOINT),
            "line_checkpoint_sha256": digest(LINE_CHECKPOINT),
            "calibration_sources": sources[:12], "confirmation_sources": sources[12:],
            "source_train_disjoint": True, "threshold_grid": list(GRID),
            "comparison": "Default real-photo detector original polarity threshold 0.4 versus archived line-trained dual-polarity detector with calibration-selected threshold",
            "repair": "Full predicted mask -> Telea radius 3 -> write original outside mask; RGB MSE to paired source",
            "limits": ["All evaluation photo sources were viewed in historical research; this is not a fresh blind test",
                       "Underlying pretrained network source overlap is unknown",
                       "Only newly added visible synthetic strokes are truth; source photos can contain old damage",
                       "A synthetic-line win is not proof of real-photo accuracy or repair quality"]}


def check_protocol():
    p = read(OUT / "protocol.json")
    assert p["source_protocol_sha256"] == digest(SOURCE / "protocol.json")
    assert p["base_detector_sha256"] == digest(base_module.__file__)
    assert p["candidate_detector_sha256"] == digest(candidate_module.__file__)
    assert p["base_checkpoint_sha256"] == digest(BASE_CHECKPOINT)
    assert p["line_checkpoint_sha256"] == digest(LINE_CHECKPOINT)
    assert not set(p["calibration_sources"]) & set(p["confirmation_sources"])
    assert len(p["calibration_sources"]) == len(p["confirmation_sources"]) == 12
    return p


def prepare():
    assert not (OUT / "protocol.json").exists()
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "protocol.json", protocol())
    print("Frozen 12 calibration / 12 confirmation photo sources.")


def rows_for(sources):
    rows = read(SOURCE / "protocol.json")["evaluation"]
    lines = sorted((r for r in rows if r["kind"] == "new_lines" and r["source_id"] in sources),
                   key=lambda r: r["sample_id"])
    controls = sorted((r for r in rows if r["kind"] == "texture_control" and r["source_id"] in sources),
                      key=lambda r: r["sample_id"])
    assert len(lines) == len(sources) * 4 and len(controls) == len(sources)
    return lines, controls


def infer(rows, controls, section):
    baseline, candidate = LearnedScratchDetector(.5, 1600), SyntheticLineScratchDetector(.4)
    cases, clean_controls = [], []
    for i, row in enumerate(rows, 1):
        sid = row["sample_id"]
        damaged = image(input_path(row, "input"))
        truth = image(input_path(row, "truth"), "L")
        ignore = image(input_path(row, "ignore"), "L")
        base_mask = baseline.detect(damaged)
        scores = candidate.response(damaged).astype(np.float32)
        assert base_mask.shape == scores.shape == truth.shape == ignore.shape
        directory = OUT / section / "scores"
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / f"{sid}.npz", score=scores)
        previous = image(SOURCE / "masks" / f"{sid}_base_original.png", "L")
        assert np.array_equal(base_mask, previous), (sid, "base detector parity")
        archived = image(SOURCE / "masks" / f"{sid}_lines_union.png", "L")
        assert np.array_equal(scores >= .4, archived > 0), (sid, "line detector parity")
        cases.append({"id": sid, "source_id": row["source_id"],
                      "group": f'{row["width_class"]}_{row["polarity"]}',
                      "input_sha256": row["files"]["input"]["sha256"],
                      "truth_sha256": row["files"]["truth"]["sha256"],
                      "ignore_sha256": row["files"]["ignore"]["sha256"],
                      "score_sha256": digest(directory / f"{sid}.npz"),
                      "base": count(base_mask, truth, ignore),
                      "curve": {str(t): count(scores >= t, truth, ignore) for t in GRID}})
        if i % 12 == 0:
            print(section, "damaged", i, "/", len(rows), flush=True)
    for row in controls:
        sid = row["sample_id"]
        clean = image(input_path(row, "input"))
        base_mask = baseline.detect(clean)
        scores = candidate.response(clean).astype(np.float32)
        directory = OUT / section / "scores"
        np.savez_compressed(directory / f"{sid}.npz", score=scores)
        previous = image(SOURCE / "masks" / f"{sid}_base_original.png", "L")
        assert np.array_equal(base_mask, previous), (sid, "base control parity")
        clean_controls.append({"id": sid, "source_id": row["source_id"],
                               "input_sha256": row["files"]["input"]["sha256"],
                               "score_sha256": digest(directory / f"{sid}.npz"),
                               "pixels": int(scores.size),
                               "base_selected": int(np.count_nonzero(base_mask)),
                               "selected": {str(t): int(np.count_nonzero(scores >= t)) for t in GRID}})
    return cases, clean_controls


def calibrate():
    import torch
    torch.set_num_threads(4)
    p = check_protocol()
    assert not (OUT / "calibration.json").exists()
    cases, controls = infer(*rows_for(set(p["calibration_sources"])), "calibration")
    curves = {str(t): part_metrics([{**c, "selected": c["curve"][str(t)]} for c in cases], "selected")
              for t in GRID}
    control_fractions = {str(t): sum(c["selected"][str(t)] for c in controls) /
                         sum(c["pixels"] for c in controls) for t in GRID}
    choice = select(curves, control_fractions)
    write(OUT / "calibration.json", {"cases": cases, "controls": controls,
                                      "curves": curves, "control_fractions": control_fractions,
                                      "choice": choice,
                                      "base": part_metrics(cases, "base")})
    print("Calibration selected", choice["selected_threshold"],
          "F1 gain", round(choice["calibration_f1_gain"], 4), flush=True)


def repaired(original, mask):
    output = cv2.inpaint(original, mask, 3, cv2.INPAINT_TELEA)
    output[mask == 0] = original[mask == 0]
    return output


def mse(a, b):
    return float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))


def overlay(original, mask):
    out = original.copy()
    selected = mask > 0
    out[selected] = np.rint(.4 * out[selected] + .6 * np.asarray([254, 64, 74])).astype(np.uint8)
    return out


def board(row, base_mask, candidate_mask, base_repair, candidate_repair):
    sid = row["sample_id"]
    damaged = image(input_path(row, "input"))
    truth = image(input_path(row, "truth"), "L") > 0
    green = damaged.copy()
    green[truth] = np.rint(.4 * green[truth] + .6 * np.asarray([50, 240, 90])).astype(np.uint8)
    w, h = damaged.shape[1], damaged.shape[0]
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    panels = [("合成受损", damaged), ("已知划痕", green), ("当前检测", overlay(damaged, base_mask)),
              ("候选检测", overlay(damaged, candidate_mask)),
              ("当前 + Telea", base_repair), ("候选 + Telea", candidate_repair)]
    canvas = Image.new("RGB", (w * 3, (h + 24) * 2), (17, 30, 42))
    pen = ImageDraw.Draw(canvas)
    for i, (label, picture) in enumerate(panels):
        x, y = (i % 3) * w, (i // 3) * (h + 24)
        pen.text((x + 6, y + 3), label, font=font, fill="white")
        canvas.paste(Image.fromarray(picture), (x, y + 24))
    path = OUT / "confirmation" / "boards" / f"{sid}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def control_board(row, base_mask, candidate_mask):
    clean = image(input_path(row, "input"))
    w, h = clean.shape[1], clean.shape[0]
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    panels = [("参考原图", clean), ("当前检测", overlay(clean, base_mask)),
              ("候选检测", overlay(clean, candidate_mask))]
    canvas = Image.new("RGB", (w * 3, h + 24), (17, 30, 42))
    pen = ImageDraw.Draw(canvas)
    for i, (label, picture) in enumerate(panels):
        x = i * w
        pen.text((x + 6, 3), label, font=font, fill="white")
        canvas.paste(Image.fromarray(picture), (x, 24))
    path = OUT / "confirmation" / "control_boards" / f'{row["sample_id"]}.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def confirm():
    import torch
    torch.set_num_threads(4)
    p = check_protocol()
    assert not (OUT / "confirmation.json").exists()
    cal = read(OUT / "calibration.json")
    threshold = cal["choice"]["selected_threshold"]
    rows, control_rows = rows_for(set(p["confirmation_sources"]))
    cases, controls = infer(rows, control_rows, "confirmation")
    lookup = {r["sample_id"]: r for r in rows}
    outputs = []
    for i, case in enumerate(cases, 1):
        row, sid = lookup[case["id"]], case["id"]
        damaged, clean = image(input_path(row, "input")), image(input_path(row, "clean"))
        base_mask = image(SOURCE / "masks" / f"{sid}_base_original.png", "L")
        with np.load(OUT / "confirmation" / "scores" / f"{sid}.npz") as z:
            candidate_mask = (z["score"] >= threshold).astype(np.uint8) * 255
        base_repair = repaired(damaged, base_mask)
        candidate_repair = repaired(damaged, candidate_mask)
        directory = OUT / "confirmation" / "outputs" / sid
        directory.mkdir(parents=True, exist_ok=True)
        for name, arr in (("base_mask", base_mask), ("candidate_mask", candidate_mask),
                          ("base_repair", base_repair), ("candidate_repair", candidate_repair)):
            Image.fromarray(arr).save(directory / f"{name}.png")
        if i <= 12:
            board(row, base_mask, candidate_mask, base_repair, candidate_repair)
        result = {"id": sid, "source_id": case["source_id"], "group": case["group"],
                  "base": case["base"], "selected": case["curve"][str(threshold)],
                  "input_mse": mse(damaged, clean),
                  "base_repair_mse": mse(base_repair, clean),
                  "candidate_repair_mse": mse(candidate_repair, clean),
                  "base_mask_pixels": int(np.count_nonzero(base_mask)),
                  "candidate_mask_pixels": int(np.count_nonzero(candidate_mask)),
                  "candidate_mask_sha256": digest(directory / "candidate_mask.png"),
                  "candidate_repair_sha256": digest(directory / "candidate_repair.png")}
        outputs.append(result)
    base = part_metrics(outputs, "base")
    selected = part_metrics(outputs, "selected")
    reference_base = sum(c["base_selected"] for c in controls) / sum(c["pixels"] for c in controls)
    reference_selected = sum(c["selected"][str(threshold)] for c in controls) / sum(c["pixels"] for c in controls)
    base_mse = float(np.mean([r["base_repair_mse"] for r in outputs]))
    candidate_mse = float(np.mean([r["candidate_repair_mse"] for r in outputs]))
    gate = (selected["rates"]["f1"] > base["rates"]["f1"] and
            all(selected["groups"][g]["rates"]["recall"] >= base["groups"][g]["rates"]["recall"]
                for g in GROUPS) and
            reference_selected <= reference_base + .005 and candidate_mse < base_mse)
    write(OUT / "confirmation.json", {"threshold": threshold, "sources": len(p["confirmation_sources"]),
                                       "images": len(outputs), "cases": outputs, "controls": controls,
                                       "base": base, "candidate": selected,
                                       "reference_base_fraction": reference_base,
                                       "reference_candidate_fraction": reference_selected,
                                       "base_repair_mean_mse": base_mse,
                                       "candidate_repair_mean_mse": candidate_mse,
                                       "synthetic_gate": gate,
                                       "gate_rule": "Higher pooled F1, no recall loss in any width/polarity group, reference selection at most 0.5 percentage points higher, lower mean paired Telea RGB MSE."})
    render()
    verify()


def render():
    cal, conf = read(OUT / "calibration.json"), read(OUT / "confirmation.json")
    a, b = conf["base"]["rates"], conf["candidate"]["rates"]
    rows = "".join(f'<tr><td>{html.escape(g)}</td><td>{conf["base"]["groups"][g]["rates"]["recall"]:.1%}</td><td>{conf["candidate"]["groups"][g]["rates"]["recall"]:.1%}</td><td>{conf["base"]["groups"][g]["rates"]["f1"]:.1%}</td><td>{conf["candidate"]["groups"][g]["rates"]["f1"]:.1%}</td></tr>' for g in GROUPS)
    source = {r["sample_id"]: r for r in read(SOURCE / "protocol.json")["evaluation"]}
    selected_cases = []
    for i, source_id in enumerate(sorted({c["source_id"] for c in conf["cases"]})):
        group = GROUPS[i % len(GROUPS)]
        case = next(c for c in conf["cases"] if c["source_id"] == source_id and c["group"] == group)
        selected_cases.append(case)
        sid = case["id"]
        directory = OUT / "confirmation" / "outputs" / sid
        board(source[sid], image(directory / "base_mask.png", "L"),
              image(directory / "candidate_mask.png", "L"),
              image(directory / "base_repair.png"), image(directory / "candidate_repair.png"))
    boards = "".join(f'<article><h3>{html.escape(c["id"])}</h3><p>划痕检出 {c["base"]["tp"]}/{c["base"]["tp"]+c["base"]["fn"]} → {c["selected"]["tp"]}/{c["selected"]["tp"]+c["selected"]["fn"]}；Telea RGB MSE {c["base_repair_mse"]:.2f} → {c["candidate_repair_mse"]:.2f}</p><img loading="lazy" src="confirmation/boards/{c["id"]}.png"></article>' for c in selected_cases)
    for control in conf["controls"]:
        row = source[control["id"]]
        with np.load(OUT / "confirmation" / "scores" / f'{control["id"]}.npz') as z:
            mask = (z["score"] >= conf["threshold"]).astype(np.uint8) * 255
        reference = image(SOURCE / "masks" / f'{control["id"]}_base_original.png', "L")
        control_board(row, reference, mask)
    control_examples = "".join(f'<article><h3>{html.escape(c["id"])}</h3><p>当前选中 {c["base_selected"]} 像素；候选选中 {c["selected"][str(conf["threshold"])]} 像素。红色仅表示候选检测，原图可能已有损伤。</p><img loading="lazy" src="confirmation/control_boards/{c["id"]}.png"></article>' for c in conf["controls"])
    verdict = "通过这轮合成线条门槛；仅为合成研究候选，不替换真实照片默认检测器。" if conf["synthetic_gate"] else "未通过这轮合成线条门槛；保留当前真实照片检测器。"
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>合成划痕检测器改进</title><style>body{{font:17px system-ui,"Microsoft YaHei",sans-serif;background:#10202a;color:#eef6f8;margin:0}}main{{max-width:1500px;margin:auto;padding:28px}}a{{color:#8de3f7}}p{{line-height:1.7}}article{{border-top:1px solid #435964;padding:24px 0}}img{{width:100%}}td,th{{padding:7px 16px;border-bottom:1px solid #435964;text-align:left}}.lead{{background:#244652;padding:18px;border-radius:8px}}</style><main><h1>用现有合成线条改进检测器</h1>
<p class="lead">{verdict} 确认来源 12 个、48 张合成线条图。精确率 {a['precision']:.1%} → {b['precision']:.1%}，召回率 {a['recall']:.1%} → {b['recall']:.1%}，F1 {a['f1']:.1%} → {b['f1']:.1%}。阈值 {cal['choice']['selected_threshold']} 只由另外 12 个来源选定。</p>
<p>参考图候选面积 {conf['reference_base_fraction']:.2%} → {conf['reference_candidate_fraction']:.2%}；同条件 Telea 整图 RGB MSE {conf['base_repair_mean_mse']:.2f} → {conf['candidate_repair_mean_mse']:.2f}（越低越好）。</p>
<table><tr><th>合成线条类别</th><th>当前召回</th><th>候选召回</th><th>当前 F1</th><th>候选 F1</th></tr>{rows}</table>
<p>输入只包含受损照片；标注和配对参考图仅用于评分。这 24 个来源在历史研究中已查看，不能称新盲测。原照片可能已有损伤，所以已知真值外的预测不全是可证实误检。合成效果也不能证明真实老照片修复已完成。</p>
<p><a href="protocol.json">来源划分和固定规则</a> · <a href="calibration.json">调参记录</a> · <a href="confirmation.json">确认计数</a> · <a href="verification.json">复核</a> · <a href="../existing_line_injection_current_detector_20261022/index.html">旧检测器纯线基线</a></p><h2>划痕与修复：每个确认来源各一张</h2>{boards}<h2>未注入划痕的参考图：检查正常结构误选</h2>{control_examples}</main></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print("Rendered", OUT / "index.html")


def verify():
    p = check_protocol()
    cal, conf = read(OUT / "calibration.json"), read(OUT / "confirmation.json")
    assert set(p["calibration_sources"]).isdisjoint(p["confirmation_sources"])
    curves = {str(t): part_metrics([{**c, "selected": c["curve"][str(t)]} for c in cal["cases"]], "selected") for t in GRID}
    controls = {str(t): sum(c["selected"][str(t)] for c in cal["controls"]) /
                sum(c["pixels"] for c in cal["controls"]) for t in GRID}
    assert curves == cal["curves"] and controls == cal["control_fractions"]
    assert select(curves, controls) == cal["choice"]
    source = {r["sample_id"]: r for r in read(SOURCE / "protocol.json")["evaluation"]}
    for case in conf["cases"]:
        row, sid = source[case["id"]], case["id"]
        damaged, clean = image(input_path(row, "input")), image(input_path(row, "clean"))
        truth, ignore = image(input_path(row, "truth"), "L"), image(input_path(row, "ignore"), "L")
        score_path = OUT / "confirmation" / "scores" / f"{sid}.npz"
        with np.load(score_path) as z:
            score = z["score"]
        directory = OUT / "confirmation" / "outputs" / sid
        mask = image(directory / "candidate_mask.png", "L")
        result = image(directory / "candidate_repair.png")
        assert np.array_equal(mask, (score >= conf["threshold"]).astype(np.uint8) * 255)
        assert count(mask, truth, ignore) == case["selected"]
        assert np.array_equal(result, repaired(damaged, mask))
        assert np.array_equal(result[mask == 0], damaged[mask == 0])
        assert abs(mse(result, clean) - case["candidate_repair_mse"]) < 1e-9
        assert digest(directory / "candidate_mask.png") == case["candidate_mask_sha256"]
        assert digest(directory / "candidate_repair.png") == case["candidate_repair_sha256"]
    assert part_metrics(conf["cases"], "base") == conf["base"]
    assert part_metrics(conf["cases"], "selected") == conf["candidate"]
    write(OUT / "verification.json", {"status": "passed", "calibration_sources": 12,
                                      "confirmation_sources": 12, "confirmation_images": len(conf["cases"]),
                                      "stored_scores_thresholded": True, "telea_replayed": len(conf["cases"]),
                                      "source_disjoint": True, "selection_recomputed": True,
                                      "report_sha256": digest(OUT / "index.html")})
    print("Verified", len(conf["cases"]), "confirmation masks and repairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "calibrate", "confirm", "render", "verify"))
    {"prepare": prepare, "calibrate": calibrate, "confirm": confirm,
     "render": render, "verify": verify}[parser.parse_args().action]()
