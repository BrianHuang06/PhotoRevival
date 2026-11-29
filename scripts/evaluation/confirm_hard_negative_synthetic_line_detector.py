"""Calibrate on historical line pairs, then confirm on frozen reserved sources."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))
import confirm_synthetic_line_detector as previous
from photo_revival.learned_scratch_detection import LearnedScratchDetector
from photo_revival.synthetic_line_scratch_detection import SyntheticLineScratchDetector, LINE_CHECKPOINT
from photo_revival.synthetic_line_hard_negative_detection import (
    CHECKPOINT, HardNegativeSyntheticLineDetector,
)
import photo_revival.synthetic_line_hard_negative_detection as hard_module

PILOT = ROOT / "artifacts/evaluations/mixed_scratch_pilot_20260915"
OUT = ROOT / "artifacts/evaluations/synthetic_line_hard_negatives_20261022"
GRID = tuple(round(i * .05, 2) for i in range(6, 17))
GROUPS = previous.GROUPS


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def image(path, mode="RGB"):
    with Image.open(path) as im:
        return np.asarray(im.convert(mode)).copy()


def paired_gray_reference(path):
    """Line synthesis used grayscale, so score repair against that same source."""
    clean = image(path, "L")
    return np.repeat(clean[:, :, None], 3, axis=2)


def path_and_hash(asset):
    path = Path(asset["path"])
    assert sha(path) == asset["sha256"]
    return path


def group(row):
    return f'{row.get("width_class", row.get("width"))}_{row["polarity"]}'


def development_rows():
    protocol = read(PILOT / "protocol.json")
    lines = sorted((r for r in protocol["evaluation"] if r["kind"] == "new_lines"),
                   key=lambda r: r["sample_id"])
    controls = sorted((r for r in protocol["evaluation"] if r["kind"] == "texture_control"),
                      key=lambda r: r["sample_id"])
    assert len(lines) == 96 and len(controls) == 24
    return lines, controls


def reserved_rows():
    lines = read(OUT / "reserved.json")
    sources = read(OUT / "protocol.json")["reserved_sources"]
    assert len(lines) == 136 and len(sources) == 34
    controls = [{"id": f'{r["source_id"]}_control', "source_id": r["source_id"],
                 "clean_path": r["clean_path"], "clean_sha256": r["clean_sha256"]} for r in sources]
    return lines, controls


def metrics(cases, kind):
    return previous.part_metrics(cases, kind)


def fraction(controls, kind):
    return sum(x[kind] for x in controls) / sum(x["pixels"] for x in controls)


def infer(lines, controls, section):
    base = LearnedScratchDetector(.5, 1600)
    parent = SyntheticLineScratchDetector(.5)
    candidate = HardNegativeSyntheticLineDetector(.5)
    line_results, control_results = [], []
    for i, row in enumerate(lines, 1):
        sid = row.get("sample_id", row.get("id"))
        files = row["files"]
        damaged = image(path_and_hash(files["input"]))
        truth = image(path_and_hash(files["truth"]), "L")
        ignore = image(path_and_hash(files["ignore"]), "L")
        base_mask = base.detect(damaged)
        parent_score = parent.response(damaged)
        score = candidate.response(damaged)
        assert base_mask.shape == parent_score.shape == score.shape == truth.shape
        directory = OUT / section / "scores"
        directory.mkdir(parents=True, exist_ok=True)
        score_path = directory / f"{sid}.npz"
        np.savez_compressed(score_path, parent=parent_score, candidate=score)
        if section == "development":
            archived_base = image(PILOT / "masks" / f"{sid}_base_original.png", "L")
            archived_parent = image(PILOT / "masks" / f"{sid}_lines_union.png", "L")
            assert np.array_equal(base_mask, archived_base), sid
            assert np.array_equal(parent_score >= .4, archived_parent > 0), sid
        line_results.append({"id": sid, "source_id": row["source_id"], "group": group(row),
                             "input_sha256": files["input"]["sha256"],
                             "truth_sha256": files["truth"]["sha256"],
                             "score_sha256": sha(score_path),
                             "base": previous.count(base_mask, truth, ignore),
                             "parent": previous.count(parent_score >= .5, truth, ignore),
                             "curve": {str(t): previous.count(score >= t, truth, ignore) for t in GRID}})
        if i % 20 == 0:
            print(section, "lines", i, "/", len(lines), flush=True)
    for i, row in enumerate(controls, 1):
        sid = row.get("sample_id", row.get("id"))
        if section == "development":
            asset = row["files"]["input"]
            clean = image(path_and_hash(asset))
            clean_hash = asset["sha256"]
        else:
            path = Path(row["clean_path"])
            assert sha(path) == row["clean_sha256"]
            clean, clean_hash = image(path), row["clean_sha256"]
        base_mask = base.detect(clean)
        parent_score = parent.response(clean)
        score = candidate.response(clean)
        directory = OUT / section / "scores"
        score_path = directory / f"{sid}.npz"
        np.savez_compressed(score_path, parent=parent_score, candidate=score)
        if section == "development":
            archived_base = image(PILOT / "masks" / f"{sid}_base_original.png", "L")
            assert np.array_equal(base_mask, archived_base), sid
        control_results.append({"id": sid, "source_id": row["source_id"],
                                "clean_sha256": clean_hash, "score_sha256": sha(score_path),
                                "pixels": int(score.size),
                                "base": int(np.count_nonzero(base_mask)),
                                "parent": int(np.count_nonzero(parent_score >= .5)),
                                "selected": {str(t): int(np.count_nonzero(score >= t)) for t in GRID}})
        if i % 20 == 0:
            print(section, "controls", i, "/", len(controls), flush=True)
    return line_results, control_results


def check_training():
    p = read(OUT / "protocol.json")
    runtime = read(OUT / "training_runtime.json")
    assert runtime["status"] == "complete" and sha(CHECKPOINT) == runtime["checkpoint_sha256"]
    assert sha(LINE_CHECKPOINT) == p["parent_line_checkpoint_sha256"]
    assert sha(PILOT / "protocol.json") == p["training_protocol_sha256"]
    assert len(read(OUT / "reserved.json")) == 136
    for row in read(OUT / "reserved.json"):
        for asset in row["files"].values():
            path_and_hash(asset)
    return p


def select(lines, controls):
    parent = metrics(lines, "parent")
    parent_control = fraction(controls, "parent")
    ranked = []
    for t in GRID:
        cases = [{**x, "selected": x["curve"][str(t)]} for x in lines]
        result = metrics(cases, "selected")
        control = sum(x["selected"][str(t)] for x in controls) / sum(x["pixels"] for x in controls)
        eligible = (result["rates"]["recall"] >= parent["rates"]["recall"] - .02 and
                    all(result["groups"][g]["rates"]["recall"] >= parent["groups"][g]["rates"]["recall"] - .02
                        for g in GROUPS) and control <= parent_control)
        ranked.append({"threshold": t, "eligible": eligible, "precision": result["rates"]["precision"],
                       "recall": result["rates"]["recall"], "f1": result["rates"]["f1"],
                       "control_fraction": control,
                       "group_recall": {g: result["groups"][g]["rates"]["recall"] for g in GROUPS}})
    choices = [r for r in ranked if r["eligible"]]
    if choices:
        winner = max(choices, key=lambda r: (r["f1"], r["threshold"]))
    else:
        winner = max(ranked, key=lambda r: (r["f1"], r["threshold"]))
    return {"threshold": winner["threshold"], "development_eligible": bool(choices),
            "rule": "Highest pooled F1 on 0.30..0.80 subject to pooled and each group recall no more than 2 percentage points below archived line candidate at 0.5 and selected control fraction no higher; if none eligible, choose max F1 for diagnostic only.",
            "curve": ranked, "parent_control_fraction": parent_control}


def calibrate():
    import torch
    torch.set_num_threads(4)
    p = check_training()
    assert not (OUT / "development.json").exists()
    lines, controls = development_rows()
    reserved = {r["source_id"] for r in p["reserved_sources"]}
    assert not reserved & {r["source_id"] for r in lines + controls}
    cases, controls = infer(lines, controls, "development")
    choice = select(cases, controls)
    write(OUT / "development.json", {"sources": 24, "line_images": len(cases),
                                      "controls_count": len(controls), "choice": choice,
                                      "base": metrics(cases, "base"),
                                      "parent": metrics(cases, "parent"),
                                      "cases": cases, "controls": controls})
    print("Development threshold", choice["threshold"], "eligible", choice["development_eligible"], flush=True)


def compose_board(row, case):
    sid = case["id"]
    damaged = image(path_and_hash(row["files"]["input"]))
    truth = image(path_and_hash(row["files"]["truth"]), "L") > 0
    output = OUT / "confirmation" / "outputs" / sid
    parent_mask = image(output / "parent_mask.png", "L")
    candidate_mask = image(output / "candidate_mask.png", "L")
    parent_repair = image(output / "parent_repair.png")
    candidate_repair = image(output / "candidate_repair.png")
    true_overlay = damaged.copy()
    true_overlay[truth] = np.rint(.4 * true_overlay[truth] + .6 * np.array([50, 235, 95])).astype(np.uint8)
    panels = [("合成受损", damaged), ("精确合成位置", true_overlay),
              ("先前候选检测", previous.overlay(damaged, parent_mask)),
              ("新增负样本后检测", previous.overlay(damaged, candidate_mask)),
              ("先前候选 + Telea", parent_repair), ("新增负样本 + Telea", candidate_repair)]
    w, h = damaged.shape[1], damaged.shape[0]
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    canvas = Image.new("RGB", (w * 3, (h + 24) * 2), (17, 30, 42))
    pen = ImageDraw.Draw(canvas)
    for i, (label, panel) in enumerate(panels):
        x, y = (i % 3) * w, (i // 3) * (h + 24)
        pen.text((x + 6, y + 3), label, font=font, fill="white")
        canvas.paste(Image.fromarray(panel), (x, y + 24))
    path = OUT / "confirmation" / "boards" / f"{sid}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def compose_control_board(row, threshold):
    sid = row["id"]
    clean_path = Path(row["clean_path"])
    assert sha(clean_path) == row["clean_sha256"]
    clean = image(clean_path)
    with np.load(OUT / "confirmation" / "scores" / f"{sid}.npz") as z:
        parent_mask = (z["parent"] >= .5).astype(np.uint8) * 255
        candidate_mask = (z["candidate"] >= threshold).astype(np.uint8) * 255
    panels = [("参考原图", clean), ("先前候选检测", previous.overlay(clean, parent_mask)),
              ("新增负样本后检测", previous.overlay(clean, candidate_mask))]
    w, h = clean.shape[1], clean.shape[0]
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    canvas = Image.new("RGB", (w * 3, h + 24), (17, 30, 42))
    pen = ImageDraw.Draw(canvas)
    for i, (label, panel) in enumerate(panels):
        x = i * w
        pen.text((x + 6, 3), label, font=font, fill="white")
        canvas.paste(Image.fromarray(panel), (x, 24))
    path = OUT / "confirmation" / "control_boards" / f"{sid}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def confirm():
    import torch
    torch.set_num_threads(4)
    p = check_training()
    assert not (OUT / "confirmation.json").exists()
    dev = read(OUT / "development.json")
    threshold = dev["choice"]["threshold"]
    lines, controls = reserved_rows()
    assert {r["source_id"] for r in lines} == {r["source_id"] for r in controls}
    assert {r["source_id"] for r in controls} == {r["source_id"] for r in p["reserved_sources"]}
    cases, controls = infer(lines, controls, "confirmation")
    lookup = {r["id"]: r for r in lines}
    outputs = []
    for i, case in enumerate(cases, 1):
        row, sid = lookup[case["id"]], case["id"]
        damaged = image(path_and_hash(row["files"]["input"]))
        clean_path = Path(row["clean_path"])
        assert sha(clean_path) == row["clean_sha256"]
        clean = paired_gray_reference(clean_path)
        support = (image(path_and_hash(row["files"]["truth"]), "L") > 0) | (image(path_and_hash(row["files"]["ignore"]), "L") > 0)
        assert np.array_equal(damaged[~support], clean[~support])
        with np.load(OUT / "confirmation" / "scores" / f"{sid}.npz") as z:
            parent_mask = (z["parent"] >= .5).astype(np.uint8) * 255
            candidate_mask = (z["candidate"] >= threshold).astype(np.uint8) * 255
        parent_repair = previous.repaired(damaged, parent_mask)
        candidate_repair = previous.repaired(damaged, candidate_mask)
        folder = OUT / "confirmation" / "outputs" / sid
        folder.mkdir(parents=True, exist_ok=True)
        for name, arr in (("parent_mask", parent_mask), ("candidate_mask", candidate_mask),
                          ("parent_repair", parent_repair), ("candidate_repair", candidate_repair)):
            Image.fromarray(arr).save(folder / f"{name}.png")
        outputs.append({"id": sid, "source_id": case["source_id"], "group": case["group"],
                        "base": case["base"], "parent": case["parent"],
                        "candidate": case["curve"][str(threshold)],
                        "score_sha256": case["score_sha256"],
                        "parent_mask_sha256": sha(folder / "parent_mask.png"),
                        "candidate_mask_sha256": sha(folder / "candidate_mask.png"),
                        "parent_repair_sha256": sha(folder / "parent_repair.png"),
                        "candidate_repair_sha256": sha(folder / "candidate_repair.png"),
                        "input_mse": previous.mse(damaged, clean),
                        "parent_repair_mse": previous.mse(parent_repair, clean),
                        "candidate_repair_mse": previous.mse(candidate_repair, clean)})
    base, parent, candidate = (metrics(outputs, k) for k in ("base", "parent", "candidate"))
    control = {"base": fraction(controls, "base"), "parent": fraction(controls, "parent"),
               "candidate": sum(r["selected"][str(threshold)] for r in controls) / sum(r["pixels"] for r in controls)}
    repair = {"parent_mean_mse": float(np.mean([x["parent_repair_mse"] for x in outputs])),
              "candidate_mean_mse": float(np.mean([x["candidate_repair_mse"] for x in outputs])),
              "candidate_better_count": sum(x["candidate_repair_mse"] < x["parent_repair_mse"] for x in outputs)}
    gate = (dev["choice"]["development_eligible"] and
            candidate["rates"]["f1"] > parent["rates"]["f1"] and
            candidate["rates"]["f1"] > base["rates"]["f1"] and
            all(candidate["groups"][g]["rates"]["recall"] >= parent["groups"][g]["rates"]["recall"] - .02 and
                candidate["groups"][g]["rates"]["recall"] >= base["groups"][g]["rates"]["recall"] - .02
                for g in GROUPS) and control["candidate"] <= control["parent"] and
            repair["candidate_mean_mse"] <= repair["parent_mean_mse"])
    write(OUT / "confirmation.json", {"sources": 34, "line_images": len(outputs), "controls_count": len(controls),
                                       "threshold": threshold, "cases": outputs, "controls": controls,
                                       "base": base, "parent": parent, "candidate": candidate,
                                       "control_fraction": control, "repair": repair, "synthetic_gate": gate,
                                       "gate_rule": "Development eligible; final F1 exceeds both parent line and current default; each group recall no more than 2 points below parent and default; control selected fraction no higher than parent; paired Telea mean MSE no higher than parent."})
    render()
    verify()


def render():
    dev, result = read(OUT / "development.json"), read(OUT / "confirmation.json")
    lines, controls = reserved_rows()
    lookup = {r["id"]: r for r in lines}
    examples = []
    for i, sid in enumerate(sorted({c["source_id"] for c in result["cases"]})[:12]):
        group_name = GROUPS[i % len(GROUPS)]
        case = next(x for x in result["cases"] if x["source_id"] == sid and x["group"] == group_name)
        compose_board(lookup[case["id"]], case)
        examples.append(case)
    rows = "".join(f'<tr><td>{html.escape(g)}</td><td>{result["base"]["groups"][g]["rates"]["recall"]:.1%}</td><td>{result["parent"]["groups"][g]["rates"]["recall"]:.1%}</td><td>{result["candidate"]["groups"][g]["rates"]["recall"]:.1%}</td></tr>' for g in GROUPS)
    boards = "".join(f'<article><h3>{html.escape(x["id"])}</h3><p>配对 Telea MSE {x["parent_repair_mse"]:.2f} → {x["candidate_repair_mse"]:.2f}</p><img loading="lazy" src="confirmation/boards/{x["id"]}.png"></article>' for x in examples)
    control_lookup = {r["id"]: r for r in controls}
    high_controls = sorted(result["controls"],
                           key=lambda x: (-x["selected"][str(result["threshold"])], x["id"]))[:12]
    for row in high_controls:
        compose_control_board(control_lookup[row["id"]], result["threshold"])
    control_boards = "".join(f'<article><h3>{html.escape(x["id"])}</h3><p>选中像素 {x["parent"]} → {x["selected"][str(result["threshold"])]}；这些参考图未注入新线条，可能已有原生损伤。</p><img loading="lazy" src="confirmation/control_boards/{x["id"]}.png"></article>' for x in high_controls)
    status = "通过新一轮合成线条门槛；仍需真实照片验证。" if result["synthetic_gate"] else "没有通过预先固定的合成线条门槛；不替换当前真实照片检测器。"
    p = result["parent"]["rates"]
    c = result["candidate"]["rates"]
    source_wins = 0
    for source_id in {x["source_id"] for x in result["cases"]}:
        members = [x for x in result["cases"] if x["source_id"] == source_id]
        old_counts = previous.total([x["parent"] for x in members])
        new_counts = previous.total([x["candidate"] for x in members])
        source_wins += previous.rate(new_counts)["f1"] > previous.rate(old_counts)["f1"]
    control_wins = sum(x["selected"][str(result["threshold"])] < x["parent"] for x in result["controls"])
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>划痕检测：正常结构负样本微调</title>
<style>body{{font:17px system-ui,"Microsoft YaHei",sans-serif;background:#10202a;color:#edf6f7;margin:0}}main{{max-width:1550px;margin:auto;padding:28px}}a{{color:#8de3f7}}p{{line-height:1.7}}article{{border-top:1px solid #435964;padding:24px 0}}img{{width:100%}}td,th{{padding:7px 16px;border-bottom:1px solid #435964;text-align:left}}.lead{{background:#244652;padding:18px;border-radius:8px}}</style>
<main><h1>划痕检测：加入正常结构负样本</h1><p class="lead">{status} 34 个保留来源、136 张新合成的亮/暗、粗/细线条，阈值 {result['threshold']} 仅用另外 24 个已知来源选定。旧线条候选 → 本次微调：精确率 {p['precision']:.1%} → {c['precision']:.1%}；召回率 {p['recall']:.1%} → {c['recall']:.1%}；F1 {p['f1']:.1%} → {c['f1']:.1%}。</p>
<p>按照片来源合并计算，{source_wins}/34 个来源的 F1 提高；{control_wins}/34 张未注入线条的参考图选中面积下降。</p>
<p>34 张未注入线条的参考图，选中面积 {result['control_fraction']['parent']:.2%} → {result['control_fraction']['candidate']:.2%}；同掩码接 Telea、对合成前灰度参考图的整图 MSE {result['repair']['parent_mean_mse']:.2f} → {result['repair']['candidate_mean_mse']:.2f}（越低越好）。</p>
<table><tr><th>线条类别</th><th>当前默认召回</th><th>旧线条候选召回</th><th>新增负样本召回</th></tr>{rows}</table>
<p>预设门槛未通过的项目：暗细线条召回比旧候选低约 3.0 个百分点；亮细线条召回比当前默认检测器低约 5.4 个百分点。汇总改善不能抹掉这两类漏检。</p>
<p>训练只用旧训练来源，加入模型容易误选的正常结构图。34 个保留来源在微调、负样本挖掘、阈值选择时均未用于模型评分。合成线条的可见位置是准确真值；原图本身可能已有损伤，正常结构对照也不是人工确认的完全无损图。源照片曾在其他历史研究中出现，不是全新真实老照片盲测。</p>
<p><a href="protocol.json">预留来源与训练方案</a> · <a href="mining.json">负样本挖掘</a> · <a href="training_runtime.json">训练记录</a> · <a href="development.json">阈值选择</a> · <a href="confirmation.json">确认计数</a> · <a href="verification.json">复核</a> · <a href="../synthetic_line_detector_confirmation_20261022/index.html">上轮候选</a></p>
<h2>检测掩码与 Telea 对照</h2>{boards}<h2>参考图中仍被选中的正常结构</h2>{control_boards}</main></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print("Rendered", OUT / "index.html", flush=True)


def verify():
    p = check_training()
    dev, result = read(OUT / "development.json"), read(OUT / "confirmation.json")
    assert select(dev["cases"], dev["controls"]) == dev["choice"]
    assert result["threshold"] == dev["choice"]["threshold"]
    lines, controls = reserved_rows()
    lookup = {r["id"]: r for r in lines}
    assert {r["source_id"] for r in lines} == {r["source_id"] for r in p["reserved_sources"]}
    for case in result["cases"]:
        row, sid = lookup[case["id"]], case["id"]
        damaged = image(path_and_hash(row["files"]["input"]))
        clean = paired_gray_reference(row["clean_path"])
        truth = image(path_and_hash(row["files"]["truth"]), "L")
        ignore = image(path_and_hash(row["files"]["ignore"]), "L")
        score_path = OUT / "confirmation" / "scores" / f"{sid}.npz"
        assert sha(score_path) == case["score_sha256"]
        with np.load(score_path) as z:
            score_parent, score_candidate = z["parent"], z["candidate"]
        folder = OUT / "confirmation" / "outputs" / sid
        for name, score, threshold in (("parent", score_parent, .5),
                                       ("candidate", score_candidate, result["threshold"])):
            mask_path = folder / f"{name}_mask.png"
            repair_path = folder / f"{name}_repair.png"
            mask, repair = image(mask_path, "L"), image(repair_path)
            assert np.array_equal(mask, (score >= threshold).astype(np.uint8) * 255)
            assert previous.count(mask, truth, ignore) == case[name]
            assert np.array_equal(repair, previous.repaired(damaged, mask))
            assert np.array_equal(repair[mask == 0], damaged[mask == 0])
            assert abs(previous.mse(repair, clean) - case[f"{name}_repair_mse"]) < 1e-9
            assert sha(mask_path) == case[f"{name}_mask_sha256"]
            assert sha(repair_path) == case[f"{name}_repair_sha256"]
    assert metrics(result["cases"], "base") == result["base"]
    assert metrics(result["cases"], "parent") == result["parent"]
    assert metrics(result["cases"], "candidate") == result["candidate"]
    write(OUT / "verification.json", {"status": "passed", "reserved_sources": 34,
                                      "replayed_line_images": len(result["cases"]),
                                      "threshold_selection_recomputed": True,
                                      "masks_and_telea_replayed": True,
                                      "report_sha256": sha(OUT / "index.html")})
    print("Verified", len(result["cases"]), "reserved masks and repairs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "confirm", "render", "verify"))
    {"calibrate": calibrate, "confirm": confirm, "render": render,
     "verify": verify}[parser.parse_args().action]()
