"""Frozen synthetic sampling comparison and complete predicted-mask Telea replay."""
from __future__ import annotations
import argparse
import gc
import html
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.training import refine_synthetic_faint_sampling as exp
from scripts.evaluation.confirm_segformer_scratch_lines import repair, mse

OUT = exp.OUT
NAMES = {"frozen": "A 原始像素基线", "continued": "B 常规继续训练", "faint_sampling": "C 增加细弱采样"}


def check():
    p = exp.check()
    freeze = exp.read(OUT / "evaluation_protocol.json")
    assert exp.sha(__file__) == freeze["script_sha256"]
    assert exp.sha(OUT / "frozen_selections.json") == freeze["selections_sha256"]
    return p, exp.read(OUT / "frozen_selections.json")


def freeze():
    p = exp.check()
    assert not (OUT / "evaluation_protocol.json").exists()
    assert not (OUT / "confirmation.json").exists()
    selections = exp.read(OUT / "frozen_selections.json")
    for arm in exp.ARMS:
        assert exp.sha(OUT / arm / "endpoint.pt") == selections[arm]["checkpoint_sha256"]
    exp.write(OUT / "evaluation_protocol.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "script_sha256": exp.sha(__file__), "training_protocol_sha256": exp.sha(OUT / "protocol.json"),
        "selections_sha256": exp.sha(OUT / "frozen_selections.json"), "confirmation_cases": len(p["evaluation"]["confirmation"]),
        "supplementary_probe_cases": 216, "primary_full_pipeline": "frozen development threshold per arm; original input -> predicted mask -> Telea radius3",
        "fixed039_supplement": "detection only; no separate repair artifacts", "no_real_labels": True, "historical_confirmation_reuse": True})


def grouped(records, threshold, groups):
    return exp.diagnosis.metric([dict(r["curve"][str(threshold)], source_id=r["source_id"])
                                for r in records if not r["control"] and r["group"] in groups])


def confirm():
    import torch
    exp.configure(); p, selections = check()
    assert not (OUT / "confirmation.json").exists()
    if not (OUT / "confirmation_opening.json").exists():
        exp.write(OUT / "confirmation_opening.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
            "evaluation_protocol_sha256": exp.sha(OUT / "evaluation_protocol.json"), "selection_sha256": exp.sha(OUT / "frozen_selections.json")})
    rows = p["evaluation"]["confirmation"]
    results = {}
    for arm in exp.ARMS:
        result_path = OUT / arm / "confirmation/result.json"
        if result_path.exists():
            results[arm] = exp.read(result_path); continue
        assert exp.sha(OUT / arm / "endpoint.pt") == selections[arm]["checkpoint_sha256"]
        model = exp.base.previous.load_model(OUT / arm / "endpoint.pt").eval().requires_grad_(False)
        threshold = selections[arm]["threshold"]
        points = tuple(dict.fromkeys((threshold, .39)))
        records = exp.base.parent.evaluate(model, rows, score_dir=OUT / arm / "confirmation/scores", thresholds=points)
        cases = []
        for index, row in enumerate(rows, 1):
            image, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
            with np.load(OUT / arm / "confirmation/scores" / f'{row["id"]}.npz') as z:
                mask = (z["score"] >= threshold).astype(np.uint8) * 255
            restored = repair(image, mask)
            assert np.array_equal(restored[mask == 0], image[mask == 0])
            folder = OUT / arm / "confirmation/outputs" / row["id"]; folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask).save(folder / "mask.png"); Image.fromarray(restored).save(folder / "repair.png")
            case = {k: row[k] for k in ("id", "source_id", "group", "control")}
            case.update(input_mse=mse(image, clean), whole_mse=mse(restored, clean), mask_sha256=exp.sha(folder / "mask.png"), repair_sha256=exp.sha(folder / "repair.png"))
            if not row["control"]:
                truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
                case.update(normal_mse=mse(restored, clean, ~truth & ~ignore), scratch_mse=mse(restored, clean, truth))
            cases.append(case)
            if index % 200 == 0:
                print(arm, "confirmation Telea", index, "/702", flush=True)
        damaged = [r for r in cases if not r["control"]]
        metrics = exp.base.parent.aggregate(records, threshold)
        result = {"threshold": threshold, "records": records, "metrics": metrics,
                  "faint": grouped(records, threshold, ("faint_bright", "faint_dark")),
                  "fixed039": {"metrics": exp.base.parent.aggregate(records, .39), "faint": grouped(records, .39, ("faint_bright", "faint_dark"))},
                  "group_metrics": {g: grouped(records, threshold, (g,)) for g in exp.base.parent.GROUPS},
                  "repairs": {"cases": cases, "all": {k: float(np.mean([r[k] for r in damaged])) for k in ("input_mse", "whole_mse", "normal_mse", "scratch_mse")}},
                  "checkpoint_sha256": selections[arm]["checkpoint_sha256"]}
        exp.write(result_path, result); results[arm] = result
        print(arm, "confirmation", threshold, "faintR", result["faint"]["source_macro_recall"], "shortP/R", metrics["fragments"]["rates"]["precision"], metrics["fragments"]["source_macro_recall"], "Telea", result["repairs"]["all"], flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
    comparisons = {}
    c = results["faint_sampling"]; cm = c["metrics"]
    for reference in ("frozen", "continued"):
        b = results[reference]; bm = b["metrics"]
        checks = {"development_eligible": selections["faint_sampling"]["eligible"],
                  "faint_recall_increased": c["faint"]["source_macro_recall"] > b["faint"]["source_macro_recall"],
                  "fragment_recall_increased": cm["fragments"]["source_macro_recall"] > bm["fragments"]["source_macro_recall"],
                  "fragment_precision90": cm["fragments"]["rates"]["precision"] >= .90, "legacy_precision95": cm["legacy"]["rates"]["precision"] >= .95,
                  "normal_fpr_budget": cm["rates"]["normal_fpr"] <= .002, "control_area_budget": cm["control_area"] <= .001,
                  "legacy_recall_retained": cm["legacy"]["source_macro_recall"] >= bm["legacy"]["source_macro_recall"] - .01,
                  "whole_mse_no_increase": c["repairs"]["all"]["whole_mse"] <= b["repairs"]["all"]["whole_mse"],
                  "normal_mse_no_increase": c["repairs"]["all"]["normal_mse"] <= b["repairs"]["all"]["normal_mse"]}
        source_differences = []
        for sid in sorted({r["source_id"] for r in rows}):
            def value(result):
                group = [r for r in result["records"] if r["source_id"] == sid]
                return grouped(group, result["threshold"], ("faint_bright", "faint_dark"))["recall"]
            source_differences.append(value(c) - value(b))
        comparisons[reference] = {"clauses": checks, "all_passed": all(checks.values()),
                                 "faint_source_recall_delta": c["faint"]["source_macro_recall"] - b["faint"]["source_macro_recall"],
                                 "faint_recall_source_wins": int(np.count_nonzero(np.array(source_differences) > 0)), "source_count": 54}
    exp.write(OUT / "confirmation.json", {"arms": results, "comparisons": comparisons, "product_default_changed": False})


def probe():
    import torch
    exp.configure(); p, selections = check()
    assert not (OUT / "supplementary_probe.json").exists()
    sources = [r for r in p["evaluation"]["confirmation"] if r["control"]]
    results = {}
    for arm in exp.ARMS:
        model = exp.base.previous.load_model(OUT / arm / "endpoint.pt").eval().requires_grad_(False)
        records = []
        folder = OUT / arm / "supplementary_probe"; folder.mkdir(exist_ok=True)
        with torch.inference_mode():
            for row in sources:
                clean = exp.rgb(row["clean_path"])
                for width, delta, broken, polarity in p["supplementary_probe"]["settings"]:
                    image, truth, ignore = exp.diagnosis.probe(clean, row["source_id"], width, delta, broken, polarity)
                    score = model(exp.models.tensor(image, "cuda")).sigmoid()[0, 0].cpu().numpy()
                    ident = f'{row["source_id"]}_w{width}_d{delta}_{int(broken)}_{polarity}'
                    path = folder / f"{ident}.npz"; np.savez_compressed(path, score=score)
                    mask = score >= selections[arm]["threshold"]
                    restored = repair(image, mask.astype(np.uint8) * 255)
                    records.append({"id": ident, "source_id": row["source_id"], "width": width, "delta": delta, "broken": broken, "polarity": polarity,
                                    **exp.diagnosis.counts(mask, truth, ignore), "score_sha256": exp.sha(path), "image_digest": exp.base.digest(image),
                                    "truth_digest": exp.base.digest(truth), "whole_mse": mse(restored, clean), "normal_mse": mse(restored, clean, ~truth & ~ignore)})
        results[arm] = {"records": records, "metrics": exp.diagnosis.metric(records),
                        "whole_mse": float(np.mean([r["whole_mse"] for r in records])), "normal_mse": float(np.mean([r["normal_mse"] for r in records]))}
        print(arm, "supplementary", results[arm]["metrics"]["source_macro_recall"], flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
    exp.write(OUT / "supplementary_probe.json", {"arms": results, "used_for_selection": False})


def verify():
    import torch
    exp.configure(); p, selections = check()
    results = exp.read(OUT / "confirmation.json")["arms"]
    images, ignores = exp.cache(p)
    logs = {a: exp.read(OUT / a / "training_log.json") for a in exp.ARMS[1:]}
    replayed = 0
    for arm in exp.ARMS[1:]:
        expected = [v for e in range(1, exp.EPOCHS + 1) for v in exp.schedule(e, p["train"], arm)]
        assert len(logs[arm]) == len(expected) == 2284
        for (row, job), record in zip(expected, logs[arm]):
            assert all(job[k] == record[k] for k in job)
            image, truth, ignore = exp.base.pair(images[row["source_id"]], job, ignores[row["source_id"]])
            assert exp.base.digest(image) == record["image_digest"] and exp.base.digest(truth) == record["truth_digest"] and exp.base.digest(ignore) == record["ignore_digest"]
            clean = np.rot90(images[row["source_id"]], job["rotate"])
            if job["flip"]:
                clean = np.fliplr(clean)
            difference = np.abs(image.astype(np.int16) - clean.astype(np.int16)).max(2)
            assert np.array_equal(truth, difference >= 3)
            replayed += 1
        print("Replayed training", arm, len(expected), flush=True)
    changed = 0
    for b, c in zip(logs["continued"], logs["faint_sampling"]):
        for key in ("epoch", "trial_epoch", "source_id", "source_index", "seed", "rotate", "flip", "control", "original_group"):
            assert b[key] == c[key]
        if c["replaced"]:
            assert b["group"].startswith(("short_", "broken_")) and c["group"].startswith("faint_")
            changed += 1
        else:
            assert all(b[k] == c[k] for k in ("image_digest", "truth_digest", "ignore_digest"))
    assert changed == p["planned_jobs"]["faint_sampling"]["replaced"]
    verified, baseline_exact, audits = 0, 0, 0
    for row in p["evaluation"]["confirmation"]:
        assert exp.sha(row["clean_path"]) == row["clean_sha256"]
        for item in row["files"].values():
            assert exp.sha(item["path"]) == item["sha256"]
        image, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
        truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
        difference = np.abs(image.astype(np.int16) - clean.astype(np.int16)).max(2)
        assert np.array_equal(truth, difference >= 3) and np.all(difference[~truth & ~ignore] == 0)
        audits += 1
        for arm in exp.ARMS:
            result = results[arm]
            record = next(r for r in result["records"] if r["id"] == row["id"])
            case = next(r for r in result["repairs"]["cases"] if r["id"] == row["id"])
            path = OUT / arm / "confirmation/scores" / f'{row["id"]}.npz'
            assert exp.sha(path) == record["score_sha256"]
            with np.load(path) as z:
                score = z["score"]
            if arm == "frozen":
                with np.load(exp.base.OUT / "original512/native_confirmation/scores" / f'{row["id"]}.npz') as z:
                    assert np.array_equal(score, z["score"])
                baseline_exact += 1
            for t in dict.fromkeys((result["threshold"], .39)):
                pred = score >= t
                if row["control"]:
                    assert int(pred.sum()) == record["selected"][str(t)]
                else:
                    assert exp.diagnosis.counts(pred, truth, ignore) == record["curve"][str(t)]
            folder = OUT / arm / "confirmation/outputs" / row["id"]
            mask, restored = exp.gray(folder / "mask.png"), exp.rgb(folder / "repair.png")
            assert exp.sha(folder / "mask.png") == case["mask_sha256"] and exp.sha(folder / "repair.png") == case["repair_sha256"]
            assert np.array_equal(mask, (score >= result["threshold"]).astype(np.uint8) * 255)
            replay = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA); replay[mask == 0] = image[mask == 0]
            assert np.array_equal(replay, restored) and np.array_equal(restored[mask == 0], image[mask == 0])
            assert abs(mse(restored, clean) - case["whole_mse"]) < 1e-12
            if not row["control"]:
                assert abs(mse(restored, clean, ~truth & ~ignore) - case["normal_mse"]) < 1e-12
            verified += 1
    for arm, result in results.items():
        assert exp.base.parent.aggregate(result["records"], result["threshold"]) == result["metrics"]
        damaged = [r for r in result["repairs"]["cases"] if not r["control"]]
        for k in result["repairs"]["all"]:
            assert float(np.mean([r[k] for r in damaged])) == result["repairs"]["all"][k]
    probe_results = exp.read(OUT / "supplementary_probe.json")["arms"]
    controls = {r["source_id"]: r for r in p["evaluation"]["confirmation"] if r["control"]}
    probe_verified = 0
    for arm, result in probe_results.items():
        for row in result["records"]:
            clean = exp.rgb(controls[row["source_id"]]["clean_path"])
            image, truth, ignore = exp.diagnosis.probe(clean, row["source_id"], row["width"], row["delta"], row["broken"], row["polarity"])
            assert exp.base.digest(image) == row["image_digest"] and exp.base.digest(truth) == row["truth_digest"]
            path = OUT / arm / "supplementary_probe" / f'{row["id"]}.npz'
            assert exp.sha(path) == row["score_sha256"]
            with np.load(path) as z:
                mask = z["score"] >= selections[arm]["threshold"]
            assert all(exp.diagnosis.counts(mask, truth, ignore)[k] == row[k] for k in ("tp", "fp", "fn", "tn"))
            restored = repair(image, mask.astype(np.uint8) * 255)
            assert abs(mse(restored, clean) - row["whole_mse"]) < 1e-12 and abs(mse(restored, clean, ~truth & ~ignore) - row["normal_mse"]) < 1e-12
            probe_verified += 1
    opening = exp.read(OUT / "confirmation_opening.json")
    assert opening["evaluation_protocol_sha256"] == exp.sha(OUT / "evaluation_protocol.json")
    assert opening["created_utc"] > exp.read(OUT / "evaluation_protocol.json")["created_utc"]
    from photo_revival.native_zoo_detection import NativeZooScratchDetector, _load
    adapters = []
    for arm in exp.ARMS:
        row = p["evaluation"]["confirmation"][0]
        prediction = NativeZooScratchDetector(OUT / f"{arm}_research_detector.json", "cuda").detect_with_details(exp.rgb(row["files"]["input"]["path"]))
        with np.load(OUT / arm / "confirmation/scores" / f'{row["id"]}.npz') as z:
            assert np.array_equal(prediction.score, z["score"])
        assert not prediction.metadata["uses_annotations"] and not prediction.metadata["resize"]
        adapters.append({"arm": arm, "score_exact": True, "uses_annotations": False})
    _load.cache_clear(); torch.cuda.empty_cache()
    cpu = []
    for arm in exp.ARMS:
        row = p["evaluation"]["confirmation"][0]
        model = exp.base.previous.load_model(OUT / arm / "endpoint.pt", device="cpu").eval().requires_grad_(False)
        with torch.inference_mode():
            score = model(exp.models.tensor(exp.rgb(row["files"]["input"]["path"]), "cpu")).sigmoid()[0, 0].numpy()
        with np.load(OUT / arm / "confirmation/scores" / f'{row["id"]}.npz') as z:
            expected = z["score"]
        maximum = float(np.max(np.abs(score - expected))); assert maximum < .0001
        cpu.append({"arm": arm, "max_difference": maximum, "mask_flips": int(np.count_nonzero((score >= selections[arm]["threshold"]) != (expected >= selections[arm]["threshold"])))})
        del model; gc.collect()
    exp.write(OUT / "verification.json", {"status": "passed", "training_replays": replayed, "changed_training_slots": changed,
        "unchanged_training_slots": 2284 - changed, "confirmation_input_audits": audits, "full_pipeline_replays": verified,
        "frozen_baseline_scores_exact": baseline_exact, "supplementary_probe_replays": probe_verified, "CPU_checks": cpu, "adapters": adapters,
        "new_real_annotations": 0, "product_default_changed": False, "browser_render_tested": False})
    print("Verified", replayed, "training jobs,", verified, "pipeline outputs,", probe_verified, "probe outputs", flush=True)


def report():
    p, selected = check()
    assert exp.read(OUT / "verification.json")["status"] == "passed"
    data = exp.read(OUT / "confirmation.json"); results = data["arms"]
    probe_results = exp.read(OUT / "supplementary_probe.json")["arms"]
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    first_source = p["evaluation"]["confirmation"][0]["source_id"]
    examples = []
    for row in p["evaluation"]["confirmation"]:
        if row["source_id"] != first_source or row["control"]:
            continue
        image, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
        truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
        x, y = max([(x, y) for y in (0, 256) for x in (0, 256)], key=lambda xy: truth[xy[1]:xy[1] + 256, xy[0]:xy[0] + 256].sum())
        board = Image.new("RGB", (1280, 592), (20, 29, 39)); draw = ImageDraw.Draw(board)
        gt = image.copy(); gt[truth] = np.rint(.25 * gt[truth] + .75 * np.array([50, 215, 255])).astype(np.uint8)
        panels = [(0, 0, "合成受损", image), (1, 0, "新增可见真值", gt), (0, 1, "配对参考底图", clean), (1, 1, "合成受损", image)]
        for col, arm in enumerate(exp.ARMS, 2):
            folder = OUT / arm / "confirmation/outputs" / row["id"]
            mask = exp.gray(folder / "mask.png") > 0
            overlay = image.copy()
            for region, color in ((truth & mask, (50, 215, 255)), (truth & ~mask, (255, 210, 30)), (mask & ~truth & ~ignore, (255, 65, 65))):
                overlay[region] = np.rint(.25 * overlay[region] + .75 * np.array(color)).astype(np.uint8)
            panels += [(col, 0, NAMES[arm], overlay), (col, 1, "预测掩码→Telea", exp.rgb(folder / "repair.png"))]
        for col, line, title, array in panels:
            draw.text((col * 256 + 5, line * 296 + 8), title, font=font, fill="white")
            board.paste(Image.fromarray(array[y:y + 256, x:x + 256]), (col * 256, line * 296 + 40))
        path = OUT / "examples" / f'{row["id"]}.png'; path.parent.mkdir(exist_ok=True); board.save(path)
        examples.append({"id": row["id"], "roi": [x, y, 256, 256], "path": str(path), "sha256": exp.sha(path)})
    exp.write(OUT / "examples.json", examples)
    def table_rows():
        return "".join(f'<tr><td>{NAMES[a]}</td><td>{r["threshold"]:.2f}</td><td>{r["faint"]["source_macro_recall"]:.2%}</td><td>{r["metrics"]["fragments"]["source_macro_recall"]:.2%}</td><td>{r["metrics"]["fragments"]["rates"]["precision"]:.2%}</td><td>{r["metrics"]["legacy"]["source_macro_recall"]:.2%}</td><td>{r["repairs"]["all"]["whole_mse"]:.4f}</td><td>{r["repairs"]["all"]["normal_mse"]:.4f}</td></tr>' for a, r in results.items())
    fixed_rows = "".join(f'<tr><td>{NAMES[a]}</td><td>{r["fixed039"]["faint"]["source_macro_recall"]:.2%}</td><td>{r["fixed039"]["metrics"]["fragments"]["source_macro_recall"]:.2%}</td><td>{r["fixed039"]["metrics"]["fragments"]["rates"]["precision"]:.2%}</td></tr>' for a, r in results.items())
    probe_rows = "".join(f'<tr><td>{NAMES[a]}</td><td>{r["metrics"]["source_macro_recall"]:.2%}</td><td>{r["metrics"]["precision"]:.2%}</td><td>{r["whole_mse"]:.4f}</td><td>{r["normal_mse"]:.4f}</td></tr>' for a, r in probe_results.items())
    cards = "".join(f'<figure><figcaption>{html.escape(e["id"])}</figcaption><img src="examples/{e["id"]}.png"></figure>' for e in examples)
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>合成细弱划痕采样对照</title>
    <style>body{{max-width:1380px;margin:32px auto;padding:0 24px;font:16px/1.7 system-ui;color:#203040;background:#f5f7f9}}h1{{font-size:29px}}img{{width:100%;height:auto}}figure,section{{margin:22px 0;padding:20px;background:white;border:1px solid #dce4e9;border-radius:10px}}table{{border-collapse:collapse;width:100%}}td,th{{padding:7px 9px;border-bottom:1px solid #dde4e9;text-align:left}}.note{{color:#536477}}</style>
    <h1>合成细弱划痕采样对照</h1><p>同一345万参数SegFormer · 原始像素512 · 每组2284次更新 · 无新增真实标注</p>
    <p>B保留原采样，C仅将272个短线/断续训练位置替换为同明暗方向的细弱样本。正常底图571次与长线853次完全相同。所有模型都由输入图自动预测掩码，再接固定半径3的Telea。</p>
    <section><h2>54个历史确认来源 · 702张输入</h2><p>各组阈值只由12个开发来源选定；历史确认来源反复使用，属于回归比较。</p><table><tr><th>方法</th><th>阈值</th><th>细弱来源召回</th><th>短碎来源召回</th><th>短碎精确率</th><th>长线来源召回</th><th>整图MSE</th><th>非注入区MSE</th></tr>{table_rows()}</table></section>
    <section><h2>统一0.39阈值的检测补充</h2><p>用于区分模型响应变化与工作点影响；此表没有另行生成修复输出。</p><table><tr><th>方法</th><th>细弱来源召回</th><th>短碎来源召回</th><th>短碎精确率</th></tr>{fixed_rows}</table></section>
    <section><h2>216个补充绘制样本</h2><p>使用未参与训练的RGB增减9/18组合和固定曲线路径，背景来自同54来源。未用于选择权重或阈值；这是跨绘制方式检查，不能称真实照片泛化。</p><table><tr><th>方法</th><th>来源召回</th><th>精确率</th><th>整图MSE</th><th>非注入区MSE</th></tr>{probe_rows}</table></section>
    <section><h2>预定原像素局部</h2><p>首个确认来源的全部12种合成类型，按真值覆盖最多象限展示。青色检出、黄色漏检、红色标注外选中；未按预测效果挑图。</p>{cards}</section>
    <p class="note">合成真值只表示新增可见变化；底图可能已有破损。单训练种子、固定预算，局部收益与退步同时保留。未替换产品默认模型。</p>
    <p><a href="confirmation.json">全部确认数据</a> · <a href="supplementary_probe.json">补充样式结果</a> · <a href="protocol.json">训练方案</a> · <a href="verification.json">核验记录</a> · <a href="../segformer_synthetic_diagnosis_20261025/index.html">开发集漏检诊断</a></p></html>'''
    (OUT / "index.html").write_text(body, encoding="utf-8")
    resources = re.findall(r'(?:src|href)="([^"#]+)"', body); assert all((OUT / path).exists() for path in resources)
    exp.write(OUT / "status.json", {"status": "completed", "report_resources": len(resources), "visual_review_pending": True, "product_default_changed": False})
    print("Report", OUT / "index.html", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=("freeze", "confirm", "probe", "verify", "report"))
    args = parser.parse_args(); {"freeze": freeze, "confirm": confirm, "probe": probe, "verify": verify, "report": report}[args.stage]()
