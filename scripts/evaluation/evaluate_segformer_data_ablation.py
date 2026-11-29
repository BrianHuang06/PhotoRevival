"""Frozen detection -> predicted mask -> fixedTelea data-ablation evaluation."""
from __future__ import annotations
import argparse
import gc
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.training import ablate_segformer_data as exp
from scripts.evaluation.confirm_segformer_scratch_lines import repair, mse, overlay
from photo_revival.native_zoo_detection import NativeZooScratchDetector, _load

OUT = exp.OUT
NAMES = {"original": "A 原始数据", "conflict_ignore": "B 忽略冲突", "real_appearance": "C 加入线痕外观近似"}
DETAIL_BOXES = {"damaged_obvious_000759": (260, 190, 600, 710), "damaged_obvious_000803": (235, 140, 650, 750)}


def score_dir(arm, split):
    return exp.parent.OUT / "segformer_b0/confirmation/scores" if arm == "original" and split == "confirmation" else OUT / arm / split / "scores"


def output_dir(arm, split):
    return exp.parent.OUT / "segformer_b0/confirmation/outputs" if arm == "original" and split == "confirmation" else OUT / arm / split / "outputs"


def load(arm, device="cuda"):
    frozen = exp.read(OUT / "frozen_selections.json")[arm]
    assert exp.sha(frozen["checkpoint_path"]) == frozen["checkpoint_sha256"]
    assert exp.sha(OUT / arm / "selection.json") == frozen["selection_sha256"]
    return exp.load_model(frozen["checkpoint_path"], device).requires_grad_(False)


def aggregate_style(records, threshold):
    key = str(threshold)
    total = exp.parent.base.summed([r["curve"][key] for r in records])
    def recalls(rows):
        return [exp.parent.base.rates(exp.parent.base.summed([r["curve"][key] for r in rows if r["source_id"] == sid]))["recall"] for sid in sorted({r["source_id"] for r in rows})]
    return {"rates": exp.parent.base.rates(total), "counts": total, "source_macro_recall": float(np.mean(recalls(records))),
            "groups": {g: {"rates": exp.parent.base.rates(exp.parent.base.summed([r["curve"][key] for r in records if r["group"] == g])),
                            "source_macro_recall": float(np.mean(recalls([r for r in records if r["group"] == g])))} for g in exp.STYLE_GROUPS}}


def repair_cases(arm, split, rows, threshold):
    cases = []
    for index, row in enumerate(rows, 1):
        image, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
        with np.load(score_dir(arm, split) / f'{row["id"]}.npz') as z:
            mask = (z["score"] >= threshold).astype(np.uint8) * 255
        restored = repair(image, mask)
        folder = output_dir(arm, split) / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(folder / "mask.png")
        Image.fromarray(restored).save(folder / "repair.png")
        record = {k: row[k] for k in ("id", "source_id", "group", "control")}
        record.update(input_mse=mse(image, clean), whole_mse=mse(restored, clean),
                      mask_sha256=exp.sha(folder / "mask.png"), repair_sha256=exp.sha(folder / "repair.png"))
        if not row["control"]:
            truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
            record.update(normal_mse=mse(restored, clean, ~truth & ~ignore), scratch_mse=mse(restored, clean, truth))
        assert np.array_equal(restored[mask == 0], image[mask == 0])
        cases.append(record)
        if index % 200 == 0:
            print(arm, split, "fixedTelea", index, "/", len(rows), flush=True)
    def summarize(items):
        return {k: float(np.mean([r[k] for r in items])) for k in ("input_mse", "whole_mse", "normal_mse", "scratch_mse")}
    damaged = [r for r in cases if not r["control"]]
    result = {"cases": cases, "all": summarize(damaged)}
    if split == "confirmation":
        result.update(legacy=summarize([r for r in damaged if r["group"] in exp.parent.base.GROUPS]),
                      fragments=summarize([r for r in damaged if r["group"] in exp.parent.NEW_GROUPS]),
                      control_mse=float(np.mean([r["whole_mse"] for r in cases if r["control"]])))
    return result


def compare(results, candidate, reference):
    a, b = results[reference], results[candidate]
    rules = exp.check()["rules"]
    old, new = a["metrics"], b["metrics"]
    clauses = {"development_eligible": exp.read(OUT / candidate / "selection.json")["eligible"],
               "fragment_precision90": new["fragments"]["rates"]["precision"] >= rules["confirmation_fragment_precision_floor"],
               "legacy_precision95": new["legacy"]["rates"]["precision"] >= rules["confirmation_legacy_precision_floor"],
               "normal_fp_budget": new["rates"]["normal_fpr"] <= rules["normal_fpr_budget"],
               "control_budget": new["control_area"] <= rules["control_area_budget"],
               "fragment_recall_gain3points": new["fragments"]["source_macro_recall"] >= old["fragments"]["source_macro_recall"] + rules["fragment_source_recall_gain"],
               "legacy_recall_drop_at_most1point": new["legacy"]["source_macro_recall"] >= old["legacy"]["source_macro_recall"] - rules["legacy_source_recall_drop_limit"],
               "whole_Telea_mse_no_worse": b["repairs"]["all"]["whole_mse"] <= a["repairs"]["all"]["whole_mse"],
               "normal_Telea_mse_no_worse": b["repairs"]["all"]["normal_mse"] <= a["repairs"]["all"]["normal_mse"]}
    sources = sorted({r["source_id"] for r in a["records"]})
    def values(result, sid):
        key = str(result["threshold"])
        counts = exp.parent.base.summed([r["curve"][key] for r in result["records"] if r["source_id"] == sid and r["group"] in exp.parent.NEW_GROUPS])
        repairs = [r for r in result["repairs"]["cases"] if r["source_id"] == sid and not r["control"]]
        return np.array([exp.parent.base.rates(counts)["recall"], np.mean([r["whole_mse"] for r in repairs]), np.mean([r["normal_mse"] for r in repairs])])
    differences = np.array([values(b, sid) - values(a, sid) for sid in sources])
    rng = np.random.default_rng(exp.SEED)
    draws = differences[rng.integers(0, len(sources), (4000, len(sources)))].mean(axis=1)
    return {"candidate": candidate, "reference": reference, "gate_clauses": clauses, "all_synthetic_gates_passed": all(clauses.values()),
            "source_recall_wins": int((differences[:, 0] > 0).sum()), "source_count": len(sources),
            "columns": ["fragment_source_recall", "whole_Telea_MSE", "normal_Telea_MSE"], "mean_differences": differences.mean(0).tolist(),
            "conditional_source_bootstrap95": np.quantile(draws, [.025, .975], axis=0).T.tolist(),
            "limits": "Conditional on selected checkpoint/threshold/generators; excludes selection, training-seed and historical-reuse uncertainty"}


def confirm():
    import torch
    exp.configure()
    p = exp.check()
    assert not (OUT / "confirmation.json").exists(), "Preserve completed confirmation"
    frozen = exp.read(OUT / "frozen_selections.json")
    assert set(frozen) == set(exp.ARMS)
    opening = {"protocol_sha256": exp.sha(OUT / "protocol.json"), "frozen_selections_sha256": exp.sha(OUT / "frozen_selections.json"),
               "evaluation_script_sha256": exp.sha(__file__), "style_manifest_sha256": exp.sha(OUT / "style_challenge/manifest.json"),
               "main_sources": 54, "main_images": 702, "style_images": 216,
               "historical_note": "A main confirmation already observed in prior architecture experiment; B/Cnew fixed before opening their confirmation"}
    assert opening["style_manifest_sha256"] == p["style_challenge_manifest_sha256"]
    if (OUT / "confirmation_opening.json").exists():
        assert exp.read(OUT / "confirmation_opening.json") == opening
    else:
        exp.write(OUT / "confirmation_opening.json", opening)
    styles = exp.read(OUT / "style_challenge/manifest.json")
    results = {}
    for arm in exp.ARMS:
        result_path = OUT / arm / "confirmation/result.json"
        if result_path.exists():
            results[arm] = exp.read(result_path)
        elif arm == "original":
            original = exp.read(exp.parent.OUT / "segformer_b0/confirmation/result.json")
            assert original["threshold"] == frozen[arm]["threshold"] and original["checkpoint_sha256"] == frozen[arm]["checkpoint_sha256"]
            results[arm] = original | {"baseline_reused": True, "baseline_result_sha256": exp.sha(exp.parent.OUT / "segformer_b0/confirmation/result.json"),
                                       "baseline_result_path": str(exp.parent.OUT / "segformer_b0/confirmation/result.json")}
            exp.write(result_path, results[arm])
        else:
            model = load(arm)
            points = tuple(dict.fromkeys([frozen[arm]["threshold"], frozen[arm]["precision95_threshold"]]))
            print("Confirm", arm, "primary threshold", frozen[arm]["threshold"], flush=True)
            records = exp.parent.evaluate(model, p["evaluation"]["confirmation"], score_dir=score_dir(arm, "confirmation"), thresholds=points)
            repairs = repair_cases(arm, "confirmation", p["evaluation"]["confirmation"], frozen[arm]["threshold"])
            results[arm] = {"threshold": frozen[arm]["threshold"], "epoch": exp.read(OUT / arm / "selection.json")["epoch"],
                            "metrics": exp.parent.aggregate(records, frozen[arm]["threshold"]), "records": records, "repairs": repairs,
                            "precision95": {"eligible_on_development": frozen[arm]["precision95_eligible"], "threshold": frozen[arm]["precision95_threshold"],
                                            "metrics": exp.parent.aggregate(records, frozen[arm]["precision95_threshold"])},
                            "runtime": exp.read(OUT / arm / "runtime.json"), "checkpoint_sha256": frozen[arm]["checkpoint_sha256"], "baseline_reused": False}
            exp.write(result_path, results[arm])
            del model
            gc.collect()
            torch.cuda.empty_cache()
        style_result_path = OUT / arm / "style_challenge/result.json"
        if style_result_path.exists():
            style_result = exp.read(style_result_path)
        else:
            model = load(arm)
            threshold = frozen[arm]["threshold"]
            records = exp.parent.evaluate(model, styles, score_dir=score_dir(arm, "style_challenge"), thresholds=(threshold,))
            repairs = repair_cases(arm, "style_challenge", styles, threshold)
            style_result = {"threshold": threshold, "metrics": aggregate_style(records, threshold), "records": records, "repairs": repairs,
                            "role": "Supplemental only; fixed same main-dev threshold, withheld template source IDs but historical training backgrounds"}
            exp.write(style_result_path, style_result)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        results[arm]["style_challenge"] = style_result
        print(arm, "main fragment P/R", results[arm]["metrics"]["fragments"]["rates"]["precision"], results[arm]["metrics"]["fragments"]["source_macro_recall"],
              "mainTelea", results[arm]["repairs"]["all"]["whole_mse"], "styleP/R", style_result["metrics"]["rates"]["precision"], style_result["metrics"]["source_macro_recall"], flush=True)
    comparisons = [compare(results, a, b) for a, b in p["rules"]["comparisons"]]
    exp.write(OUT / "confirmation.json", {"arms": results, "comparisons": comparisons, "product_default_changed": False})
    exp.write(OUT / "status.json", {"status": "confirmed", "product_default_changed": False})


def export_config(arm):
    p, frozen = exp.check(), exp.read(OUT / "frozen_selections.json")[arm]
    protocol_path = exp.parent.OUT / "protocol.json" if arm == "original" else OUT / "protocol.json"
    config = {"schema": "native512_detector_zoo_research_v1", "arm": "segformer_b0", "data_ablation_arm": arm, "threshold": frozen["threshold"],
              "checkpoint": frozen["checkpoint_path"], "checkpoint_sha256": frozen["checkpoint_sha256"],
              "protocol": str(protocol_path), "protocol_sha256": exp.sha(protocol_path),
              "data_ablation_protocol": str(OUT / "protocol.json"), "data_ablation_protocol_sha256": exp.sha(OUT / "protocol.json"),
              "model_implementation_sha256": p["model_implementation_sha256"], "line_models_sha256": p["line_models_sha256"],
              "resize": False, "tile_size": 512, "stride": 384, "research_only": True, "real_validation": "Qualitative only; no real pixel truth"}
    path = OUT / f"{arm}_research_detector.json"
    exp.write(path, config)
    return path


def real_review():
    import torch
    exp.configure()
    p = exp.check()
    assert (OUT / "confirmation.json").exists()
    assert not (OUT / "real_review/records.json").exists(), "Preserve completed real outputs"
    configs = {a: export_config(a) for a in exp.ARMS}
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    records = []
    for row in p["real_cohort"]:
        assert exp.sha(row["path"]) == row["sha256"]
        image = exp.rgb(row["path"])
        assert row["sha256"] not in {r["clean_sha256"] for r in p["train"]}
        folder = OUT / "real_review" / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row["path"], folder / "input.png")
        record = {**row, "shape": list(image.shape), "methods": {}}
        for arm in exp.ARMS:
            detector = NativeZooScratchDetector(configs[arm], "cuda")
            detail = detector.detect_with_details(image)
            assert not detail.metadata["uses_annotations"]
            restored = repair(image, detail.mask)
            for suffix, arr in (("mask", detail.mask), ("overlay", overlay(image, detail.mask)), ("repair", restored)):
                Image.fromarray(arr).save(folder / f"{arm}_{suffix}.png")
            np.savez_compressed(folder / f"{arm}_score.npz", score=detail.score)
            record["methods"][arm] = {"coverage": float((detail.mask > 0).mean()), "metadata": detail.metadata,
                                       "mask_sha256": exp.sha(folder / f"{arm}_mask.png"), "repair_sha256": exp.sha(folder / f"{arm}_repair.png")}
            assert np.array_equal(restored[detail.mask == 0], image[detail.mask == 0])
        for filename, box in (("contact.png", (0, 0, image.shape[1], image.shape[0])), ("native_detail.png", DETAIL_BOXES.get(row["id"]))):
            if box is None:
                continue
            cw, ch = box[2] - box[0], box[3] - box[1]
            panels = [[("输入", "input.png")] + [(NAMES[a] + " 检测", f"{a}_overlay.png") for a in exp.ARMS],
                      [("输入", "input.png")] + [(NAMES[a] + " Telea", f"{a}_repair.png") for a in exp.ARMS]]
            if filename == "contact.png":
                ratio = min(1., 330 / cw)
                display = (round(cw * ratio), round(ch * ratio))
            else:
                display = (cw, ch)
            board = Image.new("RGB", (4 * display[0], 2 * (display[1] + 30)), (20, 30, 40))
            draw = ImageDraw.Draw(board)
            for j, parts in enumerate(panels):
                for i, (title, name) in enumerate(parts):
                    x, y = i * display[0], j * (display[1] + 30)
                    draw.text((x + 3, y + 3), title, font=font, fill="white")
                    panel = Image.open(folder / name).convert("RGB").crop(box)
                    if panel.size != display:
                        panel = panel.resize(display, Image.Resampling.LANCZOS)
                    board.paste(panel, (x, y + 30))
            board.save(folder / filename)
        records.append(record)
        print("Real", row["id"], {a: round(v["coverage"], 6) for a, v in record["methods"].items()}, flush=True)
    exp.write(OUT / "real_review/records.json", records)
    _load.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()
    exp.write(OUT / "status.json", {"status": "real_review_ready", "product_default_changed": False})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("confirm", "real"))
    args = ap.parse_args()
    confirm() if args.stage == "confirm" else real_review()
