"""Native-source challenge and original-photo repair with frozen epoch20 endpoints."""
from __future__ import annotations
import argparse
import gc
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.training import compare_original_pixel_crops as exp
from scripts.evaluation.confirm_segformer_scratch_lines import repair, mse, overlay
from photo_revival.native_zoo_detection import NativeZooScratchDetector, _load

OUT = exp.OUT
NAMES = {"scaled512": "缩小底图训练", "original512": "原图裁块训练"}


def load(arm):
    p = exp.check()
    path = OUT / arm / "endpoint.pt"
    assert exp.sha(path) == exp.read(OUT / arm / "runtime.json")["checkpoint_sha256"]
    return exp.previous.load_model(path).requires_grad_(False)


def select():
    import torch
    exp.configure()
    p = exp.check()
    assert not (OUT / "frozen_selections.json").exists(), "Preserve frozen thresholds"
    selections = {}
    for arm in exp.ARMS:
        runtime = exp.read(OUT / arm / "runtime.json")
        assert runtime["epoch"] == 20 and runtime["updates"] == 11420
        model = load(arm)
        records = exp.parent.evaluate(model, p["evaluation"]["development"], score_dir=OUT / arm / "development/scores")
        exp.write(OUT / arm / "development/records.json", records)
        choice = exp.parent.select(records)
        strict = exp.parent.select(records, .95)
        exp.write(OUT / arm / "selection.json", {"epoch": 20, **choice})
        exp.write(OUT / arm / "precision95_selection.json", {"epoch": 20, **strict})
        selections[arm] = {"epoch": 20, "checkpoint_path": str(OUT / arm / "endpoint.pt"), "checkpoint_sha256": exp.sha(OUT / arm / "endpoint.pt"),
                           "threshold": choice["threshold"], "eligible": choice["eligible"], "selection_sha256": exp.sha(OUT / arm / "selection.json"),
                           "precision95_threshold": strict["threshold"], "precision95_eligible": strict["eligible"],
                           "precision95_selection_sha256": exp.sha(OUT / arm / "precision95_selection.json"), "development_records_sha256": exp.sha(OUT / arm / "development/records.json")}
        print("Frozen epoch20", arm, "native devT", choice["threshold"], "P/R", choice["metrics"]["fragments"]["rates"]["precision"], choice["metrics"]["fragments"]["source_macro_recall"], "eligible", choice["eligible"], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    exp.write(OUT / "frozen_selections.json", selections)
    exp.write(OUT / "status.json", {"status": "selected", "confirmation_opened": False, "product_default_changed": False})


def repaired(arm, domain, rows, threshold):
    cases = []
    for index, row in enumerate(rows, 1):
        image, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
        with np.load(OUT / arm / domain / "scores" / f'{row["id"]}.npz') as z:
            mask = (z["score"] >= threshold).astype(np.uint8) * 255
        restored = repair(image, mask)
        folder = OUT / arm / domain / "outputs" / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(folder / "mask.png")
        Image.fromarray(restored).save(folder / "repair.png")
        case = {k: row[k] for k in ("id", "source_id", "group", "control")}
        case.update(input_mse=mse(image, clean), whole_mse=mse(restored, clean), mask_sha256=exp.sha(folder / "mask.png"), repair_sha256=exp.sha(folder / "repair.png"))
        if not row["control"]:
            truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
            case.update(normal_mse=mse(restored, clean, ~truth & ~ignore), scratch_mse=mse(restored, clean, truth))
        assert np.array_equal(restored[mask == 0], image[mask == 0])
        cases.append(case)
        if index % 200 == 0:
            print(arm, domain, "Telea", index, "/", len(rows), flush=True)
    def mean(items):
        return {key: float(np.mean([r[key] for r in items])) for key in ("input_mse", "whole_mse", "normal_mse", "scratch_mse")}
    damaged = [r for r in cases if not r["control"]]
    return {"cases": cases, "all": mean(damaged), "legacy": mean([r for r in damaged if r["group"] in exp.parent.base.GROUPS]),
            "fragments": mean([r for r in damaged if r["group"] in exp.parent.NEW_GROUPS]),
            "control_mse": float(np.mean([r["whole_mse"] for r in cases if r["control"]]))}


def compare(results):
    rules = exp.check()["rules"]
    a, b = results["scaled512"], results["original512"]
    old, new = a["metrics"], b["metrics"]
    clauses = {"development_eligible": exp.read(OUT / "original512/selection.json")["eligible"],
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
        counts = exp.parent.base.summed([r["curve"][str(result["threshold"])] for r in result["records"] if r["source_id"] == sid and r["group"] in exp.parent.NEW_GROUPS])
        repairs = [r for r in result["repairs"]["cases"] if r["source_id"] == sid and not r["control"]]
        return np.array([exp.parent.base.rates(counts)["recall"], np.mean([r["whole_mse"] for r in repairs]), np.mean([r["normal_mse"] for r in repairs])])
    delta = np.array([values(b, sid) - values(a, sid) for sid in sources])
    rng = np.random.default_rng(exp.SEED)
    draws = delta[rng.integers(0, len(sources), (4000, len(sources)))].mean(1)
    return {"candidate": "original512", "reference": "scaled512", "gate_clauses": clauses, "all_synthetic_gates_passed": all(clauses.values()),
            "source_recall_wins": int((delta[:, 0] > 0).sum()), "source_count": len(sources),
            "columns": ["fragment_source_recall", "whole_Telea_MSE", "normal_Telea_MSE"], "mean_differences": delta.mean(0).tolist(),
            "conditional_source_bootstrap95": np.quantile(draws, [.025, .975], axis=0).T.tolist(),
            "limits": "Conditional on fixed endpoints, selected thresholds and generators; excludes seed and selection uncertainty"}


def confirm():
    import torch
    exp.configure()
    p = exp.check()
    assert not (OUT / "confirmation.json").exists(), "Preserve completed confirmation"
    frozen = exp.read(OUT / "frozen_selections.json")
    opening = {"protocol_sha256": exp.sha(OUT / "protocol.json"), "frozen_selections_sha256": exp.sha(OUT / "frozen_selections.json"),
               "evaluation_script_sha256": exp.sha(__file__), "native_confirmation_images": 702, "scaled_secondary_images": 702,
               "thresholds_chosen_on_native_dev_only": True, "historical_source_split": True}
    if (OUT / "confirmation_opening.json").exists():
        assert opening == exp.read(OUT / "confirmation_opening.json")
    else:
        exp.write(OUT / "confirmation_opening.json", opening)
    domains = {}
    for domain, rows in (("native_confirmation", p["evaluation"]["confirmation"]), ("scaled_confirmation", p["scaled_evaluation"]["confirmation"])):
        results = {}
        for arm in exp.ARMS:
            result_path = OUT / arm / domain / "result.json"
            if result_path.exists():
                results[arm] = exp.read(result_path)
                continue
            selection = frozen[arm]
            assert exp.sha(selection["checkpoint_path"]) == selection["checkpoint_sha256"]
            assert exp.sha(OUT / arm / "selection.json") == selection["selection_sha256"]
            model = load(arm)
            points = tuple(dict.fromkeys([selection["threshold"], selection["precision95_threshold"]]))
            records = exp.parent.evaluate(model, rows, score_dir=OUT / arm / domain / "scores", thresholds=points)
            repairs = repaired(arm, domain, rows, selection["threshold"])
            result = {"threshold": selection["threshold"], "epoch": 20, "checkpoint_sha256": selection["checkpoint_sha256"],
                      "metrics": exp.parent.aggregate(records, selection["threshold"]), "records": records, "repairs": repairs,
                      "precision95": {"eligible_on_development": selection["precision95_eligible"], "threshold": selection["precision95_threshold"],
                                      "metrics": exp.parent.aggregate(records, selection["precision95_threshold"])}}
            exp.write(result_path, result)
            results[arm] = result
            print(domain, arm, "shortP/R", result["metrics"]["fragments"]["rates"]["precision"], result["metrics"]["fragments"]["source_macro_recall"], "wholeMSE", repairs["all"]["whole_mse"], flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        domains[domain] = {"arms": results, "comparison": compare(results), "primary": domain == "native_confirmation"}
    exp.write(OUT / "confirmation.json", {"domains": domains, "product_default_changed": False})
    exp.write(OUT / "status.json", {"status": "confirmed", "confirmation_opened": True, "product_default_changed": False})


def export_config(arm):
    p = exp.check()
    frozen = exp.read(OUT / "frozen_selections.json")[arm]
    config = {"schema": "native512_detector_zoo_research_v1", "arm": "segformer_b0", "crop_arm": arm, "threshold": frozen["threshold"],
              "checkpoint": frozen["checkpoint_path"], "checkpoint_sha256": frozen["checkpoint_sha256"],
              "protocol": str(OUT / "protocol.json"), "protocol_sha256": exp.sha(OUT / "protocol.json"),
              "model_implementation_sha256": p["model_implementation_sha256"], "line_models_sha256": p["line_models_sha256"],
              "resize": False, "tile_size": 512, "stride": 384, "research_only": True, "real_validation": "qualitative only"}
    path = OUT / f"{arm}_research_detector.json"
    exp.write(path, config)
    return path


def panel_board(folder, filename, box, overview=False):
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    cw, ch = box[2] - box[0], box[3] - box[1]
    ratio = min(1., 380 / cw) if overview else 1.
    dw, dh = round(cw * ratio), round(ch * ratio)
    board = Image.new("RGB", (3 * dw, 2 * (dh + 32)), (22, 29, 38))
    draw = ImageDraw.Draw(board)
    for j, suffix in enumerate(("overlay", "repair")):
        parts = [("原始输入", "input.png")] + [(NAMES[a] + (" 检测" if j == 0 else " Telea"), f"{a}_{suffix}.png") for a in exp.ARMS]
        for i, (title, name) in enumerate(parts):
            x, y = i * dw, j * (dh + 32)
            draw.text((x + 4, y + 5), title, fill="white", font=font)
            with Image.open(folder / name) as im:
                im = im.convert("RGB").crop(box)
                if (dw, dh) != im.size:
                    im = im.resize((dw, dh), Image.Resampling.LANCZOS)
                board.paste(im, (x, y + 32))
    board.save(folder / filename)


def real():
    import torch
    exp.configure()
    p = exp.check()
    assert (OUT / "confirmation.json").exists()
    assert not (OUT / "real_review/records.json").exists(), "Preserve completed real review"
    configs = {a: export_config(a) for a in exp.ARMS}
    exp.write(OUT / "real_review/cohort.json", {"rows": p["real_cohort"], "frozen_selections_sha256": exp.sha(OUT / "frozen_selections.json"),
                                               "role": "all7sameoriginalexports; qualitative only; not used in training or selection", "resize": False})
    records = []
    for row in p["real_cohort"]:
        assert exp.sha(row["path"]) == row["sha256"]
        assert row["source_id"] not in {r["source_id"] for r in exp.read(OUT / "sources.json")["rows"]}
        image = exp.rgb(row["path"])
        assert list(image.shape) == row["shape"]
        folder = OUT / "real_review" / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row["path"], folder / "input.png")
        record = {**row, "methods": {}}
        for arm in exp.ARMS:
            result = NativeZooScratchDetector(configs[arm], "cuda").detect_with_details(image)
            restored = repair(image, result.mask)
            assert not result.metadata["uses_annotations"] and not result.metadata["resize"]
            assert np.array_equal(restored[result.mask == 0], image[result.mask == 0])
            for kind, array in (("mask", result.mask), ("overlay", overlay(image, result.mask)), ("repair", restored)):
                Image.fromarray(array).save(folder / f"{arm}_{kind}.png")
            np.savez_compressed(folder / f"{arm}_score.npz", score=result.score)
            record["methods"][arm] = {"coverage": float((result.mask > 0).mean()), "metadata": result.metadata,
                                       "mask_sha256": exp.sha(folder / f"{arm}_mask.png"), "repair_sha256": exp.sha(folder / f"{arm}_repair.png")}
        h, w = image.shape[:2]
        panel_board(folder, "contact.png", (0, 0, w, h), True)
        panel_board(folder, "native_center.png", (w // 2 - 192, h // 2 - 192, w // 2 + 192, h // 2 + 192))
        if row["id"] in ("damaged_obvious_000759", "damaged_obvious_000803"):
            box = (260, 190, 600, 710) if row["id"].endswith("759") else (235, 140, 650, 750)
            panel_board(folder, "native_detail.png", box)
        records.append(record)
        print("Original real export", row["id"], {a: round(v["coverage"], 6) for a, v in record["methods"].items()}, flush=True)
    exp.write(OUT / "real_review/records.json", records)
    _load.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("select", "confirm", "real"))
    args = ap.parse_args()
    {"select": select, "confirm": confirm, "real": real}[args.stage]()
