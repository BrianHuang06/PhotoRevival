"""Independent data replay, frozen-selection, mask and repair checks."""
from __future__ import annotations
import argparse
import gc
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import cv2
import numpy as np
from PIL import Image
from scripts.evaluation import evaluate_segformer_data_ablation as ev

exp, OUT = ev.exp, ev.OUT


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def data_check():
    cv2.setNumThreads(1)
    p = exp.check()
    audit = exp.read(exp.AUDIT / "frozen_audit.json")
    images = {}
    masks = {r["source_id"]: exp.gray(r["ignore_path"]) > 0 for r in audit["decisions"]}
    source_sets, group_sets, hash_sets = [], [], []
    for rows in [p["train"], p["evaluation"]["development"], p["evaluation"]["confirmation"]]:
        source_sets.append({r["source_id"] for r in rows})
        group_sets.append({r["content_group"] for r in rows})
        hash_sets.append({r["clean_sha256"] for r in rows})
    for sets in (source_sets, group_sets, hash_sets):
        assert all(not sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3))
    for row in p["train"]:
        assert exp.sha(row["clean_path"]) == row["clean_sha256"]
        images[row["source_id"]] = exp.rgb(row["clean_path"])
    for row in audit["decisions"]:
        rebuilt = np.zeros((512, 512), np.uint8)
        for x0, y0, x1, y1 in row.get("boxes", []):
            rebuilt[y0:y1, x0:x1] = 255
        for line in row.get("lines", []):
            cv2.polylines(rebuilt, [np.array(line, np.int32)], False, 255, row.get("width", 9))
        assert np.array_equal(rebuilt, exp.gray(row["ignore_path"]))
        assert int((rebuilt > 0).sum()) == row["ignored_pixels"]
        board = exp.rgb(exp.AUDIT / "overlays" / f'{row["audit_id"]}.png')
        assert np.array_equal(board[28:540, :512], images[row["source_id"]])
    train_style_ids = {r["source_id"] for r in audit["templates"] if r["partition"] == "train"}
    challenge_style_ids = {r["source_id"] for r in audit["templates"] if r["partition"] == "challenge"}
    assert not train_style_ids & challenge_style_ids
    assert train_style_ids | challenge_style_ids <= source_sets[0]
    exact = 0
    for split in ("development", "confirmation"):
        for row in p["evaluation"][split]:
            for info in row["files"].values():
                assert exp.sha(info["path"]) == info["sha256"]
            assert exp.sha(row["clean_path"]) == row["clean_sha256"]
            original, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
            if row["control"]:
                assert np.array_equal(original, clean)
                continue
            truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
            difference = np.abs(original.astype(np.int16) - clean.astype(np.int16)).max(2)
            assert np.array_equal(truth, difference >= 3) and not np.any(truth & ignore)
            assert not np.any(difference[~truth & ~ignore])
            exact += 1
    styles = exp.read(OUT / "style_challenge/manifest.json")
    assert exp.sha(OUT / "style_challenge/manifest.json") == p["style_challenge_manifest_sha256"]
    for row in styles:
        clean = exp.rgb(row["clean_path"])
        image, truth, ignore, detail = exp.style_pair(clean, row["seed"], "challenge", row["group"], True)
        for name, arr in (("input", image), ("truth", truth.astype(np.uint8) * 255), ("ignore", ignore.astype(np.uint8) * 255)):
            info = row["files"][name]
            assert exp.sha(info["path"]) == info["sha256"]
            actual = exp.rgb(info["path"]) if name == "input" else exp.gray(info["path"])
            assert np.array_equal(arr, actual)
        assert detail == row["synthesis"]
        assert {x["source_id"] for x in detail["placements"]} <= challenge_style_ids
    ledgers = {arm: [] for arm in exp.NEW_ARMS}
    summary = {arm: {"jobs": 0, "controls": 0, "style_jobs": 0, "extra_ignored_negative_pixels": 0, "positive_overlap_kept": 0} for arm in exp.NEW_ARMS}
    for index, (row, job) in enumerate(exp.scheduled_with_rows(p["train"]), 1):
        clean = images[row["source_id"]]
        a_image, a_truth, a_ignore = exp.pair(clean, job, "original")
        reference = np.rot90(clean, job["rotate"])
        native = np.rot90(masks.get(row["source_id"], np.zeros((512, 512), bool)), job["rotate"])
        if job["flip"]:
            reference, native = np.fliplr(reference), np.fliplr(native)
        for arm in exp.NEW_ARMS:
            image, truth, ignore = exp.pair(clean, job, arm, masks.get(row["source_id"]))
            is_style = arm == "real_appearance" and exp.uses_style(job)
            if not is_style:
                assert np.array_equal(image, a_image) and np.array_equal(truth, a_truth)
                assert np.array_equal(ignore, a_ignore | (native & ~a_truth))
            else:
                expected_image, expected_truth, expected_ignore, details = exp.style_pair(reference.copy(), job["seed"], details=True)
                assert np.array_equal(image, expected_image) and np.array_equal(truth, expected_truth)
                assert np.array_equal(ignore, expected_ignore | (native & ~truth))
                assert {x["source_id"] for x in details["placements"]} <= train_style_ids
            difference = np.abs(image.astype(np.int16) - reference.astype(np.int16)).max(2)
            assert np.array_equal(truth, difference >= 3)
            assert not np.any(truth & ignore) and int((~ignore).sum()) > 0
            assert not np.any(difference[~truth & ~ignore])
            if job["control"]:
                assert np.array_equal(image, reference) and not truth.any()
            info = {**job, "style_job": bool(is_style), "valid_pixels": int((~ignore).sum()), "positive_pixels": int(truth.sum()),
                    "input_digest": digest(image), "truth_digest": digest(truth), "ignore_digest": digest(ignore)}
            ledgers[arm].append(info)
            s = summary[arm]
            s["jobs"] += 1
            s["controls"] += int(job["control"])
            s["style_jobs"] += int(is_style)
            s["extra_ignored_negative_pixels"] += int((native & ~truth).sum())
            s["positive_overlap_kept"] += int((native & truth).sum())
        if index % 571 == 0:
            print("Data replay epoch", index // 571, "/20; both new arms", flush=True)
    for arm, rows in ledgers.items():
        exp.write(OUT / f"{arm}_data_ledger.json", rows)
    verification = {"status": "passed", "protocol_sha256": exp.sha(OUT / "protocol.json"), "script_sha256": exp.sha(__file__),
                    "source_disjoint": [len(x) for x in source_sets], "native_mask_geometry_replays": len(audit["decisions"]),
                    "original_exact_pairs": exact, "style_exact_pairs_replayed": len(styles), "training_replay": summary,
                    "ledgers": {arm: {"path": str(OUT / f"{arm}_data_ledger.json"), "sha256": exp.sha(OUT / f"{arm}_data_ledger.json")} for arm in exp.NEW_ARMS},
                    "input_photos_modified": False, "template_source_overlap": False}
    exp.write(OUT / "data_verification.json", verification)
    print("Data replay checks passed", summary, flush=True)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("src", "href") and value:
                self.refs.append(value)


def check_links():
    count = 0
    for path in (OUT / "index.html", OUT / "training_audit/index.html", OUT / "real_review/index.html"):
        parser = Links()
        parser.feed(path.read_text("utf-8"))
        for ref in parser.refs:
            parsed = urlsplit(ref)
            if parsed.scheme or not parsed.path:
                continue
            target = (path.parent / unquote(parsed.path)).resolve()
            assert target.exists(), (path, ref)
            count += 1
    return count


def final_check():
    import torch
    exp.configure()
    p = exp.check()
    data = exp.read(OUT / "data_verification.json")
    assert data["status"] == "passed" and data["protocol_sha256"] == exp.sha(OUT / "protocol.json")
    assert data["script_sha256"] == exp.sha(__file__)
    frozen = exp.read(OUT / "frozen_selections.json")
    opening = exp.read(OUT / "confirmation_opening.json")
    assert opening["frozen_selections_sha256"] == exp.sha(OUT / "frozen_selections.json")
    assert opening["evaluation_script_sha256"] == exp.sha(ev.__file__)
    results = exp.read(OUT / "confirmation.json")
    log_counts = {}
    for arm in exp.ARMS:
        root = exp.parent.OUT / "segformer_b0" if arm == "original" else OUT / arm
        logs = exp.read(root / "training_log.json")
        expected = list(exp.scheduled_with_rows(p["train"]))
        assert len(logs) == len(expected) == 11420
        for actual, (row, job) in zip(logs, expected):
            assert all(actual[k] == v for k, v in job.items())
        if arm != "original":
            ledger_info = data["ledgers"][arm]
            assert exp.sha(ledger_info["path"]) == ledger_info["sha256"]
            ledger = exp.read(ledger_info["path"])
            for actual, expected in zip(logs, ledger):
                for key in ("valid_pixels", "positive_pixels", "style_job"):
                    assert actual[key] == expected[key], (arm, key)
            assert sum(r["style_job"] for r in logs) == results["arms"][arm]["runtime"]["style_jobs"]
        log_counts[arm] = len(logs)
        history = exp.read(OUT / arm / "learning_curve.json")
        assert len(history) == 20
        chosen = max(history, key=lambda r: tuple(r["rank"]))
        choice = exp.read(OUT / arm / "selection.json")
        assert choice["epoch"] == chosen["epoch"] and choice["threshold"] == chosen["threshold"]
        records_path = exp.parent.OUT / "segformer_b0/development/records.json" if arm == "original" else OUT / arm / "development/records.json"
        expected_choice = exp.parent.select(exp.read(records_path))
        assert {k: choice[k] for k in expected_choice} == expected_choice
        secondary = exp.parent.select(exp.read(records_path), .95)
        assert secondary == exp.read(OUT / arm / "precision95_selection.json")
        assert frozen[arm]["threshold"] == choice["threshold"] and frozen[arm]["precision95_threshold"] == secondary["threshold"]
        assert exp.sha(frozen[arm]["checkpoint_path"]) == frozen[arm]["checkpoint_sha256"]
    repair_replays = 0
    for arm in exp.ARMS:
        method = results["arms"][arm]
        for split, rows, result in (("confirmation", p["evaluation"]["confirmation"], method),
                                    ("style_challenge", exp.read(OUT / "style_challenge/manifest.json"), method["style_challenge"])):
            records = {r["id"]: r for r in result["records"]}
            repairs = {r["id"]: r for r in result["repairs"]["cases"]}
            assert len(records) == len(rows) == len(repairs)
            for row in rows:
                sid = row["id"]
                path = ev.score_dir(arm, split) / f"{sid}.npz"
                with np.load(path) as z:
                    score = z["score"]
                assert score.shape == (512, 512) and score.dtype == np.float32 and np.isfinite(score).all()
                record = records[sid]
                assert exp.sha(path) == record["score_sha256"]
                if row["control"]:
                    for key, value in record["selected"].items():
                        assert int((score >= float(key)).sum()) == value
                else:
                    truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
                    for key, values in record["curve"].items():
                        assert exp.parent.base.counts(score >= float(key), truth, ignore) == values
                output = ev.output_dir(arm, split) / sid
                actual_mask, restored = exp.gray(output / "mask.png"), exp.rgb(output / "repair.png")
                assert np.array_equal(actual_mask, (score >= result["threshold"]).astype(np.uint8) * 255)
                image, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
                assert np.array_equal(restored, ev.repair(image, actual_mask))
                assert np.array_equal(restored[actual_mask == 0], image[actual_mask == 0])
                actual = repairs[sid]
                assert exp.sha(output / "mask.png") == actual["mask_sha256"] and exp.sha(output / "repair.png") == actual["repair_sha256"]
                assert abs(ev.mse(restored, clean) - actual["whole_mse"]) < 1e-10
                if not row["control"]:
                    assert abs(ev.mse(restored, clean, truth) - actual["scratch_mse"]) < 1e-10
                    assert abs(ev.mse(restored, clean, ~truth & ~ignore) - actual["normal_mse"]) < 1e-10
                repair_replays += 1
            if split == "confirmation":
                assert exp.parent.aggregate(list(records.values()), result["threshold"]) == result["metrics"]
            else:
                assert ev.aggregate_style(list(records.values()), result["threshold"]) == result["metrics"]
            print("Mask/Telea replay", arm, split, len(rows), flush=True)
    comparisons = [ev.compare(results["arms"], a, b) for a, b in p["rules"]["comparisons"]]
    assert comparisons == results["comparisons"]
    cpu_gpu = []
    sample = next(r for r in p["evaluation"]["confirmation"] if r["group"] == "faint_dark")
    for arm in exp.ARMS:
        model = ev.load(arm, "cpu")
        image = exp.rgb(sample["files"]["input"]["path"])
        with torch.inference_mode():
            cpu = model(exp.models.tensor(image, "cpu")).sigmoid()[0, 0].numpy()
            model.cuda()
            gpu = model(exp.models.tensor(image, "cuda")).sigmoid()[0, 0].cpu().numpy()
        error = float(np.max(np.abs(cpu - gpu)))
        assert error < 3e-4
        threshold = frozen[arm]["threshold"]
        detail = ev.NativeZooScratchDetector(OUT / f"{arm}_research_detector.json", "cuda").detect_with_details(image)
        assert float(np.abs(detail.score - gpu).max()) == 0
        assert np.array_equal(detail.mask, (gpu >= threshold).astype(np.uint8) * 255)
        cpu_gpu.append({"arm": arm, "maximum_score_difference": error,
                        "threshold_pixel_disagreements": int(np.count_nonzero((cpu >= threshold) != (gpu >= threshold))),
                        "adapter_gpu_maximum_difference": 0.})
        del model
        ev._load.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
    real_replays = 0
    for row in exp.read(OUT / "real_review/records.json"):
        folder = OUT / "real_review" / row["id"]
        image = exp.rgb(folder / "input.png")
        assert exp.sha(row["path"]) == row["sha256"]
        assert np.array_equal(image, exp.rgb(row["path"]))
        for arm, item in row["methods"].items():
            mask, restored = exp.gray(folder / f"{arm}_mask.png"), exp.rgb(folder / f"{arm}_repair.png")
            with np.load(folder / f"{arm}_score.npz") as z:
                score = z["score"]
            assert mask.shape == image.shape[:2] == score.shape and np.isfinite(score).all()
            assert np.array_equal(mask, (score >= frozen[arm]["threshold"]).astype(np.uint8) * 255)
            assert np.array_equal(restored, ev.repair(image, mask))
            assert np.array_equal(restored[mask == 0], image[mask == 0])
            assert exp.sha(folder / f"{arm}_mask.png") == item["mask_sha256"]
            assert exp.sha(folder / f"{arm}_repair.png") == item["repair_sha256"]
            assert item["metadata"]["uses_annotations"] is False and item["metadata"]["resize"] is False
            real_replays += 1
    for length in (1, 128, 511, 512, 513, 767, 1024, 1500):
        coverage = np.zeros(max(length, 512), bool)
        for start in ev.NativeZooScratchDetector.positions(max(length, 512)):
            coverage[start:start + 512] = True
        assert coverage.all()
    observations = exp.read(OUT / "real_review/observations.json")
    assert observations["used_for_training_or_selection"] is False and observations["all7boards_inspected"] is True
    result = {"status": "passed", "protocol_sha256": exp.sha(OUT / "protocol.json"), "data_verification_sha256": exp.sha(OUT / "data_verification.json"),
              "training_jobs_matched": log_counts, "mask_and_Telea_replays": repair_replays, "real_mask_and_Telea_replays": real_replays,
              "cpu_gpu_and_adapter": cpu_gpu, "tile_coverage_checked": True, "product_default_changed": False,
              "source_photos_unchanged": True, "real_accuracy_claimed": False, "verification_script_sha256": exp.sha(__file__)}
    exp.write(OUT / "verification.json", result)
    from scripts.evaluation.report_segformer_data_ablation import report
    report()
    result["local_report_resource_references"] = check_links()
    result["report_sha256"] = {name: exp.sha(OUT / name) for name in ("index.html", "training_audit/index.html", "real_review/index.html")}
    exp.write(OUT / "verification.json", result)
    exp.write(OUT / "status.json", {"status": "completed", "verification": "passed", "product_default_changed": False})
    print("Final verification passed", result, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("data", "final"))
    args = ap.parse_args()
    data_check() if args.stage == "data" else final_check()
