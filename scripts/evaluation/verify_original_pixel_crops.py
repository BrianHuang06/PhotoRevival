"""Independent source-coordinate, training-ledger, mask and Telea checks."""
from __future__ import annotations
import argparse
from html.parser import HTMLParser
from pathlib import Path
import sys
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageOps
from scripts.evaluation import evaluate_original_pixel_crops as ev

exp, OUT = ev.exp, ev.OUT


def source_data():
    p = exp.check()
    sources = exp.read(OUT / "sources.json")["rows"]
    total_ignore, intersecting = 0, 0
    for index, row in enumerate(sources, 1):
        for pathkey, hashkey in (("clean_path", "clean_sha256"), ("original_path", "original_sha256"), ("scaled_path", "scaled_sha256"), ("metadata_path", "metadata_sha256"), ("ignore_path", "ignore_sha256")):
            assert exp.sha(row[pathkey]) == row[hashkey]
        with Image.open(row["original_path"]) as raw:
            original = np.asarray(ImageOps.exif_transpose(raw).convert("RGB"))
        left, top, right, bottom = row["native_crop_box"]
        assert right - left == bottom - top == 512
        crop = original[top:bottom, left:right]
        assert np.array_equal(crop, exp.rgb(row["clean_path"])) and exp.digest(crop) == row["pixel_sha256"]
        mask = exp.gray(row["ignore_path"]) > 0
        if row["old_ignore_path"]:
            # Independent coordinate walk, rather than calling the mapping helper.
            old = exp.gray(row["old_ignore_path"]) > 0
            box = row["old_crop_box"]
            for y in range(512):
                oy = int((top + y + .5 - box[1]) * 512 // (box[3] - box[1]))
                ox = [int((left + x + .5 - box[0]) * 512 // (box[2] - box[0])) for x in range(512)]
                assert np.array_equal(mask[y], old[oy, ox])
        else:
            assert not mask.any()
        assert int(mask.sum()) == row["ignore_pixels"]
        total_ignore += int(mask.sum())
        intersecting += bool(mask.any())
        if index % 150 == 0:
            print("Verify source-pixel crops", index, "/637", flush=True)
    counts = [sum(r["split"] == split for r in sources) for split in ("train", "development", "confirmation")]
    assert counts == [571, 12, 54]
    for key in ("source_id", "content_group", "original_sha256", "pixel_sha256"):
        sets = [{r[key] for r in sources if r["split"] == split} for split in ("train", "development", "confirmation")]
        assert all(not sets[i] & sets[j] for i in range(3) for j in range(i))
    exact = 0
    for split, rows in p["evaluation"].items():
        for row in rows:
            clean = exp.rgb(row["clean_path"])
            if row["control"]:
                generated = clean, np.zeros((512, 512), bool), np.zeros((512, 512), bool)
            elif row["group"] in exp.parent.NEW_GROUPS:
                generated = exp.parent.data.fragment_pair(clean, row["seed"], row["group"])
            else:
                generated = exp.parent.base.line_pair(clean, row["seed"], row["group"])
            for (kind, asset), array in zip(row["files"].items(), generated):
                assert exp.sha(asset["path"]) == asset["sha256"]
                saved = exp.rgb(asset["path"]) if kind == "input" else exp.gray(asset["path"]) > 0
                assert np.array_equal(array, saved)
            visible = np.max(np.abs(generated[0].astype(np.int16) - clean.astype(np.int16)), axis=2) >= 3
            assert np.array_equal(visible, generated[1])
            exact += 1
    result = {"status": "passed", "source_pixel_crops": len(sources), "source_splits": counts, "all_source_and_metadata_hashes_unchanged": True,
              "all_crops_direct_pixel_equal": True, "native_ignore_sources_intersecting_center": intersecting, "native_ignore_unique_crop_pixels": total_ignore,
              "exact_native_injection_replays": exact, "source_manifest_sha256": exp.sha(OUT / "sources.json")}
    exp.write(OUT / "source_verification.json", result)
    print("Source and injection verification passed", result, flush=True)
    return result


def data():
    import torch
    p = exp.check()
    result = exp.read(OUT / "source_verification.json") if (OUT / "source_verification.json").exists() else source_data()
    assert result["source_manifest_sha256"] == exp.sha(OUT / "sources.json")
    for row in exp.read(OUT / "sources.json")["rows"]:
        for pathkey, hashkey in (("clean_path", "clean_sha256"), ("original_path", "original_sha256"), ("scaled_path", "scaled_sha256"), ("metadata_path", "metadata_sha256"), ("ignore_path", "ignore_sha256")):
            assert exp.sha(row[pathkey]) == row[hashkey]
    for cohort in (p["evaluation"], p["scaled_evaluation"]):
        for rows in cohort.values():
            for row in rows:
                for asset in row["files"].values():
                    assert exp.sha(asset["path"]) == asset["sha256"]
    train = {r["source_id"]: r for r in p["train"]}
    images = {sid: exp.rgb(row["clean_path"]) for sid, row in train.items()}
    masks = {sid: exp.gray(row["ignore_path"]) > 0 for sid, row in train.items()}
    logs = exp.read(OUT / "original512/training_log.json")
    baseline = torch.load(p["reused_endpoint"]["path"], map_location="cpu", weights_only=True)
    scaled = torch.load(OUT / "scaled512/endpoint.pt", map_location="cpu", weights_only=True)
    assert all(torch.equal(v, scaled["state_dict"][k]) for k, v in baseline["state_dict"].items())
    assert len(logs) == len(baseline["logs"]) == 11420
    expected = [j for e in range(1, 21) for _, j in exp.parent.schedule(e, p["train"])]
    controls, valid_total, positives = 0, 0, 0
    for index, (job, log, oldlog) in enumerate(zip(expected, logs, baseline["logs"]), 1):
        assert all(log[k] == oldlog[k] == job[k] for k in job)
        image, truth, ignore = exp.pair(images[job["source_id"]], job, masks[job["source_id"]])
        assert exp.digest(image) == log["image_digest"] and exp.digest(truth) == log["truth_digest"] and exp.digest(ignore) == log["ignore_digest"]
        assert int(truth.sum()) == log["positive_pixels"] and int((~ignore).sum()) == log["valid_pixels"]
        assert not (truth & ignore).any()
        controls += job["control"]
        valid_total += int((~ignore).sum())
        positives += int(truth.sum())
        if index % 2500 == 0:
            print("Verify all native training pairs", index, "/11420", flush=True)
    result.update(native_training_pair_replays=len(logs), common_training_schedule_matches_baseline=True,
                  source_hashes_unchanged_after_training=True,
                  **{
              "scaled_endpoint_state_exactly_equals_original_endpoint": True, "control_updates": controls,
              "repeated_training_valid_pixels": valid_total, "repeated_training_positive_pixels": positives})
    exp.write(OUT / "data_verification.json", result)
    print("Data verification passed", result, flush=True)


def outputs():
    import torch
    exp.configure()
    p = exp.check()
    frozen = exp.read(OUT / "frozen_selections.json")
    opening = exp.read(OUT / "confirmation_opening.json")
    assert opening["protocol_sha256"] == exp.sha(OUT / "protocol.json")
    assert opening["frozen_selections_sha256"] == exp.sha(OUT / "frozen_selections.json")
    assert opening["evaluation_script_sha256"] == exp.sha(ev.__file__)
    confirmation = exp.read(OUT / "confirmation.json")
    count, real_count, parity = 0, 0, {}
    for arm in exp.ARMS:
        selection = frozen[arm]
        assert exp.sha(selection["checkpoint_path"]) == selection["checkpoint_sha256"]
        records = exp.read(OUT / arm / "development/records.json")
        assert exp.parent.select(records) == {k: v for k, v in exp.read(OUT / arm / "selection.json").items() if k != "epoch"}
        assert exp.parent.select(records, .95) == {k: v for k, v in exp.read(OUT / arm / "precision95_selection.json").items() if k != "epoch"}
        assert exp.sha(OUT / arm / "selection.json") == selection["selection_sha256"]
        assert exp.sha(OUT / arm / "precision95_selection.json") == selection["precision95_selection_sha256"]
        # Independently replay all development curves from saved FP32 scores.
        for row, record in zip(p["evaluation"]["development"], records):
            score_path = OUT / arm / "development/scores" / f'{row["id"]}.npz'
            assert exp.sha(score_path) == record["score_sha256"]
            with np.load(score_path) as z:
                score = z["score"]
            if not row["control"]:
                dev_truth = exp.gray(row["files"]["truth"]["path"]) > 0
                dev_ignore = exp.gray(row["files"]["ignore"]["path"]) > 0
            for threshold in exp.parent.THRESHOLDS:
                mask = score >= threshold
                if row["control"]:
                    assert int(mask.sum()) == record["selected"][str(threshold)]
                else:
                    assert exp.parent.base.counts(mask, dev_truth, dev_ignore) == record["curve"][str(threshold)]
        for domain, rows in (("native_confirmation", p["evaluation"]["confirmation"]), ("scaled_confirmation", p["scaled_evaluation"]["confirmation"])):
            result = confirmation["domains"][domain]["arms"][arm]
            assert result["epoch"] == 20 and result["threshold"] == selection["threshold"]
            assert exp.parent.aggregate(result["records"], selection["threshold"]) == result["metrics"]
            for row, record, case in zip(rows, result["records"], result["repairs"]["cases"]):
                assert row["id"] == record["id"] == case["id"]
                path = OUT / arm / domain / "scores" / f'{row["id"]}.npz'
                assert exp.sha(path) == record["score_sha256"]
                with np.load(path) as z:
                    score = z["score"]
                assert score.dtype == np.float32 and np.isfinite(score).all()
                image, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
                folder = OUT / arm / domain / "outputs" / row["id"]
                mask, restored = exp.gray(folder / "mask.png"), exp.rgb(folder / "repair.png")
                assert np.array_equal(mask, (score >= selection["threshold"]).astype(np.uint8) * 255)
                assert np.array_equal(restored, ev.repair(image, mask)) and np.array_equal(restored[mask == 0], image[mask == 0])
                assert exp.sha(folder / "mask.png") == case["mask_sha256"] and exp.sha(folder / "repair.png") == case["repair_sha256"]
                assert ev.mse(image, clean) == case["input_mse"] and ev.mse(restored, clean) == case["whole_mse"]
                for threshold in dict.fromkeys((selection["threshold"], selection["precision95_threshold"])):
                    if row["control"]:
                        assert int((score >= threshold).sum()) == record["selected"][str(threshold)]
                    else:
                        truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
                        assert exp.parent.base.counts(score >= threshold, truth, ignore) == record["curve"][str(threshold)]
                if not row["control"]:
                    assert ev.mse(restored, clean, ~truth & ~ignore) == case["normal_mse"] and ev.mse(restored, clean, truth) == case["scratch_mse"]
                count += 1
                if count % 500 == 0:
                    print("Verify synthetic mask/Telea", count, "/2808", flush=True)
        # Adapter parity on a true512crop; same config used for all original photos.
        row = p["evaluation"]["development"][0]
        image = exp.rgb(row["files"]["input"]["path"])
        config = OUT / f"{arm}_research_detector.json"
        result = ev.NativeZooScratchDetector(config, "cuda").detect_with_details(image)
        with np.load(OUT / arm / "development/scores" / f'{row["id"]}.npz') as z:
            assert np.array_equal(result.score, z["score"])
        cpu_model = exp.previous.load_model(selection["checkpoint_path"], "cpu").requires_grad_(False)
        with torch.inference_mode():
            cpu_score = cpu_model(exp.models.tensor(image, "cpu")).sigmoid()[0, 0].numpy()
        difference = float(np.max(np.abs(cpu_score - result.score)))
        flips = int(((cpu_score >= selection["threshold"]) != (result.score >= selection["threshold"])).sum())
        assert difference < 1e-3
        parity[arm] = {"gpu_adapter_matches_direct_scores_exactly": True, "cpu_gpu_max_score_difference": difference, "cpu_gpu_threshold_pixel_differences": flips}
        del cpu_model
    for domain in confirmation["domains"].values():
        assert ev.compare(domain["arms"]) == domain["comparison"]
    for row in exp.read(OUT / "real_review/records.json"):
        folder = OUT / "real_review" / row["id"]
        assert exp.sha(row["path"]) == row["sha256"] == exp.sha(folder / "input.png")
        image = exp.rgb(row["path"])
        for arm, method in row["methods"].items():
            with np.load(folder / f"{arm}_score.npz") as z:
                score = z["score"]
            mask, restored = exp.gray(folder / f"{arm}_mask.png"), exp.rgb(folder / f"{arm}_repair.png")
            assert score.shape == image.shape[:2] and np.isfinite(score).all() and score.dtype == np.float32
            assert np.array_equal(mask, (score >= frozen[arm]["threshold"]).astype(np.uint8) * 255)
            assert np.array_equal(restored, ev.repair(image, mask)) and np.array_equal(restored[mask == 0], image[mask == 0])
            assert exp.sha(folder / f"{arm}_mask.png") == method["mask_sha256"] and exp.sha(folder / f"{arm}_repair.png") == method["repair_sha256"]
            assert not method["metadata"]["uses_annotations"] and not method["metadata"]["resize"]
            real_count += 1
    result = {"status": "passed", "development_thresholds_recomputed": 2, "synthetic_mask_and_Telea_replays": count,
              "real_original_export_mask_and_Telea_replays": real_count, "adapter_parity": parity, "outside_mask_pixels_unchanged": True,
              "confirmed_gates_and_bootstrap_recomputed": True, "real_accuracy_claimed": False}
    exp.write(OUT / "output_verification.json", result)
    print("Output verification passed", result, flush=True)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(v for k, v in attrs if k in ("src", "href") and v)


def finalize():
    p = exp.check()
    assert exp.read(OUT / "data_verification.json")["status"] == "passed"
    assert exp.read(OUT / "output_verification.json")["status"] == "passed"
    planned = exp.read(OUT / "example_selection.json")
    actual = exp.read(OUT / "examples/manifest.json")
    assert planned["rows"] == [{k: r[k] for k in ("domain", "id", "group", "source_id", "box")} for r in actual]
    assert planned["report_script_sha256"] == exp.sha(ROOT / "scripts/evaluation/report_original_pixel_crops.py")
    if not (OUT / "verification.json").exists():
        exp.write(OUT / "verification.json", {"status": "checking_report_resources"})
    resources, pages = 0, {}
    for path in (OUT / "index.html", OUT / "real_review/index.html"):
        parser = Links()
        parser.feed(path.read_text(encoding="utf-8"))
        for link in parser.links:
            if link.startswith(("#", "https://", "http://", "data:")):
                continue
            target = (path.parent / unquote(urlparse(link).path)).resolve()
            assert target.is_file(), (path, link, target)
            resources += 1
        pages[str(path.relative_to(OUT))] = exp.sha(path)
    result = {"status": "passed", "data_verification_sha256": exp.sha(OUT / "data_verification.json"),
              "output_verification_sha256": exp.sha(OUT / "output_verification.json"), "local_report_resources": resources,
              "report_sha256": pages, "protocol_sha256": exp.sha(OUT / "protocol.json"), "browser_render_tested": False,
              "product_default_changed": False, "verification_script_sha256": exp.sha(__file__)}
    exp.write(OUT / "verification.json", result)
    exp.write(OUT / "status.json", {"status": "completed", "verification": "passed", "product_default_changed": False})
    print("Completed; verification passed", resources, "report resources", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("sources", "data", "outputs", "finalize"))
    args = ap.parse_args()
    {"sources": source_data, "data": data, "outputs": outputs, "finalize": finalize}[args.stage]()
