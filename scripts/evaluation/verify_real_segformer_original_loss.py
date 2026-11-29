"""Source separation, matched ledgers, fixed selection, mask and Telea replay."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image
from scripts.evaluation import evaluate_real_segformer_original_loss as ev

exp, OUT = ev.exp, ev.OUT


def data():
    import torch
    p = exp.check()
    label_counts = []
    for rows in p["evaluation"].values():
        for row in rows:
            assert exp.sha(row["image"]) == row["image_sha256"] and exp.sha(row["source_path"]) == row["source_sha256"]
            assert exp.sha(row["label"]) == row["label_sha256"] and exp.sha(row["old_label"]) == row["old_label_sha256"]
            x, y, w, h = row["roi"]
            assert np.array_equal(exp.rgb(row["image"]), exp.rgb(row["source_path"])[y:y + h, x:x + w])
            old, label = exp.gray(row["old_label"]), exp.gray(row["label"])
            for yy in range(512):
                positive_x = np.array([any(l <= xx < r and t <= yy < b for l, t, r, b in row["definition"]["positive"]) for xx in range(512)])
                normal_x = np.array([any(l <= xx < r and t <= yy < b for l, t, r, b in row["definition"]["normal"]) for xx in range(512)])
                assert np.array_equal(label[yy] == 1, (old[yy] == 1) & positive_x)
                assert np.array_equal(label[yy] == 0, (old[yy] == 0) & normal_x)
            assert int((label == 1).sum()) == row["positive_pixels"] and int((label == 0).sum()) == row["normal_pixels"]
            label_counts.append({"id": row["id"], "positive": row["positive_pixels"], "normal": row["normal_pixels"]})
    cohorts = [p["real_train"], *p["evaluation"].values()]
    for key in ("source_id", "content_group", "source_sha256"):
        sets = [{r[key] for r in rows} for rows in cohorts]
        assert all(not sets[i] & sets[j] for i in range(3) for j in range(i))
    synthetic_sources = {r["source_id"] for r in p["train"]} | {r["source_id"] for r in p["synthetic_confirmation"]} | {r["source_id"] for r in exp.base.check()["evaluation"]["development"]}
    assert not synthetic_sources & {r["source_id"] for rows in cohorts for r in rows}
    initial = torch.load(p["initialization"]["path"], map_location="cpu", weights_only=True)["state_dict"]
    synthetics, ignores, reals = {}, {}, {}
    for row in p["train"]:
        assert exp.sha(row["clean_path"]) == row["clean_sha256"] and exp.sha(row["ignore_path"]) == row["ignore_sha256"]
        synthetics[row["source_id"]], ignores[row["source_id"]] = exp.rgb(row["clean_path"]), exp.gray(row["ignore_path"]) > 0
    for row in p["real_train"]:
        assert exp.sha(row["image"]) == row["image_sha256"] and exp.sha(row["label"]) == row["label_sha256"]
        reals[row["id"]] = exp.rgb(row["image"]), exp.gray(row["label"])
    schedule = [(r, j) for epoch in range(1, 5) for r, j in exp.schedule(epoch, p["train"])]
    ledgers = {}
    for arm in ("synthetic", "mixed_real"):
        logs = exp.read(OUT / arm / "training_log.json")
        assert len(logs) == len(schedule) == 2284
        previous_logs = exp.read(exp.pilot.OUT / "mixed_trial" / arm / "training_log.json")
        assert all(all(a[k] == b[k] for k in ("source_id", "epoch", "trial_epoch", "rotate", "flip", "seed", "control", "group", "real_id", "image_digest", "label_digest")) for a, b in zip(logs, previous_logs))
        counts = {sid: 0 for sid in ("R04", "R09", "R16", "R19")}
        for index, ((row, job), log) in enumerate(zip(schedule, logs), 1):
            assert all(log[k] == job[k] for k in job)
            image, label, real = exp.pair(row, job, arm, synthetics, ignores, reals)
            assert real == log["real_id"] and exp.base.digest(image) == log["image_digest"] and exp.base.digest(label) == log["label_digest"]
            assert int((label == 1).sum()) == log["positive_pixels"] and int((label == 0).sum()) == log["normal_pixels"] and int((label == 255).sum()) == log["ignored_pixels"]
            if real:
                counts[real] += 1
                assert bool(job["control"]) == (real == "R19")
            if index % 800 == 0:
                print("Verify training data", arm, index, "/2284", flush=True)
        runtime = exp.read(OUT / arm / "runtime.json")
        assert runtime["updates"] == 2284 and runtime["skipped_updates"] == 0 and exp.sha(OUT / arm / "endpoint.pt") == runtime["checkpoint_sha256"]
        state = torch.load(OUT / arm / "endpoint.pt", map_location="cpu", weights_only=True)
        assert state["protocol_sha256"] == exp.sha(OUT / "protocol.json")
        assert any(not torch.equal(v, state["state_dict"][k]) for k, v in initial.items() if k.startswith("encoder."))
        assert sum(r["control"] for r in logs) == p["training"]["control_updates_each"] == 571
        assert counts == (p["training"]["replacement_counts"] if arm == "mixed_real" else dict.fromkeys(counts, 0))
        ledgers[arm] = {"updates": len(logs), "real_replacements": counts, "control_roles_preserved": True, "encoder_updated": True}
    result = {"status": "passed", "reviewed_evaluation_labels": label_counts, "real_sources_disjoint_4_6_6": True,
              "all_native_crops_and_old_label_subsets_exact": True, "training_pair_replays": ledgers, "prior_files_unchanged": True,
              "protocol_sha256": exp.sha(OUT / "protocol.json"), "verifier_sha256": exp.sha(__file__)}
    exp.write(OUT / "data_verification.json", result)
    print("Mixed-real data verification passed", flush=True)


def outputs():
    import torch
    exp.configure()
    p, frozen = exp.check(), exp.read(OUT / "frozen_selections.json")
    opening = exp.read(OUT / "confirmation_opening.json")
    assert opening["protocol_sha256"] == exp.sha(OUT / "protocol.json") and opening["frozen_selections_sha256"] == exp.sha(OUT / "frozen_selections.json") and opening["evaluator_sha256"] == exp.sha(ev.__file__)
    result = exp.read(OUT / "confirmation.json")
    real_replays, synthetic_replays, cpu_checks = 0, 0, []
    for arm in exp.ARMS:
        f = frozen[arm]
        assert exp.sha(f["checkpoint"]) == f["checkpoint_sha256"] and exp.sha(OUT / arm / "selection.json") == f["selection_sha256"]
        calibration = exp.read(OUT / arm / "calibration/records.json")
        assert exp.select(calibration) == exp.read(OUT / arm / "selection.json")
        for split, rows, records, score_dir in (("calibration", p["evaluation"]["calibration"], calibration, OUT / arm / "calibration/scores"),
                                                ("confirmation", p["evaluation"]["confirmation"], result["arms"][arm]["real"]["records"], OUT / arm / "real_confirmation/scores")):
            for row, record in zip(rows, records):
                path = score_dir / f'{row["id"]}.npz'
                assert exp.sha(path) == record["score_sha256"] and row["id"] == record["id"]
                with np.load(path) as z:
                    score = z["score"]
                label = exp.gray(row["label"])
                assert score.dtype == np.float32 and np.isfinite(score).all()
                for t, metric in record["thresholds"].items():
                    selected = score >= float(t)
                    tp = int((selected & (label == 1)).sum())
                    fp = int((selected & (label == 0)).sum())
                    assert tp == metric["tp"] and fp == metric["fp_on_marked_normal"] and int((~selected & (label == 1)).sum()) == metric["fn"]
                    assert fp / int((label == 0).sum()) == metric["normal_fpr"] and float(selected.mean()) == metric["whole_crop_coverage"]
                    if row["positive_pixels"]:
                        assert metric["core_recall"] == tp / row["positive_pixels"]
                if split == "confirmation":
                    folder = OUT / arm / "real_confirmation/outputs" / row["id"]
                    image, mask, restored = exp.rgb(row["image"]), exp.gray(folder / "mask.png"), exp.rgb(folder / "repair.png")
                    assert np.array_equal(mask, (score >= f["threshold"]).astype(np.uint8) * 255)
                    assert np.array_equal(restored, ev.repair(image, mask)) and np.array_equal(restored[mask == 0], image[mask == 0])
                    real_replays += 1
        real = result["arms"][arm]["real"]
        assert exp.aggregate(real["records"], f["threshold"]) == real["metrics"] and exp.aggregate(real["records"], .5) == real["fixed05"]
        synthetic = result["arms"][arm]["synthetic"]
        assert exp.base.parent.aggregate(synthetic["records"], f["threshold"]) == synthetic["metrics"]
        for row, record, case in zip(p["synthetic_confirmation"], synthetic["records"], synthetic["repairs"]["cases"]):
            assert row["id"] == record["id"] == case["id"]
            path = ev.score_path(arm, row["id"])
            assert exp.sha(path) == record["score_sha256"]
            with np.load(path) as z:
                score = z["score"]
            folder = OUT / arm / "synthetic/outputs" / row["id"]
            image, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
            mask, restored = exp.gray(folder / "mask.png"), exp.rgb(folder / "repair.png")
            assert np.array_equal(mask, (score >= f["threshold"]).astype(np.uint8) * 255)
            assert np.array_equal(restored, ev.repair(image, mask)) and np.array_equal(restored[mask == 0], image[mask == 0])
            assert exp.sha(folder / "mask.png") == case["mask_sha256"] and exp.sha(folder / "repair.png") == case["repair_sha256"]
            assert ev.mse(restored, clean) == case["whole_mse"] and ev.mse(image, clean) == case["input_mse"]
            if not row["control"]:
                truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
                assert ev.mse(restored, clean, ~truth & ~ignore) == case["normal_mse"] and ev.mse(restored, clean, truth) == case["scratch_mse"]
                for t, counts in record["curve"].items():
                    assert exp.base.parent.base.counts(score >= float(t), truth, ignore) == counts
            else:
                assert all(int((score >= float(t)).sum()) == n for t, n in record["selected"].items())
            synthetic_replays += 1
            if synthetic_replays % 500 == 0:
                print("Verify synthetic mask/Telea", synthetic_replays, "/2106", flush=True)
        row = p["evaluation"]["confirmation"][0]
        model = exp.base.previous.load_model(f["checkpoint"], "cpu").requires_grad_(False)
        with torch.inference_mode():
            score_cpu = model(exp.models.tensor(exp.rgb(row["image"]), "cpu")).sigmoid()[0, 0].numpy()
        with np.load(OUT / arm / "real_confirmation/scores" / f'{row["id"]}.npz') as z:
            score_gpu = z["score"]
        diff = float(np.max(np.abs(score_cpu - score_gpu)))
        assert diff < 1e-3
        cpu_checks.append({"arm": arm, "max_score_difference": diff, "threshold_pixel_differences": int(((score_cpu >= f["threshold"]) != (score_gpu >= f["threshold"])).sum())})
        del model
    assert ev.gate(result["arms"]) == result["comparison"]
    original_parity, real7_replays = 0, 0
    for row in exp.read(OUT / "real7/records.json"):
        image, folder = exp.rgb(row["path"]), OUT / "real7" / row["id"]
        assert exp.sha(row["path"]) == row["sha256"] == exp.sha(folder / "input.png")
        for arm, method in row["methods"].items():
            with np.load(folder / f"{arm}_score.npz") as z:
                score = z["score"]
            mask, restored = exp.gray(folder / f"{arm}_mask.png"), exp.rgb(folder / f"{arm}_repair.png")
            assert np.array_equal(mask, (score >= frozen[arm]["threshold"]).astype(np.uint8) * 255)
            assert np.array_equal(restored, ev.repair(image, mask)) and np.array_equal(restored[mask == 0], image[mask == 0])
            assert exp.sha(folder / f"{arm}_mask.png") == method["mask_sha256"] and exp.sha(folder / f"{arm}_repair.png") == method["repair_sha256"]
            assert method["metadata"]["uses_annotations"] is False and method["metadata"]["resize"] is False
            if arm == "frozen":
                with np.load(exp.base.OUT / "real_review" / row["id"] / "original512_score.npz") as z:
                    assert np.array_equal(score, z["score"])
                original_parity += 1
            real7_replays += 1
    exp.write(OUT / "output_verification.json", {"status": "passed", "real_confirmation_mask_Telea_replays": real_replays, "synthetic_mask_Telea_replays": synthetic_replays,
                                               "real7_mask_Telea_replays": real7_replays, "original_frozen_raw_score_parity": original_parity, "cpu_gpu_checks": cpu_checks,
                                               "thresholds_and_gates_recomputed": True, "all_outside_mask_pixels_unchanged": True, "verifier_sha256": exp.sha(__file__)})
    print("Mixed-real output verification passed", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("data", "outputs"))
    args = ap.parse_args()
    {"data": data, "outputs": outputs}[args.stage]()
