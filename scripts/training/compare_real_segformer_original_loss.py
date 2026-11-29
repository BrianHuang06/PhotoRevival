"""Follow-up retaining original pos3BCE+Dice; all data and schedules matched.

The preceding balanced-BCE run is preserved because its synthetic-only control
regressed. This follow-up changes only the common loss in both updated arms.
"""
from __future__ import annotations
import argparse
import gc
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image
from scripts.diagnostics import segformer_real_smallfit as pilot
from scripts.evaluation import evaluate_original_pixel_crops as old_ev

base, OUT = pilot.parent, pilot.OUT / "matched_original_loss"
ARMS = ("frozen", "synthetic", "mixed_real")
SEED, EPOCHS = 2026102405, 4
read, write, sha, rgb, gray = pilot.read, pilot.write, pilot.sha, pilot.rgb, pilot.gray
models, configure = pilot.models, pilot.configure
EVAL_REVIEW = {
    "R05": {"positive": [[337, 165, 422, 290]], "normal": [[0, 0, 512, 512]], "note": "接受肩部3条明确亮痕核心；孤立胸前亮点未知。鼻部、白领和袖口沿用已核查正常区。"},
    "R10": {"positive": [[20, 70, 80, 105], [110, 305, 163, 352]], "normal": [[0, 0, 512, 512]], "note": "只接受左背景与左下裙摆两处孤立亮痕核心。上臂、衣物交界和颗粒密集片段保持未知。"},
    "R17": {"positive": [], "normal": [[0, 0, 512, 512]], "note": "白短线也可能为干草/枝条，正标签全部降为未知；仅保留原先已核查的植被正常区域。"},
    "R18": {"positive": [], "normal": [[230, 230, 280, 280], [320, 370, 360, 420]], "note": "片状表面损伤未知，只接受两小块无明确线状痕迹的原正常区域。"},
    "R23": {"positive": [], "normal": [[270, 40, 333, 490]], "note": "上下文可追踪的场景绳索和邻近岩石为正常；其他原大面积弱正常区本轮不评分。"},
    "R29": {"positive": [], "normal": [[140, 120, 245, 205], [272, 25, 345, 105], [240, 230, 440, 440]], "note": "只保留明确拱形建筑边缘、雕刻及树枝结构，其他旧正常像素改为未知。"},
    "R07": {"positive": [[10, 270, 56, 294]], "normal": [[0, 0, 512, 512]], "note": "只保留左衣料中孤立短亮痕；长弧线与衣料走势难分，本轮降为未知。衬衣已核查部分保留正常。"},
    "R12": {"positive": [[380, 100, 512, 245]], "normal": [[0, 0, 512, 512]], "note": "只接受右背景上明显暗线核心；衣物上较短亮线未知。头发、面部及衬衣的原正常区保留。"},
    "R14": {"positive": [[78, 380, 480, 506]], "normal": [[0, 0, 512, 512]], "note": "接受下方跨过衣物的明确亮痕核心；接近裁块边缘和其他孤立碎片未知。白衬衣和下颌的原正常区保留。"},
    "R24": {"positive": [], "normal": [[0, 0, 512, 512]], "note": "原已核查栏杆、柱子装饰和几何边缘保留为正常；其他区域未知。"},
    "R26": {"positive": [], "normal": [[145, 25, 190, 450], [260, 40, 298, 440], [310, 285, 468, 351], [15, 322, 122, 396]], "note": "只接受连接关系明确的飞机撑杆/线缆和局部机体，缩小原大面积正常区。"},
    "R30": {"positive": [], "normal": [[0, 0, 512, 512]], "note": "原已核查金属门框和窗边结构保留为正常，轮子和白板上的可疑细痕仍未知。"},
}


def seed_for(key):
    import hashlib
    return int.from_bytes(hashlib.sha256(f"{SEED}:{key}".encode()).digest()[:8], "little")


def schedule(epoch, sources):
    for row, job in base.parent.schedule(epoch + 20, sources):
        yield row, job | {"trial_epoch": epoch}


def real_id(job):
    if seed_for(f'replace:{job["epoch"]}:{job["source_id"]}') % 4:
        return None
    return "R19" if job["control"] else ("R04", "R09", "R16")[seed_for(f'real:{job["epoch"]}:{job["source_id"]}') % 3]


def pair(row, job, arm, synthetics, ignores, reals):
    sid = real_id(job) if arm == "mixed_real" else None
    if sid:
        image, label = reals[sid]
        image, label = np.rot90(image, job["rotate"]), np.rot90(label, job["rotate"])
        if job["flip"]:
            image, label = np.fliplr(image), np.fliplr(label)
        return image.copy(), label.copy(), sid
    image, truth, ignore = base.pair(synthetics[row["source_id"]], job, ignores[row["source_id"]])
    label = truth.astype(np.uint8)
    label[ignore] = 255
    return image, label, None


def prepare():
    assert read(pilot.OUT / "pilot/decision.json")["passed"] and read(pilot.OUT / "pilot/verification.json")["status"] == "passed"
    assert not (OUT / "protocol.json").exists()
    p, pp = base.check(), pilot.check()
    old = read(pilot.OLD)
    full = {r["sample_id"]: r for r in read(ROOT / "data/work/real_scratch_assistant_v1_20261022/dataset.json")["items"]}
    evaluation = {"calibration": [], "confirmation": []}
    for old_row in old["items"]:
        if old_row["id"] not in EVAL_REVIEW:
            continue
        sid = old_row["id"]
        definition = EVAL_REVIEW[sid]
        label = gray(ROOT / old_row["label"])
        revised = np.full_like(label, 255)
        revised[(label == 0) & pilot.box_mask(definition["normal"])] = 0
        revised[(label == 1) & pilot.box_mask(definition["positive"])] = 1
        folder = OUT / "labels"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{sid}.png"
        Image.fromarray(revised).save(path)
        split = "calibration" if old_row["partition"] == "calibration" else "confirmation"
        source = full[sid]
        row = {"id": sid, "source_id": old_row["source_id"], "content_group": source["content_group"], "split": split, "roi": old_row["roi"],
               "image": str(ROOT / old_row["image"]), "image_sha256": old_row["image_sha256"], "label": str(path), "label_sha256": sha(path),
               "old_label": str(ROOT / old_row["label"]), "old_label_sha256": old_row["label_sha256"],
               "source_path": str(ROOT / source["image_path"]), "source_sha256": source["export_sha256"],
               "positive_pixels": int((revised == 1).sum()), "normal_pixels": int((revised == 0).sum()), "definition": definition}
        assert row["normal_pixels"] > 0
        evaluation[split].append(row)
        pilot.render_review(row)
    assert [len(rows) for rows in evaluation.values()] == [6, 6]
    cohorts = [pp["items"], *evaluation.values()]
    for key in ("source_id", "content_group", "source_sha256"):
        sets = [{r[key] for r in rows} for rows in cohorts]
        assert all(not sets[i] & sets[j] for i in range(3) for j in range(i))
    jobs = [job for e in range(1, EPOCHS + 1) for _, job in schedule(e, p["train"])]
    assert len(jobs) == 2284
    counts = {sid: sum(real_id(j) == sid for j in jobs) for sid in ("R04", "R09", "R16", "R19")}
    write(OUT / "evaluation_review.json", {"items": [r for rows in evaluation.values() for r in rows],
                                           "all12original_and_old_label_overlays_inspected_before_new_model_scoring": True,
                                           "revision": "Only source-image-based conservative label subsets; R17ambiguouswhiteobject is unknown. No current detector response used.",
                                           "independent_ground_truth": False})
    earlier = read(pilot.OUT / "mixed_trial/protocol.json")
    assert earlier["initialization"] == pp["initialization"]
    for split, rows in evaluation.items():
        for row, old_row in zip(rows, earlier["evaluation"][split]):
            assert row["id"] == old_row["id"] and np.array_equal(gray(row["label"]), gray(old_row["label"]))
    protocol = {"schema": "matched_segformer_sparse_real_original_loss_v1", "date": "2026-10-24", "arms": list(ARMS), "seed": SEED, "epochs": EPOCHS,
                "followup": {"earlier_protocol_sha256": sha(pilot.OUT / "mixed_trial/protocol.json"),
                             "trigger": "Synthetic-only control of preceding balancedBCEtrial severely overselected normal content; retain original loss to distinguish common-loss effects from real-data effects",
                             "only_change_from_earlier_training": "common pos3BCE+0.5Dice instead of class-balancedBCE; same initialization, source jobs, replacement choices, learning rates, updates and labels",
                             "confirmation_sources_already_seen_in_earlier_trial": True},
                "script_sha256": sha(__file__), "pilot_protocol_sha256": sha(pilot.OUT / "protocol.json"), "pilot_script_sha256": sha(pilot.__file__),
                "initialization": pp["initialization"], "model_implementation_sha256": pp["model_implementation_sha256"], "line_models_sha256": pp["line_models_sha256"],
                "train": p["train"], "real_train": pp["items"], "evaluation": evaluation, "synthetic_confirmation": p["evaluation"]["confirmation"], "real7": p["real_cohort"],
                "training": {"updates_each_updated_arm": 2284, "source_epochs": [21, 22, 23, 24], "control_updates_each": sum(j["control"] for j in jobs),
                             "loss": "original BCE(pos3)+0.5Dice over valid pixels for positivejobs, BCE(pos3)only for controls, samefunction as native20baseline; no loss on255", "optimizer": "AdamW encoder1e-5 head1e-4 wd1e-4, fourepochcosine1->0.1",
                             "mixture": "hash selects approximately25%of bothpositiveandcontrol slots. Positive slots replaced by3reviewedrealpositivecrops; control slots replaced byR19. Preserve total updates and control roles; reuse same rotation/reflection",
                             "replacement_counts": counts, "input": "native512RGB; noresize; inheritedsyntheticgeneratorandnativeignore",
                             "normalization_precision": "frozenBN, allotherparametersupdated; AMPforward/FP32loss; GradScaler256clip1; strictFP32evaluation, TF32off",
                             "checkpoint": "fixed4epochendpoint; no checkpoint selection; bothnewarms restart from original20epochendpoint, never pilotweights"},
                "selection": {"thresholds": list(base.parent.THRESHOLDS), "normal_fpr_max_each_calibration_source": .005, "whole_crop_selection_max_each": .10,
                              "objective": "maximize mean marked-core recall over calibration positive sources, then lower worstnormalFPR then higherT", "fallback": "minimum worstnormalFPR then higher recall; diagnostic only",
                              "calibration_positive_source_count": sum(r["positive_pixels"] > 0 for r in evaluation["calibration"])},
                "gates": {"candidate": "mixed_real", "reference": "synthetic", "core_source_recall_gain": .05, "normal_fpr_max_each_confirmation_source": .005,
                          "whole_crop_selection_max_each": .10, "synthetic_fragment_recall_drop_max": .02, "synthetic_normal_mse_no_increase": True},
                "limitations": ["4realtraining sources and275positivecorepixels only; labels are re-reviewed assistant judgments, not independent human gold", "Only2positive calibration sources and3positive confirmation sources; threshold and generalization estimates unstable",
                                "Sparse core/normal metrics do not establish full-image precision/recall or complete scratch boundaries", "All these real sources historically reviewed; no blindtestclaim. No source overlap among current real train/calibration/confirmation or syntheticsourcepools",
                                "Single seed and fixed4epochs; no convergence claim", "Cchanges source/content/domain and exposure distribution; BvsCestimates thisspecificreal-dataaddition, not universal superiority",
                                "Real7originalexports remain qualitative, no clean reference. No manuallydefinedmask enters inference or Telea"], "product_default_changed": False}
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="utf-8")
    write(OUT / "status.json", {"status": "prepared", "confirmation_opened": False})
    print("Frozen3arms:2284updates eachB/C;real replacements", counts, "real calibration/confirmation6/6", flush=True)


def check():
    p = read(OUT / "protocol.json")
    assert sha(__file__) == p["script_sha256"] and sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    assert sha(p["initialization"]["path"]) == p["initialization"]["sha256"] and sha(pilot.__file__) == p["pilot_script_sha256"]
    pilot.check()
    return p


def load(arm):
    p = check()
    return base.previous.load_model(p["initialization"]["path"] if arm == "frozen" else OUT / arm / "endpoint.pt")


def evaluate_real(model, rows, folder, thresholds):
    import torch
    model.eval()
    records = []
    for row in rows:
        with torch.inference_mode():
            score = model(models.tensor(rgb(row["image"]), "cuda")).sigmoid()[0, 0].cpu().numpy()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'{row["id"]}.npz'
        np.savez_compressed(path, score=score)
        records.append({"id": row["id"], "source_id": row["source_id"], "score_sha256": sha(path),
                        "thresholds": {str(t): pilot.metrics(score, gray(row["label"]), t) for t in thresholds}})
    return records


def aggregate(records, threshold):
    values = [r["thresholds"][str(threshold)] for r in records]
    positives = [r for r in values if r["positive_pixels"]]
    return {"core_source_macro_recall": float(np.mean([r["core_recall"] for r in positives])),
            "core_pixel_recall": sum(r["tp"] for r in positives) / sum(r["positive_pixels"] for r in positives),
            "marked_normal_fpr": sum(r["fp_on_marked_normal"] for r in values) / sum(r["normal_pixels"] for r in values),
            "worst_source_normal_fpr": max(r["normal_fpr"] for r in values), "max_crop_coverage": max(r["whole_crop_coverage"] for r in values),
            "positive_sources": len(positives), "positive_pixels": sum(r["positive_pixels"] for r in positives), "normal_pixels": sum(r["normal_pixels"] for r in values)}


def select(records):
    p = check()["selection"]
    curve = [{"threshold": t, **aggregate(records, t)} for t in p["thresholds"]]
    eligible = [r for r in curve if r["worst_source_normal_fpr"] <= p["normal_fpr_max_each_calibration_source"] and r["max_crop_coverage"] <= p["whole_crop_selection_max_each"]]
    winner = max(eligible, key=lambda r: (r["core_source_macro_recall"], -r["worst_source_normal_fpr"], r["threshold"])) if eligible else min(curve, key=lambda r: (r["worst_source_normal_fpr"], -r["core_source_macro_recall"], -r["threshold"]))
    return {"eligible": bool(eligible), "threshold": winner["threshold"], "metrics": winner, "curve": curve}


def train():
    import torch
    configure()
    p = check()
    synthetics = {r["source_id"]: rgb(r["clean_path"]) for r in p["train"]}
    ignores = {r["source_id"]: gray(r["ignore_path"]) > 0 for r in p["train"]}
    reals = {r["id"]: (rgb(r["image"]), gray(r["label"])) for r in p["real_train"]}
    for arm in ("synthetic", "mixed_real"):
        folder = OUT / arm
        folder.mkdir(exist_ok=True)
        if (folder / "runtime.json").exists():
            continue
        assert not (folder / "training_log.json").exists(), "Audit incomplete run before recovery"
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        model = models.training_mode(load("frozen"))
        optimizer = torch.optim.AdamW([{"params": [v for n, v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad], "lr": 1e-5},
                                      {"params": [v for n, v in model.named_parameters() if not n.startswith("encoder.") and v.requires_grad], "lr": 1e-4}], weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", init_scale=256.)
        norm_digest = base.parent.base.frozen_digest(model)
        logs, started = [], time.perf_counter()
        for epoch in range(1, EPOCHS + 1):
            factor = .1 + .9 * (1 + math.cos(math.pi * (epoch - 1) / (EPOCHS - 1))) / 2
            for group, initial_lr in zip(optimizer.param_groups, (1e-5, 1e-4)):
                group["lr"] = initial_lr * factor
            losses = []
            for index, (row, job) in enumerate(schedule(epoch, p["train"]), 1):
                image, label, real = pair(row, job, arm, synthetics, ignores, reals)
                x, y = models.tensor(image, "cuda"), torch.from_numpy(label.astype(np.int64))[None, None].cuda()
                models.training_mode(model)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                loss = base.parent.loss_value(logits, (y == 1).float(), (y != 255).float(), job["control"])
                assert torch.isfinite(loss)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                assert scaler.get_scale() >= before
                losses.append(float(loss.detach()))
                logs.append({**job, "index": index, "real_id": real, "loss": losses[-1], "grad_norm": float(norm),
                             "image_digest": base.digest(image), "label_digest": base.digest(label),
                             "positive_pixels": int((label == 1).sum()), "normal_pixels": int((label == 0).sum()), "ignored_pixels": int((label == 255).sum())})
                if index == 1 or index % 200 == 0:
                    write(OUT / "status.json", {"status": "training", "arm": arm, "epoch": epoch, "index": index, "epochs": EPOCHS, "per_epoch": 571, "confirmation_opened": False})
                    print(arm, epoch, index, "loss", round(losses[-1], 6), flush=True)
            write(folder / "training_log.json", logs)
            print(arm, "epoch", epoch, "mean loss", float(np.mean(losses)), flush=True)
        assert len(logs) == 2284 and base.parent.base.frozen_digest(model) == norm_digest
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "arm": "segformer_b0", "real_data_arm": arm,
                    "epoch": 4, "protocol_sha256": sha(OUT / "protocol.json")}, folder / "endpoint.pt")
        write(folder / "runtime.json", {"updates": len(logs), "epochs": 4, "seconds": time.perf_counter() - started, "checkpoint_sha256": sha(folder / "endpoint.pt"),
                                       "real_updates": sum(r["real_id"] is not None for r in logs), "control_updates": sum(r["control"] for r in logs), "skipped_updates": 0, "BN_unchanged": True})
        del model, optimizer, scaler, logits, loss, x, y
        gc.collect()
        torch.cuda.empty_cache()
    frozen = {}
    for arm in ARMS:
        model = load(arm).requires_grad_(False)
        records = evaluate_real(model, p["evaluation"]["calibration"], OUT / arm / "calibration/scores", base.parent.THRESHOLDS)
        choice = select(records)
        write(OUT / arm / "calibration/records.json", records)
        write(OUT / arm / "selection.json", choice)
        checkpoint = p["initialization"]["path"] if arm == "frozen" else str(OUT / arm / "endpoint.pt")
        frozen[arm] = {"checkpoint": checkpoint, "checkpoint_sha256": sha(checkpoint), "threshold": choice["threshold"], "eligible": choice["eligible"], "selection_sha256": sha(OUT / arm / "selection.json")}
        print("Frozen real-calibration", arm, "T", choice["threshold"], choice["metrics"], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    write(OUT / "frozen_selections.json", frozen)
    write(OUT / "status.json", {"status": "selected", "confirmation_opened": False})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare", "train"))
    args = ap.parse_args()
    {"prepare": prepare, "train": train}[args.stage]()
