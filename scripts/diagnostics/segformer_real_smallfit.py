"""Re-reviewed real scratch cores: fixed-budget fitting before any mixed-data trial.

Labels are sparse assistant judgments, not complete repair masks or human gold.
Unknown pixels never enter the supervised loss, metrics, or repair inputs.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import html
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.training import compare_original_pixel_crops as parent
from scripts.evaluation.confirm_segformer_scratch_lines import repair, overlay

OUT = ROOT / "artifacts/evaluations/segformer_real_supervision_20261024"
DATA = ROOT / "data/work/real_scratch_segformer_pilot_20261024"
OLD = ROOT / "data/work/real_scratch_reviewed_v2_20261022/dataset.json"
SEED, STEPS = 2026102404, 1200
CHECKPOINTS = (0, 100, 200, 400, 800, 1200)
THRESHOLDS = (.5, .83)
read, write, sha, rgb, gray = parent.read, parent.write, parent.sha, parent.rgb, parent.gray
models, configure = parent.models, parent.configure
REVIEWS = {
    "R04": {"positive_boxes": [[347, 55, 366, 151], [437, 70, 487, 96]],
            "normal_boxes": [[210, 254, 236, 278], [180, 326, 235, 361]], "new_normal_boxes": [],
            "note": "重新检查平滑背景内两处黑色表面划痕核心；上缘杂乱刻痕、头发、其他线族未知。仅保留额部和鼻部已核查正常区。"},
    "R09": {"positive_boxes": [[226, 373, 254, 398]],
            "normal_boxes": [[237, 97, 274, 141], [248, 322, 280, 354]],
            "new_normal_boxes": [[219, 380, 226, 397], [251, 380, 258, 396]],
            "note": "仅接受衣物上孤立折线状亮痕的已核查中心，衣物大范围颗粒与背景疑似斜线不作正负判定；鼻部、纽扣及亮痕两侧小块布料为正常。"},
    "R16": {"positive_boxes": [[0, 234, 95, 251]],
            "normal_boxes": [[24, 74, 104, 187]],
            "new_normal_boxes": [[3, 222, 101, 231], [3, 255, 101, 264], [103, 233, 121, 252]],
            "note": "横跨幕布褶皱的独立亮痕核心已在6倍最近邻显示上复核；细亮边界保留未知，不把一像素核心当完整宽度。正常幕布纵褶及亮痕上下/右侧清晰邻域作为负例。"},
    "R19": {"positive_boxes": [],
            "normal_boxes": [[299, 36, 382, 144], [100, 137, 187, 230], [330, 176, 360, 386]],
            "new_normal_boxes": [],
            "note": "儿童头发、五官、白领和纽扣是需保留的正常结构；边框、背景尘点与其他衣料未标，不声明整张照片无损。"},
}


def box_mask(boxes):
    mask = np.zeros((512, 512), bool)
    for left, top, right, bottom in boxes:
        assert 0 <= left < right <= 512 and 0 <= top < bottom <= 512
        mask[top:bottom, left:right] = True
    return mask


def render_review(row):
    im, labels = rgb(row["image"]), gray(row["label"])
    display = im.copy()
    display[labels == 0] = np.rint(.5 * display[labels == 0] + .5 * np.array([0, 215, 225])).astype(np.uint8)
    # Display dilation only. Saved training labels are never thickened.
    core = cv2.dilate((labels == 1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    display[core] = [255, 55, 65]
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    board = Image.new("RGB", (1024, 548), (22, 29, 38))
    draw = ImageDraw.Draw(board)
    draw.text((5, 6), row["id"] + " 原始512像素", font=font, fill="white")
    draw.text((517, 6), "新监督：红核心/青正常/其余忽略", font=font, fill="white")
    board.paste(Image.fromarray(im), (0, 36))
    board.paste(Image.fromarray(display), (512, 36))
    board.save(OUT / "review" / f'{row["id"]}_revised.png')


def prepare():
    assert not (OUT / "protocol.json").exists(), "Preserve frozen fitting protocol"
    p = parent.check()
    old, original = read(OLD), read(ROOT / "data/work/real_scratch_assistant_v1_20261022/dataset.json")
    original = {r["sample_id"]: r for r in original["items"]}
    by_id = {r["id"]: r for r in old["items"]}
    source_sets = {"synthetic_train": {r["source_id"] for r in p["train"]},
                   **{f"synthetic_{s}": {r["source_id"] for r in rows} for s, rows in p["evaluation"].items()},
                   "historical_real7": {r["source_id"] for r in p["real_cohort"]}}
    items = []
    for sid, definition in REVIEWS.items():
        old_row, full = by_id[sid], original[sid]
        assert old_row["partition"] == "train" and not any(old_row["source_id"] in s for s in source_sets.values())
        image, old_label = rgb(ROOT / old_row["image"]), gray(ROOT / old_row["label"])
        assert sha(ROOT / old_row["image"]) == old_row["image_sha256"] and sha(ROOT / old_row["label"]) == old_row["label_sha256"]
        source_path = ROOT / full["image_path"]
        assert sha(source_path) == full["export_sha256"]
        x, y, width, height = old_row["roi"]
        assert width == height == 512 and np.array_equal(rgb(source_path)[y:y + height, x:x + width], image)
        positive = (old_label == 1) & box_mask(definition["positive_boxes"])
        normal = ((old_label == 0) & box_mask(definition["normal_boxes"])) | box_mask(definition["new_normal_boxes"])
        assert not (positive & normal).any() and normal.any()
        if definition["positive_boxes"]:
            assert positive.any()
        label = np.full((512, 512), 255, np.uint8)
        label[normal], label[positive] = 0, 1
        folder = DATA / sid
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(folder / "input.png")
        Image.fromarray(label).save(folder / "labels.png")
        row = {"id": sid, "source_id": old_row["source_id"], "content_group": full["content_group"], "partition": "pilot_fit",
               "source_path": str(source_path), "source_sha256": full["export_sha256"], "roi": old_row["roi"],
               "image": str(folder / "input.png"), "image_sha256": sha(folder / "input.png"),
               "label": str(folder / "labels.png"), "label_sha256": sha(folder / "labels.png"),
               "old_label": str(ROOT / old_row["label"]), "old_label_sha256": old_row["label_sha256"],
               "positive_pixels": int(positive.sum()), "normal_pixels": int(normal.sum()), "unknown_pixels": int((label == 255).sum()),
               "definition": definition, "annotation_origin": "assistant_re_reviewed_sparse_core_and_structure; not independent human gold"}
        items.append(row)
        render_review(row)
    assert len({r["source_id"] for r in items}) == len({r["content_group"] for r in items}) == 4
    dataset = {"schema": "real_scratch_segformer_pilot_sparse_v1", "items": items, "old_dataset_sha256": sha(OLD),
               "old_labels_overwritten": False, "semantics": {"0": "explicitly re-reviewed normal", "1": "selected confirmed scratch core", "255": "unknown; no loss or metric"},
               "review": "Four native input+old overlays, three6xnearest details and all four revised overlays inspected before training", "independent_ground_truth": False}
    write(DATA / "dataset.json", dataset)
    write(OUT / "source_overlap.json", {"status": "passed", "fit_sources": [r["source_id"] for r in items],
                                      "overlap_with_synthetic_571_12_54_or_real7": False, "heldout6_used_for_selection_or_training": False,
                                      "historical_note": "These four sources were previously visually reviewed and used in an old-response refiner; no new blind-source claim"})
    write(OUT / "status.json", {"status": "awaiting_revised_label_visual_check", "training_started": False, "default_changed": False})
    print("Revised four real crops:", [(r["id"], r["positive_pixels"], r["normal_pixels"]) for r in items], flush=True)


def freeze():
    import torch
    configure()
    p = parent.check()
    assert not (OUT / "protocol.json").exists()
    dataset = read(DATA / "dataset.json")
    assert read(OUT / "review/visual_check.json")["all_four_revised_overlays_inspected"]
    initial = parent.OUT / "original512/endpoint.pt"
    model = parent.previous.load_model(initial)
    # Independently check positive/normal/ignored direct loss gradients.
    test_logits = torch.tensor([0., 0., 0.], requires_grad=True)
    y = torch.tensor([1, 0, 255])
    value = partial_loss(test_logits, y)
    value.backward()
    assert test_logits.grad[0] < 0 and test_logits.grad[1] > 0 and test_logits.grad[2] == 0
    write(OUT / "loss_check.json", {"status": "passed", "logits": [0, 0, 0], "labels": [1, 0, 255], "gradient": test_logits.grad.tolist(), "ignore_direct_gradient_zero": True})
    protocol = {"schema": "segformer_real_sparse_smallfit_v1", "date": "2026-10-24", "seed": SEED, "steps": STEPS,
                "checkpoints": list(CHECKPOINTS), "thresholds": list(THRESHOLDS), "primary_threshold": .5,
                "dataset": str(DATA / "dataset.json"), "dataset_sha256": sha(DATA / "dataset.json"),
                "initialization": {"path": str(initial), "sha256": sha(initial), "source_protocol_sha256": sha(parent.OUT / "protocol.json")},
                "model_implementation_sha256": sha(models.__file__), "line_models_sha256": sha(models.lines.__file__),
                "script_sha256": sha(__file__), "items": dataset["items"], "parameters": sum(v.numel() for v in model.parameters()),
                "training": {"input": "exact original512RGB pixels, no resizing or augmentation", "order": "seeded permutation of four items each4updates; each source300presentations",
                             "optimizer": "AdamW encoder1e-5 head1e-4 wd1e-4, fixed learning rates; frozenBN and all other parameters trainable",
                             "loss": "only labels0/1; positive and normal mean BCE each0.5 if positives present, normal mean BCE otherwise; no loss on255",
                             "precision": "AMP forward, FP32loss, GradScaler256, clip1; strictFP32evaluation; TF32off", "stop": "fixed1200; no epoch/checkpoint selection"},
                "pilot_gate": {"check_steps": [800, 1200], "core_recall_min": .95, "marked_precision_min": .90,
                               "marked_normal_fpr_max": .005, "whole_crop_selection_max": .10,
                               "scope": "all4cases at both checks; core recall and marked precision only where positive labels exist; this tests fitting, not generalization"},
                "next_stage": "Only if pilot gate passes: compare frozen current endpoint, same-budget continued native synthetic training, same-budget mixed real/synthetic training. Both updated arms restart at current endpoint, never at smallfit weights. Use real source-separated calibration/confirmation and fixedTelea; freeze separate trial protocol before training.",
                "limitations": ["Sparse re-reviewed assistant labels; not independent human gold, no full-image precision/recall", "Unlabeled damage/fringes ignored; sparse cores do not specify complete repair width",
                                "Four previously reviewed sources, fixed images, no augmentation and single seed; fitting may memorize content", "Real7and synthetic571/12/54 excluded from fitting by source; public pretraining overlap unknown",
                                "Whole crop area budget is an anti-flooding guard, not a true precision measure", "No clean real reference; Telea judged qualitatively, no real full-reference quality score"],
                "product_default_changed": False}
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="utf-8")
    write(OUT / "status.json", {"status": "prepared", "training_started": False, "default_changed": False})
    print("Frozen four-source fitting protocol;1200steps, primary threshold0.5; no heldout sources opened", flush=True)


def check():
    p = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip() and sha(__file__) == p["script_sha256"]
    assert sha(p["dataset"]) == p["dataset_sha256"] and sha(p["initialization"]["path"]) == p["initialization"]["sha256"]
    parent.check()
    return p


def partial_loss(logits, labels):
    import torch.nn.functional as F
    logits = logits.float()
    positive, normal = labels == 1, labels == 0
    assert normal.any()
    negative_loss = F.softplus(logits[normal]).mean()
    return .5 * (F.softplus(-logits[positive]).mean() + negative_loss) if positive.any() else negative_loss


def metrics(score, label, threshold):
    selected = score >= threshold
    positive, normal = label == 1, label == 0
    tp, fp, fn = int((selected & positive).sum()), int((selected & normal).sum()), int((~selected & positive).sum())
    return {"tp": tp, "fp_on_marked_normal": fp, "fn": fn, "positive_pixels": int(positive.sum()), "normal_pixels": int(normal.sum()),
            "core_recall": tp / int(positive.sum()) if positive.any() else None,
            "marked_precision": tp / (tp + fp) if positive.any() and tp + fp else 0. if positive.any() else None,
            "normal_fpr": fp / int(normal.sum()), "whole_crop_coverage": float(selected.mean()),
            "unknown_selected": int((selected & (label == 255)).sum())}


def evaluate(model, step, items):
    import torch
    model.eval()
    results = {}
    for row in items:
        image = rgb(row["image"])
        with torch.inference_mode():
            score = model(models.tensor(image, "cuda")).sigmoid()[0, 0].cpu().numpy()
        assert score.shape == (512, 512) and np.isfinite(score).all()
        folder = OUT / "pilot" / f"step_{step:04d}" / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "score.npz", score=score)
        # Read supervision only after raw image inference has finished.
        label = gray(row["label"])
        result = {"id": row["id"], "score_sha256": sha(folder / "score.npz"), "thresholds": {}}
        for threshold in THRESHOLDS:
            mask = (score >= threshold).astype(np.uint8) * 255
            restored = repair(image, mask)
            assert np.array_equal(restored[mask == 0], image[mask == 0])
            suffix = str(threshold)
            for name, array in (("mask", mask), ("repair", restored), ("overlay", overlay(image, mask))):
                Image.fromarray(array).save(folder / f"{name}_{suffix}.png")
            result["thresholds"][suffix] = metrics(score, label, threshold) | {"mask_sha256": sha(folder / f"mask_{suffix}.png"), "repair_sha256": sha(folder / f"repair_{suffix}.png")}
        results[row["id"]] = result
    write(OUT / "pilot" / f"step_{step:04d}" / "metrics.json", results)
    return results


def train():
    import torch
    configure()
    p = check()
    assert not (OUT / "pilot/runtime.json").exists(), "Preserve completed fitting"
    assert not (OUT / "pilot/training_log.json").exists(), "A partial run requires explicit audited recovery"
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = models.training_mode(parent.previous.load_model(p["initialization"]["path"]))
    optimizer = torch.optim.AdamW([{"params": [v for n, v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad], "lr": 1e-5},
                                  {"params": [v for n, v in model.named_parameters() if not n.startswith("encoder.") and v.requires_grad], "lr": 1e-4}], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.)
    images, labels = {}, {}
    for row in p["items"]:
        assert sha(row["image"]) == row["image_sha256"] and sha(row["label"]) == row["label_sha256"]
        images[row["id"]], labels[row["id"]] = rgb(row["image"]), gray(row["label"])
    initial_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    evaluate(model, 0, p["items"])
    norm_digest = parent.parent.base.frozen_digest(model)
    logs, rng, started = [], np.random.default_rng(SEED), time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    while len(logs) < STEPS:
        for source_index in rng.permutation(len(p["items"])):
            row = p["items"][int(source_index)]
            sid, step = row["id"], len(logs) + 1
            models.training_mode(model)
            x = models.tensor(images[sid], "cuda")
            y = torch.from_numpy(labels[sid].astype(np.int64))[None, None].cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            loss = partial_loss(logits, y)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            assert scaler.get_scale() >= before, "Skipped update"
            logs.append({"step": step, "id": sid, "source_index": int(source_index), "loss": float(loss.detach()), "grad_norm": float(norm)})
            if step % 100 == 0:
                write(OUT / "pilot/training_log.json", logs)
                write(OUT / "status.json", {"status": "pilot_training", "step": step, "steps": STEPS, "default_changed": False})
                print("Real fitting", step, "/1200 loss", round(logs[-1]["loss"], 6), flush=True)
            if step in CHECKPOINTS:
                results = evaluate(model, step, p["items"])
                print("Fixed0.5", step, {sid: {k: r["thresholds"]["0.5"][k] for k in ("core_recall", "marked_precision", "normal_fpr", "whole_crop_coverage")} for sid, r in results.items()}, flush=True)
                if step in (800, 1200):
                    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "arm": "segformer_b0", "real_supervision_stage": "pilot",
                                "step": step, "protocol_sha256": sha(OUT / "protocol.json")}, OUT / "pilot" / f"step_{step:04d}.pt")
    assert parent.parent.base.frozen_digest(model) == norm_digest
    encoder_updated = any(not torch.equal(initial_state[k], v.detach().cpu()) for k, v in model.state_dict().items() if k.startswith("encoder."))
    assert encoder_updated
    write(OUT / "pilot/runtime.json", {"status": "trained", "steps": len(logs), "presentations_each": {r["id"]: sum(j["id"] == r["id"] for j in logs) for r in p["items"]},
                                     "encoder_updated": True, "BN_unchanged": True, "skipped_updates": 0, "seconds": time.perf_counter() - started,
                                     "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30, "final_checkpoint_sha256": sha(OUT / "pilot/step_1200.pt")})
    decision()


def decision():
    p = check()
    rules = p["pilot_gate"]
    clauses = []
    for step in rules["check_steps"]:
        for sid, row in read(OUT / "pilot" / f"step_{step:04d}/metrics.json").items():
            m = row["thresholds"][str(p["primary_threshold"]) ]
            conditions = {"marked_normal_fpr": m["normal_fpr"] <= rules["marked_normal_fpr_max"],
                          "whole_crop_anti_flooding": m["whole_crop_coverage"] <= rules["whole_crop_selection_max"]}
            if m["positive_pixels"]:
                conditions.update(core_recall=m["core_recall"] >= rules["core_recall_min"], marked_precision=m["marked_precision"] >= rules["marked_precision_min"])
            clauses.append({"step": step, "id": sid, "conditions": conditions, "passed": all(conditions.values())})
    passed = all(r["passed"] for r in clauses)
    write(OUT / "pilot/decision.json", {"passed": passed, "primary_threshold": .5, "clauses": clauses,
                                       "next_stage": "freeze_then_run_three_arm_mixed_real_trial" if passed else "stop_after_failed_fitting_diagnostic; no three-arm expansion",
                                       "fitting_is_not_generalization": True})
    write(OUT / "status.json", {"status": "pilot_passed" if passed else "pilot_failed", "three_arm_trial_authorized_if_passed": True, "default_changed": False})
    print("Four-source real fitting gate", passed, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare", "freeze", "train", "decision"))
    args = ap.parse_args()
    {"prepare": prepare, "freeze": freeze, "train": train, "decision": decision}[args.stage]()
