"""Compare v4-only, marked-only, and domain-balanced alpha training.

All new arms use the same initialization, 1200-step budget, augmentations,
optimizer, loss, and clean-control ratio.  Model selection uses an equal-domain
validation macro MSE.  Paired test and real-photo test are read only after the
validation summaries have been written.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np
import psutil
import torch
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival import learned_scratch_detection as detector


DATA = ROOT / "data/work/combined_damage_v1"
OUT = ROOT / "artifacts/evaluations/combined_alpha_ablation_1200_20260919"
HISTORY_RUN = ROOT / "artifacts/evaluations/v4_alpha_regression_fp32_20260917"
HISTORY_CHECKPOINT = HISTORY_RUN / "alpha_decoder_step300.pt"
SEED = 2026091901
STEPS = 1200
PREFIXES = ("up_path.2.", "up_path.3.", "last.")
NEW_ARMS = ("v4_only_1200", "marked_only_1200", "combined_3to1_1200")
ALL_ARMS = ("history_v4_300",) + NEW_ARMS
DOMAINS = ("markedimages_texture_v3_512", "clean_texture_scratch_v4_unfiltered_random")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def alpha(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def full_path(relative: str) -> Path:
    return ROOT / relative


def cycle_ids(rows: list[dict], count: int, rng: random.Random) -> list[str]:
    result: list[str] = []
    ids = [row["record_id"] for row in rows]
    while len(result) < count:
        block = ids.copy(); rng.shuffle(block); result.extend(block)
    return result[:count]


def schedules(train_rows: list[dict]) -> dict[str, list[dict]]:
    by_domain = {domain: [row for row in train_rows if row["source_dataset"] == domain] for domain in DOMAINS}
    if {key: len(value) for key, value in by_domain.items()} != {
        "markedimages_texture_v3_512": 1713,
        "clean_texture_scratch_v4_unfiltered_random": 162,
    }:
        raise RuntimeError("unexpected combined train composition")
    common_rng = random.Random(SEED)
    negative = [False] * 900 + [True] * 300; common_rng.shuffle(negative)
    transforms = [{
        "negative": negative[index],
        "rotate": common_rng.randrange(4),
        "flip": bool(common_rng.randrange(2)),
        "invert": bool(common_rng.randrange(2)),
    } for index in range(STEPS)]

    result = {}
    v4_ids = cycle_ids(by_domain[DOMAINS[1]], STEPS, random.Random(SEED + 11))
    marked_ids = cycle_ids(by_domain[DOMAINS[0]], STEPS, random.Random(SEED + 12))
    domains = [DOMAINS[0]] * 900 + [DOMAINS[1]] * 300
    random.Random(SEED + 13).shuffle(domains)
    marked_mixed = cycle_ids(by_domain[DOMAINS[0]], 900, random.Random(SEED + 14))
    v4_mixed = cycle_ids(by_domain[DOMAINS[1]], 300, random.Random(SEED + 15))
    cursors = Counter()
    mixed_ids = []
    for domain in domains:
        source = marked_mixed if domain == DOMAINS[0] else v4_mixed
        mixed_ids.append(source[cursors[domain]]); cursors[domain] += 1
    for arm, ids in (
        ("v4_only_1200", v4_ids),
        ("marked_only_1200", marked_ids),
        ("combined_3to1_1200", mixed_ids),
    ):
        result[arm] = [{"step": index + 1, "record_id": record_id, **transforms[index]} for index, record_id in enumerate(ids)]
    return result


def prepare() -> None:
    if OUT.exists():
        raise RuntimeError(f"Preserve existing experiment: {OUT}")
    audit = read_json(DATA / "audit.json")
    if audit["status"] != "passed" or audit["paired_rows"] != 2103 or audit["real_test_rows"] != 223:
        raise RuntimeError("combined dataset audit mismatch")
    pairs = read_csv(DATA / "paired_manifest.csv")
    real_test = read_csv(DATA / "real_test_manifest.csv")
    train = [row for row in pairs if row["split"] == "train"]
    validation = [row for row in pairs if row["split"] == "validation"]
    test = [row for row in pairs if row["split"] == "test"]
    jobs = schedules(train)
    row_lookup = {row["record_id"]: row for row in train}
    schedule_counts = {}
    for arm, schedule in jobs.items():
        counts = Counter((row_lookup[job["record_id"]]["source_dataset"], "negative" if job["negative"] else "positive") for job in schedule)
        schedule_counts[arm] = {f"{domain}:{kind}": count for (domain, kind), count in sorted(counts.items())}
    dependencies = [
        Path(__file__), DATA / "paired_manifest.csv", DATA / "real_test_manifest.csv",
        DATA / "audit.json", DATA / "sampling_plan.json", HISTORY_CHECKPOINT,
        HISTORY_RUN / "protocol.json", Path(detector.__file__), detector.CHECKPOINT,
        detector.MODEL_DIR / "detection_models/networks.py",
        detector.MODEL_DIR / "detection_models/antialiasing.py",
    ]
    protocol = {
        "experiment": OUT.name,
        "seed": SEED,
        "steps_per_new_arm": STEPS,
        "arms": {
            "history_v4_300": "existing v4-only 300-step checkpoint; historical reference only",
            "v4_only_1200": "v4 train only, fair 1200-step control",
            "marked_only_1200": "marked texture-v3 train only",
            "combined_3to1_1200": "900 marked-domain draws plus 300 v4-domain draws",
        },
        "schedule_counts": schedule_counts,
        "schedules": jobs,
        "training_record_ids": [row["record_id"] for row in train],
        "validation_record_ids": [row["record_id"] for row in validation],
        "paired_test_record_ids": [row["record_id"] for row in test],
        "real_test_record_ids": [row["record_id"] for row in real_test],
        "training": {
            "initialization": "same unchanged BOPBTL base for every new arm",
            "trainable_prefixes": list(PREFIXES),
            "resolution": 256,
            "optimizer": "AdamW(lr=3e-5, weight_decay=1e-4)",
            "loss": "soft BCE + intensity-weighted L1 + 0.1 finite-difference gradient L1",
            "clean_controls": "300/1200 steps; zero alpha target",
            "augmentation": "same per-step rot90, horizontal flip, grayscale inversion for all arms",
            "precision": "float32",
        },
        "inference": {
            "low": "min-side 256 / max-side 512",
            "high": "min-side 512 / max-side 1024",
            "output": "arithmetic mean of low and high, each max(gray, inverted-gray)",
        },
        "selection": {
            "criterion": "lowest equal-domain macro validation alpha MSE",
            "paired_test_used": False,
            "real_test_used": False,
        },
        "real_score": "mean of highest 1% predicted alpha pixels; weak image-level AUROC only",
        "dependencies": {str(path): sha256(path) for path in dependencies},
        "limits": [
            "paired test has only five v4 photo sources",
            "existing textures overlap across paired splits",
            "real test labels are weak image-level labels without pixel alpha ground truth",
            "base-model pretraining overlap is unknown",
        ],
    }
    OUT.mkdir(parents=True)
    write_json(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha256(OUT / "protocol.json"), encoding="ascii")
    write_json(OUT / "status.json", {"status": "prepared", "completed_arms": []})
    print(json.dumps({"schedule_counts": schedule_counts, "validation": len(validation), "paired_test": len(test), "real_test": len(real_test)}, ensure_ascii=False, indent=2), flush=True)


def verify(protocol: dict) -> None:
    if sha256(OUT / "protocol.json") != (OUT / "protocol.sha256").read_text().strip():
        raise RuntimeError("protocol changed")
    for path, digest in protocol["dependencies"].items():
        if sha256(Path(path)) != digest:
            raise RuntimeError(f"dependency changed: {path}")


def train_one(arm: str, schedule: list[dict], rows: dict[str, dict]) -> dict:
    detector._load_model.cache_clear()
    model, provenance = detector._load_model()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(PREFIXES))
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.requires_grad_(False)
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    initial = {name: value.detach().clone() for name, value in model.named_parameters() if name in trainable}
    model.to("cuda").eval()
    optimizer = torch.optim.AdamW([value for value in model.parameters() if value.requires_grad], lr=3e-5, weight_decay=1e-4)
    logs = []; started = time.perf_counter(); peak_rss = 0; min_available = psutil.virtual_memory().available
    torch.cuda.reset_peak_memory_stats()
    for job in schedule:
        row = rows[job["record_id"]]
        source = full_path(row["clean_path"] if job["negative"] else row["degraded_path"])
        x = gray(source)
        y = np.zeros_like(x, dtype=np.float32) if job["negative"] else alpha(full_path(row["alpha_path"]))
        x = np.rot90(x, job["rotate"]); y = np.rot90(y, job["rotate"])
        if job["flip"]:
            x = np.fliplr(x); y = np.fliplr(y)
        if job["invert"]:
            x = 255 - x
        xt = torch.from_numpy(x.copy()).float()[None, None].to("cuda") / 127.5 - 1
        yt = torch.from_numpy(y.copy()).float()[None, None].to("cuda")
        xt = F.interpolate(xt, (256, 256), mode="bilinear", align_corners=False)
        yt = F.interpolate(yt, (256, 256), mode="area")
        optimizer.zero_grad(set_to_none=True)
        logits = model(xt).float(); probability = logits.sigmoid()
        soft_bce = F.binary_cross_entropy_with_logits(logits, yt)
        weighted_l1 = (torch.abs(probability - yt) * (1 + 3 * yt)).mean()
        gradient = (
            F.l1_loss(probability[:, :, :, 1:] - probability[:, :, :, :-1], yt[:, :, :, 1:] - yt[:, :, :, :-1])
            + F.l1_loss(probability[:, :, 1:, :] - probability[:, :, :-1, :], yt[:, :, 1:, :] - yt[:, :, :-1, :])
        )
        loss = soft_bce + weighted_l1 + 0.1 * gradient
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss in {arm} step {job['step']}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([value for value in model.parameters() if value.requires_grad], 1.0, error_if_nonfinite=True)
        optimizer.step()
        peak_rss = max(peak_rss, psutil.Process().memory_info().rss)
        min_available = min(min_available, psutil.virtual_memory().available)
        logs.append({"step": job["step"], "record_id": row["record_id"], "domain": row["source_dataset"], "negative": job["negative"], "loss": float(loss.detach()), "soft_bce": float(soft_bce.detach()), "weighted_l1": float(weighted_l1.detach()), "gradient": float(gradient.detach()), "grad_norm": float(norm)})
        if job["step"] == 1 or job["step"] % 100 == 0:
            write_json(OUT / f"training_log_{arm}.json", logs)
            write_json(OUT / "status.json", {"status": "training", "arm": arm, "step": job["step"]})
            print(f"{arm} [{job['step']}/{STEPS}] loss={float(loss):.4f} reserved={torch.cuda.max_memory_reserved()/2**30:.3f}GiB", flush=True)
        if torch.cuda.max_memory_reserved() > 6.5 * 2**30 or min_available < 4 * 2**30:
            raise RuntimeError("resource guard reached")
    torch.cuda.synchronize(); elapsed = time.perf_counter() - started
    model.cpu()
    state = {name: value.detach().cpu().clone() for name, value in model.named_parameters() if name in trainable}
    delta = sum(float((state[name] - initial[name]).square().sum()) for name in trainable) ** 0.5
    checkpoint = OUT / f"alpha_{arm}_step{STEPS}.pt"
    torch.save({"trainable_state": state, "base_sha256": provenance["weights_sha256"], "protocol_sha256": sha256(OUT / "protocol.json"), "arm": arm, "steps": STEPS}, checkpoint)
    write_json(OUT / f"training_log_{arm}.json", logs)
    runtime = {
        "arm": arm, "seconds": elapsed, "steps": STEPS,
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "parameter_delta_l2": delta,
        "peak_gpu_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "peak_gpu_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
        "peak_rss_GiB": peak_rss / 2**30, "min_available_ram_GiB": min_available / 2**30,
        "downloads": 0,
    }
    write_json(OUT / f"training_runtime_{arm}.json", runtime)
    del model, optimizer, state; gc.collect(); torch.cuda.empty_cache()
    print(json.dumps(runtime, ensure_ascii=False, indent=2), flush=True)
    return runtime


def train() -> None:
    protocol = read_json(OUT / "protocol.json"); verify(protocol)
    if read_json(OUT / "status.json")["status"] != "prepared":
        raise RuntimeError("training requires prepared status")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if torch.cuda.mem_get_info()[0] < 2 * 2**30 or psutil.virtual_memory().available < 5 * 2**30:
        raise RuntimeError("insufficient resources")
    torch.set_num_threads(4); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.backends.cuda.matmul.allow_tf32 = False
    rows = {row["record_id"]: row for row in read_csv(DATA / "paired_train.csv")}
    runtimes = []
    for arm in NEW_ARMS:
        runtimes.append(train_one(arm, protocol["schedules"][arm], rows))
    write_json(OUT / "training_summary.json", {"status": "complete", "arms": runtimes, "total_seconds": sum(row["seconds"] for row in runtimes), "downloads": 0})
    write_json(OUT / "status.json", {"status": "trained", "completed_arms": list(NEW_ARMS)})


def predict_once(model, image: np.ndarray, min_target: int, max_target: int, device: str) -> np.ndarray:
    height, width = image.shape
    scale = min(min_target / min(height, width), max_target / max(height, width))
    target_height = max(32, round(height * scale / 16) * 16)
    target_width = max(32, round(width * scale / 16) * 16)
    tensor = torch.from_numpy(image.copy()).float()[None, None].to(device) / 127.5 - 1
    tensor = F.interpolate(tensor, (target_height, target_width), mode="bilinear", align_corners=False)
    with torch.inference_mode():
        probability = torch.sigmoid(model(tensor))[0, 0].float().cpu().numpy()
    return cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def predict_multiscale(model, image: np.ndarray, device: str) -> np.ndarray:
    def polarity(min_target: int, max_target: int) -> np.ndarray:
        first = predict_once(model, image, min_target, max_target, device)
        second = predict_once(model, 255 - image, min_target, max_target, device)
        return np.maximum(first, second)
    return (polarity(256, 512) + polarity(512, 1024)) / 2


def alpha_metrics(probability: np.ndarray, target: np.ndarray) -> dict:
    error = probability - target
    support = target > (1 / 255); background = ~support
    correlation = float(np.corrcoef(probability.ravel(), target.ravel())[0, 1]) if np.std(probability) and np.std(target) else 0.0
    return {
        "mae": float(np.mean(np.abs(error))), "mse": float(np.mean(error ** 2)),
        "support_mae": float(np.mean(np.abs(error[support]))) if support.any() else 0.0,
        "background_mean": float(np.mean(probability[background])) if background.any() else None,
        "pearson": correlation,
    }


def checkpoint_states() -> tuple[dict[str, dict], str]:
    paths = {"history_v4_300": HISTORY_CHECKPOINT}
    paths.update({arm: OUT / f"alpha_{arm}_step{STEPS}.pt" for arm in NEW_ARMS})
    states = {}; base_hash = None
    for arm, path in paths.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if arm != "history_v4_300" and checkpoint["protocol_sha256"] != sha256(OUT / "protocol.json"):
            raise RuntimeError(f"checkpoint protocol mismatch: {arm}")
        base_hash = base_hash or checkpoint["base_sha256"]
        if checkpoint["base_sha256"] != base_hash:
            raise RuntimeError("checkpoint base mismatch")
        states[arm] = checkpoint["trainable_state"]
    return states, base_hash


def summarize_paired(records: list[dict]) -> dict:
    summary = {}
    for split in ("validation", "test"):
        summary[split] = {}
        domains = sorted({row["source_dataset"] for row in records if row["split"] == split})
        for arm in ALL_ARMS:
            summary[split][arm] = {"domains": {}}
            for domain in domains:
                group = [row for row in records if row["split"] == split and row["source_dataset"] == domain and row["arm"] == arm]
                values = {"rows": len(group), "sources": len({row["source_id"] for row in group})}
                for metric in ("mae", "mse", "support_mae", "background_mean", "pearson"):
                    items = [row[metric] for row in group if row[metric] is not None]
                    values["mean_" + metric] = float(np.mean(items))
                summary[split][arm]["domains"][domain] = values
            if domains:
                for metric in ("mae", "mse", "support_mae", "background_mean", "pearson"):
                    summary[split][arm]["macro_mean_" + metric] = float(np.mean([summary[split][arm]["domains"][domain]["mean_" + metric] for domain in domains]))
    return summary


def auc(scores: list[float], labels: list[int]) -> float:
    positives = [score for score, label in zip(scores, labels) if label]
    negatives = [score for score, label in zip(scores, labels) if not label]
    wins = sum(1 if p > n else 0.5 if p == n else 0 for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def summarize_real(records: list[dict]) -> dict:
    summary = {}
    for arm in ALL_ARMS:
        group = [row for row in records if row["arm"] == arm]
        scores = [row["top1pct_mean"] for row in group]
        labels = [int(row["dataset_class"] == "damaged_obvious") for row in group]
        values = {"weak_image_auc": auc(scores, labels), "classes": {}}
        for label in ("clean_near", "damaged_obvious"):
            subset = [row for row in group if row["dataset_class"] == label]
            values["classes"][label] = {
                "images": len(subset),
                "mean_alpha": float(np.mean([row["mean_alpha"] for row in subset])),
                "mean_p95_alpha": float(np.mean([row["p95_alpha"] for row in subset])),
                "mean_top1pct": float(np.mean([row["top1pct_mean"] for row in subset])),
                "mean_coverage_gt_0_1": float(np.mean([row["coverage_gt_0_1"] for row in subset])),
            }
        summary[arm] = values
    return summary


def evaluate() -> None:
    protocol = read_json(OUT / "protocol.json"); verify(protocol)
    if read_json(OUT / "status.json")["status"] != "trained":
        raise RuntimeError("evaluation requires trained status")
    states, base_hash = checkpoint_states()
    pairs = read_csv(DATA / "paired_manifest.csv")
    validation = [row for row in pairs if row["split"] == "validation"]
    paired_test = [row for row in pairs if row["split"] == "test"]
    real_test = read_csv(DATA / "real_test_manifest.csv")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4); cv2.setNumThreads(1)
    paired_records = []; real_records = []; started = time.perf_counter()
    for arm_index, arm in enumerate(ALL_ARMS, 1):
        detector._load_model.cache_clear(); model, provenance = detector._load_model()
        if provenance["weights_sha256"] != base_hash:
            raise RuntimeError("base model changed")
        parameters = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in states[arm].items(): parameters[name].copy_(value)
        model.to(device).float().eval().requires_grad_(False)
        # Validation is completed and saved before either test track is read.
        arm_validation = []
        for index, row in enumerate(validation, 1):
            image = gray(full_path(row["degraded_path"])); target = alpha(full_path(row["alpha_path"]))
            probability = predict_multiscale(model, image, device)
            arm_validation.append({"arm": arm, "record_id": row["record_id"], "source_id": row["source_id"], "source_dataset": row["source_dataset"], "split": "validation", "level": row["level"], **alpha_metrics(probability, target)})
            if index % 50 == 0: print(f"{arm} validation [{index}/{len(validation)}]", flush=True)
        paired_records.extend(arm_validation)
        write_json(OUT / f"validation_records_{arm}.json", arm_validation)
        for index, row in enumerate(paired_test, 1):
            image = gray(full_path(row["degraded_path"])); target = alpha(full_path(row["alpha_path"]))
            probability = predict_multiscale(model, image, device)
            paired_records.append({"arm": arm, "record_id": row["record_id"], "source_id": row["source_id"], "source_dataset": row["source_dataset"], "split": "test", "level": row["level"], **alpha_metrics(probability, target)})
        for index, row in enumerate(real_test, 1):
            probability = predict_multiscale(model, gray(full_path(row["image_path"])), device)
            flat = probability.ravel(); count = max(1, round(flat.size * 0.01))
            real_records.append({
                "arm": arm, "record_id": row["record_id"], "source_id": row["source_id"],
                "dataset_class": row["dataset_class"], "image_path": row["image_path"],
                "mean_alpha": float(flat.mean()), "p95_alpha": float(np.quantile(flat, 0.95)),
                "top1pct_mean": float(np.partition(flat, -count)[-count:].mean()),
                "coverage_gt_0_1": float(np.mean(flat > 0.1)),
            })
            if index % 50 == 0: print(f"{arm} real [{index}/{len(real_test)}]", flush=True)
        print(f"evaluated arm {arm_index}/{len(ALL_ARMS)}: {arm}", flush=True)
        del model; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    paired_summary = summarize_paired(paired_records)
    selected = min(ALL_ARMS, key=lambda arm: paired_summary["validation"][arm]["macro_mean_mse"])
    real_summary = summarize_real(real_records)
    result = {
        "status": "complete", "selected_on_validation": selected,
        "selection_metric": "equal-domain macro validation alpha MSE",
        "paired": paired_summary, "real_test": real_summary,
        "limits": protocol["limits"],
    }
    write_json(OUT / "paired_records.json", paired_records)
    write_csv(OUT / "real_records.csv", real_records, list(real_records[0]))
    write_json(OUT / "summary.json", result)
    runtime = {"seconds": time.perf_counter() - started, "paired_inferences": len(paired_records), "real_inferences": len(real_records), "device": device, "downloads": 0}
    write_json(OUT / "evaluation_runtime.json", runtime)
    write_json(OUT / "audit.json", {"status": "passed", "selected": selected, "paired_records": len(paired_records), "real_records": len(real_records), "protocol_sha256": sha256(OUT / "protocol.json"), "summary_sha256": sha256(OUT / "summary.json")})
    write_json(OUT / "status.json", {"status": "complete", "selected": selected})
    print(json.dumps({"selected": selected, "validation": paired_summary["validation"], "test": paired_summary["test"], "real": real_summary, "runtime": runtime}, ensure_ascii=False, indent=2), flush=True)


def report() -> None:
    protocol = read_json(OUT / "protocol.json"); verify(protocol)
    result = read_json(OUT / "summary.json"); runtime = read_json(OUT / "training_summary.json"); evaluation = read_json(OUT / "evaluation_runtime.json")
    labels = {
        "history_v4_300": "历史 v4 300步",
        "v4_only_1200": "v4 1200步",
        "marked_only_1200": "大数据集 1200步",
        "combined_3to1_1200": "合并3:1 1200步",
    }
    lines = [
        "# 合并数据透明度检测对照实验", "",
        "三个新模型使用相同初始化、1200步预算、损失和增强。模型只按两个验证域等权的透明度 MSE 选择；配对测试和真实测试没有参与选择。", "",
        "## 验证集", "", "| 方法 | 等权 MAE | 等权 MSE | 等权 Pearson |", "|---|---:|---:|---:|",
    ]
    for arm in ALL_ARMS:
        values = result["paired"]["validation"][arm]
        lines.append(f"| {labels[arm]} | {values['macro_mean_mae']:.6f} | {values['macro_mean_mse']:.6f} | {values['macro_mean_pearson']:.4f} |")
    lines += ["", f"验证集选择：**{labels[result['selected_on_validation']]}**。", "", "## v4配对测试", "", "| 方法 | MAE | MSE | Pearson |", "|---|---:|---:|---:|"]
    test_domain = "clean_texture_scratch_v4_unfiltered_random"
    for arm in ALL_ARMS:
        values = result["paired"]["test"][arm]["domains"][test_domain]
        lines.append(f"| {labels[arm]} | {values['mean_mae']:.6f} | {values['mean_mse']:.6f} | {values['mean_pearson']:.4f} |")
    lines += ["", "## 223张真实照片弱标签检查", "", "| 方法 | 图像级AUROC | 近干净平均α | 近干净>0.1覆盖率 | 明显破损Top1%响应 |", "|---|---:|---:|---:|---:|"]
    for arm in ALL_ARMS:
        values = result["real_test"][arm]; clean = values["classes"]["clean_near"]; damaged = values["classes"]["damaged_obvious"]
        lines.append(f"| {labels[arm]} | {values['weak_image_auc']:.4f} | {clean['mean_alpha']:.5f} | {clean['mean_coverage_gt_0_1']:.5f} | {damaged['mean_top1pct']:.5f} |")
    lines += [
        "", "真实照片只有弱图像级标签，没有像素级真值；AUROC用于比较响应分布，不能当成划痕像素准确率。",
        "", "## 资源", "", f"三组训练总耗时 {runtime['total_seconds']:.1f} 秒，评价耗时 {evaluation['seconds']:.1f} 秒；下载 0。",
    ]
    (OUT / "experiment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("report written", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "evaluate", "report"))
    {"prepare": prepare, "train": train, "evaluate": evaluate, "report": report}[parser.parse_args().action]()
