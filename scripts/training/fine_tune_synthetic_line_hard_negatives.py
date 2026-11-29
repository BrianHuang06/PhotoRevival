"""Fine-tune the archived synthetic-line decoder on source-disjoint structural controls.

Run prepare, mine, train. Evaluation and threshold selection are separate so the
34 reserved photo sources cannot influence training.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "training"))
from photo_revival.learned_scratch_detection import CHECKPOINT as BASE_CHECKPOINT
from photo_revival.synthetic_line_scratch_detection import (
    LINE_CHECKPOINT, SyntheticLineScratchDetector, _load_line_model,
)
import photo_revival.synthetic_line_scratch_detection as candidate_module
from pilot_mixed_scratch_detector import line_pair
import pilot_mixed_scratch_detector as generator_module

PILOT = ROOT / "artifacts/evaluations/mixed_scratch_pilot_20260915"
RELEASE = ROOT / "data/work/markedimages_v1/releases/texture_v3_512"
OUT = ROOT / "artifacts/evaluations/synthetic_line_hard_negatives_20261022"
SEED = 20261022
STEPS = 300


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def gray(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L")).copy()


def protocol():
    source = read(PILOT / "protocol.json")
    training = source["training"]
    train_sources = {r["source_id"] for r in training}
    train_groups = {r["content_group"] for r in training}
    old_eval_sources = {r["source_id"] for r in source["evaluation"]}
    with (RELEASE / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    validation = [r for r in manifest if r["split"] == "validation"]
    reserved = sorted({r["source_id"] for r in validation} - old_eval_sources)
    assert len(reserved) == 34 and not set(reserved) & train_sources
    rows = []
    for sid in reserved:
        options = [r for r in validation if r["source_id"] == sid]
        assert len(options) == 3 and len({r["clean_path"] for r in options}) == 1
        row = options[0]
        assert row["content_group"] not in train_groups
        path = RELEASE / row["clean_path"]
        assert gray(path).shape == (512, 512)
        rows.append({"source_id": sid, "content_group": row["content_group"],
                     "clean_path": str(path), "clean_sha256": sha(path)})
    return {"schema": "synthetic_line_hard_negatives_v1", "seed": SEED, "steps": STEPS,
            "training_protocol_sha256": sha(PILOT / "protocol.json"),
            "release_manifest_sha256": sha(RELEASE / "manifest.csv"),
            "generator_sha256": sha(generator_module.__file__),
            "candidate_code_sha256": sha(candidate_module.__file__),
            "base_checkpoint_sha256": sha(BASE_CHECKPOINT),
            "parent_line_checkpoint_sha256": sha(LINE_CHECKPOINT),
            "reserved_sources": rows, "reserved_source_count": len(rows),
            "training_source_count": len(train_sources), "training_pairs_with_lines": sum("line_input" in r["files"] for r in training),
            "design": "300 extra decoder-only steps from archived line checkpoint; 200 exact synthetic-line positives and 100 source controls (80 top mined false-positive controls, 20 other controls); 256x256 crops, balanced rotation/flip/inversion; no reserved-source access during mining or training.",
            "limitations": ["Source controls are weak negatives and can contain existing damage",
                            "Reserved backgrounds may have appeared in other historical research",
                            "Pretrained base-model source overlap unknown"]}


def check():
    p = read(OUT / "protocol.json")
    for key, path in (("training_protocol_sha256", PILOT / "protocol.json"),
                      ("release_manifest_sha256", RELEASE / "manifest.csv"),
                      ("generator_sha256", generator_module.__file__),
                      ("candidate_code_sha256", candidate_module.__file__),
                      ("base_checkpoint_sha256", BASE_CHECKPOINT),
                      ("parent_line_checkpoint_sha256", LINE_CHECKPOINT)):
        assert p[key] == sha(path), key
    assert len(p["reserved_sources"]) == 34
    for row in p["reserved_sources"]:
        assert sha(row["clean_path"]) == row["clean_sha256"]
    return p


def prepare():
    assert not OUT.exists(), "Preserve completed or partial run"
    p = protocol()
    OUT.mkdir(parents=True)
    write(OUT / "protocol.json", p)
    records = []
    for i, row in enumerate(p["reserved_sources"], 1):
        clean = gray(row["clean_path"])
        for width in ("thin", "thick"):
            for polarity in ("bright", "dark"):
                sid = f'{row["source_id"]}_{width}_{polarity}'
                seed = int.from_bytes(hashlib.sha256(f"20261022-reserved:{sid}".encode()).digest()[:8], "little")
                damaged, truth, ignore, _ = line_pair(clean, seed, width, polarity)
                assert np.array_equal(damaged[~(truth | ignore)], clean[~(truth | ignore)])
                folder = OUT / "reserved" / sid
                folder.mkdir(parents=True)
                files = {}
                for name, array in (("input", damaged), ("truth", truth.astype(np.uint8) * 255),
                                    ("ignore", ignore.astype(np.uint8) * 255)):
                    path = folder / f"{name}.png"
                    Image.fromarray(array).save(path)
                    files[name] = {"path": str(path), "sha256": sha(path)}
                records.append({"id": sid, "source_id": row["source_id"], "width": width,
                                "polarity": polarity, "seed": seed, "clean_path": row["clean_path"],
                                "clean_sha256": row["clean_sha256"], "files": files})
        if i % 10 == 0:
            print("Frozen reserved sources", i, "/", len(p["reserved_sources"]), flush=True)
    assert len(records) == 136
    write(OUT / "reserved.json", records)
    write(OUT / "status.json", {"status": "prepared", "reserved_sources": 34,
                                "reserved_line_images": len(records)})
    print("Reserved 34 sources, 136 exact synthetic-line masks and 34 controls.", flush=True)


def mine():
    import torch
    torch.set_num_threads(4)
    check()
    assert read(OUT / "status.json")["status"] == "prepared"
    source = read(PILOT / "protocol.json")
    controls = {}
    for row in source["training"]:
        controls.setdefault(row["source_id"], row)
    assert len(controls) == 464
    detector = SyntheticLineScratchDetector(.5)
    ranking = []
    for i, (source_id, row) in enumerate(sorted(controls.items()), 1):
        file = row["files"]["clean"]
        path = Path(file["path"])
        assert sha(path) == file["sha256"]
        image = gray(path)
        response = detector.response(image)
        selected = int(np.count_nonzero(response >= .5))
        ranking.append({"source_id": source_id, "sample_id": row["sample_id"],
                        "clean_path": str(path), "clean_sha256": file["sha256"],
                        "selected_pixels": selected, "fraction": selected / response.size})
        if i % 50 == 0:
            print("Mined controls", i, "/", len(controls), flush=True)
    ranking.sort(key=lambda x: (-x["selected_pixels"], x["source_id"]))
    write(OUT / "mining.json", {"threshold": .5, "training_controls": ranking,
                                "model_checkpoint_sha256": sha(LINE_CHECKPOINT),
                                "reserved_sources_used": False})
    write(OUT / "status.json", {"status": "mined", "controls": len(ranking),
                                "top_selected_pixels": ranking[0]["selected_pixels"]})
    print("Mined", len(ranking), "training-source controls; top selected", ranking[0]["selected_pixels"], flush=True)


def frozen_digest(model, trainable):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name not in trainable:
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train():
    import psutil
    import torch
    import torch.nn.functional as F
    p = check()
    assert read(OUT / "status.json")["status"] == "mined"
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 3 * 2**30:
        raise RuntimeError("GPU unavailable or less than 3 GiB free")
    if psutil.virtual_memory().available < 5 * 2**30:
        raise RuntimeError("Less than 5 GiB RAM available")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    source = read(PILOT / "protocol.json")
    positive = [r for r in source["training"] if "line_input" in r["files"]]
    by_source = {}
    for row in positive:
        by_source.setdefault(row["source_id"], row)
    assert len(by_source) >= 200
    rng = random.Random(SEED)
    positives = rng.sample(sorted(by_source), 200)
    mined = read(OUT / "mining.json")["training_controls"]
    hard = mined[:80]
    other = rng.sample(mined[80:], 20)
    jobs = [{"kind": "line", "row": by_source[s]} for s in positives]
    jobs += [{"kind": "control", "row": r} for r in hard + other]
    rng.shuffle(jobs)
    schedule = []
    for i, job in enumerate(jobs, 1):
        if job["kind"] == "line":
            row = job["row"]
            schedule.append({"step": i, "kind": "line", "source_id": row["source_id"],
                             "sample_id": row["sample_id"], "input": row["files"]["line_input"],
                             "truth": row["files"]["line_truth"], "ignore": row["files"]["line_ignore"],
                             "rotate": rng.randrange(4), "flip": bool(rng.randrange(2)),
                             "invert": bool(rng.randrange(2))})
        else:
            row = job["row"]
            schedule.append({"step": i, "kind": "control", "source_id": row["source_id"],
                             "sample_id": row["sample_id"],
                             "input": {"path": row["clean_path"], "sha256": row["clean_sha256"]},
                             "rotate": rng.randrange(4), "flip": bool(rng.randrange(2)),
                             "invert": bool(rng.randrange(2))})
    assert len(schedule) == STEPS
    write(OUT / "schedule.json", schedule)
    model, provenance = _load_line_model()
    model = copy.deepcopy(model)
    # Same trainable decoder prefixes as the archived line-only run.
    from pilot_bopbtl_detector import PREFIXES as ORIGINAL_PREFIXES
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(ORIGINAL_PREFIXES))
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.requires_grad_(False)
    names = {name for name, value in model.named_parameters() if value.requires_grad}
    assert sum(value.numel() for value in model.parameters() if value.requires_grad) == 922753
    initial = {name: value.detach().clone() for name, value in model.named_parameters() if name in names}
    before = frozen_digest(model, names)
    model.to("cuda").eval()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5,
                                   weight_decay=.0001)
    scaler = torch.amp.GradScaler("cuda")
    started = time.perf_counter()
    logs = []
    write(OUT / "status.json", {"status": "training", "step": 0})
    try:
        for job in schedule:
            inp = job["input"]
            assert sha(inp["path"]) == inp["sha256"]
            image = gray(inp["path"])
            if job["kind"] == "line":
                truth, ignore = job["truth"], job["ignore"]
                assert sha(truth["path"]) == truth["sha256"] and sha(ignore["path"]) == ignore["sha256"]
                target = gray(truth["path"])
                valid = gray(ignore["path"]) == 0
            else:
                target, valid = np.zeros_like(image), np.ones_like(image, bool)
            image, target, valid = [np.rot90(a, job["rotate"]) for a in (image, target, valid)]
            if job["flip"]:
                image, target, valid = [np.fliplr(a) for a in (image, target, valid)]
            if job["invert"]:
                image = 255 - image
            x = torch.from_numpy(image.copy()).float()[None, None].to("cuda") / 127.5 - 1
            y = torch.from_numpy(target.copy()).float()[None, None].to("cuda") / 255
            weight = torch.from_numpy(valid.copy()).float()[None, None].to("cuda")
            x = F.interpolate(x, (256, 256), mode="bilinear", align_corners=False)
            weight = F.interpolate(weight, (256, 256), mode="area")
            y = F.interpolate(y, (256, 256), mode="area") / weight.clamp_min(1e-8)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            logits = logits.float()
            probs = logits.sigmoid()
            bce = F.binary_cross_entropy_with_logits(logits, y,
                      pos_weight=torch.tensor(3., device="cuda"), reduction="none")
            bce = (bce * weight).sum() / weight.sum().clamp_min(1)
            dice = 1 - (2 * (probs * y * weight).sum() + 1) / ((probs * weight).sum() + (y * weight).sum() + 1)
            loss = bce if job["kind"] == "control" else bce + .5 * dice
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                   1., error_if_nonfinite=True)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            assert scaler.get_scale() >= previous_scale, "Skipped optimizer step"
            logs.append({"step": job["step"], "kind": job["kind"], "source_id": job["source_id"],
                         "loss": float(loss.detach()), "bce": float(bce.detach()),
                         "dice": float(dice.detach()), "grad_norm": float(norm)})
            if job["step"] == 1 or job["step"] % 50 == 0:
                write(OUT / "training_log.json", logs)
                write(OUT / "status.json", {"status": "training", "step": job["step"]})
                print("Training", job["step"], "/", STEPS, "loss", round(logs[-1]["loss"], 4), flush=True)
            if psutil.virtual_memory().available < 4 * 2**30:
                raise RuntimeError("Resource guard: less than 4 GiB RAM")
        torch.cuda.synchronize()
        model.cpu()
        assert frozen_digest(model, names) == before
        tuned = {name: value.detach().clone() for name, value in model.named_parameters() if name in names}
        delta = sum(float((tuned[name] - initial[name]).square().sum()) for name in names) ** .5
        assert delta > 0 and all(torch.isfinite(v).all() for v in tuned.values())
        checkpoint = OUT / "decoder_step300.pt"
        torch.save({"trainable_state": tuned, "base_sha256": sha(BASE_CHECKPOINT),
                    "parent_line_sha256": sha(LINE_CHECKPOINT), "protocol_sha256": sha(OUT / "protocol.json"),
                    "mining_sha256": sha(OUT / "mining.json"), "schedule_sha256": sha(OUT / "schedule.json"),
                    "steps": STEPS, "arm": "line_hard_negatives"}, checkpoint)
        write(OUT / "training_runtime.json", {"status": "complete", "seconds": time.perf_counter() - started,
                                               "steps": STEPS, "positive_steps": 200, "control_steps": 100,
                                               "hard_control_steps": 80, "checkpoint_sha256": sha(checkpoint),
                                               "frozen_state_unchanged": True, "parameter_delta_l2": delta,
                                               "training_sources": len({j["source_id"] for j in schedule}),
                                               "reserved_sources_used": False})
        write(OUT / "status.json", {"status": "trained", "checkpoint_sha256": sha(checkpoint)})
        print("Trained hard-negative candidate", round(time.perf_counter() - started, 1), "seconds", flush=True)
    except Exception as exc:
        write(OUT / "training_log.json", logs)
        write(OUT / "status.json", {"status": "stopped", "step": len(logs),
                                    "error_type": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "mine", "train"))
    {"prepare": prepare, "mine": mine, "train": train}[parser.parse_args().action]()
