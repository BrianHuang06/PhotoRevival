"""Bounded BOPBTL decoder adaptation; local data/weights, frozen paired evaluation.

No production checkpoint is overwritten. Alpha masks supervise injected surface
damage, not a human-labelled scratch category. Run prepare, train, then evaluate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival import learned_scratch_detection as detector

OUT = ROOT / "artifacts/evaluations/bopbtl_decoder_pilot_20260914"
RELEASE = ROOT / "data/work/markedimages_v1/releases/texture_v3_512"
OLD = ROOT / "artifacts/evaluations/scratch_polarity_ablation_20260912"
SEED, STEPS = 20260914, 300
PREFIXES = ("up_path.2.", "up_path.3.", "last.")
STYLES = ("light_abrasion", "dark_emulsion_crack")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image(path, mode="L"):
    with Image.open(path) as im:
        return np.array(im.convert(mode))


def stamp(path):
    return dict(path=str(path), sha256=sha(path))


def link(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        try:
            os.link(source, dest)
        except OSError:
            shutil.copyfile(source, dest)
    assert sha(source) == sha(dest)


def verify(protocol):
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    for path, digest in protocol["dependencies"].items():
        assert sha(path) == digest, f"Changed frozen dependency: {path}"
    seen = set()
    for row in protocol["training"] + protocol["evaluation"]:
        for value in row["files"].values():
            if value["path"] not in seen:
                assert sha(value["path"]) == value["sha256"], value["path"]
                seen.add(value["path"])


def prepare():
    if OUT.exists():
        raise RuntimeError(f"Preserve existing experiment: {OUT}")
    from photo_revival.training.manifest import load_manifest
    print("Validating all 1,911 local pairs and source/content/decoded-pixel splits...", flush=True)
    splits = load_manifest(RELEASE / "manifest.csv", allow_assistant_visual=True)
    assert not splits["test"]
    old = read(OLD / "protocol.json")
    assert sha(OLD / "protocol.json") == (OLD / "protocol.sha256").read_text().strip()
    assert read(OLD / "status.json")["status"] == "complete"
    excluded_ids = {r[k] for r in old["inputs"] for k in ("source_id", "content_group") if k in r}
    excluded_hashes = {r["source_sha256"] for r in old["inputs"]}
    metadata = {}
    for split in ("train", "validation"):
        for row in splits[split]:
            metadata[row.sample_id] = read(row.metadata_path)
    eligible = lambda r: (metadata[r.sample_id]["degradation"]["operation"]["kind"] in STYLES
                         and r.source_id not in excluded_ids and r.content_group not in excluded_ids
                         and metadata[r.sample_id]["source_file_sha256"] not in excluded_hashes)
    valid_pool = [r for r in splits["validation"] if eligible(r)]
    source_ids = sorted({r.source_id for r in valid_pool}, key=lambda s: hashlib.sha256(f"{SEED}:{s}".encode()).hexdigest())[:24]
    assert len(source_ids) == 24
    valid = [r for r in valid_pool if r.source_id in source_ids]
    val_textures = {metadata[r.sample_id]["degradation"]["texture"]["sha256"] for r in valid}
    train = [r for r in splits["train"] if eligible(r)
             and metadata[r.sample_id]["degradation"]["texture"]["sha256"] not in val_textures]
    assert len(train) >= 200
    assert not ({r.source_id for r in train} & set(source_ids))
    assert not ({r.content_group for r in train} & {r.content_group for r in valid})
    assert not ({r.clean_sha256 for r in train} & {r.clean_sha256 for r in valid})
    assert not ({metadata[r.sample_id]["degradation"]["texture"]["sha256"] for r in train} & val_textures)

    def pack(row):
        meta = metadata[row.sample_id]
        alpha = RELEASE / meta["local_alpha_path"]
        clean, damaged = image(row.clean_path, "RGB"), image(row.degraded_path, "RGB")
        mask, a = image(row.mask_path), image(alpha)
        assert np.array_equal(mask > 0, a > 0)
        assert np.array_equal(clean[mask == 0], damaged[mask == 0])
        return dict(sample_id=row.sample_id, source_id=row.source_id, content_group=row.content_group,
                    split=row.split, kind="texture", style=meta["degradation"]["operation"]["kind"],
                    level=meta["degradation"]["level"], texture_sha256=meta["degradation"]["texture"]["sha256"],
                    files=dict(input=stamp(row.degraded_path), clean=stamp(row.clean_path),
                               truth=stamp(row.mask_path), alpha=stamp(alpha), metadata=stamp(row.metadata_path)))

    training, evaluation = [pack(r) for r in train], [pack(r) for r in valid]
    for source in source_ids:
        row = next(r for r in evaluation if r["source_id"] == source)
        evaluation.append(dict(sample_id=row["sample_id"].rsplit("_", 1)[0]+"_control", source_id=source,
                               kind="texture_control", files=dict(input=row["files"]["clean"])))
    for old_row in old["inputs"]:
        files = {}
        for name in ("input", "truth", "ignore"):
            if name+"_path" in old_row:
                p = OLD / old_row[name+"_path"]
                assert sha(p) == old_row[name+"_sha256"]
                files[name] = stamp(p)
        evaluation.append(dict(sample_id=old_row["sample_id"], source_id=old_row["source_id"],
                               kind=old_row["kind"], polarity=old_row.get("polarity"),
                               width_class=old_row.get("width_class"), files=files))
    rng = random.Random(SEED)
    order = list(range(len(training)))
    rng.shuffle(order)
    schedule = [dict(step=i+1, training_index=order[i % len(order)], negative=(i % 4 == 3),
                     rotate=rng.randrange(4), flip=bool(rng.randrange(2)), invert=bool(rng.randrange(2)))
                for i in range(STEPS)]
    deps = [Path(__file__), Path(detector.__file__), detector.CHECKPOINT,
            detector.MODEL_DIR / "detection_models/networks.py", detector.MODEL_DIR / "detection_models/antialiasing.py",
            RELEASE / "manifest.csv", ROOT / "src/photo_revival/training/manifest.py", OLD / "protocol.json", OLD / "records.json"]
    protocol = dict(experiment=OUT.name, seed=SEED, steps=STEPS, training=training, evaluation=evaluation,
        schedule=schedule, dependencies={str(p): sha(p) for p in deps},
        supervision="Saved nonzero compositing alpha; injected light abrasion / dark emulsion crack only. Texture shapes also contain speckles/blobs, not scratch-only semantic labels.",
        reviews="Existing assistant_visual target review; no new assistant or human masks. Source controls are not verified clean ground truth.",
        train_config=dict(prefixes=list(PREFIXES), resolution=256, batch_size=1, optimizer="AdamW", lr=3e-5,
                          weight_decay=.0001, loss="BCEWithLogits(pos_weight=3) + 0.5*soft_Dice for nonempty target; BCE only for negative", 
                          negative_fraction=.25, augmentation="90-degree rotations, horizontal flip, intensity inversion, same mask geometry",
                          downsample="512 image bilinear to 256; alpha-support mask area-average to soft 256 target",
                          batchnorm="All running stats and affine parameters frozen; model stays eval, trainable conv gradients enabled",
                          amp="float16 with GradScaler", gradient_clip=1., checkpoint="Final step only; trained parameters only; no optimizer state"),
        selection=dict(validation_sources=source_ids, method="24 eligible validation sources ranked by seeded SHA256 before inference",
                       train_pairs=len(training), train_sources=len({r['source_id'] for r in training}), validation_pairs=len(valid),
                       validation_textures=len(val_textures), source_content_decoded_overlap=0, texture_file_overlap=0,
                       excluded_prior_diagnostic_ids=sorted(excluded_ids), reserved_test_used=False),
        evaluation_config=dict(device="cpu_float32", torch_threads=4, primary_threshold=.4,
                               preprocessing="Identical original BOPBTL global short256/maxlong512 for both checkpoints",
                               modes=["base_original", "base_union", "tuned_original", "tuned_union"],
                               union="max(p(gray),p(255-gray)); same geometry, no tiles or manual ROI", 
                               primary="texture validation pooled-pixel F1, baseline_union vs tuned_union; all other groups diagnostic",
                               selection="No threshold, step, or checkpoint selection using evaluation results",
                               historical="Previous 47 images are a repeatedly viewed development benchmark, not blind test"))
    OUT.mkdir(parents=True)
    shutil.copyfile(__file__, OUT / "training_script_snapshot.py")
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    write(OUT / "status.json", dict(status="prepared", steps=0))
    print(json.dumps(protocol["selection"], indent=2), flush=True)


def train():
    import torch
    import torch.nn.functional as F
    import psutil
    protocol = read(OUT / "protocol.json")
    verify(protocol)
    checkpoint_path = OUT / "decoder_step300.pt"
    if checkpoint_path.exists() or read(OUT / "status.json")["status"] != "prepared":
        raise RuntimeError("Training is single-use; preserve partial/completed experiment.")
    if not torch.cuda.is_available():
        raise RuntimeError("This pilot requires the local CUDA GPU.")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    if free < 4 * 1024**3 or psutil.virtual_memory().available < 6 * 1024**3:
        raise RuntimeError("Insufficient currently available GPU or system memory; nothing trained.")
    model, provenance = detector._load_model()
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(PREFIXES))
    # Freeze all BatchNorm parameters as well as their running statistics.
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.requires_grad_(False)
    names = {name for name, p in model.named_parameters() if p.requires_grad}
    initial = {name: p.detach().clone() for name, p in model.named_parameters() if name in names}
    def frozen_digest():
        digest = hashlib.sha256()
        for name, value in model.state_dict().items():
            if name not in names:
                digest.update(name.encode())
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()
    frozen_before = frozen_digest()
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    model.to("cuda").eval()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5, weight_decay=.0001)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    training, log = protocol["training"], []
    started = time.perf_counter()
    rss_peak, available_min = 0, psutil.virtual_memory().available
    write(OUT / "status.json", dict(status="training", steps=0))
    print(f"Trainable {param_count:,} / {total_count:,} parameters; 300 fixed steps, batch 1, 256 px", flush=True)
    for job in protocol["schedule"]:
        row = training[job["training_index"]]
        gray = image(row["files"]["clean" if job["negative"] else "input"]["path"])
        mask = np.zeros_like(gray) if job["negative"] else image(row["files"]["truth"]["path"])
        gray, mask = np.rot90(gray, job["rotate"]), np.rot90(mask, job["rotate"])
        if job["flip"]:
            gray, mask = np.fliplr(gray), np.fliplr(mask)
        if job["invert"]:
            gray = 255-gray
        x = torch.from_numpy(gray.copy()).float()[None, None].to("cuda") / 127.5 - 1
        y = torch.from_numpy(mask.copy()).float()[None, None].to("cuda") / 255
        x = F.interpolate(x, (256, 256), mode="bilinear", align_corners=False)
        y = F.interpolate(y, (256, 256), mode="area")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(x)
        logits = logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(3., device="cuda"))
        probs = logits.sigmoid()
        dice = 1 - (2*(probs*y).sum()+1) / (probs.sum()+y.sum()+1)
        loss = bce if job["negative"] else bce + .5*dice
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss; halt without a final checkpoint.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        assert scaler.get_scale() >= scale_before, "Optimizer update skipped; do not mislabel step count."
        rss_peak = max(rss_peak, psutil.Process().memory_info().rss)
        available_min = min(available_min, psutil.virtual_memory().available)
        entry = dict(step=job["step"], sample_id=row["sample_id"], negative=job["negative"],
                     loss=float(loss.detach()), bce=float(bce.detach()), dice_loss=float(dice.detach()), grad_norm=float(norm),
                     elapsed_seconds=time.perf_counter()-started)
        log.append(entry)
        if job["step"] == 1 or job["step"] % 25 == 0:
            write(OUT / "training_log.json", log)
            write(OUT / "status.json", dict(status="training", steps=job["step"], seconds=entry["elapsed_seconds"]))
            print(f"[{job['step']}/300] loss={entry['loss']:.4f}; GPU peak={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB; {entry['elapsed_seconds']:.1f}s", flush=True)
        if torch.cuda.max_memory_reserved() > 6.5*1024**3 or available_min < 4*1024**3:
            raise RuntimeError("Resource guard reached; no additional training launched.")
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    model.cpu()
    assert frozen_digest() == frozen_before, "Frozen weights or BatchNorm buffers changed"
    tuned = {name: value.detach().cpu().clone() for name, value in model.named_parameters() if name in names}
    delta_l2 = sum(float((tuned[name]-initial[name]).square().sum()) for name in names)**.5
    assert delta_l2 > 0 and all(torch.isfinite(t).all() for t in tuned.values())
    torch.save(dict(trainable_state=tuned, base_sha256=provenance["weights_sha256"],
                    protocol_sha256=sha(OUT / "protocol.json"), steps=STEPS), checkpoint_path)
    write(OUT / "training_runtime.json", dict(steps=STEPS, seconds=elapsed, gpu=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__), trainable_parameters=param_count, total_parameters=total_count,
        peak_gpu_allocated_bytes=allocated, peak_gpu_reserved_bytes=reserved, sampled_peak_rss_bytes=rss_peak,
        sampled_min_available_ram_bytes=available_min, frozen_state_sha256=frozen_before,
        frozen_state_unchanged=True, parameter_delta_l2=delta_l2, checkpoint=stamp(checkpoint_path),
        checkpoint_bytes=checkpoint_path.stat().st_size, unique_positive_pairs=len({e['sample_id'] for e in log if not e['negative']}),
        negative_steps=sum(e['negative'] for e in log), base_provenance=provenance))
    write(OUT / "training_log.json", log)
    write(OUT / "status.json", dict(status="trained", steps=STEPS))
    print(f"Training complete: {elapsed:.1f}s, compact checkpoint {checkpoint_path.stat().st_size/1024**2:.2f} MiB", flush=True)


def score(mask, row):
    pred = mask > 0
    result = dict(coverage=float(pred.mean()))
    if "truth" in row["files"]:
        truth = image(row["files"]["truth"]["path"]) > 0
        valid = image(row["files"]["ignore"]["path"]) == 0 if "ignore" in row["files"] else np.ones_like(truth)
        tp, fp, fn = [int(a.sum()) for a in (pred & truth & valid, pred & ~truth & valid, ~pred & truth & valid)]
        result.update(tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1), f1=2*tp/max(2*tp+fp+fn, 1))
    return result


def evaluate():
    import torch
    protocol = read(OUT / "protocol.json")
    verify(protocol)
    assert read(OUT / "status.json")["status"] == "trained", "Evaluation runs once after training"
    torch.set_num_threads(4)
    model, provenance = detector._load_model()
    model.cpu().float().eval().requires_grad_(False)
    runtime = read(OUT / "training_runtime.json")
    assert sha(runtime["checkpoint"]["path"]) == runtime["checkpoint"]["sha256"]
    checkpoint = torch.load(runtime["checkpoint"]["path"], map_location="cpu", weights_only=True)
    assert checkpoint["base_sha256"] == provenance["weights_sha256"]
    assert checkpoint["protocol_sha256"] == sha(OUT / "protocol.json")
    old_records = {r["sample_id"]: r for r in read(OLD / "records.json")}
    rows = protocol["evaluation"]
    records = [dict(sample_id=r["sample_id"], source_id=r["source_id"], kind=r["kind"],
                    style=r.get("style"), level=r.get("level"), polarity=r.get("polarity"),
                    width_class=r.get("width_class"), outputs={}) for r in rows]
    (OUT / "masks").mkdir(exist_ok=True)
    (OUT / "inputs").mkdir(exist_ok=True)
    for row in rows:
        link(row["files"]["input"]["path"], OUT / "inputs" / (row["sample_id"]+".png"))
    started = time.perf_counter()
    exact = 0
    for checkpoint_name in ("base", "tuned"):
        if checkpoint_name == "tuned":
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in checkpoint["trainable_state"]:
                        param.copy_(checkpoint["trainable_state"][name])
            assert len(checkpoint["trainable_state"]) > 0
        for i, (row, record) in enumerate(zip(rows, records)):
            gray = image(row["files"]["input"]["path"])
            p = detector.LearnedScratchDetector._predict(model, gray)
            q = detector.LearnedScratchDetector._predict(model, 255-gray)
            for mode, probability in (("original", p), ("union", np.maximum(p, q))):
                mask = (probability >= .4).astype(np.uint8)*255
                name = checkpoint_name+"_"+mode
                target = OUT / "masks" / f"{row['sample_id']}_{name}.png"
                Image.fromarray(mask).save(target)
                record["outputs"][name] = dict(mask_path=str(target.relative_to(OUT)), mask_sha256=sha(target), scores=score(mask, row))
                if checkpoint_name == "base" and row["sample_id"] in old_records:
                    prior = OLD / old_records[row["sample_id"]]["outputs"][mode]["mask_path"]
                    np.testing.assert_array_equal(mask, image(prior))
                    exact += 1
            if i == 0 or (i+1) % 10 == 0 or i+1 == len(rows):
                write(OUT / "records.json", records)
                write(OUT / "status.json", dict(status="evaluating", checkpoint=checkpoint_name, completed=i+1, total=len(rows), steps=STEPS))
                print(f"{checkpoint_name} [{i+1}/{len(rows)}] {time.perf_counter()-started:.1f}s", flush=True)
    assert exact == 94
    write(OUT / "records.json", records)
    write(OUT / "evaluation_runtime.json", dict(seconds=time.perf_counter()-started, baseline_previous_masks_exact=exact,
                                               device="cpu_float32", images=len(rows), masks=4*len(rows)))
    write(OUT / "status.json", dict(status="complete", steps=STEPS, images=len(rows), masks=4*len(rows)))
    print("Evaluation complete. All 94 historical baseline masks match exactly.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "evaluate"))
    args = parser.parse_args()
    {"prepare": prepare, "train": train, "evaluate": evaluate}[args.action]()
