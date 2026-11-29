"""Fixed-epoch SegFormer comparison: historical resized backgrounds vs source pixels.

Both arms stop at epoch20. Only thresholds are selected on the new native-crop
development set. The completed historical ignore-conflict endpoint is reused.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import math
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scripts.training import ablate_segformer_data as previous

parent = previous.parent
models, configure = parent.models, parent.configure
read, write, sha, rgb, gray = parent.read, parent.write, parent.sha, parent.rgb, parent.gray
OUT = ROOT / "artifacts/evaluations/segformer_original_pixel_crops_20261024"
ARMS = ("scaled512", "original512")
SEED, EPOCHS = parent.SEED, 20


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def remap_ignore(mask, old_box, native_box):
    """Nearest old-label cell at each original pixel center, with no soft labels."""
    left, top, right, bottom = old_box
    x = np.floor((np.arange(native_box[0], native_box[2]) + .5 - left) * 512 / (right - left)).astype(int)
    y = np.floor((np.arange(native_box[1], native_box[3]) + .5 - top) * 512 / (bottom - top)).astype(int)
    assert x.min() >= 0 and x.max() < 512 and y.min() >= 0 and y.max() < 512
    return mask[y[:, None], x[None, :]].copy()


def pair(clean, job, native_ignore):
    image, truth, invisible = parent.training_pair(clean, job)
    local = np.rot90(native_ignore, job["rotate"])
    if job["flip"]:
        local = np.fliplr(local)
    return image, truth, invisible | (local & ~truth)


def check():
    p = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    assert sha(__file__) == p["training_script_sha256"]
    assert sha(previous.__file__) == p["previous_training_script_sha256"]
    previous.check()
    assert sha(OUT / "sources.json") == p["source_manifest_sha256"]
    assert sha(p["initialization"]["path"]) == p["initialization"]["sha256"]
    assert sha(p["reused_endpoint"]["path"]) == p["reused_endpoint"]["sha256"]
    assert sha(models.__file__) == p["model_implementation_sha256"]
    assert sha(models.lines.__file__) == p["line_models_sha256"]
    return p


def preview(rows):
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    selected = rows[:6] + [r for r in rows if r["audit_id"] in ("T022", "T271", "T537")]
    records = []
    for i, row in enumerate(selected):
        board = Image.new("RGB", (1536, 548), (22, 29, 38))
        draw = ImageDraw.Draw(board)
        for col, title, path in ((0, "历史缩小底图", row["scaled_path"]), (1, "原图直接裁512", row["clean_path"])):
            board.paste(Image.open(path).convert("RGB"), (col * 512, 36))
            draw.text((col * 512 + 5, 6), title, font=font, fill="white")
        image = rgb(row["clean_path"])
        mask = gray(row["ignore_path"]) > 0
        image[mask] = np.rint(.45 * image[mask] + .55 * np.array([255, 130, 0])).astype(np.uint8)
        board.paste(Image.fromarray(image), (1024, 36))
        draw.text((1029, 6), "映射后的训练忽略区", font=font, fill="white")
        path = OUT / "previews" / f'{i:02d}_{Path(row["clean_path"]).stem}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        board.save(path)
        records.append({"source_id": row["source_id"], "path": str(path), "sha256": sha(path)})
    write(OUT / "previews/manifest.json", records)


def prepare():
    import torch
    configure()
    assert not (OUT / "protocol.json").exists(), "Preserve frozen protocol"
    old = previous.check()
    assert read(previous.OUT / "verification.json")["status"] == "passed"
    OUT.mkdir(parents=True, exist_ok=True)
    audit = read(previous.AUDIT / "frozen_audit.json")
    audited = {r["source_id"]: r for r in audit["decisions"]}
    labels = {r["source_id"]: r["audit_id"] for r in read(previous.AUDIT / "manifest.json")["records"]}
    sources, by_split = [], {}
    for split in ("train", "development", "confirmation"):
        refs = old["train"] if split == "train" else parent.base.source_rows(old["evaluation"][split])
        rows = []
        for ref in refs:
            sid = ref["source_id"]
            scaled_path = Path(ref["clean_path"])
            assert sha(scaled_path) == ref["clean_sha256"]
            meta_path = scaled_path.parent.parent / "metadata" / f"{scaled_path.stem}_light.json"
            meta = read(meta_path)
            assert meta["source_id"] == sid and meta["content_group"] == ref["content_group"]
            raw_path = ROOT / "MarkedImages" / meta["source_export_path"]
            raw_sha = sha(raw_path)
            assert raw_sha == meta["source_file_sha256"]
            g = meta["geometry"]
            with Image.open(raw_path) as im:
                original = ImageOps.exif_transpose(im).convert("RGB")
                assert list(original.size) == g["oriented_original_size"]
                old_box = g["crop_box"]
                reconstructed = original.crop(tuple(old_box)).resize((512, 512), Image.Resampling.LANCZOS)
                assert np.array_equal(np.asarray(reconstructed), rgb(scaled_path))
                left = old_box[0] + (old_box[2] - old_box[0] - 512) // 2
                top = old_box[1] + (old_box[3] - old_box[1] - 512) // 2
                box = [left, top, left + 512, top + 512]
                assert box[0] >= old_box[0] and box[1] >= old_box[1] and box[2] <= old_box[2] and box[3] <= old_box[3]
                image = np.asarray(original.crop(tuple(box))).copy()
                assert np.array_equal(image, np.asarray(original)[top:top + 512, left:left + 512])
            clean_path = OUT / "native_backgrounds" / split / scaled_path.name
            clean_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(clean_path)
            native_ignore = remap_ignore(gray(audited[sid]["ignore_path"]) > 0, old_box, box) if sid in audited else np.zeros((512, 512), bool)
            ignore_path = OUT / "native_ignores" / split / scaled_path.name
            ignore_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(native_ignore.astype(np.uint8) * 255).save(ignore_path)
            row = {"source_id": sid, "content_group": ref["content_group"], "split": split,
                   "clean_path": str(clean_path), "clean_sha256": sha(clean_path), "pixel_sha256": digest(image),
                   "scaled_path": str(scaled_path), "scaled_sha256": sha(scaled_path),
                   "original_path": str(raw_path), "original_sha256": raw_sha, "original_size": g["oriented_original_size"],
                   "old_crop_box": old_box, "native_crop_box": box, "metadata_path": str(meta_path), "metadata_sha256": sha(meta_path),
                   "ignore_path": str(ignore_path), "ignore_sha256": sha(ignore_path), "ignore_pixels": int(native_ignore.sum()),
                   "audit_id": labels.get(sid), "old_ignore_path": audited.get(sid, {}).get("ignore_path"), "resize": False}
            rows.append(row)
            sources.append(row)
            if len(sources) % 100 == 0:
                print("Prepared source pixels", len(sources), "/637; old reconstructions and direct crop equality passed", flush=True)
        by_split[split] = rows
    assert [len(by_split[s]) for s in by_split] == [571, 12, 54]
    for key in ("source_id", "content_group", "original_sha256", "pixel_sha256"):
        sets = [{r[key] for r in by_split[s]} for s in by_split]
        assert all(not sets[i] & sets[j] for i in range(3) for j in range(i))
    write(OUT / "sources.json", {"schema": "source_pixel_center512_v1", "rows": sources, "all_637_old_reconstructions_exact": True,
                                "all_637_direct_crops_exact": True, "ignore_mapping": "floor((original_pixel_center-old_crop_origin)*512/old_crop_side); hard nearest label, no positive annotations added"})
    evaluation = {}
    for split in ("development", "confirmation"):
        native = {r["source_id"]: r for r in by_split[split]}
        rows = []
        for old_case in old["evaluation"][split]:
            ref = native[old_case["source_id"]]
            clean = rgb(ref["clean_path"])
            if old_case["control"]:
                image, truth, ignore = clean, np.zeros((512, 512), bool), np.zeros((512, 512), bool)
            elif old_case["group"] in parent.NEW_GROUPS:
                image, truth, ignore = parent.data.fragment_pair(clean, old_case["seed"], old_case["group"])
            else:
                image, truth, ignore = parent.base.line_pair(clean, old_case["seed"], old_case["group"])
            difference = np.max(np.abs(image.astype(np.int16) - clean.astype(np.int16)), axis=2)
            assert np.array_equal(truth, difference >= 3)
            files = {}
            for name, array in (("input", image), ("truth", truth.astype(np.uint8) * 255), ("ignore", ignore.astype(np.uint8) * 255)):
                # Source IDs may contain slashes; retain the historical safe ID hierarchy.
                path = OUT / "inputs" / split / old_case["id"] / f"{name}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(array).save(path)
                files[name] = {"path": str(path), "sha256": sha(path)}
            rows.append({k: old_case[k] for k in ("id", "source_id", "content_group", "group", "control")} |
                        {"seed": old_case.get("seed", 0), "clean_path": ref["clean_path"], "clean_sha256": ref["clean_sha256"], "files": files})
        evaluation[split] = rows
    preview(by_split["train"])
    endpoint = previous.OUT / "conflict_ignore/last.pt"
    saved = torch.load(endpoint, map_location="cpu", weights_only=True)
    assert saved["epoch"] == EPOCHS and len(saved["logs"]) == 11420
    expected = [j for e in range(1, EPOCHS + 1) for _, j in parent.schedule(e, old["train"])]
    assert all(all(log[k] == j[k] for k in j) for log, j in zip(saved["logs"], expected))
    # Replay the first four scaled-background updates and discard them.
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = models.training_mode(previous.load_model(old["initialization"]["path"]))
    optimizer = models.optimizer(model)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.)
    differences = []
    for index, (ref, job) in enumerate(parent.schedule(1, old["train"])):
        if index == 4:
            break
        mask = gray(audited[ref["source_id"]]["ignore_path"]) > 0 if ref["source_id"] in audited else np.zeros((512, 512), bool)
        image, truth, ignore = pair(rgb(ref["clean_path"]), job, mask)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(models.tensor(image, "cuda"))
        loss = parent.loss_value(logits, torch.from_numpy(truth.astype(np.float32))[None, None].cuda(), torch.from_numpy((~ignore).astype(np.float32))[None, None].cuda(), job["control"])
        differences.append(abs(float(loss.detach()) - saved["logs"][index]["loss"]))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        assert scaler.get_scale() >= before
    assert max(differences) < 1e-5
    write(OUT / "preflight.json", {"status": "passed", "reused_epoch": 20, "reused_updates": 11420, "all_jobs_match": True,
                                  "first4_scaled_loss_differences": differences, "replay_tolerance": 1e-5, "preflight_updates_discarded": True,
                                  "old_environment_sha256": sha(previous.OUT / "environment.json"), "GPU": torch.cuda.get_device_name()})
    del model, optimizer, scaler, logits, loss, saved
    gc.collect()
    torch.cuda.empty_cache()
    p = {"schema": "segformer_original_source_pixel_crops_v1", "date": "2026-10-24", "arms": list(ARMS), "seed": SEED, "epochs": EPOCHS,
         "training_script_sha256": sha(__file__), "previous_training_script_sha256": sha(previous.__file__),
         "parent_protocol": str(previous.OUT / "protocol.json"), "parent_protocol_sha256": sha(previous.OUT / "protocol.json"),
         "source_manifest_sha256": sha(OUT / "sources.json"), "initialization": old["initialization"],
         "reused_endpoint": {"path": str(endpoint), "sha256": sha(endpoint), "data_arm": "conflict_ignore", "epoch": 20},
         "model_implementation_sha256": old["model_implementation_sha256"], "line_models_sha256": old["line_models_sha256"],
         "train": by_split["train"], "evaluation": evaluation, "scaled_evaluation": old["evaluation"],
         "real_cohort": read(previous.OUT / "original_resolution_review/cohort.json")["rows"],
         "training": {"updates_each": 11420, "batch": 1, "architecture": "same3449569parameterSegFormerB0", "initialization": "same ImageNet encoder and exact random head state; no scratch warm start",
                      "optimizer_and_schedule": old["training"]["optimizer"], "loss": old["training"]["loss"], "precision": old["training"]["precision"],
                      "ignore": "same17suspected-damage source decisions; mapped from old512coordinates into original crop; visible injected positives override native ignore",
                      "geometry": "scaled: historical center square downsampled512; original: center512inside same square, exact original export pixels, no resizing",
                      "stop": "fixed epoch20 endpoint for BOTH; no checkpoint selection. Only thresholds selected on new native dev; epoch metrics diagnostic"},
         "selection": old["selection"], "rules": {k: v for k, v in old["rules"].items() if k not in ("comparisons", "style_challenge")},
         "native_primary": "new exact injected challenge on original512backgrounds; same old source split, groups and injection seeds",
         "scaled_secondary": "historical scaled challenge at frozen native-dev thresholds; no transfer retuning",
         "limitations": ["Historical571/12/54sources already seen; new pixel crops are not a new blind-source test", "Fixed center crops change field of view and retain higher-frequency original texture; compares preparation pipelines, not a pure resolution-only causal effect",
                         "References remain weak normal: physical damage may be unannotated; synthetic truth covers injected change only", "Mapped ignore regions are assistant judgments, not independent positive scratch labels; only intersecting center regions survive",
                         "Single seed, fixed20epochs, no convergence claim; baseline endpoint reused, AMP replay tolerance1e-5, no whole-trajectory bitwise claim", "Real7original exports qualitative only; never used for training or threshold selection"],
         "product_default_changed": False}
    write(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="utf-8")
    shutil.copyfile(__file__, OUT / "training_script_snapshot.py")
    saved = torch.load(endpoint, map_location="cpu", weights_only=True)
    (OUT / "scaled512").mkdir(exist_ok=True)
    torch.save({"state_dict": saved["state_dict"], "arm": "segformer_b0", "crop_arm": "scaled512", "epoch": 20,
                "protocol_sha256": sha(OUT / "protocol.json"), "source_checkpoint_sha256": sha(endpoint)}, OUT / "scaled512/endpoint.pt")
    write(OUT / "scaled512/runtime.json", {"baseline_reused": True, "epoch": 20, "updates": 11420, "parameters": 3449569, "checkpoint_sha256": sha(OUT / "scaled512/endpoint.pt"), "source_checkpoint_sha256": sha(endpoint)})
    write(OUT / "status.json", {"status": "prepared", "confirmation_opened": False, "product_default_changed": False})
    print("Prepared637direct512pixelcrops, matched20epoch endpoints; native development156/confirmation702", flush=True)


def train():
    import torch
    import psutil
    configure()
    p = check()
    folder = OUT / "original512"
    folder.mkdir(exist_ok=True)
    assert not (folder / "runtime.json").exists(), "Preserve completed training"
    images, ignores = {}, {}
    for row in p["train"]:
        assert sha(row["clean_path"]) == row["clean_sha256"] and sha(row["ignore_path"]) == row["ignore_sha256"]
        images[row["source_id"]] = rgb(row["clean_path"])
        ignores[row["source_id"]] = gray(row["ignore_path"]) > 0
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = models.training_mode(previous.load_model(p["initialization"]["path"]))
    frozen = parent.base.frozen_digest(model)
    encoder_before = next(v for n, v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad).detach().cpu().clone()
    optimizer = models.optimizer(model)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.)
    logs, history, first = [], [], 1
    if (folder / "last.pt").exists():
        saved = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        assert saved["protocol_sha256"] == sha(OUT / "protocol.json")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        logs, history, first = saved["logs"], saved["history"], saved["epoch"] + 1
        torch.set_rng_state(saved["rng_state"])
        torch.cuda.set_rng_state(saved["cuda_rng_state"])
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(first, EPOCHS + 1):
        models.training_mode(model)
        tick, losses = time.perf_counter(), []
        factor = .1 + .9 * (1 + math.cos(math.pi * (epoch - 1) / (EPOCHS - 1))) / 2
        for group, initial_lr in zip(optimizer.param_groups, (3e-5, 3e-4)):
            group["lr"] = initial_lr * factor
        for index, (row, job) in enumerate(parent.schedule(epoch, p["train"]), 1):
            image, truth, ignore = pair(images[row["source_id"]], job, ignores[row["source_id"]])
            x = models.tensor(image, "cuda")
            y = torch.from_numpy(truth.astype(np.float32))[None, None].cuda()
            valid = torch.from_numpy((~ignore).astype(np.float32))[None, None].cuda()
            assert valid.sum() > 0
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            loss = parent.loss_value(logits, y, valid, job["control"])
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            assert scaler.get_scale() >= before, "Skipped AMP update"
            losses.append(float(loss.detach()))
            logs.append({**job, "index": index, "loss": losses[-1], "grad_norm": float(norm), "positive_pixels": int(truth.sum()),
                         "valid_pixels": int((~ignore).sum()), "image_digest": digest(image), "truth_digest": digest(truth), "ignore_digest": digest(ignore)})
            if index == 1 or index % 150 == 0:
                write(OUT / "status.json", {"status": "training", "arm": "original512", "epoch": epoch, "index": index, "epochs": EPOCHS, "per_epoch": 571, "confirmation_opened": False})
                print("original512", epoch, index, "loss", round(losses[-1], 5), flush=True)
            assert torch.cuda.max_memory_reserved() < 6.5 * 2**30 and psutil.virtual_memory().available > 3 * 2**30
        records = parent.evaluate(model, p["evaluation"]["development"])
        choice = parent.select(records)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "threshold": choice["threshold"], "eligible": choice["eligible"], "metrics": choice["metrics"], "seconds": time.perf_counter() - tick, "checkpoint_selection": False})
        write(folder / "learning_curve.json", history)
        write(folder / "training_log.json", logs)
        temporary = folder / "last.tmp.pt"
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "arm": "segformer_b0", "crop_arm": "original512", "protocol_sha256": sha(OUT / "protocol.json"), "logs": logs,
                    "history": history, "rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state()}, temporary)
        temporary.replace(folder / "last.pt")
        print("original512 EPOCH", epoch, "devP/R", round(choice["metrics"]["fragments"]["rates"]["precision"], 4), round(choice["metrics"]["fragments"]["source_macro_recall"], 4), "T", choice["threshold"], "eligible", choice["eligible"], flush=True)
    assert len(logs) == 11420 and parent.base.frozen_digest(model) == frozen
    assert not torch.equal(encoder_before, next(v for n, v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad).detach().cpu())
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "arm": "segformer_b0", "crop_arm": "original512", "epoch": 20,
                "protocol_sha256": sha(OUT / "protocol.json")}, folder / "endpoint.pt")
    write(folder / "runtime.json", {"baseline_reused": False, "epoch": 20, "updates": len(logs), "parameters": sum(v.numel() for v in model.parameters()),
                                  "checkpoint_sha256": sha(folder / "endpoint.pt"), "seconds": time.perf_counter() - started, "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
                                  "encoder_updated": True, "frozen_BN_unchanged": True, "skipped_updates": 0, "stop": "fixed20endpoint_no_checkpoint_selection"})
    write(OUT / "status.json", {"status": "trained", "confirmation_opened": False, "product_default_changed": False})
    print("Native-pixel endpoint trained11420updates; confirmation still unopened", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare", "train"))
    args = ap.parse_args()
    prepare() if args.stage == "prepare" else train()
