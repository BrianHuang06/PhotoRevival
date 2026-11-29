"""Acquire one public checkpoint, audit existing labels, and profile two methods."""
from __future__ import annotations
import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.training import finetune_native512_detector as old
OUT = ROOT / "artifacts/evaluations/native512_method_comparison_20261020"
PREP = OUT / "preparation"
read, write, sha, require = old.read, old.write, old.sha, old.require
REPO = "timm/hrnet_w18_small_v2.ms_in1k"
DEST = ROOT / "models/weights/hrnet_w18_small_v2_ms_in1k"


def weights():
    manifest = DEST / "provenance.json"
    if manifest.exists():
        p = read(manifest)
        for f, digest in p["files_sha256"].items():
            require(sha(DEST / f) == digest, "Changed HRNet asset")
        print(json.dumps(dict(status="cached", revision=p["revision"])), flush=True)
        return
    url = f"https://huggingface.co/api/models/{REPO}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as response:
        meta = json.load(response)
    revision = meta["sha"]
    DEST.mkdir(parents=True, exist_ok=True)
    write(DEST / "remote_metadata.json", meta)
    files = {}
    for name in ("model.safetensors", "config.json", "README.md"):
        source = f"https://huggingface.co/{REPO}/resolve/{revision}/{name}"
        path = DEST / name
        item = next(x for x in meta["siblings"] if x["rfilename"] == name)
        expected_size = item.get("lfs", {}).get("size", item.get("size"))
        expected_sha = item.get("lfs", {}).get("sha256")
        if path.exists():
            require(path.stat().st_size == expected_size, "Existing file size changed")
            if expected_sha:
                require(sha(path) == expected_sha, "Existing checkpoint changed")
            files[name] = sha(path)
            continue
        partial = path.with_suffix(path.suffix + ".partial")
        for attempt in range(3):
            if partial.exists():
                failed = DEST / "failed_downloads" / f"{name}.{time.time_ns()}.partial"
                failed.parent.mkdir(exist_ok=True)
                require(failed.resolve().is_relative_to(DEST.resolve()), "Recovery path escaped weight directory")
                partial.replace(failed)
                print(json.dumps(dict(preserved=str(failed), bytes=failed.stat().st_size,
                                      expected_bytes=expected_size, sha256=sha(failed),
                                      expected_sha256=expected_sha)), flush=True)
            request = urllib.request.Request(source + "?download=true&attempt=" + str(time.time_ns()),
                                             headers={"Accept-Encoding": "identity"})
            with urllib.request.urlopen(request, timeout=180) as response, partial.open("wb") as output:
                headers = dict(response.headers)
                while block := response.read(1024 * 1024):
                    output.write(block)
            actual_sha = sha(partial)
            valid = partial.stat().st_size == expected_size and (not expected_sha or actual_sha == expected_sha)
            write(DEST / f"download_{name}_attempt_{attempt}.json",
                  dict(headers=headers, size=partial.stat().st_size, sha256=actual_sha,
                       expected_size=expected_size, expected_sha256=expected_sha, valid=valid))
            if valid:
                break
        require(valid, "Remote file failed size/digest validation after three downloads")
        partial.replace(path)
        files[name] = sha(path)
        print(json.dumps(dict(downloaded=name, bytes=path.stat().st_size)), flush=True)
    write(manifest, dict(repository=REPO, revision=revision, source="https://huggingface.co/" + REPO,
                         license=meta.get("cardData", {}).get("license"), files_sha256=files,
                         metadata=meta, at=old.prior.base.stamp()))


def audit():
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    p = old.check(inputs=True)
    require(not (PREP / "label_audit.json").exists(), "Label audit exists")
    stats = []
    for i, row in enumerate(p["train"], 1):
        clean = old.native(ROOT / row["clean_path"], rgb=True)
        image = old.native(ROOT / row["degraded_path"], rgb=True)
        raw = old.native(ROOT / row["mask_path"])
        require(np.isin(raw, [0, 255]).all(), "Nonbinary support")
        mask = raw > 0
        require(np.array_equal(clean[~mask], image[~mask]), "Changes outside label")
        delta = np.array(Image.fromarray(image).convert("L"), np.int16) - np.array(Image.fromarray(clean).convert("L"), np.int16)
        changed = np.any(image != clean, axis=2)
        n = int(mask.sum())
        stats.append(dict(id=row["record_id"], source_id=row["source_id"], level=row["level"], support=n,
                          rgb_changed_in_support=int((mask & changed).sum()),
                          dark=int((mask & (delta <= -3)).sum()), bright=int((mask & (delta >= 3)).sum()),
                          weak=int((mask & (np.abs(delta) < 3)).sum()),
                          edge_coverage=p["structure_masks"][row["source_id"]]["coverage"]))
        if i % 400 == 0:
            print(json.dumps(dict(phase="label_audit", done=i, total=len(p["train"]))), flush=True)
    # Sample only training sources, without using any candidate predictions.
    chosen, seen = [], set()
    for category, key in (
        ("dark", lambda r: r["dark"] / r["support"]),
        ("bright", lambda r: r["bright"] / r["support"]),
        ("weak", lambda r: r["weak"] / r["support"]),
        ("structure", lambda r: r["edge_coverage"]),
    ):
        for r in sorted(stats, key=key, reverse=True):
            if r["source_id"] not in seen:
                chosen.append(dict(**r, selection_reason=category))
                seen.add(r["source_id"])
                if sum(x["selection_reason"] == category for x in chosen) == 3:
                    break
    rowmap = {r["record_id"]: r for r in p["train"]}
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 13)
    sheets = []
    for category in ("dark", "bright", "weak", "structure"):
        sheet = Image.new("RGB", (1370, 1000), "#f2f6fa")
        draw = ImageDraw.Draw(sheet)
        draw.text((15, 8), f"Training label review: {category} · reference / damaged / mask / signed change / structure negative", font=font, fill="#173246")
        for i, item in enumerate(x for x in chosen if x["selection_reason"] == category):
            row = rowmap[item["id"]]
            clean = old.native(ROOT / row["clean_path"], rgb=True)
            image = old.native(ROOT / row["degraded_path"], rgb=True)
            mask = old.native(ROOT / row["mask_path"]) > 0
            delta = np.array(Image.fromarray(image).convert("L"), np.int16) - np.array(Image.fromarray(clean).convert("L"), np.int16)
            signed = np.zeros_like(image)
            signed[mask & (delta <= -3)] = [235, 65, 65]
            signed[mask & (delta >= 3)] = [55, 160, 245]
            signed[mask & (np.abs(delta) < 3)] = [245, 200, 50]
            structure = old.native(ROOT / p["structure_masks"][row["source_id"]]["path"]) > 0
            overlay = clean.copy()
            overlay[structure] = np.rint(.55 * clean[structure] + .45 * np.array([235, 110, 20])).astype(np.uint8)
            y = 40 + i * 315
            draw.text((15, y), f'{item["source_id"]} / {item["level"]} · dark {item["dark"]/item["support"]:.1%}, bright {item["bright"]/item["support"]:.1%}, weak {item["weak"]/item["support"]:.1%}', font=small, fill="#173246")
            for j, pixels in enumerate((clean, image, mask.astype(np.uint8) * 255, signed, overlay)):
                sheet.paste(Image.fromarray(pixels).convert("RGB").resize((256, 256), Image.Resampling.NEAREST),
                            (15 + j * 270, y + 28))
        path = PREP / f"labels_{category}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path)
        sheets.append(dict(category=category, path=old.relative(path), sha256=sha(path)))
    totals = {k: sum(r[k] for r in stats) for k in ("support", "rgb_changed_in_support", "dark", "bright", "weak")}
    write(PREP / "label_audit.json", dict(status="passed", train_pairs=len(stats), train_sources=len(seen_sources := {r["source_id"] for r in stats}),
          all_pairs_identical_outside_support=True, totals=totals, rows=stats, reviewed_sample_candidates=chosen,
          sheets=sheets, sampling="Three distinct train sources for each diagnostic rank; no validation or model-response sampling",
          label_semantics="Saved synthetic support remains unchanged. Signed gray change bins are diagnostic proxies, not scratch-type truth.",
          reference_semantics="All paired references are weak preserve-content negatives, not manually verified pristine images.",
          human_review="pending", parent_protocol_sha256=sha(old.OUT / "protocol.json")))
    print(json.dumps(dict(status="passed", train_pairs=len(stats), train_sources=len(seen_sources), totals=totals)), flush=True)


def preflight():
    import numpy as np
    import psutil
    import torch
    from photo_revival import native_damage_models as models
    require(torch.cuda.is_available(), "GPU required")
    p = old.check()
    rows = {r["record_id"]: r for r in p["train"]}
    job = p["schedule"][0]
    row = rows[job["record_id"]]
    results = {}
    for arm in models.ARMS:
        old.setup(cuda=True)
        require(psutil.virtual_memory().available >= 6 * 2**30, "Low available RAM")
        started = time.perf_counter()
        model = models.trainable(models.build(arm)).cuda()
        opt = models.optimizer(model, arm)
        names = [n for n, v in model.named_parameters() if v.requires_grad]
        torch.cuda.reset_peak_memory_stats()
        losses = []
        for negative in (False, True):
            rgb = old.transform(old.native(ROOT / row["clean_path" if negative else "degraded_path"], rgb=True), job)
            x = models.tensor(rgb, arm, "cuda")
            logits = model(x)
            require(tuple(logits.shape) == (1, 1, 512, 512), "Non-native output")
            if negative:
                mask = old.transform(old.native(ROOT / p["structure_masks"][row["source_id"]]["path"]) > 0, job)
                loss = models.losses(logits, structure=torch.from_numpy(mask)[None, None].cuda())
            else:
                truth = old.transform(old.native(ROOT / row["mask_path"]) > 0, job)
                loss = models.losses(logits, truth=torch.from_numpy(truth).float()[None, None].cuda())
            require(bool(torch.isfinite(loss)), "Nonfinite initial loss")
            loss.backward()
            losses.append(float(loss.detach()))
            del loss, logits, x
        norm = torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad], 1., error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        results[arm] = dict(status="passed", seconds=time.perf_counter() - started,
                            allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                            reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
                            parameters=sum(v.numel() for v in model.parameters()),
                            trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
                            trainable_names=names, losses=losses, grad_norm=float(norm), discarded_after_step=True)
        write(PREP / f"preflight_{arm}.json", results[arm])
        require(results[arm]["reserved_GiB"] <= 6.5, "VRAM resource guard")
        print(json.dumps({k: v for k, v in results[arm].items() if k != "trainable_names"} | {"arm": arm}), flush=True)
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()
    write(PREP / "preflight.json", dict(status="passed", arms=results,
          versions={k: importlib.metadata.version(k) for k in ("torch", "torchvision", "timm", "safetensors")},
          device=torch.cuda.get_device_name(), implementation_sha256=sha(Path(models.__file__))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("weights", "audit", "preflight"))
    globals()[parser.parse_args().action]()
