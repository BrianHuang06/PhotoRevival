"""Frozen follow-up: original Hybrid rules with/without local SwinIR preprocessing."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image

import compare_legacy_scratch as previous

ROOT = previous.ROOT
PREV = previous.OUT
OUT = ROOT / "artifacts/evaluations/scratch_swinir_hybrid_20260913"
NEW_MODES = ("hybrid_direct", "hybrid_resize_control", "hybrid_swinir")
MODES = previous.MODES + NEW_MODES
WEIGHTS = ROOT / "models/weights/realesrgan_s4_swinir_100k.pth"
SWINIR_SOURCE = ROOT / "third_party/DiffBIR/diffbir/model/swinir.py"
HYBRID_SOURCE = ROOT / "src/photo_revival/hybrid_restoration_pipeline.py"
MODEL_ARGS = dict(img_size=64, patch_size=1, in_chans=3, embed_dim=180,
                  depths=[6]*8, num_heads=[6]*8, window_size=8, mlp_ratio=2,
                  sf=8, img_range=1., upsampler="nearest+conv", resi_connection="1conv",
                  unshuffle=True, unshuffle_scale=8)
read, write, sha = previous.read, previous.write, previous.sha


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    assert not target.exists(), target
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def prepare():
    assert not OUT.exists(), "Existing experiment is protected; use run/report to resume."
    previous.verify_protocol()
    old = read(PREV / "protocol.json")
    assert read(PREV / "status.json")["status"] == "complete"
    assert WEIGHTS.is_file()
    OUT.mkdir(parents=True)
    for folder in ("masks", "raw_masks", "native_masks", "preprocessed", "source_snapshot"):
        (OUT / folder).mkdir()
    items, records, storage = copy.deepcopy(old["inputs"]), read(PREV / "records.json"), []
    for item in items:
        for key in ("input_path", "truth_path", "ignore_path", "alpha_path"):
            if item.get(key):
                storage.append(dict(path=item[key], method=link(PREV / item[key], OUT / item[key])))
    for record in records:
        for output in record["outputs"].values():
            for key in ("mask_path", "raw_path"):
                assert sha(PREV / output[key]) == output[key.replace("path", "sha256")]
                storage.append(dict(path=output[key], method=link(PREV / output[key], OUT / output[key])))
        record["hybrid_followup"] = {}
    files = [Path(__file__).resolve(), Path(previous.__file__).resolve(), SWINIR_SOURCE, HYBRID_SOURCE,
             ROOT / "src/photo_revival/paths.py", WEIGHTS, PREV / "protocol.json", PREV / "records.json"]
    hashes = {str(p): sha(p) for p in files}
    for path in files[:4]:
        shutil.copy2(path, OUT / "source_snapshot" / (path.name + ".txt"))
    protocol = dict(experiment=OUT.name, created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), inputs=items,
                    frozen_hashes=hashes, new_modes=list(NEW_MODES), reference_modes=list(previous.MODES),
                    model=dict(path=str(WEIGHTS), arguments=MODEL_ARGS, strict_state_dict=True,
                               device="cuda", dtype="float32 parameters; original CUDA autocast forward",
                               source="existing DiffBIR SwinIR checkpoint, not a scratch segmentation network"),
                    rules=dict(method="unchanged HybridRestorationPipeline.generate_adaptive_mask",
                               mask_type="auto", threshold=.3, native_size=[512, 512],
                               mapping="nearest resize raw mask to original common working size, then raw>=128",
                               secondary="raw>0; expose blurred-mask/fallback sensitivity"),
                    branches={"hybrid_direct": "original rule function on frozen working image",
                              "hybrid_resize_control": "original run_stage1 with torch.nn.Identity, then same rule function",
                              "hybrid_swinir": "original run_stage1 with local pretrained SwinIR, then same rule function"},
                    inference="Original run_stage1: enlarge short side to512 only when smaller, bicubic; reflect-pad to64, crop pad, uint8 truncate. No tiling, no SDXL.",
                    preflight="First frozen real input; check numerical finiteness, dimensions and GPU memory before continuing same fixed run.",
                    limitations=["Same previously seen 8 development sources with 4 synthetic variants; not an untouched test.",
                                 "GT contains newly injected visible scratches only; existing damage outside GT is counted as FP.",
                                 "Real images have no pixel truth; source control coverage is not a true FPR.",
                                 "Old Hybrid rules distort input to512x512; retain this behavior, map back to common coordinates.",
                                 "SwinIR can remove an injected scratch before rule detection; a lower recall then does not alone indicate worse restoration.",
                                 "This evaluates mask localization only; does not run or evaluate subsequent SDXL restoration.",
                                 "All new thresholds fixed before inference, no assistant masks or per-image adjustments.",
                                 "Legacy rule fallback can return uniform gray values; retained and exposed by secondary metric.",
                                 "Previous reference timings used different hardware loads; no strict speed ranking."])
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="utf-8")
    write(OUT / "records.json", records)
    write(OUT / "storage_links.json", storage)
    write(OUT / "status.json", dict(status="prepared", completed_new=0, expected_new=47*3))
    print(f"Prepared {len(items)} inputs, three new branches, eight frozen references.", flush=True)


def verify():
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    p = read(OUT / "protocol.json")
    for path, expected in p["frozen_hashes"].items():
        assert sha(path) == expected, path
    for item in p["inputs"]:
        assert sha(OUT / item["input_path"]) == item["input_sha256"]
        for key in ("truth", "ignore", "alpha"):
            if item.get(key+"_path") and item.get(key+"_sha256"):
                assert sha(OUT / item[key+"_path"]) == item[key+"_sha256"]
    return p


def amend_loader():
    """Archive every format-only correction before any new mask exists."""
    records = read(OUT / "records.json")
    assert all(not any(m in r["outputs"] for m in NEW_MODES) for r in records)
    revision = 1 + len(list(OUT.glob("protocol_revision*.json")))
    p = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    assert any(sha(s) == p["frozen_hashes"][str(Path(__file__).resolve())] for s in (OUT / "source_snapshot").glob(Path(__file__).name+"*"))
    archived = OUT / f"protocol_revision{revision}.json"
    shutil.copy2(OUT / "protocol.json", archived)
    shutil.copy2(OUT / "protocol.sha256", OUT / f"protocol_revision{revision}.sha256")
    p["loader_amendment"] = dict(reason="Loading failed before inference: checkpoint parameters are wrapped in state_dict and have DataParallel module. name prefixes. Unwrap container and strip uniform module. prefix, following the existing production loader; strict loading and parameter tensors unchanged.",
                                new_masks_before_amendment=0, previous_protocol_sha256=sha(archived),
                                time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    p["frozen_hashes"][str(Path(__file__).resolve())] = sha(__file__)
    shutil.copy2(__file__, OUT / "source_snapshot" / (Path(__file__).name+f".revision{revision+1}.txt"))
    write(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="utf-8")
    verify()
    print("Loader-only amendment recorded before inference; original protocol retained.", flush=True)


def score(array, item):
    result = dict(coverage=float(np.mean(array > 0)))
    if item["kind"] == "synthetic":
        truth, ignore = (np.asarray(Image.open(OUT / item[k+"_path"])) for k in ("truth", "ignore"))
        result.update(previous.metrics(array, truth, ignore))
    return result


def save_mask(native, mode, item, seconds):
    assert native.mode == "L" and native.size == (512, 512)
    sid = item["sample_id"]
    native_path = f"native_masks/{sid}_{mode}.png"
    raw_path = f"raw_masks/{sid}_{mode}.png"
    mask_path = f"masks/{sid}_{mode}.png"
    native.save(OUT / native_path)
    raw = np.asarray(native.resize(tuple(item["working_size"]), Image.Resampling.NEAREST))
    mask = (raw >= 128).astype(np.uint8)*255
    Image.fromarray(raw).save(OUT / raw_path)
    Image.fromarray(mask).save(OUT / mask_path)
    return dict(native_path=native_path, native_sha256=sha(OUT / native_path),
                raw_path=raw_path, raw_sha256=sha(OUT / raw_path), mask_path=mask_path,
                mask_sha256=sha(OUT / mask_path), scores=score(mask, item), raw_positive_scores=score(raw, item),
                native_uniform=bool(np.ptp(np.asarray(native)) == 0),
                cost=dict(seconds=seconds, reused=False))


def run(limit=None):
    p = verify()
    import torch
    import psutil
    from photo_revival.hybrid_restoration_pipeline import HybridRestorationPipeline
    assert torch.cuda.is_available(), "This frozen run requires CUDA; no silent CPU fallback."
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.manual_seed(20260913)
    torch.backends.cudnn.benchmark = False
    spec = importlib.util.spec_from_file_location("followup_swinir", SWINIR_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.SwinIR(**p["model"]["arguments"])
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    if all(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval().to("cuda")
    hybrid = HybridRestorationPipeline(sdxl_model_path="", swinir_model_path=str(WEIGHTS), device="cuda")
    forward_audit = {}

    def check_forward(_model, args, result):
        assert tuple(args[0].shape) == tuple(result.shape)
        assert bool(torch.isfinite(result).all()), "Nonfinite SwinIR output"
        forward_audit.update(input_shape=list(args[0].shape), output_shape=list(result.shape), dtype=str(result.dtype), finite=True)

    hook = model.register_forward_hook(check_forward)
    records = read(OUT / "records.json")
    lookup = {i["sample_id"]: i for i in p["inputs"]}
    invocations = read(OUT / "runtime.json") if (OUT / "runtime.json").exists() else []
    start, added = time.perf_counter(), 0
    torch.cuda.reset_peak_memory_stats()
    rss_samples, available_samples = [], []
    try:
        for record in records:
            if set(NEW_MODES).issubset(record["outputs"]):
                continue
            if limit is not None and added >= limit:
                break
            item = lookup[record["sample_id"]]
            rgb = Image.open(OUT / item["input_path"]).convert("RGB")
            write(OUT / "status.json", dict(status="running", current=item["sample_id"],
                                            completed_new=sum(sum(m in r["outputs"] for m in NEW_MODES) for r in records), expected_new=141))
            for mode in NEW_MODES:
                if mode in record["outputs"]:
                    continue
                begin = time.perf_counter()
                if mode == "hybrid_direct":
                    source = rgb
                else:
                    hybrid.stage1_model = torch.nn.Identity().to("cuda") if mode == "hybrid_resize_control" else model
                    source = hybrid.run_stage1(rgb)
                    torch.cuda.synchronize()
                    prep_path = f"preprocessed/{item['sample_id']}_{mode}.png"
                    source.save(OUT / prep_path)
                    record["hybrid_followup"][mode] = dict(path=prep_path, sha256=sha(OUT / prep_path), size=list(source.size),
                        stage1_seconds=time.perf_counter()-begin, forward=copy.deepcopy(forward_audit) if mode == "hybrid_swinir" else {"model":"Identity"})
                native = hybrid.generate_adaptive_mask(source, mask_type="auto", threshold=.3)
                elapsed = time.perf_counter()-begin
                record["outputs"][mode] = save_mask(native, mode, item, elapsed)
                write(OUT / "records.json", records)
            assert record["hybrid_followup"]["hybrid_swinir"]["size"] == record["hybrid_followup"]["hybrid_resize_control"]["size"]
            rss_samples.append(psutil.Process().memory_info().rss)
            available_samples.append(psutil.virtual_memory().available)
            added += 1
            done = sum(set(NEW_MODES).issubset(r["outputs"]) for r in records)
            print(f"[{done}/47] {item['sample_id']}: " + ", ".join(f"{m} area={record['outputs'][m]['scores']['coverage']:.2%}" for m in NEW_MODES), flush=True)
    finally:
        hook.remove()
        invocations.append(dict(seconds=time.perf_counter()-start, images_added=added,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            max_sampled_rss_bytes=max(rss_samples, default=0), minimum_sampled_system_available_bytes=min(available_samples, default=0),
            rss_sampling="after each image, not continuous peak", torch=torch.__version__, device=torch.cuda.get_device_name(),
            model_downloaded=False, training=False, sdxl_loaded=False))
        write(OUT / "runtime.json", invocations)
    done = sum(sum(m in r["outputs"] for m in NEW_MODES) for r in records)
    write(OUT / "status.json", dict(status="complete" if done == 141 else "paused_after_preflight", completed_new=done, expected_new=141))
    print(f"New results: {done}/141; runtime: {invocations[-1]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run", "report", "amend-loader"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "amend-loader":
        amend_loader()
    elif args.action == "run":
        run(args.limit)
    else:
        from report_swinir_hybrid import main
        main()
