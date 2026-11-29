"""Frozen, source-level oracle-mask repair comparison on BOTH existing datasets.

Uses saved inputs only. Does not train, generate damage, change defaults or download.
Run prepare, preflight, run, report in that order; successful cells are resumable.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import sys
import subprocess
import time
from collections import defaultdict
from contextlib import nullcontext

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import cv2
import numpy as np
import psutil
from PIL import Image, ImageFilter
from skimage.metrics import structural_similarity
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline

OUT = ROOT / "artifacts/evaluations/combined_oracle_repair_20260920"
MANIFEST = ROOT / "data/work/combined_damage_v1/paired_manifest.csv"
BASE = ROOT / "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1"
LORA = ROOT / "models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909/final"
PROMPT = "restore old photo, remove scratches, dust, stains and damage, preserve the original person, clothing and background, natural photographic detail"
METRICS = ("masked_mse", "mse", "psnr_db", "ssim", "outside_input_mae")
VARIANTS = ("input", "telea", "base_hard", "lora_hard", "base_oracle_alpha", "lora_oracle_alpha")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def image(path, mode="RGB"):
    with Image.open(path) as im:
        return im.convert(mode)


def load(row):
    degraded = image(ROOT / row["degraded_path"])
    clean = image(ROOT / row["clean_path"])
    mask = image(ROOT / row["mask_path"], "L")
    alpha = image(ROOT / row["alpha_path"], "L")
    assert degraded.size == clean.size == mask.size == alpha.size
    m, a = np.asarray(mask), np.asarray(alpha)
    assert set(np.unique(m)).issubset({0, 255}) and m.any()
    np.testing.assert_array_equal(m > 0, a > 0)
    assert np.array_equal(np.asarray(degraded)[m == 0], np.asarray(clean)[m == 0])
    return degraded, clean, mask, alpha


def geometry(degraded, mask):
    # Include ALL saved support plus context; scattered damage can force a full frame.
    w, h = degraded.size
    x0, y0, x1, y1 = mask.getbbox()
    margin = math.ceil(32 * max(w, h) / 512)
    box = (max(0, x0 - margin), max(0, y0 - margin), min(w, x1 + margin), min(h, y1 + margin))
    radius = math.ceil(4 * max(w, h) / 512)
    expanded = mask.filter(ImageFilter.MaxFilter(radius * 2 + 1)).crop(box)
    working, fitted = Pipeline._prepare_working_image(degraded.crop(box), 1024)
    generation = Pipeline._mask_to_working(expanded, fitted, working.size)
    return working, generation, fitted, box


def score(clean, output, degraded, mask):
    c, o, d = [np.asarray(v, dtype=np.float64) for v in (clean, output, degraded)]
    m = np.asarray(mask) > 0
    error = (c - o) ** 2
    mse = float(error.mean())
    return dict(masked_mse=float(error[m].mean()), mse=mse,
                psnr_db=float(10 * math.log10(255 ** 2 / mse)) if mse else 99.0,
                ssim=float(structural_similarity(c, o, data_range=255, channel_axis=2)),
                outside_input_mae=float(np.abs(o - d)[~m].mean()) if (~m).any() else None)


def prepare():
    if (OUT / "protocol.json").exists():
        if ARGS.refreeze_memory_fix:
            assert not (OUT / "cells").exists() and not (OUT / "preflight.json").exists(), "Cannot revise after validation or passed preflight"
            p = read(OUT / "protocol.json")
            assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
            script = str(Path(__file__).relative_to(ROOT))
            for name, expected in p["file_hashes"].items():
                if name != script:
                    assert sha(ROOT / name) == expected, name
            shutil.copy2(OUT / "protocol.json", OUT / ("protocol.before_fix_" + sha(OUT / "protocol.json")[:12] + ".json"))
            p["revision"] = "Before validation: isolate model loads in separate processes after RAM guardrail stop; use torch.no_grad instead of inference_mode because CPU offload materializes adapter parameters that PEFT must toggle. All data, numerical parameters, metrics and guardrails unchanged."
            p["file_hashes"][script] = sha(Path(__file__))
            write(OUT / "protocol.json", p)
            (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
        verify()
        print("Existing frozen protocol verified; no new split or duplicate experiment.", flush=True)
        return
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = sorted((r for r in all_rows if r["split"] == "validation"), key=lambda r: r["record_id"])
    sources = {(r["source_dataset"], r["source_id"]) for r in rows}
    assert len(rows) == 213 and len(sources) == 71
    groups = defaultdict(set)
    for r in all_rows:
        groups[r["source_content_hash"]].add(r["split"])
    assert all(len(s) == 1 for s in groups.values()), "Cross-split identical sources"
    preflight = [next(r for r in all_rows if r["split"] == "train" and r["source_dataset"] == ds and r["level"] == "medium") for ds in sorted({r["source_dataset"] for r in rows})]
    deps = [Path(__file__), MANIFEST, ROOT / "src/photo_revival/two_stage_restoration.py"]
    deps += list(LORA.glob("*.json")) + list(LORA.glob("*.safetensors"))
    deps += list(BASE.rglob("*.json")) + list(BASE.rglob("*.fp16.safetensors")) + list(BASE.rglob("*.txt"))
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in deps}
    geometries = []
    for r in rows + preflight:
        d, c, m, a = load(r)
        for key in ("clean_path", "degraded_path", "mask_path", "alpha_path"):
            if r[key] not in hashes:
                hashes[r[key]] = sha(ROOT / r[key])
        _, _, fitted, box = geometry(d, m)
        geometries.append(dict(record_id=r["record_id"], crop=list(box), fitted=list(fitted),
                               crop_fraction=(box[2] - box[0]) * (box[3] - box[1]) / (d.width * d.height),
                               mask_fraction=float((np.asarray(m) > 0).mean())))
    protocol = dict(status="locked_before_inference", samples=rows, preflight_train=preflight, file_hashes=hashes,
                    methods=list(VARIANTS), fixed=dict(seed=42, strength=0.40, steps=30, guidance=7.5, long_side=1024, prompt=PROMPT),
                    geometry="All saved mask support bounding box plus 32/512 source-long-side margin; generation dilation radius ceil(4*source-long-side/512); exact hard mask final writeback.",
                    telea="Native resolution, undilated saved binary mask, radius 3 pixels; practical traditional baseline, not a compute-matched architecture comparison.",
                    unit="Average three degradation levels within source first. Paired source bootstrap, 10000 draws; pooled bootstrap stratified by dataset. Also report datasets separately and equal-domain mean.",
                    alpha="Saved compositing opacity used ONLY in diagnostic writeback; unavailable for real photographs and not an optimal restoration confidence target.",
                    limitations=["Previously inspected validation set, not a blind test.", "Textures shared with training; source-isolated only.", "One inference seed; confidence intervals cover source sampling, not seed variability.", "Only newly injected texture is ground truth; old target defects remain reference content.", "Normal-region preservation is enforced by writeback, not learned by the model.", "v4 includes broad aging/stains as well as scratches; report domain separately.", "Oracle mask experiment does not measure an automatic end-to-end system."],
                    limits=dict(start_ram_GiB=11, stop_ram_GiB=6, free_disk_GiB=5, gpu_fraction=0.9), downloads=False,
                    geometry_audit=geometries)
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    write(OUT / "status.json", dict(status="prepared", completed_diffusion=0, planned_diffusion=426))
    print(f"Frozen: {len(rows)} validation pairs / {len(sources)} sources; 2 training-only preflight samples; 426 main diffusion calls.", flush=True)


def verify():
    p = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    for name, expected in p["file_hashes"].items():
        assert sha(ROOT / name) == expected, f"Frozen file changed: {name}"
    return p


def resource_check(start=False):
    assert psutil.virtual_memory().available >= (11 if start else 6) * 2**30, "Available RAM below guardrail"
    assert shutil.disk_usage(OUT).free >= 5 * 2**30, "Free disk below 5 GiB"


def setup():
    assert torch.cuda.is_available()
    resource_check(start=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    torch.cuda.set_per_process_memory_fraction(0.9, 0)


def cached_loader(method):
    from diffusers import StableDiffusionXLInpaintPipeline, UNet2DConditionModel
    resource_check(start=True)
    unet = UNet2DConditionModel.from_pretrained(str(BASE / "unet"), torch_dtype=torch.float16, variant="fp16", local_files_only=True, low_cpu_mem_usage=True, use_safetensors=True)
    if method == "lora":
        from peft import PeftModel
        unet = PeftModel.from_pretrained(unet, str(LORA), local_files_only=True)
        adapters = [v for n, v in unet.named_parameters() if "lora_" in n]
        assert adapters and all(bool(torch.isfinite(v).all()) for v in adapters)
        assert any(bool(torch.count_nonzero(v)) for v in adapters)
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(str(BASE), unet=unet, text_encoder=None, text_encoder_2=None, tokenizer=None, tokenizer_2=None, torch_dtype=torch.float16, variant="fp16", local_files_only=True, low_cpu_mem_usage=True, use_safetensors=True)
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_tiling()
    pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def unload(pipe):
    pipe.maybe_free_model_hooks()
    pipe.remove_all_hooks()


def infer(pipe, row, embeddings=None):
    resource_check()
    degraded, _, mask, _ = load(row)
    work, gen, fitted, box = geometry(degraded, mask)
    finite_steps, finite_decodes = [], []
    def callback(_pipe, index, timestep, kwargs):
        assert bool(torch.isfinite(kwargs["latents"]).all()), "Nonfinite latent"
        finite_steps.append(index)
        resource_check()
        return {}
    def hook(_module, _args, output):
        assert bool(torch.isfinite(output).all()), "Nonfinite VAE decode"
        finite_decodes.append(list(output.shape))
    handle = pipe.vae.decoder.register_forward_hook(hook)
    kwargs = {"prompt": PROMPT} if embeddings is None else embeddings
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.no_grad():
            raw = pipe(image=work, mask_image=gen, **kwargs, strength=.40, guidance_scale=7.5, num_inference_steps=30,
                       height=work.height, width=work.width, generator=torch.Generator("cuda").manual_seed(42), callback_on_step_end=callback).images[0].convert("RGB")
        assert len(finite_steps) == 12 and finite_decodes
    finally:
        handle.remove()
        pipe.maybe_free_model_hooks()
        torch.cuda.empty_cache()
    generated = degraded.copy()
    generated.paste(Pipeline._to_original(raw, fitted, (box[2] - box[0], box[3] - box[1])), box[:2])
    return generated, dict(seconds=time.monotonic() - started, finite_steps=len(finite_steps), decode_count=len(finite_decodes),
                           peak_gpu_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                           peak_gpu_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
                           available_ram_GiB=psutil.virtual_memory().available / 2**30,
                           process_rss_GiB=psutil.Process().memory_info().rss / 2**30, crop=list(box), working_size=list(work.size))


def preflight():
    p = verify()
    if (OUT / "preflight.json").exists():
        audit = read(OUT / "preflight.json")
        assert audit["passed"] and audit["prompt_cache_sha256"] == sha(OUT / "prompt.pt")
        print("Preflight already passed; no repeated control inference.", flush=True)
        return
    phase = ARGS.phase
    if phase == "all":
        for part in ("standard", "base", "lora"):
            subprocess.run([sys.executable, str(Path(__file__)), "preflight", "--phase", part], check=True)
        controls = [read(OUT / "preflight" / (part + "_control.json")) for part in ("standard", "base", "lora")]
        write(OUT / "preflight.json", dict(passed=True, cached_loader_exact=True, disabled_adapter_equals_base=True, active_adapter_changes_output=True,
                                           prompt_cache_sha256=sha(OUT / "prompt.pt"), controls=controls, selection="Two training samples; not validation and not parameter selection."))
        print("Preflight passed: loader, adapter switching, finite diffusion/decode, geometry and source data.", flush=True)
        return
    setup()
    (OUT / "preflight").mkdir(exist_ok=True)
    row = p["preflight_train"][0]
    control_path = OUT / "preflight" / (phase + "_control.json")
    if control_path.exists():
        control = read(control_path)
        assert control["protocol_sha256"] == sha(OUT / "protocol.json")
        for path, expected in control["hashes"].items():
            assert sha(path) == expected
        print(f"Reusing verified {phase} control.", flush=True)
        return
    if phase == "standard":
        standard = Pipeline(str(BASE), None, device="cuda")
        standard.load_sdxl()
        standard.sdxl_pipe.set_progress_bar_config(disable=True)
        original, stats = infer(standard.sdxl_pipe, row)
        original.save(OUT / "preflight/standard.png")
        with torch.inference_mode():
            encoded = standard.sdxl_pipe.encode_prompt(prompt=PROMPT, device="cuda", do_classifier_free_guidance=True)
        keys = ("prompt_embeds", "negative_prompt_embeds", "pooled_prompt_embeds", "negative_pooled_prompt_embeds")
        embeddings = {k: v.detach().cpu() for k, v in zip(keys, encoded)}
        torch.save(embeddings, OUT / "prompt.pt")
        write(control_path, dict(protocol_sha256=sha(OUT / "protocol.json"), stats=stats,
                                hashes={str(path): sha(path) for path in (OUT / "preflight/standard.png", OUT / "prompt.pt")}))
        standard.cleanup()
        return
    original = image(OUT / "preflight/standard.png")
    embeddings = torch.load(OUT / "prompt.pt", map_location="cpu", weights_only=True)
    control_stats = []
    for method in (phase,):
        pipe = cached_loader(method)
        try:
            for r in p["preflight_train"]:
                result, stats = infer(pipe, r, embeddings)
                dest = OUT / "preflight" / f'{r["record_id"]}_{method}.png'
                dest.parent.mkdir(parents=True, exist_ok=True)
                result.save(dest)
                control_stats.append(dict(control=method, record_id=r["record_id"], **stats))
                if method == "base" and r == row:
                    np.testing.assert_array_equal(np.asarray(original), np.asarray(result))
                    print("Cached prompt/no-encoder loader reproduces standard base pixels exactly.", flush=True)
            if method == "lora":
                with pipe.unet.disable_adapter():
                    disabled, stats = infer(pipe, row, embeddings)
                np.testing.assert_array_equal(np.asarray(disabled), np.asarray(original))
                control_stats.append(dict(control="lora_disabled", **stats))
                assert any(not np.array_equal(np.asarray(image(OUT / "preflight" / f'{r["record_id"]}_base.png')), np.asarray(image(OUT / "preflight" / f'{r["record_id"]}_lora.png'))) for r in p["preflight_train"]), "Adapter has no observable effect"
        finally:
            unload(pipe)
            del pipe
            gc.collect()
            torch.cuda.empty_cache()
    write(control_path, dict(protocol_sha256=sha(OUT / "protocol.json"), stats=control_stats,
                            hashes={str(path): sha(path) for path in (OUT / "preflight").glob(f"*_{phase}.png")}))
    print(f"{phase} preflight passed.", flush=True)


def save_cell(row, variant, output, stats=None):
    degraded, clean, mask, _ = load(row)
    assert output.size == degraded.size
    m = np.asarray(mask) > 0
    np.testing.assert_array_equal(np.asarray(output)[~m], np.asarray(degraded)[~m])
    path = OUT / "predictions" / row["record_id"] / f"{variant}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    output.save(path)
    record = dict(record_id=row["record_id"], source_id=row["source_id"], dataset=row["source_dataset"], level=row["level"], variant=variant,
                  scores=score(clean, output, degraded, mask), output_path=str(path.relative_to(ROOT)), output_sha256=sha(path), stats=stats,
                  protocol_sha256=sha(OUT / "protocol.json"))
    write(OUT / "cells" / row["record_id"] / f"{variant}.json", record)


def complete(row, variant):
    path = OUT / "cells" / row["record_id"] / f"{variant}.json"
    if not path.exists():
        return False
    r = read(path)
    assert r["protocol_sha256"] == sha(OUT / "protocol.json") and sha(ROOT / r["output_path"]) == r["output_sha256"]
    return True


def run():
    p = verify()
    audit = read(OUT / "preflight.json")
    assert audit["passed"] and sha(OUT / "prompt.pt") == audit["prompt_cache_sha256"]
    if ARGS.method == "all":
        for method in ("base", "lora"):
            subprocess.run([sys.executable, str(Path(__file__)), "run", "--method", method], check=True)
        return
    setup()
    started = time.monotonic()
    for row in p["samples"]:
        degraded, _, mask, _ = load(row)
        if not complete(row, "input"):
            save_cell(row, "input", degraded)
        if not complete(row, "telea"):
            restored = cv2.inpaint(np.asarray(degraded), np.asarray(mask), 3, cv2.INPAINT_TELEA)
            save_cell(row, "telea", Image.fromarray(restored))
    embeddings = torch.load(OUT / "prompt.pt", map_location="cpu", weights_only=True)
    done = sum(complete(row, method + "_hard") and complete(row, method + "_oracle_alpha") for row in p["samples"] for method in ("base", "lora"))
    try:
        for method in (ARGS.method,):
            pending = [r for r in p["samples"] if not (complete(r, method + "_hard") and complete(r, method + "_oracle_alpha"))]
            if not pending:
                continue
            pipe = cached_loader(method)
            try:
                for row in pending:
                    write(OUT / "status.json", dict(status="running", completed_diffusion=done, planned_diffusion=426, method=method, record_id=row["record_id"]))
                    degraded, _, mask, alpha = load(row)
                    raw_path = OUT / "predictions" / row["record_id"] / f"{method}_generated.png"
                    raw_meta = raw_path.with_suffix(".json")
                    if raw_meta.exists():
                        meta = read(raw_meta)
                        assert meta["protocol_sha256"] == sha(OUT / "protocol.json") and meta["sha256"] == sha(raw_path)
                        generated, stats = image(raw_path), meta["stats"]
                    else:
                        generated, stats = infer(pipe, row, embeddings)
                        generated.save(raw_path)
                        write(raw_meta, dict(sha256=sha(raw_path), stats=stats, protocol_sha256=sha(OUT / "protocol.json")))
                    for suffix, opacity in (("hard", np.asarray(mask, dtype=np.float64) / 255), ("oracle_alpha", np.asarray(alpha, dtype=np.float64) / 255)):
                        if not complete(row, method + "_" + suffix):
                            a = opacity[..., None]
                            result = np.rint(np.asarray(generated) * a + np.asarray(degraded) * (1 - a)).clip(0, 255).astype(np.uint8)
                            save_cell(row, method + "_" + suffix, Image.fromarray(result), stats)
                    done += 1
                    print(f'[{done}/426] {method} {row["record_id"]}: {stats["seconds"]:.1f}s, peak GPU {stats["peak_gpu_allocated_GiB"]:.2f} GiB', flush=True)
            finally:
                unload(pipe)
                del pipe
                gc.collect()
                torch.cuda.empty_cache()
        verify()
        write(OUT / "status.json", dict(status="inference_complete" if done == 426 else "method_complete", method=ARGS.method, completed_diffusion=done, planned_diffusion=426, elapsed_this_run_seconds=time.monotonic() - started))
    except Exception as error:
        write(OUT / "status.json", dict(status="stopped", completed_diffusion=done, planned_diffusion=426, error=repr(error)))
        raise


def report():
    p = verify()
    records = []
    for row in p["samples"]:
        for variant in VARIANTS:
            assert complete(row, variant), f"Missing {row['record_id']} {variant}"
            records.append(read(OUT / "cells" / row["record_id"] / f"{variant}.json"))
    by_source = defaultdict(list)
    for r in records:
        by_source[r["dataset"], r["source_id"], r["variant"]].append(r)
    source_records = []
    for (ds, src, variant), vals in sorted(by_source.items()):
        assert len(vals) == 3 and len({v["level"] for v in vals}) == 3
        source_records.append(dict(dataset=ds, source_id=src, variant=variant, **{k: float(np.mean([v["scores"][k] for v in vals if v["scores"][k] is not None])) if any(v["scores"][k] is not None for v in vals) else None for k in METRICS}))
    datasets = sorted({r["dataset"] for r in source_records})
    means, contrasts = {}, {}
    for ds in datasets + ["pooled"]:
        selected = [r for r in source_records if ds == "pooled" or r["dataset"] == ds]
        means[ds] = {v: {"n_sources": sum(r["variant"] == v for r in selected), **{k: float(np.mean([r[k] for r in selected if r["variant"] == v and r[k] is not None])) for k in METRICS}} for v in VARIANTS}
        contrasts[ds] = {}
        for method, reference in [(v, "input") for v in VARIANTS if v != "input"] + [("lora_hard", "base_hard"), ("lora_hard", "telea"), ("lora_oracle_alpha", "base_oracle_alpha")]:
            keyed = {(r["dataset"], r["source_id"], r["variant"]): r for r in selected}
            source_ids = sorted({(r["dataset"], r["source_id"]) for r in selected})
            delta = np.array([keyed[a, b, method]["masked_mse"] - keyed[a, b, reference]["masked_mse"] for a, b in source_ids])
            rng = np.random.default_rng(20260920)
            boot = np.zeros(10000)
            for family in sorted({a for a, b in source_ids}):
                ix = [i for i, (a, b) in enumerate(source_ids) if a == family]
                boot += delta[np.asarray(ix)[rng.integers(0, len(ix), (10000, len(ix)))]] .sum(axis=1) / len(source_ids)
            ref_mean = means[ds][reference]["masked_mse"]
            contrasts[ds][method + " minus " + reference] = dict(mean_masked_mse_delta=float(delta.mean()), paired_source_bootstrap_95ci=[float(v) for v in np.quantile(boot, [.025, .975])], source_wins=int((delta < 0).sum()), sources=len(delta), relative_reduction_percent=float(-delta.mean() / ref_mean * 100))
    macro = {v: {k: float(np.mean([means[ds][v][k] for ds in datasets])) for k in METRICS} for v in VARIANTS}
    # Independent integer-error check for every cell, separate from the vectorized scorer.
    max_difference = 0.0
    for r in records:
        row = next(s for s in p["samples"] if s["record_id"] == r["record_id"])
        c = np.asarray(image(ROOT / row["clean_path"]), dtype=np.int64)
        o = np.asarray(image(ROOT / r["output_path"]), dtype=np.int64)
        m = np.asarray(image(ROOT / row["mask_path"], "L")) > 0
        independent = int(np.square(c - o)[m].sum()) / (int(m.sum()) * 3)
        max_difference = max(max_difference, abs(independent - r["scores"]["masked_mse"]))
        assert abs(independent - r["scores"]["masked_mse"]) < 1e-8
        assert r["scores"]["outside_input_mae"] in (0, None)
    stats = [r["stats"] for r in records if r["variant"] in ("base_hard", "lora_hard")]
    result = dict(status="complete", pairs=213, sources=71, diffusion_calls=426, methods=means, equal_domain_mean=macro, contrasts=contrasts,
                  metric_recalculation_max_difference=max_difference, source_records=source_records,
                  resources=dict(total_inference_seconds=sum(s["seconds"] for s in stats), peak_gpu_allocated_GiB=max(s["peak_gpu_allocated_GiB"] for s in stats), peak_gpu_reserved_GiB=max(s["peak_gpu_reserved_GiB"] for s in stats), min_available_ram_GiB=min(s["available_ram_GiB"] for s in stats), output_size_MiB=sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 2**20), limitations=p["limitations"])
    write(OUT / "summary.json", result)
    write(OUT / "records.json", records)
    labels = dict(input="破损输入", telea="传统 Telea", base_hard="基础模型 · 硬掩码", lora_hard="LoRA · 硬掩码", base_oracle_alpha="基础模型 · 真值透明度", lora_oracle_alpha="LoRA · 真值透明度")
    md = ["# 两套现成合成数据：已知破损位置的修复比较", "", "全量验证集：213 对、71 个原照片来源（大数据集 66 个，小数据集 5 个），每个来源三个破损等级。固定种子 42、强度 0.40、30 步设定（实际 12 次去噪）、局部工作长边 1024。", "", "这是已观察验证集上的修复诊断；掩码来自已有合成记录，未测试自动检测。真值透明度写回仅为诊断分支。", ""]
    table_html = []
    for ds, values in means.items():
        md += [f"## {ds}", "", "| 方法 | 破损区域 MSE ↓ | 全图 PSNR ↑ | SSIM ↑ |", "|---|---:|---:|---:|"]
        table_html.append(f"<h2>{html.escape(ds)}</h2><table><tr><th>方法</th><th>破损区域 MSE ↓</th><th>PSNR ↑</th><th>SSIM ↑</th></tr>")
        for v, s in values.items():
            md.append(f'| {labels[v]} | {s["masked_mse"]:.2f} | {s["psnr_db"]:.3f} | {s["ssim"]:.4f} |')
            table_html.append(f'<tr><td>{labels[v]}</td><td>{s["masked_mse"]:.2f}</td><td>{s["psnr_db"]:.3f}</td><td>{s["ssim"]:.4f}</td></tr>')
        table_html.append("</table>")
        md += ["", "LoRA 硬掩码减基础模型的破损区域 MSE：" + json.dumps(contrasts[ds]["lora_hard minus base_hard"], ensure_ascii=False), ""]
    md += ["## 评价边界", ""] + ["- " + x for x in p["limitations"]]
    md += ["", "资源与校验：" + json.dumps(result["resources"], ensure_ascii=False), "", "全部输出重新计算破损区域整数平方误差，与主统计一致；写回后的正常区域与输入逐像素一致。模型和输入文件哈希复核通过。"]
    (OUT / "报告.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    cards = []
    for row in p["samples"]:
        panels = [("干净参考", ROOT / row["clean_path"]), ("已有破损掩码", ROOT / row["mask_path"])] + [(labels[v], OUT / "predictions" / row["record_id"] / f"{v}.png") for v in VARIANTS]
        imgs = "".join(f'<figure><figcaption>{label}</figcaption><a href="{os.path.relpath(path, OUT).replace(chr(92), "/")}"><img loading="lazy" src="{os.path.relpath(path, OUT).replace(chr(92), "/")}"></a></figure>' for label, path in panels)
        cards.append(f'<section><h3>{html.escape(row["record_id"])}</h3><div class="grid">{imgs}</div></section>')
    document = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>213 对已有合成数据修复比较</title><style>body{font:16px system-ui;margin:28px;background:#f6f4ef;color:#25332e}table{border-collapse:collapse}td,th{padding:8px 18px;border-bottom:1px solid #ccc;text-align:left}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}figure{margin:0;background:white;padding:8px}img{width:100%;height:280px;object-fit:contain}section{margin:36px 0}figcaption{padding:6px}h3{overflow-wrap:anywhere}@media(max-width:900px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}</style><h1>213 对已有合成数据 · 已知破损位置的修复比较</h1><p>两套数据，共 71 个原照片来源。所有样本按编号展示。硬掩码为主比较；真值透明度列仅用于诊断，真实照片没有此信息。工作区域覆盖全部破损，分散破损可能需要整张照片。每张图可点开查看原尺寸。</p>' + "".join(table_html) + "".join(cards) + "</html>"
    (OUT / "index.html").write_text(document, encoding="utf-8")
    write(OUT / "status.json", dict(status="complete", completed_diffusion=426, planned_diffusion=426, metric_cells=len(records)))
    print(json.dumps({k: v for k, v in result.items() if k not in ("source_records",)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "run", "report"))
    parser.add_argument("--phase", choices=("all", "standard", "base", "lora"), default="all")
    parser.add_argument("--method", choices=("all", "base", "lora"), default="all")
    parser.add_argument("--refreeze-memory-fix", action="store_true")
    ARGS = parser.parse_args()
    globals()[ARGS.action]()
