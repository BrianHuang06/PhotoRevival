"""One frozen, input-stratified BrushNet mask-coverage intervention; 72 new calls.

The completed baseline and all source data remain read-only. The only intervention
is an 8x8-cover generation mask with matching zeroed conditioning RGB. Both
writeback variants retain the baseline's ORIGINAL support and geometry.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import gc
import hashlib
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont
from scripts.evaluation import compare_brushnet_sd15 as baseline

old = baseline.old
OUT = ROOT / "artifacts/evaluations/brushnet_mask_coverage_20261006"
BASELINE = baseline.OUT
SEEDS = (42, 817)
LEVELS = ("light", "medium", "heavy")
LABELS = {"input": "破损输入", "telea": "Telea", "A": "原 SDXL 基础 A",
          "D": "原 SDXL＋LoRA D", "brushnet": "BrushNet 原掩码",
          "cover": "BrushNet 覆盖掩码", "brushnet_single": "原掩码 · 单次写回",
          "cover_single": "覆盖掩码 · 单次写回"}
PRIMARY = ("input", "telea", "A", "D", "brushnet", "cover")
read, write, sha = baseline.read, baseline.write, baseline.sha


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def luminance(image):
    values = np.asarray(image, dtype=np.float64)
    return values @ np.array([.299, .587, .114])


def input_geometry(row):
    # This inference path deliberately never reads the clean target.
    damaged = old.image(ROOT / row["degraded_path"])
    mask = old.image(ROOT / row["mask_path"], "L")
    assert damaged.size == mask.size == (512, 512)
    assert np.isin(np.asarray(mask), (0, 255)).all()
    crop = damaged.crop(row["crop_box"])
    working = crop.resize((512, 512), Image.Resampling.LANCZOS)
    original = mask.crop(row["crop_box"]).resize((512, 512), Image.Resampling.NEAREST)
    generation = old.expand_mask(original)
    a, g = np.asarray(original) > 0, np.asarray(generation) > 0
    tiles = a.reshape(64, 8, 64, 8).any(axis=(1, 3))
    assert a.any() and np.all(g[a]) and np.array_equal(g[::8, ::8], tiles)
    assert np.array_equal(g, np.repeat(np.repeat(tiles, 8, 0), 8, 1))
    conditioning = np.array(working)
    conditioning[g] = 0
    assert not conditioning[g].any()
    assert np.array_equal(conditioning[~g], np.asarray(working)[~g])
    audit = dict(original_coverage=float(a.mean()), generation_coverage=float(g.mean()),
                 coverage_multiplier=float(g.sum() / a.sum()),
                 original_missing_tile_fraction=float((tiles & ~a[::8, ::8]).sum() / tiles.sum()),
                 covered_missing_tile_fraction=0.,
                 known_luminance=float(luminance(working)[~a].mean()))
    return working, original, generation, Image.fromarray(conditioning), audit


def cpu_checks():
    # Off-grid singleton scratches must not disappear under nearest downsampling.
    mask = np.zeros((512, 512), np.uint8)
    mask[7, 7] = 255
    mask[511, 511] = 255
    original = Image.fromarray(mask)
    expanded = old.expand_mask(original)
    assert not (mask[::8, ::8] > 0).any()
    assert (np.asarray(expanded)[::8, ::8] > 0).sum() == 2
    assert (np.asarray(expanded) > 0).sum() == 128
    assert np.array_equal(np.asarray(old.expand_mask(expanded)), np.asarray(expanded))
    for value in (0, 255):
        im = Image.new("L", (512, 512), value)
        assert np.array_equal(np.asarray(im), np.asarray(old.expand_mask(im)))
    return ["off_grid_and_boundary_scratches_preserved", "idempotent_cover",
            "empty_and_full_masks_unchanged"]


def select_sources(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_id"]].append(row)
    features = []
    for source_id, group in sorted(groups.items()):
        assert len(group) == 3 and {r["level"] for r in group} == set(LEVELS)
        audits = [input_geometry(row)[-1] for row in group]
        features.append(dict(source_id=source_id,
            mask_alias_fraction=float(np.mean([r["original_missing_tile_fraction"] for r in audits])),
            known_luminance=float(np.mean([r["known_luminance"] for r in audits]))))
    assert len(features) == 66
    ranked = sorted(features, key=lambda r: (r["mask_alias_fraction"], r["source_id"]))
    selected = []
    for alias_bin in range(3):
        brightness = sorted(ranked[alias_bin * 22:(alias_bin + 1) * 22],
                            key=lambda r: (r["known_luminance"], r["source_id"]))
        for light_bin in range(2):
            cell = brightness[light_bin * 11:(light_bin + 1) * 11]
            for item in cell:
                item["stratum"] = f"alias{alias_bin}_brightness{light_bin}"
                item["selection_hash"] = hashlib.sha256(
                    ("20261006/" + item["source_id"]).encode()).hexdigest()
            chosen = sorted(cell, key=lambda r: r["selection_hash"])[:2]
            selected.extend(r["source_id"] for r in chosen)
    selected = sorted(selected)
    assert len(selected) == len(set(selected)) == 12
    for item in features:
        item["selected"] = item["source_id"] in selected
    chosen_rows = sorted((r for r in rows if r["source_id"] in selected),
                         key=lambda r: (r["source_id"], LEVELS.index(r["level"])))
    return selected, chosen_rows, features


def prepare():
    assert not (OUT / "protocol.json").exists(), "Already frozen: use run/report"
    baseline.guard(start=True)
    checks = cpu_checks()
    bp = baseline.verify(full=True)
    assert read(BASELINE / "status.json")["status"] == "complete"
    assert sha(BASELINE / "protocol.json") == "cdf3bad3ff2ccb7ebf2c5338e0c9e6ccad21686304bc5958a390fd674cbf979b"
    sources, rows, features = select_sources(bp["validation"])
    write(OUT / "selection.json", dict(rule="3 equal mask-alias strata x 2 brightness strata x 2 deterministic SHA256 picks; no model outputs, scores, or clean targets used", all_sources=features))
    paths = {Path(__file__), Path(baseline.__file__), Path(old.__file__),
             BASELINE / "protocol.json", BASELINE / "records.json", BASELINE / "summary.json",
             OUT / "selection.json"}
    ids = {r["record_id"] for r in rows}
    # Freeze the cached comparison files only after the input-only selection.
    for rec in read(BASELINE / "records.json"):
        if rec["record_id"] in ids:
            paths.add(ROOT / rec["image_path"])
    audits = []
    for row in rows:
        working, original, generation, conditioning, audit = input_geometry(row)
        folder = OUT / "inputs" / row["record_id"]
        folder.mkdir(parents=True, exist_ok=True)
        for name, im in (("original_mask", original), ("generation_mask", generation), ("conditioning", conditioning)):
            path = folder / f"{name}.png"
            im.save(path)
            paths.add(path)
        audit.update(record_id=row["record_id"], source_id=row["source_id"], level=row["level"])
        audits.append(audit)
        for seed in SEEDS:
            meta = BASELINE / "predictions" / row["record_id"] / f"{seed}.json"
            rec = read(meta)
            assert rec["protocol_sha256"] == sha(BASELINE / "protocol.json")
            paths.add(meta)
            for path, digest in rec["output_hashes"].items():
                assert sha(ROOT / path) == digest
                paths.add(ROOT / path)
        # New and baseline geometry must agree exactly on the ORIGINAL working support.
        *_, baseline_mask, _ = baseline.geometry(row)
        assert np.array_equal(np.asarray(baseline_mask), np.asarray(original))
        assert np.array_equal(np.asarray(baseline.compose(row, working)),
                              np.asarray(baseline.compose(row, working, single=True)))
    write(OUT / "input_audit.json", audits)
    paths.add(OUT / "input_audit.json")
    protocol = dict(name=OUT.name, created_at=stamp(), sources=sources, validation=rows,
        seeds=list(SEEDS), planned_generations=72, reused_baseline_generations=72,
        prior_protocol_sha256=sha(BASELINE / "protocol.json"), inference=bp["inference"],
        intervention="OR-pool each original 512-workspace 8x8 tile, nearest-repeat to 512. Zero RGB on this generation mask. Upstream nearest latent mask then preserves every touched tile. No vendor edits.",
        writeback="Call the frozen baseline.compose with ORIGINAL mask for both stages. Secondary single-write variant also uses original support. Never use expanded support for scoring or final writeback.",
        selection="12 input-stratified sources, all 3 levels; selection.json records all 66 candidates before inference",
        primary_metric="source-equal mean RGB squared error inside original selected native mask",
        black_proxy="fraction of original-mask pixels with output BT.601 luminance <40 and clean-target luminance >80; threshold fixed before inference, diagnostic proxy only",
        gates={"screening": "both seed means beat damaged input, both seed black-proxy means below original BrushNet, and at least 9/12 source means beat input; visual review still required",
               "telea": "both seed means beat Telea and at least 9/12 source means beat Telea; exploratory eligibility for larger comparison, not a superiority claim",
               "stop": "If screening fails, do not continue BrushNet tuning/training. Complete these 72 calls, report, and stop this configuration."},
        cpu_checks=checks,
        limitations=["Input-stratified 12-source diagnostic subset of an already inspected validation set; not an independent test or prevalence estimate",
            "Coverage expansion also removes more known RGB context: this tests their joint intervention, not nearest interpolation alone",
            "Known synthetic masks; unchanged fixed local crops, no automatic detector/full-photo generalization claim",
            "No training, no new data/degradation, no new model downloads; no guarantee of beating Telea",
            "All raw outputs include the enabled safety checker; flagged results retained",
            "Same mirror BrushNet weights as baseline, not independently verified against author Drive"],
        file_hashes={rel(p):sha(p) for p in sorted(paths)})
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    write(OUT / "status.json", dict(status="prepared", at=stamp(), planned=72))
    print(json.dumps(dict(sources=sources, pairs=len(rows), new_calls=72, protocol_sha256=sha(OUT / "protocol.json"),
        mean_original_coverage=float(np.mean([a["original_coverage"] for a in audits])),
        mean_generation_coverage=float(np.mean([a["generation_coverage"] for a in audits]))), indent=2), flush=True)


def verify(full=True):
    p = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    assert sha(BASELINE / "protocol.json") == p["prior_protocol_sha256"]
    baseline.verify(full=full)
    for path, digest in p["file_hashes"].items():
        assert sha(ROOT / path) == digest, f"Frozen dependency changed: {path}"
    return p


def loader():
    import torch
    import transformers
    baseline.guard(start=True)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.9, 0)
    torch.backends.cudnn.benchmark = False
    Model, Pipeline, Scheduler = baseline.upstream()
    brush, info = Model.from_pretrained(str(baseline.BRUSH), torch_dtype=torch.float16,
        local_files_only=True, low_cpu_mem_usage=True, use_safetensors=True, output_loading_info=True)
    assert not info.get("missing_keys") and not info.get("unexpected_keys") and not info.get("mismatched_keys"), info
    pipe = Pipeline.from_pretrained(str(baseline.BASE), brushnet=brush, torch_dtype=torch.float16,
        variant="fp16", local_files_only=True, low_cpu_mem_usage=True, use_safetensors=True)
    assert pipe.unet.config.in_channels == 4 and pipe.brushnet.config.conditioning_channels == 5
    assert pipe.safety_checker is not None
    pipe.scheduler = Scheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    write(OUT / "loaded_model.json", dict(at=stamp(), loading_info=info, torch=torch.__version__,
        transformers=transformers.__version__, scheduler=dict(pipe.scheduler.config), safety_checker_enabled=True,
        device=torch.cuda.get_device_name(), memory_total_GiB=torch.cuda.get_device_properties(0).total_memory / 2**30))
    return pipe


def infer(pipe, row, seed, p):
    import torch
    _, original, generation, conditioning, audit = input_geometry(row)
    expected = (np.asarray(generation)[::8, ::8] == 0).astype(np.float32)
    original_tiles = (np.asarray(original) > 0).reshape(64, 8, 64, 8).any(axis=(1, 3))
    assert np.array_equal(expected == 0, original_tiles)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    steps, checked, decodes = [], [], []
    min_ram = psutil.virtual_memory().available
    def callback(_pipe, i, t, values):
        nonlocal min_ram
        assert torch.isfinite(values["latents"]).all(), "Nonfinite denoising latent"
        steps.append(i)
        if i % 5 == 0:
            baseline.guard()
            min_ram = min(min_ram, psutil.virtual_memory().available)
        return {}
    def condition_hook(_module, args, kwargs):
        if checked:
            return
        value = kwargs["brushnet_cond"]
        assert value.shape == (2, 5, 64, 64) and torch.isfinite(value).all()
        actual = value[:, -1].detach().float().cpu().numpy()
        assert np.array_equal(actual[0], expected) and np.array_equal(actual[1], expected)
        checked.append(True)
    def decoder_hook(_module, args, output):
        assert torch.isfinite(output).all()
        decodes.append(True)
    h1 = pipe.brushnet.register_forward_pre_hook(condition_hook, with_kwargs=True)
    h2 = pipe.vae.decoder.register_forward_hook(decoder_hook)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        with torch.inference_mode():
            result = pipe(prompt=p["inference"]["prompt"], negative_prompt="", image=conditioning,
                mask=generation.convert("RGB"), height=512, width=512, num_inference_steps=50,
                guidance_scale=7.5, brushnet_conditioning_scale=1.0, guess_mode=False,
                generator=torch.Generator("cuda").manual_seed(seed), callback_on_step_end=callback)
        assert len(steps) == 50 and checked and decodes
        raw = result.images[0].convert("RGB")
        assert raw.size == (512, 512)
        return raw, dict(seconds=time.monotonic()-started, steps=len(steps), mask_condition_checked=True,
            finite_decodes=len(decodes), peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30,
            min_available_ram_GiB=min_ram/2**30, nsfw_flag=bool(result.nsfw_content_detected[0])
            if result.nsfw_content_detected else False, mask_audit=audit)
    finally:
        h1.remove()
        h2.remove()
        pipe.maybe_free_model_hooks()


def black_proxy(output, target, mask):
    support = np.asarray(mask) > 0
    return float(((luminance(output) < 40) & (luminance(target) > 80) & support).sum() / support.sum())


def run():
    p = verify()
    completed = 0
    todo = []
    for row in p["validation"]:
        for seed in SEEDS:
            folder = OUT / "predictions" / row["record_id"]
            meta = folder / f"{seed}.json"
            if meta.exists():
                rec = read(meta)
                assert rec["protocol_sha256"] == sha(OUT / "protocol.json")
                for path, digest in rec["output_hashes"].items():
                    assert sha(ROOT / path) == digest
                completed += 1
            else:
                assert not any((folder / f"{name}_{seed}.png").exists() for name in ("raw", "cover", "cover_single")), "Orphan output: investigate before resume"
                todo.append((row, seed))
    started = time.monotonic()
    write(OUT / "status.json", dict(status="running", pid=os.getpid(), at=stamp(), completed=completed, total=72))
    pipe = loader() if todo else None
    for row, seed in todo:
        raw, stats = infer(pipe, row, seed, p)
        folder = OUT / "predictions" / row["record_id"]
        folder.mkdir(parents=True, exist_ok=True)
        images = {"raw": raw, "cover": baseline.compose(row, raw),
                  "cover_single": baseline.compose(row, raw, single=True)}
        paths = {key: folder / f"{key}_{seed}.png" for key in images}
        for key, path in paths.items():
            images[key].save(path)
        rec = dict(record_id=row["record_id"], source_id=row["source_id"], level=row["level"], seed=seed,
            stats=stats, scores={key:old.scores(row, images[key]) for key in ("cover", "cover_single")},
            outputs={key:rel(path) for key,path in paths.items()},
            output_hashes={rel(path):sha(path) for path in paths.values()},
            protocol_sha256=sha(OUT / "protocol.json"))
        write(folder / f"{seed}.json", rec)
        completed += 1
        write(OUT / "progress.json", dict(completed=completed, total=72, last_record=row["record_id"],
            last_seed=seed, at=stamp(), seconds_last=stats["seconds"], peak_gpu_GiB=stats["peak_gpu_GiB"],
            elapsed_session_seconds=time.monotonic()-started))
        print(f"Mask coverage: {completed}/72; {row['source_id']} {row['level']} seed {seed}; {stats['seconds']:.1f}s", flush=True)
    del pipe
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    verify()
    assert completed == 72
    write(OUT / "status.json", dict(status="generated", completed=completed, at=stamp(), seconds_session=time.monotonic()-started))


def report():
    p = verify()
    assert read(OUT / "status.json")["status"] in {"generated", "complete"}
    rows = {row["record_id"]:row for row in p["validation"]}
    ids = p["sources"]
    records = [r for r in read(BASELINE / "records.json") if r["record_id"] in rows]
    assert len(records) == 360
    generated, raw_proxies = [], []
    new_hashes = 0
    baseline_flags = []
    for row in rows.values():
        for seed in SEEDS:
            rec = read(OUT / "predictions" / row["record_id"] / f"{seed}.json")
            assert rec["protocol_sha256"] == sha(OUT / "protocol.json")
            assert rec["stats"]["steps"] == 50 and rec["stats"]["mask_condition_checked"]
            generated.append(rec)
            for path, digest in rec["output_hashes"].items():
                assert sha(ROOT / path) == digest
                new_hashes += 1
            for arm in ("cover", "cover_single"):
                records.append(dict(record_id=row["record_id"], source_id=row["source_id"], level=row["level"],
                    seed=seed, arm=arm, scores=rec["scores"][arm], image_path=rec["outputs"][arm]))
            prior = read(BASELINE / "predictions" / row["record_id"] / f"{seed}.json")
            if prior["stats"]["nsfw_flag"]:
                baseline_flags.append(dict(source_id=row["source_id"], record_id=row["record_id"], seed=seed))
            target = old.image(ROOT / row["clean_path"]).crop(row["crop_box"]).resize((512,512), Image.Resampling.LANCZOS)
            original = input_geometry(row)[1]
            for arm, path in (("brushnet", prior["outputs"]["raw"]), ("cover", rec["outputs"]["raw"])):
                raw_proxies.append(dict(source_id=row["source_id"], record_id=row["record_id"], seed=seed, arm=arm,
                    black_proxy=black_proxy(old.image(ROOT / path), target, original)))
    assert len(records) == 504 and len(generated) == 72 and new_hashes == 216
    expected = {(rid,a):(1 if a in {"input","telea"} else 2) for rid in rows for a in LABELS}
    assert Counter((r["record_id"],r["arm"]) for r in records) == expected
    for rec in records:
        row = rows[rec["record_id"]]
        d, c, m = old.pair(row)
        output = old.image(ROOT / rec["image_path"])
        selected = np.zeros((512,512), bool)
        x,y,r,b = row["crop_box"]
        selected[y:b,x:r] = np.asarray(m)[y:b,x:r] > 0
        difference = (np.asarray(output,dtype=np.int64)-np.asarray(c,dtype=np.int64))[selected]
        independent_mse = float(np.sum(difference * difference, dtype=np.int64) / difference.size)
        assert abs(independent_mse-rec["scores"]["masked_mse"]) < 1e-9
        assert np.array_equal(np.asarray(output)[~selected],np.asarray(d)[~selected])
        recomputed = old.scores(row, output)
        for key, value in recomputed.items():
            assert (value is None and rec["scores"][key] is None) or (value is not None and abs(value-rec["scores"][key]) < 1e-9), key
        rec["scores"]["black_proxy"] = black_proxy(output.crop(row["crop_box"]),c.crop(row["crop_box"]),m.crop(row["crop_box"]))
    metrics = ("masked_mse", "roi_ssim", "damaged_edge_mae", "black_proxy")
    groups = defaultdict(list)
    for rec in records:
        groups[rec["source_id"],rec["arm"]].append(rec)
    source_means = {key:{m:float(np.mean([r["scores"][m] for r in values if r["scores"][m] is not None]))
                        for m in metrics} for key, values in groups.items()}
    means = {a:{m:float(np.mean([source_means[s,a][m] for s in ids])) for m in metrics} for a in LABELS}
    rng = np.random.default_rng(20261006)
    indices = rng.integers(0,12,(10000,12))
    comparisons = {}
    for arm, ref in (("cover","brushnet"),("cover","input"),("cover","telea"),("cover","A"),("cover","D"),("cover_single","cover")):
        delta = np.array([source_means[s,arm]["masked_mse"]-source_means[s,ref]["masked_mse"] for s in ids])
        comparisons[f"{arm}_minus_{ref}"] = dict(mean_difference=float(delta.mean()),
            source_bootstrap_ci95=np.quantile(delta[indices].mean(axis=1),[.025,.975]).tolist(),
            source_wins=int((delta < 0).sum()), relative_reduction_percent=float(-100*delta.mean()/means[ref]["masked_mse"]))
    per_seed = {str(seed):{a:{m:float(np.mean([r["scores"][m] for r in records if r["arm"]==a and (r["seed"]==seed or r["seed"] is None) and r["scores"][m] is not None]))
                            for m in metrics} for a in LABELS} for seed in SEEDS}
    screening = (all(per_seed[str(s)]["cover"]["masked_mse"] < per_seed[str(s)]["input"]["masked_mse"] and
                     per_seed[str(s)]["cover"]["black_proxy"] < per_seed[str(s)]["brushnet"]["black_proxy"] for s in SEEDS)
                 and comparisons["cover_minus_input"]["source_wins"] >= 9)
    telea_gate = (all(per_seed[str(s)]["cover"]["masked_mse"] < per_seed[str(s)]["telea"]["masked_mse"] for s in SEEDS)
                 and comparisons["cover_minus_telea"]["source_wins"] >= 9)
    coverage = read(OUT / "input_audit.json")
    summary = dict(status="complete", sources=12, pairs=36, new_generations=72, reused_baseline_generations=72,
        verified_metric_records=504, means=means, comparisons=comparisons, per_seed=per_seed,
        by_level={lv:{a:{m:float(np.mean([r["scores"][m] for r in records if r["arm"]==a and r["level"]==lv and r["scores"][m] is not None])) for m in metrics} for a in LABELS} for lv in LEVELS},
        raw_black_proxy={a:float(np.mean([r["black_proxy"] for r in raw_proxies if r["arm"]==a])) for a in ("brushnet","cover")},
        coverage_means={k:float(np.mean([r[k] for r in coverage])) for k in ("original_coverage","generation_coverage","original_missing_tile_fraction","covered_missing_tile_fraction")},
        numerical_screening_passed=screening, numerical_telea_gate_passed=telea_gate,
        decision="Review visuals; no automatic training or expansion" if screening else "Stop this BrushNet configuration; no further tuning/training",
        safety_flag_count=sum(r["stats"]["nsfw_flag"] for r in generated),
        safety_flags=[dict(record_id=r["record_id"], source_id=r["source_id"], seed=r["seed"]) for r in generated if r["stats"]["nsfw_flag"]],
        cached_baseline_safety_flags=baseline_flags,
        seconds_generated=sum(r["stats"]["seconds"] for r in generated),
        peak_gpu_GiB=max(r["stats"]["peak_gpu_GiB"] for r in generated),
        min_available_ram_GiB=min(r["stats"]["min_available_ram_GiB"] for r in generated),
        new_download_bytes=0, limitations=p["limitations"])
    write(OUT / "records.json", records)
    write(OUT / "summary.json", summary)
    write(OUT / "raw_black_proxy.json", raw_proxies)
    write(OUT / "source_metrics.json", [dict(source_id=s,arm=a,**values) for (s,a),values in sorted(source_means.items())])
    build_gallery(p, summary, source_means)
    class Links(HTMLParser):
        def __init__(self):
            super().__init__(); self.images=0; self.checked=0
        def handle_starttag(self,tag,attrs):
            self.images += tag == "img"
            for key,value in attrs:
                if key in {"src","href"} and not value.startswith("#"):
                    resolved=(OUT/value).resolve()
                    assert resolved.is_relative_to((ROOT/"artifacts/evaluations").resolve()) and resolved.is_file(), value
                    self.checked+=1
    links=Links(); links.feed((OUT/"index.html").read_text(encoding="utf-8"))
    assert links.images == 36*13 + 6
    write(OUT / "output_audit.json",dict(passed=True,new_generations=72,raw_and_final_hashes_checked=216,
        metric_records=504,independent_int64_mse_recomputations=504,all_stored_metric_fields_recomputed=504,
        unchanged_outside_original_mask=True,finite_50_step_runs=72,gallery_image_links=links.images,
        gallery_links_checked=links.checked,protocol_sha256=sha(OUT/"protocol.json")))
    write(OUT / "status.json",dict(status="complete",at=stamp(),generations=72,metrics=504))
    print(json.dumps({k:summary[k] for k in ("means","comparisons","numerical_screening_passed","numerical_telea_gate_passed","safety_flag_count","seconds_generated")},ensure_ascii=False,indent=2),flush=True)


def build_gallery(p, summary, source_means):
    def url(path):
        return os.path.relpath(path,OUT).replace("\\","/")
    lookup = {r["record_id"]:r for r in p["validation"]}
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",18)
    selection=[]
    for reference in ("brushnet","telea"):
        ranked=sorted(p["sources"],key=lambda s:source_means[s,"cover"]["masked_mse"]-source_means[s,reference]["masked_mse"])
        for name,index in (("best",0),("median",6),("worst",-1)):
            source=ranked[index]
            row=next(r for r in lookup.values() if r["source_id"]==source and r["level"]=="medium")
            rid=row["record_id"]
            d,c,_=old.pair(row)
            prior=old.OUT/"predictions"/rid
            panels=[("破损",d.crop(row["crop_box"])),("干净参考",c.crop(row["crop_box"])),
                ("Telea",old.image(prior/"telea_roi.png")),
                ("BrushNet 原掩码",old.image(BASELINE/"predictions"/rid/"brushnet_42.png").crop(row["crop_box"])),
                ("BrushNet 覆盖掩码",old.image(OUT/"predictions"/rid/"cover_42.png").crop(row["crop_box"])),
                ("原 SDXL＋LoRA D",old.image(prior/"D_42_roi.png"))]
            sheet=Image.new("RGB",(1152,912),"#f5f3ee");draw=ImageDraw.Draw(sheet)
            draw.text((12,10),f"vs {reference} / {name} / {source} / medium / seed 42",font=font,fill="#17352c")
            for i,(title,im) in enumerate(panels):
                x=(i%3)*384;y=52+(i//3)*430
                draw.text((x+10,y+4),title,font=font,fill="#17352c");sheet.paste(im,(x,y+36))
            filename=f"comparison_vs_{reference}_{name}.png";sheet.save(OUT/filename)
            selection.append(dict(reference=reference,rank=name,source_id=source,record_id=rid,file=filename))
    write(OUT/"visual_review_selection.json",dict(rule="source-average differences over all 3 levels and both seeds; display medium seed42",selections=selection))
    cards=[]
    for row in p["validation"]:
        rid=row["record_id"];prior=old.OUT/"predictions"/rid
        panels=[("干净参考",prior/"clean_roi.png"),("破损输入",prior/"input_roi.png"),
            ("Telea",prior/"telea_roi.png"),("原 SDXL＋LoRA D · 42",prior/"D_42_roi.png"),
            ("原始掩码 · 512",OUT/"inputs"/rid/"original_mask.png"),
            ("覆盖生成掩码 · 512",OUT/"inputs"/rid/"generation_mask.png"),
            ("实际条件图 · 512",OUT/"inputs"/rid/"conditioning.png")]
        for seed in SEEDS:
            panels.append((f"旧 BrushNet · {seed}",BASELINE/"predictions"/rid/f"brushnet_{seed}_roi.png"))
            target=OUT/"predictions"/rid/f"cover_{seed}_roi.png"
            old.image(OUT/"predictions"/rid/f"cover_{seed}.png").crop(row["crop_box"]).save(target)
            panels.append((f"覆盖掩码结果 · {seed}",target))
        panels.extend([("旧原始生成 · 42",BASELINE/"predictions"/rid/"raw_42.png"),
                       ("新原始生成 · 42",OUT/"predictions"/rid/"raw_42.png")])
        assert len(panels)==13
        figures="".join(f'<figure><figcaption>{html.escape(title)}</figcaption><a href="{url(path)}"><img loading="lazy" src="{url(path)}" alt="{html.escape(title)}"></a></figure>' for title,path in panels)
        cards.append(f'<section data-key="{rid} {row["source_id"]} {row["level"]}"><h2>{row["source_id"]} · {row["level"]}</h2><p>{rid}</p><div class="grid">{figures}</div></section>')
    table="".join(f'<tr><td>{LABELS[a]}</td><td>{summary["means"][a]["masked_mse"]:.2f}</td><td>{summary["means"][a]["roi_ssim"]:.4f}</td><td>{summary["means"][a]["damaged_edge_mae"]:.2f}</td><td>{100*summary["means"][a]["black_proxy"]:.2f}%</td></tr>' for a in PRIMARY)
    sheets="".join(f'<figure><figcaption>vs {v["reference"]} · {v["rank"]} · {v["source_id"]}</figcaption><a href="{v["file"]}"><img loading="lazy" src="{v["file"]}" alt="代表对照图"></a></figure>' for v in selection)
    screening="通过数值筛查，仍需目视复核" if summary["numerical_screening_passed"] else "未通过数值筛查，停止这套配置的继续调参和训练"
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BrushNet 细划痕掩码诊断</title><style>body{font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif;background:#f5f3ee;color:#17352c;margin:24px}main{max-width:1500px;margin:auto}h1{font-size:30px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0;background:#fff;padding:10px}img{width:100%;height:auto}figcaption{font-weight:600}section{margin:40px 0}td,th{padding:9px 16px;text-align:left;border-bottom:1px solid #c7d3cd}table{background:#fff}.note{padding:16px 20px;background:#fff;border-left:5px solid #a44b33}a{color:#195f89}input{padding:10px;font:inherit;width:min(90%,480px)}@media(max-width:850px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}body{margin:12px}table{font-size:13px}td,th{padding:6px}}</style><main><h1>BrushNet：细划痕掩码压缩诊断</h1><p>12 个来源 · 36 对现有照片 · 两个种子 · 72 次新增生成；旧输出直接复用。</p><p class="note">'''+screening+'''。只改变生成掩码及相应置黑区域；最终写回与评价沿用原始破损区域。此为已观察验证集的诊断子集，不是独立泛化检验。</p><p><a href="summary.json">统计结果</a> · <a href="protocol.json">冻结方案</a> · <a href="selection.json">全部候选与选择规则</a> · <a href="input_audit.json">掩码审计</a></p><table><tr><th>方法</th><th>破损 MSE ↓</th><th>局部 SSIM ↑</th><th>结构区 MAE ↓</th><th>暗斑代理 ↓</th></tr>'''+table+'''</table><p>暗斑代理：原始破损区内，输出亮度低于 40 且干净参考高于 80 的像素比例；只是固定阈值诊断，不能代替目视检查。源级平均覆盖三个破损等级与两个种子。</p><p>扩大生成掩码也会遮掉更多已知上下文；即使结果改善，也不能把收益全部归因于下采样方式。原始图片、纹理、监督和写回掩码均未修改。</p><h2>最好、中位、最差来源</h2><p>按全部等级与种子的来源平均差排序，展示固定 medium / seed 42。“最好”不保证胜过参照。</p><div class="grid">'''+sheets+'''</div><h2>完整逐图对照</h2><input id="filter" placeholder="按来源、编号或 light/medium/heavy 筛选" aria-label="筛选">'''+"".join(cards)+'''</main><script>document.querySelector('#filter').addEventListener('input',e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('section').forEach(s=>s.hidden=!s.dataset.key.toLowerCase().includes(q))})</script></html>'''
    (OUT/"index.html").write_text(page,encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","run","report","execute"))
    args=parser.parse_args()
    import msvcrt
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"runner.lock").open("a+b") as lock:
        lock.seek(0);lock.write(b"0");lock.flush();lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if args.action == "execute":
                run(); report()
            else:
                globals()[args.action]()
        except Exception as exc:
            write(OUT/"error.json",dict(action=args.action,at=stamp(),error=repr(exc),traceback=traceback.format_exc()))
            write(OUT/"status.json",dict(status="failed",action=args.action,at=stamp(),error=repr(exc)))
            raise
