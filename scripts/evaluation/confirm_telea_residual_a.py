"""Fixed-weight A confirmation on the remaining 54 v3 validation sources.

Only unchanged input, native Telea and the existing A checkpoint are evaluated.
No training, SD inference, automatic-mask evaluation, or sealed-test access.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
OUT = ROOT / "artifacts/evaluations/telea_residual_a_confirmation_20261019"
PRIOR = ROOT / "artifacts/evaluations/telea_residual_pilot_20261018"
DATA = ROOT / "data/work/markedimages_v1/releases/texture_v3_512"
CHECKPOINT = ROOT / "models/checkpoints/telea_residual_pilot_20261018/A/final/head.pt"
LEVELS = ("light", "medium", "heavy")
METHODS = ("input", "telea", "A")
BOOTSTRAP_SEED = 20261019
MANIFEST_SHA = "5d992a17b79a1c911118df21cc18269cea293668be37a781dc031e0a7560e863"
METRICS = ("full_mse", "masked_mse", "masked_mae", "inner_boundary_mae",
           "full_psnr_db", "masked_psnr_db", "full_ssim", "outside_change_mae")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def local(value):
    path = (ROOT / value).resolve()
    path.relative_to(ROOT.resolve())
    return path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def versions():
    return {name: importlib.metadata.version(name) for name in
            ("torch", "numpy", "Pillow", "scikit-image", "scipy", "opencv-python")}


def picture(path, mask=False):
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        require(image.size == (512, 512), f"Unexpected native size: {path}")
        require(ImageOps.exif_transpose(image).tobytes() == image.tobytes(), f"Unexpected EXIF orientation: {path}")
        result = np.array(image.convert("L" if mask else "RGB"))
    if mask:
        require(np.isin(result, [0, 255]).all() and (result > 0).any(), f"Invalid binary support: {path}")
    return result


def selection():
    require(sha(DATA / "manifest.csv") == MANIFEST_SHA, "Original release manifest changed")
    with (DATA / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        release = list(csv.DictReader(f))
    require(Counter(r["split"] for r in release) == {"train": 1713, "validation": 198}, "Release counts differ")
    require(len({r["sample_id"] for r in release}) == len(release), "Repeated sample ID")
    grouped = defaultdict(list)
    for row in release:
        grouped[row["source_id"]].append(row)
    for key, rows in grouped.items():
        require(len({r["split"] for r in rows}) == len({r["content_group"] for r in rows}) == 1,
                f"Source crosses split/content groups: {key}")
        require(Counter(r["sample_id"].rsplit("_", 1)[-1] for r in rows) == Counter(LEVELS), "Wrong source severities")
    old = read(PRIOR / "protocol.json")
    require(sha(PRIOR / "protocol.json") == (PRIOR / "protocol.sha256").read_text().strip(), "Old protocol hash differs")
    train = [r for r in old["samples"] if r["group"] == "train"]
    dev = [r for r in old["samples"] if r["group"] == "dev"]
    require(len(train) == 192 and len({r["source_id"] for r in train}) == 64, "Old train scope differs")
    excluded = {r["source_id"] for r in dev}
    require(len(dev) == 36 and len(excluded) == 12, "Old dev scope differs")
    candidates = [r for r in release if r["split"] == "validation" and r["source_id"] not in excluded]
    require(len(candidates) == 162 and len({r["source_id"] for r in candidates}) == 54, "Expected 54x3 remaining pairs")
    require(len({r["content_group"] for r in candidates}) == 54, "Expected 54 distinct content groups")
    all_train = [r for r in release if r["split"] == "train"]
    for key in ("source_id", "content_group"):
        require(not ({r[key] for r in candidates} & {r[key] for r in all_train + dev}), f"Candidate {key} overlap")
    return sorted(candidates, key=lambda r: (r["source_id"], LEVELS.index(r["sample_id"].rsplit("_", 1)[-1]))), train, dev


def prepare():
    import numpy as np
    ast.parse((ROOT / "scripts/evaluation/verify_telea_residual_a_confirmation.py").read_text(encoding="utf-8"))
    require(not (OUT / "protocol.json").exists(), "Protocol already exists; use --evaluate without refreezing")
    candidates, train, dev = selection()
    old_freeze = read(PRIOR / "evaluation_freeze.json")
    for name, expected in old_freeze["config"]["versions"].items():
        require(importlib.metadata.version(name) == expected, f"Old runtime differs: {name}")
    for path, digest in old_freeze["config"]["files"].items():
        require(sha(local(path)) == digest, f"Frozen dependency changed: {path}")
    training = read(PRIOR / "A/training_summary.json")
    require(training["status"] == "complete" and training["arm"] == "A" and training["optimizer_steps"] == 1500,
            "Unexpected A training summary")
    require(sha(CHECKPOINT) == training["final_head_sha256"], "A checkpoint changed")
    require(read(PRIOR / "training_pair_audit.json")["status"] == "passed", "Prior matched training audit did not pass")
    catalog = read(DATA / "files_sha256.json")
    input_hashes, prior_clean_encoded, prior_clean_decoded = {}, set(), set()
    for row in train + dev:
        path = local(row["clean_path"])
        if row["clean_path"] not in input_hashes:
            digest = sha(path)
            require(digest == row["clean_sha256"], "Prior clean target changed")
            input_hashes[row["clean_path"]] = digest
            prior_clean_encoded.add(digest)
            prior_clean_decoded.add(hashlib.sha256(picture(path).tobytes()).hexdigest())
    samples, decoded_to_source = [], {}
    for original in candidates:
        row = {"id": original["sample_id"], "source_id": original["source_id"],
               "content_group": original["content_group"], "group": "confirmation",
               "original_split": "validation", "level": original["sample_id"].rsplit("_", 1)[-1],
               "review_status": original["review_status"], "original_size": [512, 512]}
        arrays = {}
        for role in ("clean", "degraded", "mask"):
            path = (DATA / original[role + "_path"]).resolve()
            path.relative_to(DATA.resolve())
            digest = sha(path)
            require(catalog[path.relative_to(DATA).as_posix()] == digest, f"Changed release asset: {path}")
            row[role + "_path"], row[role + "_sha256"] = relative(path), digest
            input_hashes[relative(path)] = digest
            arrays[role] = picture(path, mask=role == "mask")
        clean, degraded, support = arrays["clean"], arrays["degraded"], arrays["mask"] > 0
        require(np.array_equal(clean[~support], degraded[~support]), "Pair changes outside saved support")
        decoded = hashlib.sha256(clean.tobytes()).hexdigest()
        require(decoded not in prior_clean_decoded and row["clean_sha256"] not in prior_clean_encoded,
                "Exact target duplicate with training/old dev")
        require(decoded not in decoded_to_source or decoded_to_source[decoded] == row["source_id"],
                "Duplicate decoded target across confirmation sources")
        decoded_to_source[decoded] = row["source_id"]
        row.update(clean_decoded_sha256=decoded, support_pixels=int(support.sum()), support_fraction=float(support.mean()))
        samples.append(row)
    ranking = sorted({r["source_id"] for r in samples}, key=lambda x: hashlib.sha256(("confirm-a-20261019|" + x).encode()).hexdigest())
    parity_rows = [r for r in sorted(dev, key=lambda r: (r["source_id"], r["id"])) if r["level"] == "medium"][:3]
    dependencies = [Path(__file__), ROOT / "scripts/evaluation/verify_telea_residual_a_confirmation.py",
                    ROOT / "src/photo_revival/telea_residual_pilot.py", ROOT / "scripts/evaluation/verify_telea_residual_pilot.py",
                    DATA / "manifest.csv", DATA / "files_sha256.json", CHECKPOINT,
                    PRIOR / "protocol.json", PRIOR / "evaluation_freeze.json", PRIOR / "evaluation_records.json",
                    PRIOR / "training_freeze.json", PRIOR / "training_pair_audit.json", PRIOR / "A/training_summary.json",
                    PRIOR / "normalization.json"]
    p = dict(name=OUT.name, frozen_at=stamp(), status="frozen_before_any_confirmation_prediction",
             selection="All original validation sources except the exact 12 prior dev sources; all three levels; no output-based exclusions",
             counts=dict(sources=54, pairs=162, methods=3, expected_records=486, expected_A_predictions=162),
             excluded_dev_sources=sorted({r["source_id"] for r in dev}), training_sources=sorted({r["source_id"] for r in train}),
             dataset_manifest_sha256=MANIFEST_SHA, files_sha256={relative(p): sha(p) for p in dependencies},
             input_files_sha256=input_hashes, samples=samples, parity_samples=parity_rows,
             methods=list(METHODS), checkpoint=dict(path=relative(CHECKPOINT), sha256=sha(CHECKPOINT),
                  arm="A", training_seed=42, training_updates=1500),
             runtime=dict(versions=versions(), device="cpu", torch_threads=4, deterministic=True, inference_repeats=1),
             inference=dict(native_size=[512, 512], resize=False, crop=False, mask_expansion=False,
                  telea_radius=3, telea_algorithm="INPAINT_TELEA", input_channels="RGB[-1,1], TeleaRGB[-1,1], mask[0,1], seven exact zeros",
                  clean_reference_used_for_inference=False, raw_output="clamp(Telea+(64/255)*tanh(residual),0,1)",
                  quantization="numpy.rint(float32_output*255), clip0..255, uint8",
                  writeback="exact original binary support; original degraded RGB outside"),
             metrics=dict(primary="source_equal_masked_mse", reported=list(METRICS),
                  scale="native uint8 RGB 0..255", inner_boundary="mask AND NOT 3x3 square binary erosion, border_value=0",
                  perfect_psnr="null with perfect flags; never substitute a finite maximum",
                  aggregation="average3 severity levels within photo, then equal mean54 sources; no replicated inference seeds",
                  bootstrap=dict(unit="source", seed=BOOTSTRAP_SEED, replicates=10000, confidence=.95)),
             confirmation_gate=dict(candidate="A", comparator="telea", minimum_masked_mse_reduction=.05,
                  minimum_source_wins=36, full_mse_no_worse_than=["telea", "input"],
                  inner_boundary_mae_no_worse_than_telea=True, outside_changed_pixels=0,
                  interpretation="Engineering confirmation on historically observed validation; not independent significance or deployment approval; prior C gate unchanged"),
             visual_review=dict(selection="first6 source hashes in fixed confirm-a-20261019 ranking, all3 levels", sources=ranking[:6],
                  failure_selection="after evaluation, all source-level A losses versus Telea disclosed, no exclusions"),
             limitations=["54 sources were not used in this head's 12-source screening, but were observed in historical experiments; not a fresh blind test.",
                  "Known synthetic masks, v3 local scratches, assistant-reviewed targets; no automatic detection or real-photo efficacy claim.",
                  "One already-trained checkpoint/one training seed; this run does not measure training-seed stability.",
                  "Outside-mask preservation is guaranteed by composition, not evidence that the head learned to preserve normal regions.",
                  "No training, parameter selection, new degradation, sealed-test access, or production-default changes."])
    write(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json") + "\n", encoding="ascii")
    write(OUT / "data_audit.json", dict(status="passed", at=stamp(), sources=54, pairs=162,
          source_and_content_overlap_with_train_and_old_dev=0, exact_target_overlap_with64train_and12dev=0,
          input_files=len(input_hashes), confirmation_pixel_files=len({r[k + '_path'] for r in samples for k in ('clean', 'degraded', 'mask')}),
          all_native512=True, outside_damage_pixels_unchanged=True, sealed_test_images_read=0))
    print(json.dumps(dict(action="prepare", status="passed", sources=54, pairs=162, protocol_sha256=sha(OUT / 'protocol.json'))), flush=True)


def verify_protocol(check_inputs=False):
    p = read(OUT / "protocol.json")
    require(sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip(), "Protocol changed")
    for name, digest in p["files_sha256"].items():
        require(sha(local(name)) == digest, f"Frozen dependency changed: {name}")
    require(versions() == p["runtime"]["versions"], "Runtime versions changed")
    if check_inputs:
        for name, digest in p["input_files_sha256"].items():
            require(sha(local(name)) == digest, f"Input changed: {name}")
    return p


def tensor_input(degraded, telea, mask):
    import numpy as np
    import torch
    return torch.cat((torch.from_numpy(degraded.astype(np.float32) / 127.5 - 1).permute(2, 0, 1),
                      torch.from_numpy(telea.astype(np.float32) / 127.5 - 1).permute(2, 0, 1),
                      torch.from_numpy((mask > 0).astype(np.float32))[None],
                      torch.zeros((7, 512, 512), dtype=torch.float32)), 0)


def head_prediction(model, degraded, telea, mask):
    import numpy as np
    import torch
    from photo_revival.telea_residual_pilot import compose_prediction
    x = tensor_input(degraded, telea, mask)
    started = time.perf_counter()
    with torch.inference_mode():
        prediction, delta = model(x[None], return_delta=True)
    seconds = time.perf_counter() - started
    require(torch.isfinite(prediction).all().item() and torch.isfinite(delta).all().item(), "Nonfinite prediction")
    require(float(delta.abs().max()) <= 64 / 255 + 1e-7, "Residual bound changed")
    raw = np.clip(np.rint(prediction[0].permute(1, 2, 0).numpy() * 255), 0, 255).astype(np.uint8)
    result = compose_prediction(prediction, degraded, mask > 0)
    return result, raw, dict(seconds=seconds, input_tensor_sha256=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest(),
                            max_absolute_delta_0_1=float(delta.abs().max()), sd_channels_zero=True)


def score(clean, result, degraded, mask):
    import numpy as np
    from scipy.ndimage import binary_erosion
    from skimage.metrics import structural_similarity
    c, r, d = [a.astype(np.float64) for a in (clean, result, degraded)]
    support = mask > 0
    boundary = support & ~binary_erosion(support, structure=np.ones((3, 3), bool), border_value=0)
    square, absolute = (r - c)**2, abs(r - c)
    full, damaged = float(square.mean()), float(square[support].mean())
    return dict(full_mse=full, masked_mse=damaged, masked_mae=float(absolute[support].mean()),
                inner_boundary_mae=float(absolute[boundary].mean()),
                full_psnr_db=None if full == 0 else 10 * math.log10(255**2 / full),
                masked_psnr_db=None if damaged == 0 else 10 * math.log10(255**2 / damaged),
                perfect_full=full == 0, perfect_masked=damaged == 0,
                full_ssim=float(structural_similarity(c, r, data_range=255, channel_axis=2)),
                outside_change_mae=float(abs(r - d)[~support].mean()) if (~support).any() else None,
                outside_changed_pixels=int(np.count_nonzero(np.any(result != degraded, axis=2) & ~support)),
                damaged_pixels=int(support.sum()), boundary_pixels=int(boundary.sum()))


def image_record(path):
    return dict(path=relative(path), sha256=sha(path), size=[512, 512])


def parity(p, model):
    import cv2
    import numpy as np
    lookup = {(r['id'], r['method'], r['seed']): r for r in read(PRIOR / 'evaluation_records.json')}
    checked = []
    for row in p['parity_samples']:
        d, mask = picture(local(row['degraded_path'])), picture(local(row['mask_path']), True)
        for role in ('degraded', 'mask'):
            require(sha(local(row[role + '_path'])) == row[role + '_sha256'], 'Parity input changed')
        telea = cv2.inpaint(d, mask, 3, cv2.INPAINT_TELEA)
        result, raw, stats = head_prediction(model, d, telea, mask)
        old = lookup[(row['id'], 'A', 42)]
        for kind, current in (('writeback', result), ('raw_native', raw)):
            asset = old['outputs'][kind]
            require(sha(local(asset['path'])) == asset['sha256'], 'Prior output changed')
            require(np.array_equal(current, picture(local(asset['path']))), f'A parity failed: {row["id"]}:{kind}')
        require(stats['input_tensor_sha256'] == old['stats']['input_tensor_sha256'], 'A input parity failed')
        reference = lookup[(row['id'], 'telea', None)]['outputs']['writeback']
        require(sha(local(reference['path'])) == reference['sha256'], 'Prior Telea changed')
        require(np.array_equal(telea, picture(local(reference['path']))), 'Telea parity failed')
        checked.append(dict(id=row['id'], input_tensor_equal=True, A_raw_equal=True, A_writeback_equal=True, telea_equal=True))
    write(OUT / 'implementation_parity.json', dict(status='passed', checked=checked, included_in_confirmation=False))


def evaluate():
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from photo_revival.telea_residual_pilot import load_head
    p = verify_protocol(check_inputs=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = load_head(CHECKPOINT, device='cpu')
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    require(checkpoint['arm'] == 'A', 'Wrong checkpoint arm')
    require(checkpoint['training_freeze_signature'] == read(PRIOR / 'A/training_summary.json')['training_freeze_signature'], 'Checkpoint provenance differs')
    parity(p, model)
    records = []
    started_all = time.perf_counter()
    for index, row in enumerate(p['samples'], 1):
        destination = OUT / 'predictions' / row['id']
        record_path = destination / 'records.json'
        if record_path.exists():
            existing = read(record_path)
            require(len(existing) == 3 and {r['method'] for r in existing} == set(METHODS), 'Incomplete saved sample')
            for r in existing:
                require(r['protocol_sha256'] == sha(OUT / 'protocol.json') and r['id'] == row['id'], 'Stale output record')
                for item in r['outputs'].values():
                    require(sha(local(item['path'])) == item['sha256'], 'Saved prediction changed')
            records.extend(existing)
            continue
        d, mask = picture(local(row['degraded_path'])), picture(local(row['mask_path']), True)
        start = time.perf_counter()
        telea = cv2.inpaint(d, mask, 3, cv2.INPAINT_TELEA)
        telea_seconds = time.perf_counter() - start
        final, raw, stats = head_prediction(model, d, telea, mask)
        clean = picture(local(row['clean_path']))  # Read only after producing predictions.
        destination.mkdir(parents=True, exist_ok=True)
        current = []
        for method, result in (('input', d), ('telea', telea), ('A', final)):
            if method == 'input':
                output_path = local(row['degraded_path'])
            else:
                output_path = destination / (method + '.png')
                Image.fromarray(result).save(output_path, 'PNG')
            outputs = {'writeback': image_record(output_path)}
            if method == 'A':
                raw_path = destination / 'A_raw.png'
                Image.fromarray(raw).save(raw_path, 'PNG')
                outputs['raw_native'] = image_record(raw_path)
            metrics = score(clean, result, d, mask)
            require(metrics['outside_changed_pixels'] == 0, 'Outside-support pixel changed')
            record = dict(id=row['id'], source_id=row['source_id'], level=row['level'], method=method,
                          seed=None, protocol_sha256=sha(OUT / 'protocol.json'), primary_metrics=metrics,
                          raw_metrics=score(clean, raw, d, mask) if method == 'A' else None, outputs=outputs,
                          stats=stats if method == 'A' else {'seconds':telea_seconds if method == 'telea' else 0},
                          data_hashes={role:row[role+'_sha256'] for role in ('clean','degraded','mask')})
            current.append(record)
        write(record_path, current)
        records.extend(current)
        if index % 9 == 0 or index == len(p['samples']):
            print(json.dumps(dict(completed_pairs=index, total_pairs=162, elapsed_seconds=round(time.perf_counter()-started_all, 1))), flush=True)
    require(len(records) == 486, 'Incomplete confirmation')
    verify_protocol(check_inputs=True)
    write(OUT / 'evaluation_records.json', records)
    summarize(p, records)


def average(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return sum(values) / len(values) if len(values) == len(rows) and values else None


def summarize(p, records):
    import numpy as np
    groups = defaultdict(list)
    for r in records:
        groups[(r['source_id'], r['method'])].append(r['primary_metrics'])
    source_metrics = []
    for (source, method), rows in sorted(groups.items()):
        require(len(rows) == 3, 'Every method/source needs all3 severities')
        source_metrics.append(dict(source_id=source, method=method, **{k:average(rows,k) for k in METRICS}))
    means = {method:{k:average([r for r in source_metrics if r['method']==method],k) for k in METRICS} for method in METHODS}
    by_level = {level:{method:{k:average([r['primary_metrics'] for r in records if r['method']==method and r['level']==level],k)
                                        for k in METRICS} for method in METHODS} for level in LEVELS}
    lookup = {(r['source_id'],r['method']):r for r in source_metrics}
    sources = sorted({r['source_id'] for r in source_metrics})
    contrasts = {}
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0,54,size=(10000,54))
    for candidate, baseline in (('A','telea'),('A','input'),('telea','input')):
        a = np.array([lookup[(s,candidate)]['masked_mse'] for s in sources])
        b = np.array([lookup[(s,baseline)]['masked_mse'] for s in sources])
        difference = a-b
        gains = 100*(1-a/b)
        contrasts[candidate+'_vs_'+baseline] = dict(candidate=candidate, baseline=baseline,
            source_wins=int((difference<0).sum()), source_ties=int((difference==0).sum()), sources=54,
            masked_mse_delta=float(difference.mean()), reduction_percent=float(100*(1-a.mean()/b.mean())),
            median_source_reduction_percent=float(np.median(gains)),
            delta_bootstrap95=np.quantile(difference[draws].mean(1),[.025,.975]).tolist(),
            reduction_bootstrap95=np.quantile(100*(1-a[draws].mean(1)/b[draws].mean(1)),[.025,.975]).tolist())
    loss_sources = [dict(source_id=s, A_masked_mse=lookup[(s,'A')]['masked_mse'], telea_masked_mse=lookup[(s,'telea')]['masked_mse'],
                         delta=lookup[(s,'A')]['masked_mse']-lookup[(s,'telea')]['masked_mse']) for s in sources
                    if lookup[(s,'A')]['masked_mse']>lookup[(s,'telea')]['masked_mse']]
    pair_wins = {}
    for level in LEVELS:
        subset = {(r['id'],r['method']):r['primary_metrics'] for r in records if r['level']==level}
        ids = sorted({key[0] for key in subset})
        pair_wins[level] = dict(pairs=len(ids), A_wins_vs_telea=sum(subset[(i,'A')]['masked_mse']<subset[(i,'telea')]['masked_mse'] for i in ids))
    clauses = dict(A_vs_telea_at_least5pct=contrasts['A_vs_telea']['reduction_percent']>=5,
                   A_wins_at_least36_of54=contrasts['A_vs_telea']['source_wins']>=36,
                   full_mse_no_worse_than_telea=means['A']['full_mse']<=means['telea']['full_mse'],
                   full_mse_no_worse_than_input=means['A']['full_mse']<=means['input']['full_mse'],
                   inner_boundary_mae_no_worse=means['A']['inner_boundary_mae']<=means['telea']['inner_boundary_mae'],
                   outside_pixels_unchanged=all(r['primary_metrics']['outside_changed_pixels']==0 for r in records))
    summary = dict(status='complete', at=stamp(), protocol_sha256=sha(OUT/'protocol.json'),
                   sources=54,pairs=162,records=len(records),deterministic_inference_repeats=1,
                   means=means,by_level=by_level,source_metrics=source_metrics,contrasts=contrasts,source_losses_vs_telea=loss_sources,
                   per_level_wins=pair_wins,gate=dict(status='passed' if all(clauses.values()) else 'not_passed',clauses=clauses,
                   interpretation=p['confirmation_gate']['interpretation']),
                   raw_A_means={k:average([r['raw_metrics'] for r in records if r['method']=='A'],k) for k in METRICS},
                   runtime={m:dict(measured_images=162,mean_seconds=sum(r['stats']['seconds'] for r in records if r['method']==m)/162)
                            for m in ('telea','A')}, limits=p['limitations'])
    write(OUT/'evaluation_summary.json',summary)
    with (OUT/'per_image.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['id','source_id','level','method',*METRICS])
        writer.writeheader()
        for r in records:
            writer.writerow({**{k:r[k] for k in ('id','source_id','level','method')},**{k:r['primary_metrics'][k] for k in METRICS}})
    with (OUT/'per_source.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['source_id','method',*METRICS]);writer.writeheader();writer.writerows(source_metrics)
    print(json.dumps(dict(status='complete',gate=summary['gate'],means=means,contrasts=contrasts)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare',action='store_true')
    actions.add_argument('--evaluate',action='store_true')
    args=parser.parse_args()
    prepare() if args.prepare else evaluate()
