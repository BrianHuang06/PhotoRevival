"""CPU-only geometry/mask diagnosis on the previous experiment's frozen 213 pairs.

No model weights, new degradation, training, or edits to source images.
Clean-reference controls are resampling diagnostics, NOT attainable error bounds.
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr
from skimage.morphology import skeletonize
from diffusers import StableDiffusionXLInpaintPipeline
from diffusers.image_processor import VaeImageProcessor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival import restoration_inputs as inputs

PREVIOUS = ROOT / "artifacts/evaluations/unified_training_control_20260921"
OUT = ROOT / "artifacts/evaluations/resolution_mask_diagnosis_20260923"
SIZES = (256, 512, 1024)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def imread(path, mode="RGB"):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert(mode)


def ratio(n, d):
    return float(n/d) if d else None


def mse(target, output, mask=None):
    # Independent int64 arithmetic; one denominator for all three channels.
    diff = np.asarray(target, dtype=np.int64) - np.asarray(output, dtype=np.int64)
    if mask is not None:
        diff = diff[mask]
    return float(np.square(diff).sum(dtype=np.int64) / diff.size)


def mean_defined(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def self_checks():
    line = torch.zeros(1, 1, 64, 64)
    line[:, :, :, 1] = 1
    roles = inputs.build_latent_mask_roles(generation_support=line, loss_support=line, size=(8, 8))
    assert roles.unet_input.sum() == 0 and roles.loss_supervision.sum() == 8
    line.zero_(); line[:, :, :, 8] = 1
    roles = inputs.build_latent_mask_roles(generation_support=line, loss_support=line, size=(8, 8))
    assert roles.unet_input.sum() == roles.loss_supervision.sum() == 8
    constant = Image.new("RGB", (333, 517), (123, 89, 45))
    work, fit = inputs.prepare_working_image(constant, 256)
    assert mse(constant, inputs.to_original(work, fit, constant.size)) == 0
    a = np.full((2, 2, 3), 255, dtype=np.uint8)
    assert mse(a, np.zeros_like(a)) == 65025
    return ["off_grid_one_pixel_line_lost_by_nearest_retained_by_maxpool",
            "aligned_line_retained", "constant_color_roundtrip_exact", "uint8_overflow_avoided"]


def geometry(d, c, m, resolution):
    work, fitted = inputs.prepare_working_image(d, resolution)
    target, target_fit = inputs.prepare_working_image(c, resolution)
    assert fitted == target_fit
    support = inputs.mask_to_working(m, fitted, work.size)
    work_back = inputs.to_original(support, fitted, d.size, mask=True)
    tensor = inputs.mask_tensor(support)
    latent_size = (work.height//8, work.width//8)
    roles = inputs.build_latent_mask_roles(generation_support=tensor, loss_support=tensor, size=latent_size)
    # Independently compare production outputs with NumPy and installed Diffusers.
    work_mask = np.array(support) > 0
    expected_nearest = work_mask[::8, ::8]
    expected_pool = work_mask.reshape(work.height//8, 8, work.width//8, 8).max(axis=(1, 3))
    near = roles.unet_input[0, 0].numpy().astype(bool)
    pooled = roles.loss_supervision[0, 0].numpy().astype(bool)
    assert np.array_equal(near, expected_nearest) and np.array_equal(pooled, expected_pool)
    assert torch.equal(roles.spatial_gate, roles.loss_supervision)
    pipe_near, _ = StableDiffusionXLInpaintPipeline.prepare_mask_latents(
        SimpleNamespace(vae_scale_factor=8), tensor, torch.zeros(1, 4, *latent_size),
        1, work.height, work.width, torch.float32, "cpu", None, False)
    assert torch.equal(pipe_near, roles.unet_input)
    processor = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True)
    assert torch.equal(processor.preprocess(support, height=work.height, width=work.width), tensor)
    def project_latent(values):
        expanded = np.repeat(np.repeat(values, 8, axis=0), 8, axis=1)
        return inputs.to_original(Image.fromarray(expanded.astype(np.uint8)*255), fitted, d.size, mask=True)
    def finish(raw):
        working_composite = inputs.composite_writeback(raw, work, support)
        return inputs.composite_writeback(inputs.to_original(working_composite, fitted, d.size), d, m)
    return dict(work=work, target=target, fitted=fitted, support=support, work_back=work_back,
                near=near, pooled=pooled, near_back=project_latent(near), pool_back=project_latent(pooled),
                clean_roundtrip=inputs.to_original(target, fitted, d.size),
                oracle=finish(target), identity=finish(work), finish=finish)


def inspect_pair(row, old_records):
    d, c, m, alpha = [imread(ROOT/row[k], "L" if k in {"mask_path", "alpha_path"} else "RGB")
                      for k in ("degraded_path", "clean_path", "mask_path", "alpha_path")]
    assert d.size == c.size == m.size == alpha.size
    mask = np.asarray(m) > 0
    assert mask.any() and np.isin(np.asarray(m), (0, 255)).all()
    assert np.array_equal(np.asarray(d)[~mask], np.asarray(c)[~mask])
    skel = skeletonize(mask)
    thin = skel & (distance_transform_edt(mask) <= 1.5)
    component_count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    alpha_values = np.asarray(alpha)[mask].astype(np.float64)/255
    telea_path = PREVIOUS/"predictions"/row["record_id"]/"telea.png"
    telea = imread(telea_path)
    original_mse, telea_mse = mse(c, d, mask), mse(c, telea, mask)
    assert abs(original_mse-old_records[row["record_id"], "input"]) < 1e-9
    assert abs(telea_mse-old_records[row["record_id"], "telea"]) < 1e-9
    base = dict(record_id=row["record_id"], dataset=row["source_dataset"], source_id=row["source_id"],
                level=row["level"], original_size=list(d.size), native_support_fraction=float(mask.mean()),
                thin_skeleton_pixels=int(thin.sum()), component_count=component_count-1,
                alpha_mean_on_support=float(alpha_values.mean()),
                alpha_le_025_on_support=float((alpha_values<=.25).mean()),
                alpha_support_disagreement_fraction=float(((np.asarray(alpha)>0) != mask).mean()),
                input_mse=original_mse, telea_native_mse=telea_mse,
                legacy_mse=old_records[row["record_id"], "legacy"],
                unified_mse=old_records[row["record_id"], "unified"])
    base["unified_minus_legacy"] = base["unified_mse"]-base["legacy_mse"]
    results = []
    for res in SIZES:
        g = geometry(d, c, m, res)
        work_back, near_back = np.asarray(g["work_back"])>0, np.asarray(g["near_back"])>0
        surviving = np.unique(labels[work_back & mask])
        lost_components = component_count-1-int((surviving>0).sum())
        telea_work, _ = inputs.prepare_working_image(telea, res)
        telea_resampled = g["finish"](telea_work)
        for output in (g["oracle"], g["identity"], telea_resampled):
            assert np.array_equal(np.asarray(output)[~mask], np.asarray(d)[~mask])
        cw, ch = g["fitted"]
        result = dict(base, resolution=res, working_size=list(g["work"].size), fitted_size=list(g["fitted"]),
            work_support_fraction=float((np.array(g["support"])[:ch, :cw]>0).mean()),
            native_support_missed_by_work=float((mask & ~work_back).sum()/mask.sum()),
            work_projection_precision=ratio((mask & work_back).sum(), work_back.sum()),
            thin_skeleton_missed_by_work=ratio((thin & ~work_back).sum(), thin.sum()),
            components_lost_fraction=ratio(lost_components, component_count-1),
            components_lost=lost_components,
            input_latent_coverage=float(g["near"].mean()), loss_latent_coverage=float(g["pooled"].mean()),
            supervised_tiles_without_input_fraction=ratio((g["pooled"] & ~g["near"]).sum(), g["pooled"].sum()),
            native_support_outside_input_tiles=float((mask & ~near_back).sum()/mask.sum()),
            thin_skeleton_outside_input_tiles=ratio((thin & ~near_back).sum(), thin.sum()),
            empty_work_mask=not bool(np.asarray(g["support"]).any()), empty_input_mask=not bool(g["near"].any()),
            clean_roundtrip_full_mse=mse(c, g["clean_roundtrip"]),
            clean_roundtrip_mask_mse=mse(c, g["clean_roundtrip"], mask),
            oracle_pipeline_mse=mse(c, g["oracle"], mask),
            identity_pipeline_mse=mse(c, g["identity"], mask),
            telea_resampled_pipeline_mse=mse(c, telea_resampled, mask))
        results.append(result)
    return results


METRICS = ("native_support_fraction", "work_support_fraction", "native_support_missed_by_work",
           "thin_skeleton_missed_by_work", "components_lost_fraction", "input_latent_coverage", "loss_latent_coverage",
           "supervised_tiles_without_input_fraction", "native_support_outside_input_tiles", "thin_skeleton_outside_input_tiles",
           "alpha_mean_on_support", "alpha_le_025_on_support", "alpha_support_disagreement_fraction",
           "input_mse", "telea_native_mse", "legacy_mse", "unified_mse", "clean_roundtrip_full_mse",
           "clean_roundtrip_mask_mse", "oracle_pipeline_mse", "identity_pipeline_mse", "telea_resampled_pipeline_mse")


def aggregate(records):
    summary = {}
    for ds in sorted({r["dataset"] for r in records}):
        domains = {}
        for res in SIZES:
            chosen = [r for r in records if r["dataset"]==ds and r["resolution"]==res]
            groups = defaultdict(list)
            for r in chosen:
                groups[r["source_id"]].append(r)
            source_means = {sid:{k:mean_defined([r[k] for r in group]) for k in METRICS}
                            for sid,group in groups.items()}
            means = {k:mean_defined([v[k] for v in source_means.values()]) for k in METRICS}
            counts = dict(pairs=len(chosen), sources=len(groups),
                          no_thin_skeleton_pairs=sum(r["thin_skeleton_pixels"]==0 for r in chosen),
                          lost_components=sum(r["components_lost"] for r in chosen),
                          total_components=sum(r["component_count"] for r in chosen),
                          empty_work_masks=sum(r["empty_work_mask"] for r in chosen),
                          empty_input_masks=sum(r["empty_input_mask"] for r in chosen),
                          clean_reference_pipeline_beats_telea_sources=sum(v["oracle_pipeline_mse"]<v["telea_native_mse"] for v in source_means.values()))
            levels = {level:{k:mean_defined([r[k] for r in chosen if r["level"]==level]) for k in METRICS}
                      for level in sorted({r["level"] for r in chosen})}
            domains[str(res)] = dict(means=means, counts=counts, by_level=levels)
        # Exploratory association only: repeated levels collapsed to independent sources.
        chosen = [r for r in records if r["dataset"]==ds and r["resolution"]==256]
        groups = defaultdict(list)
        for r in chosen:
            groups[r["source_id"]].append(r)
        x = [statistics.mean(r["supervised_tiles_without_input_fraction"] for r in v) for v in groups.values()]
        y = [statistics.mean(r["unified_minus_legacy"] for r in v) for v in groups.values()]
        corr = float(spearmanr(x,y).statistic) if len(groups)>5 and len(set(x))>1 else None
        summary[ds] = dict(resolutions=domains, exploratory_source_spearman=corr)
    return summary


def visual_report(rows, records):
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 19)
    small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    lookup = {r["record_id"]:r for r in rows}
    selection = {}
    for ds in sorted({r["dataset"] for r in records}):
        candidates = [r for r in records if r["dataset"]==ds and r["resolution"]==256]
        cases = [("细结构投影丢失最多", max(candidates, key=lambda r:(r["thin_skeleton_missed_by_work"] or 0,r["record_id"]))),
                 ("干净参考经实际写回后误差最大", max(candidates, key=lambda r:(r["oracle_pipeline_mse"],r["record_id"])))]
        canvas = Image.new("RGB", (1680, 1350), "#f6f3ed")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), "CPU 诊断：全部图片参与统计；以下按预设规则选例，所有掩码均为程序计算", font=font, fill="#173b30")
        draw.text((12, 38), "潜变量格子投影仅展示显式掩码通道，不表示模型完全看不到这些像素。白色为掩码。", font=small, fill="#333333")
        selected = []
        for i,(rule,record) in enumerate(cases):
            row = lookup[record["record_id"]]
            d,c,m = [imread(ROOT/row[k], "L" if k=="mask_path" else "RGB") for k in ("degraded_path","clean_path","mask_path")]
            g = geometry(d,c,m,256)
            g1024 = geometry(d,c,m,1024)
            telea = imread(PREVIOUS/"predictions"/row["record_id"]/"telea.png")
            panels = [("原始破损输入",d),("原始写回掩码",m),("256 工作掩码投影",g["work_back"]),
                      ("256 模型输入格子投影",g["near_back"]),("256 损失格子投影",g["pool_back"]),
                      ("1024 模型输入格子投影",g1024["near_back"]),
                      ("干净参考",c),("干净图 256 往返缩放",g["clean_roundtrip"]),
                      ("干净参考走 256 写回流程",g["oracle"]),("干净参考走 1024 写回流程",g1024["oracle"]),
                      ("Telea 原图修复",telea),("原输入走 256 写回流程",g["identity"])]
            y = 70+i*640
            draw.text((12,y), f"{rule}：{record['record_id']}", font=small, fill="#173b30")
            for j,(label,im) in enumerate(panels):
                x=280*(j%6)+8; top=y+28+(j//6)*300
                draw.text((x,top),label,font=small,fill="#173b30")
                tile=ImageOps.contain(im.convert("RGB"),(264,264))
                canvas.paste(tile,(x+(264-tile.width)//2,top+27+(264-tile.height)//2))
            selected.append(dict(rule=rule,record_id=record["record_id"]))
        suffix="v3" if "v3" in ds else "v4"
        canvas.save(OUT/f"diagnosis_{suffix}.png")
        selection[ds]=selected
    write(OUT/"visual_selection.json",selection)


def main():
    started=time.monotonic()
    torch.set_num_threads(4); cv2.setNumThreads(2)
    if OUT.exists():
        raise FileExistsError("Keep previous diagnosis intact; use a new dated output for a new run")
    prior=read(PREVIOUS/"protocol.json")
    prior_data_hashes={Path(k).as_posix():v for k,v in prior["data_hashes"].items()}
    assert sha(PREVIOUS/"protocol.json")== (PREVIOUS/"protocol.sha256").read_text().strip()
    rows=prior["validation"]
    assert len(rows)==213 and all(r["split"]=="validation" for r in rows)
    files={Path(__file__),ROOT/"src/photo_revival/restoration_inputs.py",ROOT/"src/photo_revival/spatial_lora.py",
           PREVIOUS/"protocol.json",PREVIOUS/"records.json",PREVIOUS/"summary.json"}
    for row in rows:
        for key in ("clean_path","degraded_path","mask_path","alpha_path"):
            path=ROOT/row[key]; files.add(path)
            if key!="alpha_path":
                assert sha(path)==prior_data_hashes[Path(row[key]).as_posix()]
        files.add(PREVIOUS/"predictions"/row["record_id"]/"telea.png")
    for module in ("image_processor.py","pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl_inpaint.py"):
        files.add(ROOT/".venv/Lib/site-packages/diffusers"/module)
    hashes={str(path.relative_to(ROOT)):sha(path) for path in sorted(files)}
    old=defaultdict(list)
    for r in read(PREVIOUS/"records.json"):
        old[r["record_id"],r["method"]].append(r["scores"]["masked_mse"])
    old={k:statistics.mean(v) for k,v in old.items()}
    checks=self_checks()
    OUT.mkdir(parents=True)
    write(OUT/"protocol.json",dict(resolutions=list(SIZES),pairs=213,sources=71,device="cpu",weights_loaded=False,
        files=hashes,prior_protocol_sha256=sha(PREVIOUS/"protocol.json"),
        controls=["clean LANCZOS roundtrip", "clean working target through actual two-writeback pipeline",
                  "damaged input through identity pipeline", "saved native Telea through same geometry pipeline"],
        thin_definition="skeleton pixels with Euclidean distance to background <= 1.5 native pixels",
        visual_selection="per domain: max thin skeleton working projection loss and max clean-reference pipeline MSE at 256; ties by record id",
        primary_aggregation="mean within photo source, then equally weight photo sources; domains separate",
        limitations=["No VAE or UNet forward; not a model quality or local-crop experiment",
                     "Clean-reference controls are NOT mathematical lower bounds or achievable performance guarantees",
                     "Nearest missing mask pixels are not proof the network has no information; other conditioning paths exist",
                     "Projected support loss measures spatial overlap, not disappearance of semantic scratches",
                     "Latent coverage is on padded grid; working coverage excludes padding",
                     "1024 whole-image resampling only; upsampling cannot create genuine new reference detail",
                     "Spearman is exploratory association, not causal attribution; no v4 correlation with only five sources"] ))
    records=[]
    for i,row in enumerate(rows):
        records.extend(inspect_pair(row,old))
        if (i+1)%10==0 or i+1==213:
            write(OUT/"progress.json",dict(pairs=i+1,total=213,elapsed_seconds=time.monotonic()-started))
            print(f"CPU diagnosis {i+1}/213",flush=True)
    summary=aggregate(records)
    write(OUT/"records.json",records); write(OUT/"summary.json",summary)
    visual_report(rows,records)
    for path,expected in hashes.items():
        assert sha(ROOT/path)==expected,path
    write(OUT/"verification.json",dict(status="complete",pairs=213,resolution_records=len(records),
        domain_pairs=dict(Counter(r["source_dataset"] for r in rows)),
        self_checks=checks,diffusers_mask_parity_cases=len(records),numpy_mask_parity_cases=len(records),
        original_and_previous_files_unchanged=len(hashes),outside_writeback_unchanged=True,
        elapsed_seconds=time.monotonic()-started,weights_loaded=False,device="cpu"))
    print(json.dumps({ds:{r:v["means"] for r,v in obj["resolutions"].items()} for ds,obj in summary.items()},indent=2),flush=True)


if __name__=="__main__":
    main()
