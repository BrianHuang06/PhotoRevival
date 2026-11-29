"""Fixed-crop grayscale/RGB ablation, retaining detector -> mask -> Telea.

Both arms use the SAME three-channel network and initialization. The gray arm
gets replicated PIL L pixels; the RGB arm gets the original RGB pixels. This
avoids changing parameter count along with input information.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.diagnostics import scratch_smallfit as base

OUT = ROOT / "artifacts/evaluations/scratch_color_ablation_20261021"
PRIOR = base.OUT
ARMS = ("gray", "rgb")
read, write, sha, rel, require = base.read, base.write, base.sha, base.rel, base.require
pixels, gray = base.pixels, base.gray
COEFFICIENTS = (.299, .587, .114)


def audit():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    require(not OUT.exists(), "Preserve existing experiment")
    p, d = base.check()
    OUT.mkdir()
    folder = OUT / "audit"
    folder.mkdir()
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    records, sheets = [], {}
    for row in d["samples"]:
        data = {k: pixels(ROOT / row["paths"][k], "L" if k == "truth" else "RGB")
                for k in ("reference", "damaged", "truth")}
        x, y, x2, y2 = row["bbox"]
        a = pixels(ROOT / row["row"]["alpha_path"], "L")[y:y2, x:x2]
        meta = read(ROOT / row["row"]["metadata_path"])
        color = tuple(meta["degradation"]["operation"]["color_rgb"])
        reference, damaged, mask = data["reference"], data["damaged"], data["truth"] > 0
        replay = np.array(Image.composite(Image.new("RGB", (256, 256), color),
                                         Image.fromarray(reference), Image.fromarray(a)))
        require(np.array_equal(replay, damaged), "Saved alpha/color replay mismatch: " + row["id"])
        require(np.array_equal(a > 0, mask), "Alpha/support mismatch")
        require(np.array_equal(reference[~mask], damaged[~mask]), "Unlabelled changes")
        for key, source in (("reference", "clean_path"), ("damaged", "degraded_path"), ("truth", "mask_path")):
            full = pixels(ROOT / row["row"][source], "L" if key == "truth" else "RGB")
            require(np.array_equal(full[y:y2, x:x2], data[key]), "Crop mismatch")
        dg = gray(damaged).astype(np.int16) - gray(reference).astype(np.int16)
        dr = damaged.astype(np.int16) - reference.astype(np.int16)
        maxrgb = abs(dr).max(axis=2)
        gray_lost = mask & (dg == 0) & (maxrgb > 0)
        item = dict(id=row["id"], group=row["group"], category=row["category"],
                    source_id=row["row"]["source_id"], support=int(mask.sum()),
                    alpha_support_exact=True, saved_composite_exact=True, crop_alignment_exact=True,
                    outside_support_changes=0, label_changed=False,
                    gray_identical=int((mask & (dg == 0)).sum()),
                    rgb_identical=int((mask & (maxrgb == 0)).sum()),
                    gray_lost_but_rgb_changed=int(gray_lost.sum()),
                    weak_gray=int((mask & (abs(dg) < 3)).sum()),
                    median_abs_gray=float(np.median(abs(dg[mask]))),
                    median_max_rgb=float(np.median(maxrgb[mask])),
                    rgb_change_below3=int((mask & (maxrgb < 3)).sum()))
        records.append(item)
        if row["category"] != "weak":
            continue
        overlay = damaged.copy()
        overlay[mask] = (overlay[mask].astype(float) * .45 + np.array([240, 65, 50]) * .55).astype(np.uint8)
        lost = np.zeros_like(damaged)
        lost[gray_lost] = (0, 190, 220)
        lost[mask & (maxrgb == 0)] = (240, 180, 0)
        cells = [
            ("参考图（不保证原本无缺陷）", reference),
            ("现有受损图 · 原始 RGB", damaged),
            ("原标注 · 白色为合成损伤", data["truth"]),
            ("标注覆盖位置", overlay),
            ("检测器的灰度输入", gray(damaged)),
            ("灰度差绝对值 ×16", np.minimum(abs(dg) * 16, 255).astype(np.uint8)),
            ("最大 RGB 通道差 ×16", np.minimum(maxrgb * 16, 255).astype(np.uint8)),
            ("青：灰度丢失；黄：RGB 也无变化", lost),
        ]
        sheet = Image.new("RGB", (1100, 635), "#f5f7fa")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), f'{row["id"]} · {row["row"]["source_id"]} · 原生 256×256 · 差分只供核查，不输入检测器',
                  font=font, fill="#172d3f")
        for i, (label, image) in enumerate(cells):
            px, py = 12 + (i % 4) * 274, 45 + (i // 4) * 286
            draw.text((px, py), label, font=font, fill="#172d3f")
            sheet.paste(Image.fromarray(image).convert("RGB"), (px, py + 24))
        draw.text((12, 618), f'标注 {mask.sum()} px；灰度无变化 {item["gray_identical"]}；RGB 无变化 {item["rgb_identical"]}；保持原标签',
                  font=font, fill="#172d3f")
        path = folder / (row["id"] + ".png")
        sheet.save(path)
        sheets[rel(path)] = sha(path)
    write(OUT / "dataset.json", d)
    write(folder / "numeric_audit.json", dict(
        status="passed", records=records, sheets=sheets, samples_checked=len(records),
        dataset_sha256=sha(OUT / "dataset.json"), prior_protocol_sha256=sha(PRIOR / "protocol.json"),
        conclusion="Saved compositing support and pixel alignment are correct; this is not human semantic scratch gold.",
        policy="Keep all labels and samples unchanged. Zero gray delta alone does not invalidate a label.",
    ))
    print(json.dumps(dict(status="audit_ready", weak=[r for r in records if r["category"] == "weak"])), flush=True)


def model():
    import torch
    net = base.model()
    original = net.first[1]
    conv = torch.nn.Conv2d(3, original.out_channels, original.kernel_size,
                           stride=original.stride, padding=original.padding,
                           dilation=original.dilation, groups=original.groups,
                           bias=original.bias is not None, padding_mode=original.padding_mode)
    with torch.no_grad():
        coefficients = original.weight.new_tensor(COEFFICIENTS)[None, :, None, None]
        conv.weight.copy_(original.weight * coefficients)
        if original.bias is not None:
            conv.bias.copy_(original.bias)
    net.first[1] = conv
    return net.float().eval()


def tensor(rgb, arm, device):
    import numpy as np
    import torch
    require(arm in ARMS and rgb.shape == (256, 256, 3) and rgb.dtype == np.uint8, "Invalid input")
    image = np.repeat(gray(rgb)[..., None], 3, axis=2) if arm == "gray" else rgb
    return torch.from_numpy(image.copy()).permute(2, 0, 1).float()[None].to(device) / 127.5 - 1


def state_hash(net):
    digest = hashlib.sha256()
    for name, value in net.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def freeze():
    import numpy as np
    import psutil
    import torch
    from photo_revival.native_damage_models import losses
    require(not (OUT / "protocol.json").exists(), "Protocol already frozen")
    prior, d = base.check()
    audit_data = read(OUT / "audit/numeric_audit.json")
    review = read(OUT / "audit/visual_review.json")
    require(audit_data["status"] == "passed" and review["status"] == "reviewed", "Complete label audit first")
    require(set(review["sample_ids"]) == {r["id"] for r in d["samples"] if r["category"] == "weak"}, "Review every weak sample")
    require(sha(OUT / "dataset.json") == sha(PRIOR / "dataset.json"), "Dataset differs")
    require(torch.cuda.is_available() and psutil.virtual_memory().available >= 6 * 2**30, "Resources unavailable")
    base.setup()
    net = model().cuda()
    initial_hash = state_hash(net)
    frozen = base.frozen_hash(net)
    arrays = base.load_samples(d)
    checks = []
    old = base.model().cuda()
    with torch.inference_mode():
        for row in d["samples"]:
            for kind in ("damaged", "reference"):
                image = arrays[row["id"]][kind]
                old_response = old(base.tensor(image, "cuda")).sigmoid()
                new_response = net(tensor(image, "gray", "cuda")).sigmoid()
                rgb_response = net(tensor(image, "rgb", "cuda")).sigmoid()
                err = float((old_response - new_response).abs().max())
                require(err < 5e-5, "Expanded initialization does not preserve grayscale response")
                checks.append(dict(id=row["id"], kind=kind, gray_original_max_error=err,
                                   initial_gray_rgb_max_error=float((rgb_response-new_response).abs().max()),
                                   initial_gray_rgb_mean_error=float((rgb_response-new_response).abs().mean())))
    del old, old_response, new_response, rgb_response
    for arm in ARMS:
        net.zero_grad(set_to_none=True)
        sample = arrays[d["samples"][0]["id"]]
        truth = torch.from_numpy(sample["truth"] > 0).float()[None, None].cuda()
        loss = losses(net(tensor(sample["damaged"], arm, "cuda")), truth=truth)
        loss.backward()
        require(bool(torch.isfinite(loss)) and all(v.grad is None or torch.isfinite(v.grad).all() for v in net.parameters()), "Bad preflight gradients")
        require(base.frozen_hash(net) == frozen and state_hash(net) == initial_hash, "Preflight changed weights")
    write(OUT / "initialization_check.json", dict(records=checks, identical_initial_state_sha256=initial_hash,
        grayscale_preservation_tolerance=5e-5, initial_rgb_difference="PIL L is rounded to uint8; RGB luminance before the first convolution is not rounded. Measured, not assumed zero."))
    parameter_count = sum(v.numel() for v in net.parameters())
    trainable_count = sum(v.numel() for v in net.parameters() if v.requires_grad)
    del net, truth, loss
    gc.collect()
    torch.cuda.empty_cache()
    dependencies = dict(prior["dependencies"])
    for path in (Path(__file__), ROOT / "scripts/diagnostics/verify_scratch_color_ablation.py",
                 PRIOR / "protocol.json", OUT / "dataset.json", OUT / "audit/numeric_audit.json",
                 OUT / "audit/visual_review.json", OUT / "initialization_check.json"):
        dependencies[rel(path)] = sha(path)
    dependencies.update(audit_data["sheets"])
    protocol = dict(
        name=OUT.name, arms=list(ARMS), seed=prior["seed"], initial_checkpoint=prior["initial_checkpoint"],
        initial_sha256=prior["initial_sha256"], expanded_initial_state_sha256=initial_hash,
        first_conv_coefficients=list(COEFFICIENTS), dependencies=dependencies,
        schedule=prior["schedule"], epochs=prior["epochs"], thresholds=prior["thresholds"],
        primary_threshold=.5, secondary_threshold=.78, primary_epoch=96,
        training=prior["training"], fit_criteria=prior["fit_criteria"],
        loss_recipe="paired_structure in BOTH arms; existing positive + paired structure-weighted negative loss",
        input_difference="gray: PIL uint8 L repeated in 3 channels; rgb: unchanged RGB. Both use [-1,1].",
        architecture="Identical three-channel U-Net in both arms; only first convolution expanded from common checkpoint; no random head",
        parameter_count=parameter_count, trainable_count=trainable_count,
        stopping="Exactly 96 epochs / 1920 updates in both arms; no score-based early stopping or checkpoint selection",
        repair=prior["repair"], limits=prior["limits"],
        decision=dict(
            threshold=.5, epoch=96, weak_fit_recall_gain_min=.05, weak_fit_f1_gain_min=.05,
            conditions=[
                "weak fit macro recall and F1 each improve >= 5 percentage points",
                "weak probe macro recall and F1 do not decrease",
                "overall fit and probe macro recall and F1 do not decrease",
                "damaged-image normal FPR, reference coverage and normal-region repair MSE do not increase in fit or probe",
                "probe full-image repair MSE does not increase",
            ],
            scope="Screen for further investigation only, never production acceptance; no threshold tuning on probe",
        ),
        limitations=prior["limitations"] + [
            "Three-channel gray control is rerun; prior one-channel training is not the causal comparator",
            "Equal initialization, order and optimizer; floating-point/CUDA nondeterminism prevents bit-exact training guarantees",
            "RGB may exploit synthetic color/context shortcuts; selected synthetic crops cannot establish real-photo scratch accuracy",
            "Colors versus rounded luminance is the tested preprocessing difference; quantization is not separately ablated",
        ],
        device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
    )
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    print(json.dumps(dict(status="frozen", protocol_sha256=sha(OUT / "protocol.json"),
                         parameter_count=parameter_count, initial_state=initial_hash,
                         gray_initial_max_error=max(r["gray_original_max_error"] for r in checks))), flush=True)


def check():
    p, d = read(OUT / "protocol.json"), read(OUT / "dataset.json")
    require(sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(), "Changed protocol")
    for path, digest in {**p["dependencies"], **d["assets"], **d["input_sha256"]}.items():
        require(sha(ROOT / path) == digest, "Changed data/dependency: " + path)
    return p, d


def assess(net, arm, folder, d, arrays, p, epoch):
    import numpy as np
    import torch
    folder.mkdir(parents=True, exist_ok=False)
    responses = {}
    with torch.inference_mode():
        for row in d["samples"]:
            for kind in ("damaged", "reference"):
                response = net(tensor(arrays[row["id"]][kind], arm, "cuda")).sigmoid()[0, 0].cpu().numpy()
                require(response.shape == (256, 256) and np.isfinite(response).all(), "Invalid response")
                responses[row["id"] + "__" + kind] = response.copy()
    np.savez_compressed(folder / "responses.npz", **responses)
    records, groups, categories = [], {}, {}
    for threshold in p["thresholds"]:
        key = f"{threshold:.2f}"
        for row in d["samples"]:
            truth = arrays[row["id"]]["truth"] > 0
            pred = responses[row["id"] + "__damaged"] >= threshold
            records.append(dict(id=row["id"], group=row["group"], category=row["category"], threshold=threshold,
                **base.binary_metrics(pred, truth),
                reference_coverage=float((responses[row["id"] + "__reference"] >= threshold).mean())))
        groups[key], categories[key] = {}, {}
        for group in ("fit", "probe"):
            subset = [r for r in records if r["threshold"] == threshold and r["group"] == group]
            groups[key][group] = base.aggregate(subset)
            categories[key][group] = {cat: base.aggregate([r for r in subset if r["category"] == cat]) for cat in base.CATEGORIES}
    result = dict(arm=arm, epoch=epoch, groups=groups, categories=categories, records=records,
        fit_criterion_met=base.fitted(groups["0.50"]["fit"], p), responses_sha256=sha(folder / "responses.npz"),
        inference_uses_truth=False, protocol_sha256=sha(OUT / "protocol.json"))
    write(folder / "scores.json", result)
    print(json.dumps(dict(phase="assessment", arm=arm, epoch=epoch,
        fit=groups["0.50"]["fit"], probe=groups["0.50"]["probe"],
        weak_fit=categories["0.50"]["fit"]["weak"])), flush=True)


def train():
    import psutil
    import torch
    from photo_revival.native_damage_models import losses
    p, d = check()
    arrays = base.load_samples(d)
    for arm in ARMS:
        folder = OUT / arm
        if (folder / "runtime.json").exists():
            require(sha(folder / "final.pt") == read(folder / "runtime.json")["checkpoint_sha256"], "Changed final checkpoint")
            continue
        require(not folder.exists(), "Partial run exists; preserve and inspect")
        folder.mkdir()
        base.setup()
        net = model()
        start_hash = state_hash(net)
        require(start_hash == p["expanded_initial_state_sha256"], "Initial state mismatch")
        frozen_before = base.frozen_hash(net)
        before = {n: v.detach().clone() for n, v in net.named_parameters() if v.requires_grad}
        net.cuda()
        params = [v for v in net.parameters() if v.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=p["training"]["lr"], weight_decay=0.)
        assess(net, arm, folder / "epoch_000", d, arrays, p, 0)
        torch.cuda.reset_peak_memory_stats()
        started, logs = time.perf_counter(), []
        min_ram = psutil.virtual_memory().available
        for step, job in enumerate(p["schedule"], 1):
            data = arrays[job["id"]]
            optimizer.zero_grad(set_to_none=True)
            truth = torch.from_numpy(data["truth"] > 0).float()[None, None].cuda()
            positive = losses(net(tensor(data["damaged"], arm, "cuda")), truth=truth)
            require(bool(torch.isfinite(positive)), "Nonfinite positive loss")
            positive.backward()
            positive_value = float(positive.detach())
            del positive, truth
            st = torch.from_numpy(data["structure"] > 0)[None, None].cuda()
            negative = losses(net(tensor(data["reference"], arm, "cuda")), structure=st)
            require(bool(torch.isfinite(negative)), "Nonfinite negative loss")
            negative.backward()
            negative_value = float(negative.detach())
            del negative, st
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            logs.append(dict(step=step, epoch=job["epoch"], id=job["id"], positive_loss=positive_value,
                negative_loss=negative_value, grad_norm=float(norm), seconds=time.perf_counter()-started))
            min_ram = min(min_ram, psutil.virtual_memory().available)
            require(min_ram >= 4*2**30 and torch.cuda.max_memory_reserved() <= 6.5*2**30, "Resource guard")
            if step == 1 or step % 40 == 0:
                write(folder / "training_log.json", logs)
                status = dict(status="training", arm=arm, step=step, epoch=job["epoch"],
                              seconds=round(time.perf_counter()-started, 1), loss=positive_value, negative=negative_value)
                write(OUT / "status.json", status)
                print(json.dumps(status), flush=True)
            if step % 20 == 0 and job["epoch"] in p["epochs"]:
                require(all(bool(torch.isfinite(v).all()) for v in params), "Nonfinite parameters")
                assess(net, arm, folder / f'epoch_{job["epoch"]:03d}', d, arrays, p, job["epoch"])
        net.cpu()
        require(base.frozen_hash(net) == frozen_before, "Frozen BN changed")
        deltas = {n: float((v.detach()-before[n]).square().sum()) for n, v in net.named_parameters() if n in before}
        require(sum(v for n, v in deltas.items() if n.startswith("down_path.")) > 0, "Encoder unchanged")
        torch.save(dict(state_dict=net.state_dict(), arm=arm, epochs=96, steps=len(logs),
                        protocol_sha256=sha(OUT / "protocol.json")), folder / "final.pt")
        write(folder / "training_log.json", logs)
        write(folder / "runtime.json", dict(status="trained", arm=arm, final_epoch=96, steps=len(logs),
            assessments=[0]+p["epochs"], seconds=time.perf_counter()-started, initial_state_sha256=start_hash,
            checkpoint_sha256=sha(folder / "final.pt"), training_log_sha256=sha(folder / "training_log.json"),
            frozen_before=frozen_before, frozen_after=base.frozen_hash(net), parameter_delta_squared=deltas,
            trainable_names=sorted(before), min_available_ram_GiB=min_ram/2**30,
            peak_gpu_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
            final_scores_sha256=sha(folder / "epoch_096/scores.json")))
        del net, optimizer, params, before
        gc.collect()
        torch.cuda.empty_cache()
    write(OUT / "status.json", dict(status="trained"))


def evaluate():
    import cv2
    import numpy as np
    from PIL import Image
    p, d = check()
    arrays = base.load_samples(d)
    records, assets, contrast, methods = [], {}, [], {}
    for arm in ARMS:
        for epoch in (0, 96):
            method = f"{arm}_{epoch:03d}"
            folder = OUT / arm / f"epoch_{epoch:03d}"
            scores = read(folder / "scores.json")
            with np.load(folder / "responses.npz") as responses:
                for row in d["samples"]:
                    data = arrays[row["id"]]
                    truth = data["truth"] > 0
                    dg = gray(data["damaged"]).astype(np.int16) - gray(data["reference"]).astype(np.int16)
                    dr = np.max(abs(data["damaged"].astype(np.int16)-data["reference"].astype(np.int16)), axis=2)
                    for threshold in (.5, .78):
                        pred = responses[row["id"]+"__damaged"] >= threshold
                        regions = dict(weak=truth & (abs(dg)<3), gray_lost=truth & (dg==0) & (dr>0),
                                       rgb_identical=truth & (dr==0), dark=truth & (dg<=-3), bright=truth & (dg>=3))
                        for name, region in regions.items():
                            contrast.append(dict(method=method, id=row["id"], group=row["group"], threshold=threshold,
                                kind=name, pixels=int(region.sum()), detected=int((region & pred).sum())))
                        for kind in ("damaged", "reference"):
                            mask = responses[row["id"]+"__"+kind] >= threshold
                            source = data[kind]
                            result = source.copy()
                            if mask.any():
                                filled = cv2.inpaint(source, mask.astype(np.uint8)*255, 3., cv2.INPAINT_TELEA)
                                result[mask] = filled[mask]
                            require(np.array_equal(result[~mask], source[~mask]), "Repair outside mask")
                            error = (result.astype(np.int32)-data["reference"].astype(np.int32))**2
                            item = dict(method=method, id=row["id"], group=row["group"], kind=kind, threshold=threshold,
                                full_mse=float(error.mean()), masked_mse=float(error[truth].mean()), normal_mse=float(error[~truth].mean()),
                                input_mse=float(((source.astype(np.int32)-data["reference"].astype(np.int32))**2).mean()))
                            parent = OUT / "repair" / method / row["id"]
                            parent.mkdir(parents=True, exist_ok=True)
                            for suffix, image in (("mask", mask.astype(np.uint8)*255), ("telea", result)):
                                dest = parent / f"{kind}_{threshold:.2f}_{suffix}.png"
                                Image.fromarray(image).save(dest)
                                item[suffix+"_path"] = rel(dest)
                                assets[rel(dest)] = sha(dest)
                            records.append(item)
            methods[method] = dict(arm=arm, epoch=epoch, fixed05=scores["groups"]["0.50"],
                fixed078=scores["groups"]["0.78"], categories05=scores["categories"]["0.50"],
                fit_criterion_met=scores["fit_criterion_met"], repair={})
            for threshold in (.5, .78):
                methods[method]["repair"][f"{threshold:.2f}"] = {}
                for group in ("fit", "probe"):
                    methods[method]["repair"][f"{threshold:.2f}"][group] = {}
                    for kind in ("damaged", "reference"):
                        part = [r for r in records if r["method"] == method and r["threshold"] == threshold
                                and r["group"] == group and r["kind"] == kind]
                        methods[method]["repair"][f"{threshold:.2f}"][group][kind] = {
                            k: float(np.mean([r[k] for r in part])) for k in ("full_mse", "input_mse", "masked_mse", "normal_mse")}
    a, b = methods["gray_096"], methods["rgb_096"]
    gates = {}
    for metric, minimum in (("macro_recall", .05), ("macro_f1", .05)):
        gain = b["categories05"]["fit"]["weak"][metric] - a["categories05"]["fit"]["weak"][metric]
        gates["weak_fit_"+metric+"_gain"] = dict(value=gain, minimum=minimum, passed=gain>=minimum)
        value = b["categories05"]["probe"]["weak"][metric]-a["categories05"]["probe"]["weak"][metric]
        gates["weak_probe_"+metric+"_change"] = dict(value=value, minimum=0., passed=value>=0.)
    for group in ("fit", "probe"):
        for metric in ("macro_recall", "macro_f1", "normal_fpr", "reference_coverage"):
            value = b["fixed05"][group][metric]-a["fixed05"][group][metric]
            higher = metric in ("macro_recall", "macro_f1")
            gates[group+"_"+metric+"_change"] = dict(value=value, direction="nondecrease" if higher else "nonincrease",
                                                     passed=value>=0 if higher else value<=0)
        value = b["repair"]["0.50"][group]["damaged"]["normal_mse"]-a["repair"]["0.50"][group]["damaged"]["normal_mse"]
        gates[group+"_normal_repair_mse_change"] = dict(value=value, direction="nonincrease", passed=value<=0)
    value = b["repair"]["0.50"]["probe"]["damaged"]["full_mse"]-a["repair"]["0.50"]["probe"]["damaged"]["full_mse"]
    gates["probe_full_repair_mse_change"] = dict(value=value, direction="nonincrease", passed=value<=0)
    write(OUT / "repair_records.json", records)
    write(OUT / "repair_assets.json", assets)
    write(OUT / "contrast_records.json", contrast)
    summary = dict(status="evaluated", protocol_sha256=sha(OUT / "protocol.json"), methods=methods,
        decision_gates=gates, passes_investigation_screen=all(r["passed"] for r in gates.values()),
        diagnostic_only=True, production_changed=False, probe_is_new_blind_test=False)
    write(OUT / "summary.json", summary)
    print(json.dumps(dict(status="evaluated", decision_gates=gates,
                         passes_investigation_screen=summary["passes_investigation_screen"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("audit", "freeze", "train", "evaluate"))
    globals()[parser.parse_args().action]()
