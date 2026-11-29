"""Matched four-crop ablation of damaged-image exterior-band negative loss."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.diagnostics import scratch_single_pair as prior

base, color = prior.base, prior.color
read, write, sha, rel, require = prior.read, prior.write, prior.sha, prior.rel, prior.require
OUT = ROOT / "artifacts/evaluations/scratch_boundary_ablation_20261021"


def masks(truth):
    import cv2
    import numpy as np
    distance = cv2.distanceTransform((~truth).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outer = (~truth) & (distance <= 3)
    yy, xx = np.ogrid[-3:4, -3:4]
    disk = ((xx*xx+yy*yy) <= 9).astype(np.uint8)
    require(np.array_equal(outer, (cv2.dilate(truth.astype(np.uint8), disk) > 0) & ~truth), "Band geometry mismatch")
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    inner = truth & (cv2.dilate((~truth).astype(np.uint8), cross, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0)
    require(outer.any() and inner.any() and not (outer & truth).any(), "Invalid boundary")
    return outer, inner


def prepare():
    import numpy as np
    import psutil
    import torch
    from PIL import Image, ImageDraw, ImageFont
    require(not OUT.exists(), "Preserve existing experiment")
    old, d = prior.check()
    verification = read(prior.OUT / "verification.json")
    require(verification["status"] == "passed" and verification["summary_sha256"] == sha(prior.OUT / "summary.json"), "Verify historical control")
    runtime = read(prior.OUT / "four_pairs/runtime.json")
    require(runtime["arm"] == "paired_support" and runtime["steps"] == 2400, "Wrong control")
    require(psutil.virtual_memory().available >= 6*2**30 and torch.cuda.is_available(), "Resources unavailable")
    arrays = base.load_samples(d)
    base.setup()
    net = color.model().cuda()
    require(color.state_hash(net) == old["initial_state_sha256"], "Initialization mismatch")
    first = arrays[old["four_ids"][0]]
    ring, _ = masks(first["truth"] > 0)
    net.zero_grad(set_to_none=True)
    backward_pair(net, first, ring, .5)
    require(all(v.grad is None or bool(torch.isfinite(v.grad).all()) for v in net.parameters()), "Nonfinite gradient")
    require(color.state_hash(net) == old["initial_state_sha256"], "Preflight changed weights")
    del net
    gc.collect()
    torch.cuda.empty_cache()
    OUT.mkdir()
    band_records, band_assets = [], {}
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    for row in d["samples"]:
        data = arrays[row["id"]]
        truth = data["truth"] > 0
        ring, inner = masks(truth)
        record = dict(id=row["id"], truth_pixels=int(truth.sum()), exterior3_pixels=int(ring.sum()),
                      inner1_pixels=int(inner.sum()), exterior_overlap_truth=0)
        for name, mask in (("outer3", ring), ("inner1", inner)):
            path = OUT / "bands" / f'{row["id"]}_{name}.png'
            path.parent.mkdir(exist_ok=True)
            Image.fromarray(mask.astype(np.uint8)*255).save(path)
            record[name+"_path"] = rel(path)
            band_assets[rel(path)] = sha(path)
        overlay = data["damaged"].copy()
        overlay[truth] = (30, 175, 115)
        overlay[ring] = (225, 75, 60)
        sheet = Image.new("RGB", (824, 338), "#f3f6fa")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), f'{row["id"]} · 原标签 {truth.sum()} px · 标注外 3 像素负区域 {ring.sum()} px', font=font, fill="#193046")
        for i, (title, value) in enumerate((("现有受损图", data["damaged"]), ("绿：原正标签 / 红：附加负监督", overlay), ("只增权重，不改变原标签", ring.astype(np.uint8)*255))):
            x = 12+i*272
            draw.text((x, 42), title, font=font, fill="#193046")
            sheet.paste(Image.fromarray(value).convert("RGB"), (x, 66))
        path = OUT / "bands" / (row["id"]+"_audit.png")
        sheet.save(path)
        band_assets[rel(path)] = sha(path)
        band_records.append(record)
    write(OUT / "dataset.json", d)
    write(OUT / "band_audit.json", dict(records=band_records, assets=band_assets,
        description="Euclidean exterior distance >0 and <=3 native pixels. Includes gaps between support speckles; excludes all original positives. Original labels unchanged."))
    deps = dict(old["dependencies"])
    control = prior.OUT / "four_pairs"
    frozen_control_files = [control / "runtime.json", control / "training_log.json", control / "final.pt",
        control / "step_1600.pt", prior.OUT / "protocol.json", prior.OUT / "verification.json", prior.OUT / "summary.json"]
    for step in old["four_checks"]:
        frozen_control_files.extend([control / f"step_{step:04d}/responses.npz", control / f"step_{step:04d}/scores.json"])
    for path in [*frozen_control_files, Path(__file__), ROOT / "scripts/diagnostics/verify_scratch_boundary_ablation.py",
                 OUT / "dataset.json", OUT / "band_audit.json"]:
        deps[rel(path)] = sha(path)
    deps.update(band_assets)
    p = dict(name=OUT.name, dependencies=deps, control_folder=rel(control),
        control_reused=True, control_description="Verified archived four-pair run, not rerun. Same initial state, data, seed, full 2400-item schedule, optimizer/settings. CUDA backward has small nondeterminism; single-seed diagnostic.",
        initial_checkpoint=old["initial_checkpoint"], initial_sha256=old["initial_sha256"], initial_state_sha256=old["initial_state_sha256"],
        frozen_state_sha256=old["frozen_state_sha256"], first_conv_coefficients=old["first_conv_coefficients"],
        seed=old["seed"], training=old["training"], schedule=old["four_schedule"], checks=old["four_checks"],
        fit_ids=old["four_ids"], thresholds=old["thresholds"], primary_threshold=.5, primary_step=2400,
        criteria=old["criteria"], original_stability_steps=old["four_decision_steps"],
        boundary_weight=.5, boundary_radius=3,
        loss="Existing paired_support loss unchanged, plus 0.5 * mean(softplus(damaged_logits[exterior3])). Added term uses the same damaged-image forward. Reference loss is unchanged.",
        screen=dict(recall_drop_max=.02, boundary_fp_reduction_min=.5,
            scope="Fixed final step 2400 / threshold0.50; all four cases meet original high-fit criteria; each recall drops <=2pp, F1/precision do not fall, normal FPR/normal repair MSE do not rise; pooled band FP halves; mean full-image repair MSE does not rise. Observation cases descriptive only. Never deployment acceptance."),
        inference="RGB image alone. No truth, reference, band, probability erosion or postprocessing at inference.",
        repair=old["repair"], limits=old["limits"],
        limitations=["Four selected synthetic training crops; two observation crops share the initial model historical training pool, not new blind tests",
                     "Support masks include abrasion/speckles and reference images need not be pristine; no label edits",
                     "600 exposures per fit crop; compare to archived four-crop control, not single-crop scores",
                     "One added loss coefficient, fixed before training; no weight, threshold or checkpoint search",
                     "No original 12/54 validation images read, no generated damage, no production replacement"],
        device=torch.cuda.get_device_name(), torch_version=str(torch.__version__))
    write(OUT / "protocol.json", p)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    print(dict(status="frozen", protocol_sha256=sha(OUT / "protocol.json"), band_counts=band_records), flush=True)


def check():
    p, d = read(OUT / "protocol.json"), read(OUT / "dataset.json")
    require(sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(), "Protocol changed")
    for path, digest in {**p["dependencies"], **d["assets"], **d["input_sha256"]}.items():
        require(sha(ROOT / path) == digest, "Changed dependency: "+path)
    return p, d


def backward_pair(net, data, ring, weight):
    import torch
    import torch.nn.functional as F
    from photo_revival.native_damage_models import losses
    mask = torch.from_numpy(data["truth"] > 0)[None, None].cuda()
    band = torch.from_numpy(ring)[None, None].cuda()
    logits = net(color.tensor(data["damaged"], "rgb", "cuda"))
    original = losses(logits, truth=mask.float()) + .5*F.softplus(-logits[mask]).mean()
    extra = weight*F.softplus(logits[band]).mean()
    positive = original+extra
    require(bool(torch.isfinite(positive)), "Nonfinite damaged loss")
    positive.backward()
    pos, ext = float(original.detach()), float(extra.detach())
    del logits, positive, original, extra
    st = torch.from_numpy(data["structure"] > 0)[None, None].cuda()
    logits = net(color.tensor(data["reference"], "rgb", "cuda"))
    negative = losses(logits, structure=st) + .5*F.softplus(logits[mask]).mean()
    require(bool(torch.isfinite(negative)), "Nonfinite reference loss")
    negative.backward()
    return pos, ext, float(negative.detach())


def response_path(arm, step, p):
    folder = ROOT / p["control_folder"] if arm == "control" else OUT / "boundary"
    return folder / f"step_{step:04d}/responses.npz"


def score(arm, step, p, d, arrays):
    import numpy as np
    source = response_path(arm, step, p)
    records = []
    with np.load(source) as probs:
        for row in d["samples"]:
            sid = row["id"]
            mask = arrays[sid]["truth"] > 0
            ring, inner = masks(mask)
            a, b = probs[sid+"__damaged"], probs[sid+"__reference"]
            for th in p["thresholds"]:
                pred, ref = a >= th, b >= th
                r = dict(id=sid, threshold=th, role="fit" if sid in p["fit_ids"] else "observation",
                    **base.binary_metrics(pred, mask), reference_coverage=float(ref.mean()),
                    reference_at_support=float(ref[mask].mean()), band_fp=int((pred & ring).sum()),
                    band_pixels=int(ring.sum()), inner_recall=float(pred[inner].mean()), inner_pixels=int(inner.sum()))
                r["criteria_passed"] = prior.passed(r, p)
                records.append(r)
    result = dict(arm=arm, step=step, records=records, responses_path=rel(source), responses_sha256=sha(source),
        protocol_sha256=sha(OUT / "protocol.json"), inference_uses_truth=False,
        fit_passed=all(r["criteria_passed"] for r in records if r["role"] == "fit" and r["threshold"] == .5))
    write(OUT / arm / f"step_{step:04d}/scores.json", result)
    return result


def assess(net, step, p, d, arrays):
    import numpy as np
    import torch
    path = response_path("boundary", step, p)
    path.parent.mkdir(exist_ok=False)
    responses = {}
    with torch.inference_mode():
        for sid, data in arrays.items():
            for kind in ("damaged", "reference"):
                a = net(color.tensor(data[kind], "rgb", "cuda")).sigmoid()[0, 0].cpu().numpy()
                require(a.shape == (256, 256) and np.isfinite(a).all(), "Invalid inference")
                responses[sid+"__"+kind] = a.copy()
    np.savez_compressed(path, **responses)
    if step == 0:
        with np.load(response_path("control", 0, p)) as old:
            require(all(np.array_equal(a, old[k]) for k, a in responses.items()), "Initial response differs from control")
    result = score("boundary", step, p, d, arrays)
    print(dict(assessment=step, fit=[r for r in result["records"] if r["role"] == "fit" and r["threshold"] == .5]), flush=True)


def train():
    import psutil
    import torch
    p, d = check()
    arrays = base.load_samples(d)
    folder = OUT / "boundary"
    require(not folder.exists(), "Preserve partial/completed candidate")
    folder.mkdir()
    for step in p["checks"]:
        score("control", step, p, d, arrays)
    base.setup()
    net = color.model()
    require(color.state_hash(net) == p["initial_state_sha256"], "Wrong initial state")
    before = {n: v.detach().clone() for n, v in net.named_parameters() if v.requires_grad}
    net.cuda()
    params = [v for v in net.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=p["training"]["lr"], weight_decay=p["training"]["weight_decay"])
    bands = {sid: masks(data["truth"] > 0)[0] for sid, data in arrays.items()}
    assess(net, 0, p, d, arrays)
    torch.cuda.reset_peak_memory_stats()
    started, logs = time.perf_counter(), []
    min_ram = psutil.virtual_memory().available
    for step, sid in enumerate(p["schedule"], 1):
        optimizer.zero_grad(set_to_none=True)
        pos, extra, neg = backward_pair(net, arrays[sid], bands[sid], p["boundary_weight"])
        norm = torch.nn.utils.clip_grad_norm_(params, p["training"]["grad_clip"], error_if_nonfinite=True)
        optimizer.step()
        logs.append(dict(step=step, id=sid, positive_original_loss=pos, boundary_loss=extra, negative_loss=neg,
                         grad_norm=float(norm), seconds=time.perf_counter()-started))
        min_ram = min(min_ram, psutil.virtual_memory().available)
        require(min_ram >= p["limits"]["min_ram_GiB"]*2**30 and torch.cuda.max_memory_reserved() <= p["limits"]["max_reserved_vram_GiB"]*2**30, "Resource limit")
        if step == 1 or step % 50 == 0:
            write(folder / "training_log.json", logs)
            status = dict(status="training", step=step, total=len(p["schedule"]), seconds=time.perf_counter()-started,
                          positive_loss=pos, boundary_loss=extra, negative_loss=neg)
            write(OUT / "status.json", status)
            print(status, flush=True)
        if step in p["checks"]:
            assess(net, step, p, d, arrays)
            if step in p["original_stability_steps"]:
                torch.save(dict(state_dict={n: v.detach().cpu().clone() for n, v in net.state_dict().items()},
                    step=step, protocol_sha256=sha(OUT / "protocol.json")), folder / f"step_{step:04d}.pt")
    net.cpu()
    require(base.frozen_hash(net) == p["frozen_state_sha256"], "Frozen BN changed")
    deltas = {n: float((v.detach()-before[n]).square().sum()) for n, v in net.named_parameters() if n in before}
    require(sum(v for n, v in deltas.items() if n.startswith("down_path.")) > 0, "Encoder unchanged")
    torch.save(dict(optimizer=optimizer.state_dict(), step=2400, protocol_sha256=sha(OUT / "protocol.json")), folder / "optimizer_2400.pt")
    write(folder / "runtime.json", dict(status="trained", steps=len(logs), initial_state_sha256=p["initial_state_sha256"],
        frozen_after=base.frozen_hash(net), parameter_delta_squared=deltas, trainable_names=sorted(before),
        training_log_sha256=sha(folder / "training_log.json"), checkpoints={str(s): sha(folder / f"step_{s:04d}.pt") for s in p["original_stability_steps"]},
        optimizer_sha256=sha(folder / "optimizer_2400.pt"), seconds=time.perf_counter()-started,
        min_available_ram_GiB=min_ram/2**30, peak_gpu_reserved_GiB=torch.cuda.max_memory_reserved()/2**30))
    write(OUT / "status.json", dict(status="trained"))


def evaluate():
    import cv2
    import numpy as np
    from PIL import Image
    p, d = check()
    arrays = base.load_samples(d)
    endpoints, repairs, assets = {}, [], {}
    for arm in ("control", "boundary"):
        endpoints[arm] = read(OUT / arm / "step_2400/scores.json")
        with np.load(response_path(arm, 2400, p)) as probs:
            for sid, data in arrays.items():
                truth = data["truth"] > 0
                for th in p["thresholds"]:
                    for kind in ("damaged", "reference"):
                        mask = probs[sid+"__"+kind] >= th
                        source, result = data[kind], data[kind].copy()
                        if mask.any():
                            filled = cv2.inpaint(source, mask.astype(np.uint8)*255, 3., cv2.INPAINT_TELEA)
                            result[mask] = filled[mask]
                        require(np.array_equal(result[~mask], source[~mask]), "Writeback outside prediction")
                        err = (result.astype(np.int32)-data["reference"].astype(np.int32))**2
                        r = dict(arm=arm, id=sid, threshold=th, kind=kind, full_mse=float(err.mean()),
                            masked_mse=float(err[truth].mean()), normal_mse=float(err[~truth].mean()),
                            input_mse=float(((source.astype(np.int32)-data["reference"].astype(np.int32))**2).mean()))
                        for suffix, value in (("mask", mask.astype(np.uint8)*255), ("telea", result)):
                            path = OUT / "repair" / arm / sid / f"{kind}_{th:.2f}_{suffix}.png"
                            path.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(value).save(path)
                            r[suffix+"_path"] = rel(path)
                            assets[rel(path)] = sha(path)
                        repairs.append(r)
    by = {a: {r["id"]: r for r in endpoints[a]["records"] if r["threshold"] == .5} for a in endpoints}
    rp = {(r["arm"], r["id"], r["kind"]): r for r in repairs if r["threshold"] == .5}
    gates = {}
    for sid in p["fit_ids"]:
        a, b = by["control"][sid], by["boundary"][sid]
        gates[sid] = dict(high_fit=b["criteria_passed"], recall_preserved=b["recall"] >= a["recall"]-p["screen"]["recall_drop_max"],
            precision_nondecrease=b["precision"] >= a["precision"], f1_nondecrease=b["f1"] >= a["f1"],
            normal_fpr_nonincrease=b["normal_fpr"] <= a["normal_fpr"],
            normal_repair_mse_nonincrease=rp[("boundary", sid, "damaged")]["normal_mse"] <= rp[("control", sid, "damaged")]["normal_mse"])
    old_fp = sum(by["control"][sid]["band_fp"] for sid in p["fit_ids"])
    new_fp = sum(by["boundary"][sid]["band_fp"] for sid in p["fit_ids"])
    collective = dict(band_fp_at_least_halved=new_fp <= old_fp*(1-p["screen"]["boundary_fp_reduction_min"]),
        mean_full_repair_mse_nonincrease=sum(rp[("boundary", sid, "damaged")]["full_mse"] for sid in p["fit_ids"]) <= sum(rp[("control", sid, "damaged")]["full_mse"] for sid in p["fit_ids"]))
    write(OUT / "repair_records.json", repairs)
    write(OUT / "repair_assets.json", assets)
    summary = dict(status="evaluated", protocol_sha256=sha(OUT / "protocol.json"), endpoints=endpoints,
        gates=gates, collective_gates=collective, band_fp_control=old_fp, band_fp_boundary=new_fp,
        passes_screen=all(all(g.values()) for g in gates.values()) and all(collective.values()),
        original_sustained_fit=all(read(OUT / "boundary" / f"step_{step:04d}/scores.json")["fit_passed"] for step in p["original_stability_steps"]),
        control_reused=True, production_changed=False, labels_changed=False, diagnostic_only=True)
    write(OUT / "summary.json", summary)
    print(dict(passes_screen=summary["passes_screen"], gates=gates, collective=collective), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "train", "evaluate"))
    globals()[parser.parse_args().action]()
