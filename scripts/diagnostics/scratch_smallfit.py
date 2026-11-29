"""Bounded, native-pixel memorization diagnostic; detection -> mask -> Telea.

Only existing train pairs are read. Crops are chosen from labels, never model
outputs. This is deliberately NOT a deployment or generalization benchmark.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
OUT = ROOT / "artifacts/evaluations/scratch_smallfit_20261020"
PARENT = ROOT / "artifacts/evaluations/native512_method_comparison_20261020"
INITIAL = PARENT / "unet_full/final.pt"
SEED = 2026102021
SIZE = 256
CATEGORIES = ("dark", "bright", "weak", "thin_proxy", "structure")
ARMS = ("damage_only", "paired_structure")
EPOCHS = (4, 8, 16, 32, 64, 96)
GRID = (.05, .1, .2, .3, .4, .5, .6, .7, .74, .78, .8, .9, .95)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def pixels(path, mode="RGB"):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        return np.array(im.convert(mode))


def gray(rgb):
    import numpy as np
    from PIL import Image
    return np.array(Image.fromarray(rgb).convert("L"))


def structure(reference):
    import cv2
    import numpy as np
    return cv2.dilate(cv2.Canny(gray(reference), 50, 150), np.ones((3, 3), np.uint8)) > 0


def prepare():
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    require(not OUT.exists(), "Output already exists; preserve the previous diagnostic")
    parent = read(PARENT / "protocol.json")
    require(sha(INITIAL) == read(PARENT / "unet_full/runtime.json")["checkpoint_sha256"], "Initial weight mismatch")
    rows = parent["train"]
    forbidden_sources = {r["source_id"] for r in parent["dev"] + parent["confirmation"]}
    forbidden_groups = {r["content_group"] for r in parent["dev"] + parent["confirmation"]}
    require(not forbidden_sources.intersection(r["source_id"] for r in rows), "Source split overlap")
    require(not forbidden_groups.intersection(r["content_group"] for r in rows), "Content split overlap")
    candidates = []
    last_reference_path, reference = None, None
    for i, row in enumerate(rows):
        if row["clean_path"] != last_reference_path:
            reference = pixels(ROOT / row["clean_path"])
            last_reference_path = row["clean_path"]
        damaged = pixels(ROOT / row["degraded_path"])
        raw = pixels(ROOT / row["mask_path"], "L")
        require(reference.shape == damaged.shape == (512, 512, 3), "Native512 source required")
        require(np.isin(raw, [0, 255]).all(), "Nonbinary saved mask")
        mask = raw > 0
        require(np.array_equal(reference[~mask], damaged[~mask]), "Unlabelled pair changes")
        delta = gray(damaged).astype(np.int16) - gray(reference).astype(np.int16)
        st = structure(reference)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        ids = [j for j in range(1, count)
               if stats[j, cv2.CC_STAT_AREA] >= 32
               and max(stats[j, 2:4]) >= 24
               and max(stats[j, 2:4]) / max(1, min(stats[j, 2:4])) >= 4
               and stats[j, cv2.CC_STAT_AREA] / max(stats[j, 2:4]) <= 8]
        thin = np.isin(labels, ids) if ids else np.zeros_like(mask)
        for y in (0, 128, 256):
            for x in (0, 128, 256):
                s = np.s_[y:y+SIZE, x:x+SIZE]
                support = int(mask[s].sum())
                if not 512 <= support <= SIZE * SIZE * .30:
                    continue
                counts = dict(dark=int((mask[s] & (delta[s] <= -3)).sum()),
                              bright=int((mask[s] & (delta[s] >= 3)).sum()),
                              weak=int((mask[s] & (abs(delta[s]) < 3)).sum()),
                              gray_identical=int((mask[s] & (delta[s] == 0)).sum()),
                              rgb_identical=int((mask[s] & np.all(damaged[s] == reference[s], axis=2)).sum()),
                              thin_proxy=int(thin[s].sum()), structure=int(st[s].sum()))
                scores = {k: counts[k] / support for k in CATEGORIES if k != "structure"}
                scores["structure"] = counts["structure"] / (SIZE * SIZE)
                candidates.append(dict(row_index=i, bbox=[x, y, x+SIZE, y+SIZE],
                                       support=support, counts=counts, scores=scores))
        if (i + 1) % 400 == 0:
            print(json.dumps(dict(phase="sampling", pairs=i+1, total=len(rows))), flush=True)
    # Four fit and two probe sources per diagnostic bucket; all 30 sources differ.
    # The bucket names are numeric proxies, not human semantic annotations.
    used_sources, used_groups, used_hashes, selected = set(), set(), set(), []
    for round_index in range(6):
        for category in CATEGORIES:
            ranked = sorted(candidates, key=lambda c: (-c["scores"][category],
                           -c["counts"][category], rows[c["row_index"]]["record_id"], c["bbox"]))
            chosen = None
            for candidate in ranked:
                row = rows[candidate["row_index"]]
                if (row["source_id"] in used_sources or row["content_group"] in used_groups
                        or row["source_content_hash"] in used_hashes):
                    continue
                if candidate["counts"][category] < (64 if category == "thin_proxy" else 128):
                    continue
                chosen = candidate
                break
            require(chosen is not None, "Not enough distinct sources for " + category)
            row = rows[chosen["row_index"]]
            used_sources.add(row["source_id"])
            used_groups.add(row["content_group"])
            used_hashes.add(row["source_content_hash"])
            split = "fit" if round_index < 4 else "probe"
            sid = f"{split}_{category}_{round_index+1:02d}"
            selected.append(dict(id=sid, group=split, category=category,
                                 row=row, **chosen))
    assets, input_hashes, sheets = {}, {}, []
    OUT.mkdir(parents=True)
    for item in selected:
        x, y, x2, y2 = item["bbox"]
        row = item["row"]
        sample = OUT / "samples" / item["id"]
        sample.mkdir(parents=True)
        data = {k: pixels(ROOT / row[path], mode)[y:y2, x:x2]
                for k, path, mode in (("reference", "clean_path", "RGB"),
                                     ("damaged", "degraded_path", "RGB"),
                                     ("truth", "mask_path", "L"))}
        data["structure"] = structure(data["reference"]).astype(np.uint8) * 255
        delta = gray(data["damaged"]).astype(np.int16) - gray(data["reference"]).astype(np.int16)
        support = data["truth"] > 0
        change = np.zeros_like(data["damaged"])
        change[support & (delta <= -3)] = (228, 70, 70)
        change[support & (delta >= 3)] = (50, 150, 240)
        change[support & (abs(delta) < 3)] = (245, 190, 50)
        data["change"] = change
        item["paths"] = {}
        for key, array in data.items():
            path = sample / (key + ".png")
            Image.fromarray(array).save(path)
            item["paths"][key] = rel(path)
            assets[rel(path)] = sha(path)
        for key in ("clean_path", "degraded_path", "mask_path", "alpha_path", "metadata_path"):
            input_hashes[row[key]] = sha(ROOT / row[key])
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    for category in CATEGORIES:
        members = [r for r in selected if r["category"] == category]
        for page in range(2):
            canvas = Image.new("RGB", (1088, 925), "#f3f6fa")
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 8), f"{category}: reference | damaged | saved support | signed change (red dark, blue bright, yellow weak)", font=font, fill="#162534")
            for index, item in enumerate(members[page*3:page*3+3]):
                top = 42 + index * 292
                draw.text((12, top), f'{item["id"]} / {item["row"]["source_id"]} / {item["row"]["level"]} / {item["bbox"]}', font=font, fill="#162534")
                for column, key in enumerate(("reference", "damaged", "truth", "change")):
                    canvas.paste(Image.open(ROOT / item["paths"][key]).convert("RGB"), (12 + column*268, top+26))
            path = OUT / "preparation" / f"labels_{category}_{page+1}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(path)
            sheets.append(rel(path))
    data = dict(samples=selected, assets=assets, input_sha256=input_hashes, sheets=sheets,
                candidate_crops=len(candidates), parent_protocol_sha256=sha(PARENT / "protocol.json"),
                fit_sources=20, probe_sources=10,
                sampling="Deterministic label/contrast/geometric rankings on train only, no model predictions; 256 crops without resize",
                label_semantics="Original synthetic alpha support, not human scratch gold; references are weak preserve-content negatives",
                probe_semantics="Source-disjoint from this fit subset, but previously exposed to initial model training; not independent generalization",
                forbidden_eval_sources_sorted=sorted(forbidden_sources))
    write(OUT / "dataset.json", data)
    print(json.dumps(dict(status="prepared", samples=len(selected), sheets=sheets)), flush=True)


def setup(cuda=True):
    import numpy as np
    import torch
    torch.set_num_threads(4)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True, warn_only=cuda)
    if cuda:
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def model():
    import torch
    from photo_revival.learned_scratch_detection import _load_model
    net = copy.deepcopy(_load_model()[0]).float()
    net.load_state_dict(torch.load(INITIAL, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    net.requires_grad_(True).eval()
    for layer in net.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.requires_grad_(False)
    return net


def tensor(rgb, device):
    import torch
    return torch.from_numpy(gray(rgb).copy()).float()[None, None].to(device) / 127.5 - 1


def frozen_hash(net):
    digest = hashlib.sha256()
    trainable = {n for n, p in net.named_parameters() if p.requires_grad}
    for name, value in net.state_dict().items():
        if name not in trainable:
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def freeze():
    import psutil
    import torch
    from photo_revival.native_damage_models import losses
    require(not (OUT / "protocol.json").exists(), "Protocol already frozen")
    dataset = read(OUT / "dataset.json")
    review = read(OUT / "preparation/visual_review.json")
    require(review["status"] == "reviewed" and set(review["sample_ids"]) == {r["id"] for r in dataset["samples"]}, "Review all samples first")
    require(torch.cuda.is_available() and psutil.virtual_memory().available >= 6 * 2**30, "Training resources unavailable")
    for path, digest in {**dataset["assets"], **dataset["input_sha256"]}.items():
        require(sha(ROOT / path) == digest, "Changed data: " + path)
    setup()
    net = model().cuda()
    frozen = frozen_hash(net)
    row = dataset["samples"][0]
    x = tensor(pixels(ROOT / row["paths"]["damaged"]), "cuda")
    y = torch.from_numpy(pixels(ROOT / row["paths"]["truth"], "L") > 0).float()[None, None].cuda()
    output = net(x)
    require(tuple(output.shape) == (1, 1, SIZE, SIZE), "Native crop output mismatch")
    loss = losses(output, truth=y)
    loss.backward()
    require(bool(torch.isfinite(loss)) and all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()), "Invalid gradient preflight")
    require(frozen_hash(net) == frozen, "Normalization changed during preflight")
    del net, output, x, y, loss
    gc.collect()
    torch.cuda.empty_cache()
    dependencies = [Path(__file__), ROOT / "scripts/diagnostics/verify_scratch_smallfit.py",
                    ROOT / "src/photo_revival/native_damage_models.py",
                    ROOT / "src/photo_revival/learned_scratch_detection.py",
                    ROOT / "third_party/Bringing-Old-Photos-Back-to-Life/Global/detection_models/networks.py",
                    INITIAL, PARENT / "protocol.json", PARENT / "unet_full/runtime.json",
                    OUT / "dataset.json", OUT / "preparation/visual_review.json"]
    dependencies += [ROOT / p for p in dataset["sheets"]]
    rng = random.Random(SEED)
    schedule = []
    fit_ids = [r["id"] for r in dataset["samples"] if r["group"] == "fit"]
    for epoch in range(1, max(EPOCHS) + 1):
        order = fit_ids.copy()
        rng.shuffle(order)
        schedule.extend(dict(epoch=epoch, id=sid) for sid in order)
    protocol = dict(name=OUT.name, seed=SEED, arms=list(ARMS), native_crop_size=SIZE,
                    initial_checkpoint=rel(INITIAL), initial_sha256=sha(INITIAL),
                    dependencies={rel(p): sha(p) for p in dependencies}, schedule=schedule,
                    epochs=list(EPOCHS), thresholds=list(GRID), primary_threshold=.5, secondary_threshold=.78,
                    training=dict(lr=1e-4, weight_decay=0., batch_size=1, float32=True,
                                  augmentation="none; fixed native crops", trainable="all non-BatchNorm parameters",
                                  normalization="all BN affine parameters and statistics frozen; model.eval()",
                                  positive="BCE(pos_weight=3)+0.5*softDice",
                                  paired_negative="0.25*(0.75*structure-weighted BCE+0.25*top1pct structure BCE)",
                                  gradient_clip=1., max_epochs=96),
                    early_stop="Two consecutive scheduled assessments meeting fixed0.5 fit criteria; no probe-based selection",
                    fit_criteria=dict(pixel_precision_min=.90, macro_recall_min=.90, macro_f1_min=.90,
                                      fraction_cases_f1_ge_085_min=.80),
                    repair="Only predicted masks; Telea radius3; hard writeback; never feed reference/truth to detector",
                    limits=dict(min_ram_GiB=4., max_reserved_vram_GiB=6.5),
                    device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                    limitations=["Single seed, small deliberately selected crop set; training fit is not generalization",
                                 dataset["probe_semantics"], dataset["label_semantics"],
                                 "256 native crops retain pixel scale but change image context and crop boundaries",
                                 "Gray weak/bright/dark and geometric thin buckets are proxies, not scratch class truth",
                                 "Upstream reflection-padding CUDA backward is nondeterministic",
                                 "No production export, no confirmation/test image reads, no synthetic damage generation"])
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    print(json.dumps(dict(status="frozen", protocol_sha256=sha(OUT / "protocol.json"), max_updates_per_arm=len(schedule))), flush=True)


def check():
    p = read(OUT / "protocol.json")
    require(sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(), "Changed protocol")
    for path, digest in p["dependencies"].items():
        require(sha(ROOT / path) == digest, "Changed dependency: " + path)
    d = read(OUT / "dataset.json")
    for path, digest in {**d["assets"], **d["input_sha256"]}.items():
        require(sha(ROOT / path) == digest, "Changed input: " + path)
    return p, d


def load_samples(dataset):
    return {r["id"]: {k: pixels(ROOT / path, "L" if k in ("truth", "structure") else "RGB")
                     for k, path in r["paths"].items() if k != "change"} for r in dataset["samples"]}


def binary_metrics(pred, truth):
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    tn = int((~pred & ~truth).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/(tp+fp) if tp+fp else 0.,
                recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn),
                normal_fpr=fp/(fp+tn), coverage=float(pred.mean()))


def aggregate(rows):
    import numpy as np
    tp, fp = sum(r["tp"] for r in rows), sum(r["fp"] for r in rows)
    return dict(pixel_precision=tp/(tp+fp) if tp+fp else 0.,
                macro_recall=float(np.mean([r["recall"] for r in rows])),
                macro_f1=float(np.mean([r["f1"] for r in rows])),
                normal_fpr=sum(r["fp"] for r in rows)/sum(r["fp"]+r["tn"] for r in rows),
                fraction_cases_f1_ge_085=float(np.mean([r["f1"] >= .85 for r in rows])),
                reference_coverage=float(np.mean([r["reference_coverage"] for r in rows])))


def fitted(summary, protocol):
    c = protocol["fit_criteria"]
    return (summary["pixel_precision"] >= c["pixel_precision_min"]
            and summary["macro_recall"] >= c["macro_recall_min"]
            and summary["macro_f1"] >= c["macro_f1_min"]
            and summary["fraction_cases_f1_ge_085"] >= c["fraction_cases_f1_ge_085_min"])


def assess(net, folder, dataset, arrays, protocol, epoch):
    import numpy as np
    import torch
    folder.mkdir(parents=True, exist_ok=False)
    responses = {}
    # Infer images alone before reading masks for scoring.
    with torch.inference_mode():
        for row in dataset["samples"]:
            for kind in ("damaged", "reference"):
                response = net(tensor(arrays[row["id"]][kind], "cuda")).sigmoid()[0, 0].cpu().numpy()
                require(response.shape == (SIZE, SIZE) and np.isfinite(response).all(), "Bad response")
                responses[row["id"]+"__"+kind] = response.copy()
    np.savez_compressed(folder / "responses.npz", **responses)
    records, groups = [], {}
    for threshold in protocol["thresholds"]:
        key = f"{threshold:.2f}"
        for row in dataset["samples"]:
            truth = arrays[row["id"]]["truth"] > 0
            pred = responses[row["id"]+"__damaged"] >= threshold
            item = dict(id=row["id"], group=row["group"], category=row["category"], threshold=threshold,
                        **binary_metrics(pred, truth),
                        reference_coverage=float((responses[row["id"]+"__reference"] >= threshold).mean()))
            records.append(item)
        groups[key] = {group: aggregate([r for r in records if r["threshold"] == threshold and r["group"] == group])
                       for group in ("fit", "probe")}
    result = dict(epoch=epoch, groups=groups, records=records,
                  fit_criterion_met=fitted(groups["0.50"]["fit"], protocol),
                  protocol_sha256=sha(OUT / "protocol.json"), inference_uses_truth=False,
                  responses_sha256=sha(folder / "responses.npz"))
    write(folder / "scores.json", result)
    print(json.dumps(dict(phase="assessment", epoch=epoch, folder=folder.name, fit=groups["0.50"]["fit"],
                          probe=groups["0.50"]["probe"], fit_criterion_met=result["fit_criterion_met"])), flush=True)
    return result


def train():
    import numpy as np
    import psutil
    import torch
    from photo_revival.native_damage_models import losses
    p, d = check()
    require(torch.cuda.is_available(), "GPU required")
    arrays = load_samples(d)
    for arm in ARMS:
        folder = OUT / arm
        if (folder / "runtime.json").exists():
            require(sha(folder / "final.pt") == read(folder / "runtime.json")["checkpoint_sha256"], "Changed completed weight")
            continue
        require(not folder.exists(), "Partial run preserved; explicit recovery required")
        folder.mkdir()
        setup()
        net = model()
        before = {n: value.detach().clone() for n, value in net.named_parameters() if value.requires_grad}
        frozen_before = frozen_hash(net)
        net.cuda()
        params = [v for v in net.parameters() if v.requires_grad]
        opt = torch.optim.AdamW(params, lr=p["training"]["lr"], weight_decay=0.)
        if not (OUT / "initial").exists():
            assess(net, OUT / "initial", d, arrays, p, 0)
        torch.cuda.reset_peak_memory_stats()
        logs, assessments, streak = [], [], 0
        started = time.perf_counter()
        min_ram = psutil.virtual_memory().available
        for step, job in enumerate(p["schedule"], 1):
            data = arrays[job["id"]]
            opt.zero_grad(set_to_none=True)
            logits = net(tensor(data["damaged"], "cuda"))
            truth = torch.from_numpy(data["truth"] > 0).float()[None, None].cuda()
            positive = losses(logits, truth=truth)
            require(bool(torch.isfinite(positive)), "Nonfinite positive loss")
            positive.backward()
            positive_value = float(positive.detach())
            del positive, logits, truth
            negative_value = 0.
            if arm == "paired_structure":
                logits = net(tensor(data["reference"], "cuda"))
                st = torch.from_numpy(data["structure"] > 0)[None, None].cuda()
                negative = losses(logits, structure=st)
                require(bool(torch.isfinite(negative)), "Nonfinite negative loss")
                negative.backward()
                negative_value = float(negative.detach())
                del negative, logits, st
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            logs.append(dict(step=step, epoch=job["epoch"], id=job["id"], positive_loss=positive_value,
                             negative_loss=negative_value, grad_norm=float(norm), seconds=time.perf_counter()-started))
            min_ram = min(min_ram, psutil.virtual_memory().available)
            require(min_ram >= 4 * 2**30 and torch.cuda.max_memory_reserved() <= 6.5 * 2**30, "Resource guard")
            if step == 1 or step % 40 == 0:
                write(folder / "training_log.json", logs)
                write(OUT / "status.json", dict(status="training", arm=arm, step=step, epoch=job["epoch"]))
                print(json.dumps(dict(arm=arm, step=step, epoch=job["epoch"], loss=positive_value,
                                      negative=negative_value, seconds=round(time.perf_counter()-started, 1))), flush=True)
            if step % 20 == 0 and job["epoch"] in p["epochs"]:
                require(all(bool(torch.isfinite(v).all()) for v in params), "Nonfinite parameter")
                result = assess(net, folder / f'epoch_{job["epoch"]:03d}', d, arrays, p, job["epoch"])
                assessments.append(job["epoch"])
                streak = streak+1 if result["fit_criterion_met"] else 0
                if streak >= 2:
                    break
        net.cpu()
        frozen_after = frozen_hash(net)
        require(frozen_before == frozen_after, "Frozen BN changed")
        current = dict(net.named_parameters())
        deltas = {n: float((current[n].detach()-value).square().sum()) for n, value in before.items()}
        encoder_delta = sum(v for n, v in deltas.items() if n.startswith("down_path."))**.5
        require(encoder_delta > 0, "Encoder failed to update")
        final_epoch = logs[-1]["epoch"]
        torch.save(dict(state_dict=net.state_dict(), arm=arm, epochs=final_epoch, steps=len(logs),
                        protocol_sha256=sha(OUT / "protocol.json"), native_crop_size=SIZE), folder / "final.pt")
        write(folder / "training_log.json", logs)
        write(folder / "runtime.json", dict(status="trained", arm=arm, final_epoch=final_epoch, steps=len(logs),
              assessments=assessments, early_stopped=streak >= 2, seconds=time.perf_counter()-started,
              initial_sha256=sha(INITIAL), checkpoint_sha256=sha(folder / "final.pt"),
              training_log_sha256=sha(folder / "training_log.json"), frozen_before=frozen_before,
              frozen_after=frozen_after, encoder_delta_l2=encoder_delta,
              parameter_delta_l2=sum(deltas.values())**.5, trainable_names=sorted(before),
              min_available_ram_GiB=min_ram/2**30, peak_gpu_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
              final_scores_sha256=sha(folder / f"epoch_{final_epoch:03d}/scores.json")))
        del net, opt, params, before, current
        gc.collect()
        torch.cuda.empty_cache()
    write(OUT / "status.json", dict(status="trained"))


def repair():
    import cv2
    import numpy as np
    from PIL import Image
    p, d = check()
    arrays = load_samples(d)
    folders = {"initial": OUT / "initial"}
    for arm in ARMS:
        r = read(OUT / arm / "runtime.json")
        folders[arm] = OUT / arm / f'epoch_{r["final_epoch"]:03d}'
    records, hashes, contrast = [], {}, []
    for method, folder in folders.items():
        with np.load(folder / "responses.npz") as responses:
            for row in d["samples"]:
                data = arrays[row["id"]]
                truth = data["truth"] > 0
                delta = gray(data["damaged"]).astype(np.int16)-gray(data["reference"]).astype(np.int16)
                for threshold in (.5, .78):
                    mask = responses[row["id"]+"__damaged"] >= threshold
                    for name, region in (("dark", truth & (delta <= -3)), ("bright", truth & (delta >= 3)),
                                         ("weak", truth & (abs(delta) < 3)), ("gray_identical", truth & (delta == 0))):
                        contrast.append(dict(method=method, id=row["id"], group=row["group"], threshold=threshold,
                                             kind=name, pixels=int(region.sum()), detected=int((region & mask).sum())))
                    for kind in ("damaged", "reference"):
                        prediction = responses[row["id"]+"__"+kind] >= threshold
                        source = data[kind]
                        result = source.copy()
                        if prediction.any():
                            filled = cv2.inpaint(source, prediction.astype(np.uint8)*255, 3., cv2.INPAINT_TELEA)
                            result[prediction] = filled[prediction]
                        require(np.array_equal(result[~prediction], source[~prediction]), "Write outside predicted mask")
                        error = (result.astype(np.int32)-data["reference"].astype(np.int32))**2
                        source_error = (source.astype(np.int32)-data["reference"].astype(np.int32))**2
                        item = dict(method=method, id=row["id"], group=row["group"], kind=kind, threshold=threshold,
                                    full_mse=float(error.mean()), input_mse=float(source_error.mean()),
                                    masked_mse=float(error[truth].mean()), normal_mse=float(error[~truth].mean()))
                        path = OUT / "repair" / method / row["id"] / f"{kind}_{threshold:.2f}"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        for suffix, image in (("mask", prediction.astype(np.uint8)*255), ("telea", result)):
                            dest = path.with_name(path.name+"_"+suffix+".png")
                            Image.fromarray(image).save(dest)
                            item[suffix+"_path"] = rel(dest)
                            hashes[rel(dest)] = sha(dest)
                        records.append(item)
    write(OUT / "repair_records.json", records)
    write(OUT / "repair_assets.json", hashes)
    write(OUT / "contrast_records.json", contrast)
    summary = dict(protocol_sha256=sha(OUT / "protocol.json"), status="diagnostic_complete",
                   diagnostic_only=True, production_changed=False, methods={})
    for method, folder in folders.items():
        scores = read(folder / "scores.json")
        summary["methods"][method] = dict(epoch=scores["epoch"], fixed05=scores["groups"]["0.50"],
                                         fixed078=scores["groups"]["0.78"],
                                         fit_criterion_met=scores["fit_criterion_met"], repair={})
        for group in ("fit", "probe"):
            summary["methods"][method]["repair"][group] = {}
            for kind in ("damaged", "reference"):
                subset = [r for r in records if r["method"] == method and r["group"] == group
                          and r["kind"] == kind and r["threshold"] == .5]
                summary["methods"][method]["repair"][group][kind] = {
                    k: float(np.mean([r[k] for r in subset])) for k in ("full_mse", "input_mse", "masked_mse", "normal_mse")}
    write(OUT / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "freeze", "train", "repair"))
    globals()[parser.parse_args().action]()
