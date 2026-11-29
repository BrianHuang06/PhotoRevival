"""Nine matched, fixed-budget runs for the two preregistered scratch candidates."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import gc
import math
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageDraw
from scripts.training import compare_original_pixel_crops as base
from scripts.training import scratch_research_renderers as render
from scripts.diagnostics import prepare_scratch_research_plan as loss_prototype
from scripts.diagnostics import diagnose_synthetic_scratch_failures as diagnosis

OUT = ROOT / "artifacts/evaluations/segformer_render_boundary_comparison_20261025"
PLAN = ROOT / "artifacts/research/scratch_detector_methods_20261025/experiment_plan.json"
SEEDS = (2026102503, 2026102504, 2026102505)
ARMS = ("control", "multi_renderer", "local_distance")
EPOCHS = 4
read, write, sha, rgb, gray = base.read, base.write, base.sha, base.rgb, base.gray
models, configure = base.models, base.configure


def now():
    return datetime.now(timezone.utc).isoformat()


def runs():
    return [dict(id=f"{arm}_s{i+1}", arm=arm, seed=seed) for i, seed in enumerate(SEEDS)
            for arm in ARMS[i:] + ARMS[:i]]


def ordered_jobs(jobs, epoch, seed):
    values = [j for j in jobs if j["trial_epoch"] == epoch]
    if seed == SEEDS[0]:
        return values
    order = np.random.default_rng(seed + 100 * epoch).permutation(len(values))
    return [values[int(i)] for i in order]


def auxiliary(logits, phi, positive, negative):
    probability = logits.float()[0, 0].sigmoid()
    if not positive.any():
        return probability.sum() * 0
    parts = [(probability[positive] * phi[positive]).mean()]
    if negative.any():
        parts.append((probability[negative] * phi[negative]).mean())
    return sum(parts) / len(parts)


def prepare():
    import torch
    configure()
    assert not (OUT / "protocol.json").exists(), "Preserve frozen experiment"
    parent = base.check(); plan = read(PLAN)
    assert sha(ROOT / plan["initialization"]) == plan["initialization_sha256"]
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "iteration_before_experiment.json").exists():
        write(OUT / "iteration_before_experiment.json", read(ROOT / "docs/scratch_detector_iteration.json"))
    images, ignores = {}, {}
    for row in parent["train"]:
        assert sha(row["clean_path"]) == row["clean_sha256"] and sha(row["ignore_path"]) == row["ignore_sha256"]
        images[row["source_id"]] = rgb(row["clean_path"])
        ignores[row["source_id"]] = gray(row["ignore_path"]) > 0
    jobs, strata = [], defaultdict(list)
    # First pass obtains actual compositions without looking at any model output.
    for epoch in range(1, 5):
        for index, (_, job) in enumerate(base.parent.schedule(epoch + 20, parent["train"]), 1):
            job = dict(job, trial_epoch=epoch, key=f"e{epoch}_{index:04d}")
            _, _, _, strokes, _ = render.trace_r0(images[job["source_id"]], job)
            job["composition"] = render.composition(job, strokes)
            jobs.append(job)
            if not job["control"]:
                strata[job["composition"]].append(job)
    for name, values in strata.items():
        ordered = sorted(values, key=lambda j: render.seed_for(f'renderer:{j["epoch"]}:{j["source_id"]}'))
        count = len(values) // 2 + (render.seed_for("odd:" + name) % 2 if len(values) % 2 else 0)
        for i, job in enumerate(ordered):
            job["r1"] = i < count
    audit, examples = [], []
    shown = set(); tick = time.perf_counter()
    for index, job in enumerate(jobs, 1):
        sid = job["source_id"]; clean = render.transformed(images[sid], job)
        image, truth, invisible, strokes, skipped = render.trace_r0(images[sid], job)
        old = base.parent.training_pair(images[sid], job)
        assert all(np.array_equal(a, b) for a, b in zip((image, truth, invisible), old)), job["key"]
        native_ignore = render.transformed(ignores[sid], job)
        ignore = invisible | (native_ignore & ~truth)
        phi, positive, negative = loss_prototype.local_distance_fields(truth, ~ignore)
        record = dict(job, r1=job.get("r1", False), versions={}, strokes=[{k: s[k] for k in ("width", "bright", "opacity", "actual_class")} for s in strokes])
        variants = [("r0", image, truth, ignore, {})]
        if record["r1"]:
            r1, t1, inv1, detail = render.gaussian_r1(clean, image, truth, strokes, skipped)
            variants.append(("r1", r1, t1, inv1 | (native_ignore & ~t1), detail))
        for version, x, y, ig, detail in variants:
            path = OUT / "training_cache" / version / f'{job["key"]}.npz'
            path.parent.mkdir(parents=True, exist_ok=True)
            extra = dict(phi=phi, negative=negative) if version == "r0" else {}
            if path.exists():
                with np.load(path) as z:
                    assert np.array_equal(z["image"], x) and np.array_equal(z["truth"], y) and np.array_equal(z["ignore"], ig)
                    for k, v in extra.items():
                        assert np.array_equal(z[k], v)
            else:
                np.savez_compressed(path, image=x, truth=y, ignore=ig, **extra)
            diff = np.abs(x.astype(np.int16) - clean.astype(np.int16)).max(2)
            assert np.array_equal(y, diff >= 3) and not (y & ig).any()
            record["versions"][version] = dict(path=str(path), sha256=sha(path), image_digest=base.digest(x),
                truth_digest=base.digest(y), ignore_digest=base.digest(ig), positive_pixels=int(y.sum()),
                difference_bins=[int(((diff >= low) & (diff < high) & y).sum()) for low, high in diagnosis.BINS], **detail)
        if record["r1"] and job["group"] not in shown:
            shown.add(job["group"])
            board = Image.new("RGB", (1536, 544), "#18212b"); draw = ImageDraw.Draw(board)
            for col, label, arr in ((0, "Reference", clean), (1, "R0 historical", image), (2, "R1 Gaussian additive", r1)):
                board.paste(Image.fromarray(arr), (col * 512, 32)); draw.text((col * 512 + 8, 8), label, fill="white")
            path = OUT / "preflight_examples" / f'{job["group"]}.png'; path.parent.mkdir(exist_ok=True); board.save(path)
            examples.append(dict(key=job["key"], path=str(path), sha256=sha(path)))
        audit.append(record)
        if index % 150 == 0:
            print("Preflight exact R0 + cached fields", index, "/2284", round(time.perf_counter()-tick, 1), "s", flush=True)
            write(OUT / "status.json", dict(status="preflight", completed=index, confirmation_opened=False))
    assert len(audit) == 2284 and sum(j["control"] for j in audit) == 571
    for name, values in strata.items():
        assert abs(2 * sum(j["r1"] for j in values) - len(values)) <= 1
    # Actual integrated loss equals the tensor prototype, including gradients.
    checks = loss_prototype.numeric_checks(); configure()
    y = np.zeros((48, 48), bool); y[24, 8:40] = True; v = np.ones_like(y); v[:8] = False
    phi, pos, neg = loss_prototype.local_distance_fields(y, v)
    z = torch.zeros((1, 1, 48, 48), requires_grad=True)
    a = auxiliary(z, torch.from_numpy(phi), torch.from_numpy(pos), torch.from_numpy(neg))
    b = loss_prototype.boundary_auxiliary(z[0, 0], y, v)
    assert torch.equal(a, b)
    assert torch.equal(torch.autograd.grad(a, z, retain_graph=True)[0], torch.autograd.grad(b, z)[0])
    # Withheld renderer audit uses a training source and analytic midgrey only.
    r2_audit = []
    for name, clean in (("analytic", np.full((512, 512, 3), 128, np.uint8)), ("train", next(iter(images.values())))):
        for width in (1, 2):
            for delta in (6, 12, 24):
                for polarity in ("bright", "dark"):
                    x, y, ig, instance = render.withheld_r2(clean, "preflight_" + name, width, delta, polarity)
                    assert not (y & ig).any() and np.array_equal(x[instance == 0], clean[instance == 0])
                    r2_audit.append(dict(source_role=name, width=width, delta=delta, polarity=polarity, visible_pixels=int(y.sum()), image_digest=base.digest(x)))
    by_split = [parent["train"], parent["evaluation"]["development"], parent["evaluation"]["confirmation"]]
    for key in ("source_id", "content_group", "clean_sha256"):
        values = [{r[key] for r in rows} for rows in by_split]
        assert all(not values[i] & values[j] for i in range(3) for j in range(i))
    write(OUT / "training_manifest.json", audit)
    write(OUT / "preflight.json", dict(status="passed", r0_exact_replays=len(audit), numeric_checks=checks,
        integrated_auxiliary_value_and_gradient_exact=True, withheld_training_and_analytic_checks=r2_audit,
        r1_jobs=sum(j["r1"] for j in audit), original_task_counts=dict(Counter(j["group"] for j in audit)),
        strata={name: dict(total=len(v), r1=sum(j["r1"] for j in v)) for name, v in strata.items()}, examples=examples))
    protocol = dict(schema="scratch_research_candidates_v1", created_utc=now(), plan=str(PLAN), plan_sha256=sha(PLAN),
        initialization=dict(path=str(ROOT / plan["initialization"]), sha256=plan["initialization_sha256"]),
        parameters=3449569, parent_protocol=str(base.OUT / "protocol.json"), parent_protocol_sha256=sha(base.OUT / "protocol.json"),
        train=parent["train"], evaluation=parent["evaluation"], runs=runs(), seeds=list(SEEDS), epochs=4,
        training_manifest_sha256=sha(OUT / "training_manifest.json"), preflight_sha256=sha(OUT / "preflight.json"),
        scripts={str(Path(f).resolve()): sha(f) for f in (__file__, render.__file__, loss_prototype.__file__, diagnosis.__file__, base.__file__, base.parent.__file__, base.parent.base.__file__, base.parent.data.__file__, models.__file__, models.lines.__file__)},
        model_implementation_sha256=sha(models.__file__), line_models_sha256=sha(models.lines.__file__),
        implementation_amendments=["The model has dropout=0 and drop_path=0. Merely resetting torch seeds would not create meaningful optimization randomness. Before any training, amend the plan: seed1 retains historical within-epoch order; seeds2/3 use fixed permutations of exactly the same571 jobs per epoch. All3 arms within a seed share order. Synthetic inputs, labels, augmentations and counts remain identical across seeds.",
            "Historical group=None long-line generator mixes3-8 strokes, not one thin/thick/weak class. R1 assignment is half per actual class-presence composition across epochs21-24, with deterministic odd ties. For this stratification only: weak=opacity<=.35, otherwise thick=width>=3, otherwise thin; polarity recorded per stroke. Original task counts remain unchanged.",
            "R1 max-pools same-polarity width-specific radial Gaussian fields, then subtracts dark from bright at mixed-polarity overlaps; labels follow actual quantized result. Skipped path coverage is explicitly counted.",
            "R2 uses raster nearest-centerline displacement, fixed nominal curve normal, radial endpoint distance and finite3sigma kernels. Twelve cases per source share geometry, first2 continuous, last2 broken.",
            "To bound disk use, store all full-resolution scores and selected masks, and fixed repair examples; recompute remaining deterministic Telea images for verification rather than retain all RGB repairs."],
        withheld_seeds={r["source_id"]: render.seed_for("withheld:" + r["source_id"]) for r in parent["evaluation"]["confirmation"] if r["control"]},
        fixed_threshold=.39, local_distance_coefficient=.1, training_conditions=plan["budget"], decision_rules=plan["decision_rules"],
        job_orders={str(seed):[j["key"] for epoch in range(1,5) for j in ordered_jobs(audit,epoch,seed)] for seed in SEEDS},
        new_real_annotations=0, product_default_changed=False)
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    frozen = base.previous.load_model(protocol["initialization"]["path"], device="cpu")
    assert sum(v.numel() for v in frozen.parameters()) == protocol["parameters"]
    (OUT / "frozen").mkdir(exist_ok=True)
    torch.save(dict(state_dict=frozen.state_dict(), arm="segformer_b0", epoch=20, protocol_sha256=sha(OUT / "protocol.json")), OUT / "frozen/endpoint.pt")
    write(OUT / "frozen/runtime.json", dict(updates=0, parameters=protocol["parameters"], checkpoint_sha256=sha(OUT / "frozen/endpoint.pt")))
    write(OUT / "status.json", dict(status="prepared", confirmation_opened=False, prepared_utc=now()))
    print("Prepared", len(audit), "jobs; R1", sum(j["r1"] for j in audit), "; frozen protocol", flush=True)


def check():
    p = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    for path, expected in p["scripts"].items():
        assert sha(path) == expected, path
    assert sha(p["initialization"]["path"]) == p["initialization"]["sha256"]
    assert sha(OUT / "training_manifest.json") == p["training_manifest_sha256"]
    return p


def train(run):
    import torch
    import psutil
    configure(); p = check()
    folder = OUT / run["id"]; folder.mkdir(exist_ok=True)
    if (folder / "runtime.json").exists():
        assert sha(folder / "endpoint.pt") == read(folder / "runtime.json")["checkpoint_sha256"]
        return
    jobs = read(OUT / "training_manifest.json")
    torch.manual_seed(run["seed"]); torch.cuda.manual_seed_all(run["seed"])
    model = models.training_mode(base.previous.load_model(p["initialization"]["path"]))
    bn = base.parent.base.frozen_digest(model)
    before_encoder = next(v for n, v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad).detach().cpu().clone()
    opt = models.optimizer(model); scaler = torch.amp.GradScaler("cuda", init_scale=256.)
    logs, history, first = [], [], 1
    if (folder / "last.pt").exists():
        saved = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        assert saved["protocol_sha256"] == sha(OUT / "protocol.json") and saved["run"] == run
        model.load_state_dict(saved["state_dict"]); opt.load_state_dict(saved["optimizer"]); scaler.load_state_dict(saved["scaler"])
        logs, history, first = saved["logs"], saved["history"], saved["epoch"] + 1
        torch.set_rng_state(saved["rng_state"]); torch.cuda.set_rng_state(saved["cuda_rng_state"])
    tick = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    for epoch in range(first, 5):
        models.training_mode(model); losses, auxiliary_losses = [], []
        factor = .1 + .9 * (1 + math.cos(math.pi * (epoch - 1) / 3)) / 2
        for group, rate in zip(opt.param_groups, (5e-6, 5e-5)):
            group["lr"] = rate * factor
        for index, job in enumerate(ordered_jobs(jobs, epoch, run["seed"]), 1):
            version = "r1" if run["arm"] == "multi_renderer" and job["r1"] else "r0"
            cache = job["versions"][version]
            assert sha(cache["path"]) == cache["sha256"]
            with np.load(cache["path"]) as z:
                image, truth, ignore = z["image"], z["truth"], z["ignore"]
                if run["arm"] == "local_distance":
                    phi, negative = torch.from_numpy(z["phi"]).cuda(), torch.from_numpy(z["negative"]).cuda()
            target = torch.from_numpy(truth.astype(np.float32))[None, None].cuda()
            valid = torch.from_numpy((~ignore).astype(np.float32))[None, None].cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(models.tensor(image, "cuda"))
            original = base.parent.loss_value(logits, target, valid, job["control"])
            extra = auxiliary(logits, phi, (target[0, 0] * valid[0, 0]).bool(), negative) if run["arm"] == "local_distance" else original * 0
            loss = original + .1 * extra
            assert torch.isfinite(loss)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            scale = scaler.get_scale(); scaler.step(opt); scaler.update()
            assert scaler.get_scale() >= scale, "Skipped AMP update"
            losses.append(float(loss.detach())); auxiliary_losses.append(float(extra.detach()))
            logs.append(dict(key=job["key"], version=version, cache_sha256=cache["sha256"], loss=losses[-1], auxiliary=auxiliary_losses[-1], grad_norm=float(norm)))
            if index == 1 or index % 150 == 0:
                write(OUT / "status.json", dict(status="training", run=run, epoch=epoch, index=index, confirmation_opened=False))
                print(run["id"], epoch, index, "loss", round(losses[-1], 5), flush=True)
            assert torch.cuda.max_memory_reserved() < 6.5 * 2**30 and psutil.virtual_memory().available > 2 * 2**30
        history.append(dict(epoch=epoch, mean_loss=float(np.mean(losses)), mean_auxiliary=float(np.mean(auxiliary_losses))))
        write(folder / "training_log.json", logs); write(folder / "history.json", history)
        torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}, optimizer=opt.state_dict(), scaler=scaler.state_dict(),
            logs=logs, history=history, epoch=epoch, run=run, rng_state=torch.get_rng_state(), cuda_rng_state=torch.cuda.get_rng_state(),
            protocol_sha256=sha(OUT / "protocol.json")), folder / "last.pt")
    assert len(logs) == 2284 and base.parent.base.frozen_digest(model) == bn
    assert not torch.equal(before_encoder, next(v for n,v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad).detach().cpu())
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}, arm="segformer_b0", epoch=4, run=run,
        protocol_sha256=sha(OUT / "protocol.json")), folder / "endpoint.pt")
    write(folder / "runtime.json", dict(run=run, updates=len(logs), epochs=4, seconds=time.perf_counter()-tick,
        parameters=sum(v.numel() for v in model.parameters()), peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        checkpoint_sha256=sha(folder / "endpoint.pt"), encoder_updated=True, frozen_BN_unchanged=True, skipped_updates=0, completed_utc=now()))
    print("TRAIN COMPLETE", run["id"], read(folder / "runtime.json"), flush=True)
    del model, opt, scaler; gc.collect(); torch.cuda.empty_cache()


def select():
    import torch
    configure(); p = check()
    assert not (OUT / "frozen_selections.json").exists()
    selections = {}
    for run in [dict(id="frozen", arm="frozen", seed=None)] + p["runs"]:
        ident = run["id"]; folder = OUT / ident
        runtime = read(folder / "runtime.json")
        assert sha(folder / "endpoint.pt") == runtime["checkpoint_sha256"]
        model = base.previous.load_model(folder / "endpoint.pt").eval().requires_grad_(False)
        records = base.parent.evaluate(model, p["evaluation"]["development"], score_dir=folder / "development/scores")
        choice = base.parent.select(records)
        write(folder / "development/records.json", records); write(folder / "selection.json", choice)
        selections[ident] = dict(**run, threshold=choice["threshold"], eligible=choice["eligible"], checkpoint_sha256=runtime["checkpoint_sha256"],
            selection_sha256=sha(folder / "selection.json"), records_sha256=sha(folder / "development/records.json"))
        config = dict(schema="native512_detector_zoo_research_v1", arm="segformer_b0", threshold=choice["threshold"],
            checkpoint=str(folder / "endpoint.pt"), checkpoint_sha256=runtime["checkpoint_sha256"],
            protocol=str(OUT / "protocol.json"), protocol_sha256=sha(OUT / "protocol.json"),
            model_implementation_sha256=p["model_implementation_sha256"], line_models_sha256=p["line_models_sha256"],
            resize=False, tile_size=512, stride=384, research_only=True)
        write(OUT / f"{ident}_research_detector.json", config)
        print("DEV SELECT", ident, choice["threshold"], "eligible", choice["eligible"], flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
    assert selections["frozen"]["threshold"] == .39
    write(OUT / "frozen_selections.json", selections)
    write(OUT / "status.json", dict(status="selected", confirmation_opened=False, selected_utc=now()))


def all_stages():
    if not (OUT / "protocol.json").exists():
        prepare()
    p = check()
    for run in p["runs"]:
        train(run)
    if not (OUT / "frozen_selections.json").exists():
        select()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=("prepare", "all", "select"))
    args = parser.parse_args()
    {"prepare":prepare, "all":all_stages, "select":select}[args.stage]()
