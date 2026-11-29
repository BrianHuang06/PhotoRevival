"""Fixed-budget, three-order follow-up isolating geometry/contrast in renderer A.

Reuses immutable control/A runs and the exact old training loop. The r1 slot now
contains a geometry/intensity-matched renderer; no previous file is overwritten.
"""
from __future__ import annotations
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageDraw
from scripts.training import compare_scratch_research_candidates as old
from scripts.training import scratch_matched_renderer as renderer
from scripts.evaluation import evaluate_scratch_research_candidates as evaluator

OLD = old.OUT
OUT = ROOT / "artifacts/evaluations/segformer_geometry_matched_rendering_20261025"
read, sha, rgb, gray = old.read, old.sha, old.rgb, old.gray
now, base, configure, models = old.now, old.base, old.configure, old.models


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda v: v.item() if isinstance(v, np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))), encoding="utf-8")


def runs():
    # The immutable training loop selects alternate caches for arm=multi_renderer.
    return [dict(id=f"matched_s{i+1}", arm="multi_renderer", renderer="geometry_intensity_matched_v1", seed=seed)
            for i, seed in enumerate(old.SEEDS)]


def prepare():
    configure(); assert not (OUT / "protocol.json").exists(), "Preserve frozen run"
    p = old.check(); assert read(OLD / "verification.json")["status"] == "passed"
    assert shutil.disk_usage(ROOT).free > 9 * 2**30
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "iteration_before_experiment.json", read(ROOT / "docs/scratch_detector_iteration.json"))
    checks = renderer.numeric_checks()
    train = {r["source_id"]: r for r in p["train"]}
    images = {}
    for sid, row in train.items():
        assert sha(row["clean_path"]) == row["clean_sha256"]
        assert sha(row["ignore_path"]) == row["ignore_sha256"]
        images[sid] = rgb(row["clean_path"])
    manifest = read(OLD / "training_manifest.json")
    audit = []; shown = set(); examples = []; tick = time.perf_counter()
    for index, job in enumerate(manifest, 1):
        original = job["versions"]["r0"]
        assert sha(original["path"]) == original["sha256"]
        if not job["r1"]:
            continue
        clean = old.render.transformed(images[job["source_id"]], job)
        r0, truth, invisible, strokes, _ = old.render.trace_r0(images[job["source_id"]], job)
        with np.load(original["path"]) as z:
            assert np.array_equal(r0, z["image"]) and np.array_equal(truth, z["truth"])
            ignore = z["ignore"].copy()
        native_ignore = old.render.transformed(gray(train[job["source_id"]]["ignore_path"]) > 0, job)
        assert np.array_equal(ignore, invisible | (native_ignore & ~truth))
        matched, detail = renderer.matched_r1(clean, r0, truth, strokes)
        assert np.array_equal(matched[~truth], r0[~truth]) and not (truth & ignore).any()
        path = OUT / "training_cache" / "r1" / f'{job["key"]}.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with np.load(path) as z:
                assert np.array_equal(z["image"], matched) and np.array_equal(z["truth"], truth) and np.array_equal(z["ignore"], ignore)
        else:
            np.savez_compressed(path, image=matched, truth=truth, ignore=ignore)
        job["original_r1_reference"] = job["versions"]["r1"]
        job["versions"]["r1"] = dict(path=str(path), sha256=sha(path), image_digest=base.digest(matched),
            truth_digest=base.digest(truth), ignore_digest=base.digest(ignore), positive_pixels=int(truth.sum()),
            difference_bins=original["difference_bins"])
        assert job["versions"]["r1"]["truth_digest"] == original["truth_digest"]
        assert job["versions"]["r1"]["ignore_digest"] == original["ignore_digest"]
        audit.append(dict(key=job["key"], group=job["group"], **detail))
        if job["group"] not in shown:
            shown.add(job["group"])
            with np.load(job["original_r1_reference"]["path"]) as z: previous = z["image"].copy()
            quadrants = [(x, y) for y in (0, 256) for x in (0, 256)]
            x, y = max(quadrants, key=lambda xy: int(truth[xy[1]:xy[1]+256, xy[0]:xy[0]+256].sum()))
            board = Image.new("RGB", (1280, 288), "#16202b"); draw = ImageDraw.Draw(board)
            for col, (label, value) in enumerate((("Clean", clean), ("R0", r0), ("Previous A", previous),
                                                  ("Matched A", matched), ("Identical R0 truth", np.repeat((truth*255).astype(np.uint8)[...,None],3,axis=2)))):
                board.paste(Image.fromarray(value[y:y+256,x:x+256]), (256*col,32))
                draw.text((256*col+8,8), label, fill="white")
            path = OUT / "preflight_examples" / f'{job["group"]}.png'; path.parent.mkdir(exist_ok=True); board.save(path)
            examples.append(dict(key=job["key"], group=job["group"], path=str(path), crop=[x,y,256,256], sha256=sha(path)))
        if len(audit) % 100 == 0:
            print("MATCHED PREFLIGHT", len(audit), "/853", round(time.perf_counter()-tick,1), "s", flush=True)
            write(OUT / "status.json", dict(status="preflight", matched_jobs=len(audit), training_started=False))
    assert len(manifest) == 2284 and len(audit) == 853 and sum(j["control"] for j in manifest) == 571
    assert all(j["versions"]["r1"]["truth_digest"] == j["versions"]["r0"]["truth_digest"] for j in manifest if j["r1"])
    original_hist = np.sum([a["polarity_magnitude_histogram"]["1"] for a in audit], axis=0)
    dark_hist = np.sum([a["polarity_magnitude_histogram"]["-1"] for a in audit], axis=0)
    preflight = dict(status="passed", numeric_checks=checks, jobs=len(manifest), matched_jobs=len(audit),
        controls=571, exact_geometry_and_ignore_jobs=len(audit), exact_histogram_jobs=len(audit),
        visible_pixels=sum(a["visible_pixels"] for a in audit),
        changed_rgb_pixels=sum(a["changed_rgb_pixels"] for a in audit),
        redistributed_magnitude_pixels=sum(a["redistributed_magnitude_pixels"] for a in audit),
        changed_jobs=sum(a["changed_rgb_pixels"] > 0 for a in audit),
        buckets=sum(a["buckets"] for a in audit), capacity_constrained_buckets=sum(a["capacity_constrained_buckets"] for a in audit),
        polarity_histograms={"bright":original_hist.tolist(), "dark":dark_hist.tolist()},
        task_counts=dict(Counter(j["group"] for j in manifest)), examples=examples)
    assert preflight["visible_pixels"] == 2684953 and preflight["changed_jobs"] > 0
    write(OUT / "training_manifest.json", manifest); write(OUT / "preflight_details.json", audit); write(OUT / "preflight.json", preflight)
    references = {}
    prior_selections = read(OLD / "frozen_selections.json")
    for ident in ["frozen"] + [f'{a}_s{s}' for a in ("control", "multi_renderer") for s in range(1,4)]:
        references[ident] = dict(path=str(OLD / ident), selection=prior_selections[ident],
            checkpoint_sha256=sha(OLD / ident / "endpoint.pt"),
            results={d:sha(OLD / ident / d / "result.json") for d in evaluator.DATASETS},
            runtime_sha256=sha(OLD / ident / "runtime.json"))
    protocol = dict(schema="geometry_intensity_matched_renderer_v1", created_utc=now(),
        parent_protocol=str(OLD / "protocol.json"), parent_protocol_sha256=sha(OLD / "protocol.json"),
        parent_manifest_sha256=sha(OLD / "training_manifest.json"), parent_verification_sha256=sha(OLD / "verification.json"),
        initialization=p["initialization"], parameters=p["parameters"], train=p["train"], evaluation=p["evaluation"],
        runs=runs(), seeds=p["seeds"], epochs=4, job_orders=p["job_orders"],
        training_conditions=p["training_conditions"], training_manifest_sha256=sha(OUT / "training_manifest.json"),
        preflight_sha256=sha(OUT / "preflight.json"), preflight_details_sha256=sha(OUT / "preflight_details.json"),
        scripts={**p["scripts"], str(Path(__file__).resolve()):sha(__file__), str(Path(renderer.__file__).resolve()):sha(renderer.__file__),
                 str(Path(evaluator.__file__).resolve()):sha(evaluator.__file__)},
        model_implementation_sha256=p["model_implementation_sha256"], line_models_sha256=p["line_models_sha256"],
        renderer=dict(slot="r1", same_853_alternate_jobs=True, source_geometry="exact visible R0 mask; subthreshold pixels unchanged",
            matching="Exact max-absolute-RGB-difference histogram per last-painted/nearest-fringe stroke owner and original dominant net polarity",
            appearance="Achromatic additive residuals, rank-ordered by abs of original A signed Gaussian field; uint8 headroom-constrained exact assignment",
            ties="Original magnitude, then raster order; no new stochastic draw",
            unchanged="All labels, native ignore masks, source order, counts, train start, optimizer, loss, budget, inference graph",
            not_matched=["RGB vector residuals", "spatial contrast correlations", "per-pixel contrast magnitude"],
            interpretation="Combined width/strength-confound diagnostic, not an independent factorial separation of width versus intensity"),
        reused_references=references,
        reuse_justification="Same initial weights, exact R0 cached inputs, all2284 jobs, three per-epoch orders, optimizer reset, loss, update budget and endpoint rule. Reuse old C/A artifacts by hash, not as newly rerun controls.",
        evaluation_inputs=str(OLD / "evaluation_inputs.json"), evaluation_inputs_sha256=sha(OLD / "evaluation_inputs.json"),
        evaluation_status="All54 sources and all3 renderer suites were inspected previously; repeated regression only, not new blind confirmation",
        selection="Same12 development sources and original feasible-threshold rule/grid; fixed epoch4 endpoint. Freeze thresholds before this candidate's regression inference.",
        decision_rules=dict(primary_comparator="same-budget control averaged across3 matched orders",
            signal="historical R2 source macro recall +2pp, positive >=2/3orders; R2 precision drop <=0.5pp",
            shared_guardrails="faint and fragment recall drop <=0.5pp; any old class recall drop <=1pp; each dataset whole/noninjected Telea MSE relative increase <=1%; all development points feasible",
            previous_A="Describe whether old faint recall and noninjected repair cost recover; descriptive comparator only",
            retention="Retain partial gains with regressions. No automatic production promotion. If failed, stop this rendering recipe rather than tune against the54-source benchmark."),
        evaluation_spec=dict(datasets={"regression":702,"additive":216,"withheld":648}, precision="FP32, no TF32",
            fixed_threshold=.39, fixed_threshold_role="detection only, no repair claims", telea_radius=3,
            bootstrap="source clusters54,2000 draws,seed2026102506; descriptive on a reused benchmark",
            examples="first historical source, every class/case, seed1; same highest-truth256quadrant with top-left ties",
            storage="Reuse all historical inputs/references. Keep new float32 score maps/masks and fixed repair examples; replay remaining deterministic repairs.",
            execution="One independent inference/replay worker per seed, up to3 local processes; original measure/summarize functions unchanged"),
        new_real_annotations=0, product_default_changed=False)
    write(OUT / "protocol.json", protocol); (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    state = read(ROOT / "docs/scratch_detector_iteration.json")
    state["next_iteration"] = dict(status="prepared_geometry_intensity_match", training_started=False, requires_new_real_annotations=False,
        experiment=OUT.name, protocol=str(OUT / "protocol.json"), direction="固定标签几何和逐笔画亮暗强度直方图，检验A外观变化；复用冻结的同预算对照。")
    write(ROOT / "docs/scratch_detector_iteration.json", state)
    write(OUT / "status.json", dict(status="prepared", created_utc=now(), training_started=False))
    print("PREPARED", {k:v for k,v in preflight.items() if k not in ("examples","polarity_histograms")}, flush=True)


def check():
    p = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    assert sha(OLD / "protocol.json") == p["parent_protocol_sha256"]
    assert sha(OLD / "training_manifest.json") == p["parent_manifest_sha256"]
    assert sha(OLD / "verification.json") == p["parent_verification_sha256"]
    for path, digest in p["scripts"].items(): assert sha(path) == digest, path
    assert sha(p["initialization"]["path"]) == p["initialization"]["sha256"]
    assert sha(OUT / "training_manifest.json") == p["training_manifest_sha256"]
    assert sha(OUT / "preflight.json") == p["preflight_sha256"]
    assert sha(OUT / "preflight_details.json") == p["preflight_details_sha256"]
    return p


def train_all():
    if not (OUT / "protocol.json").exists(): prepare()
    p = check()
    # This context redirects only this process's old immutable loop. The old
    # experiment's files, hashes and default detector configuration stay intact.
    old_out, old_check, old_write = old.OUT, old.check, old.write
    try:
        old.OUT, old.check, old.write = OUT, check, write
        for run in p["runs"]: old.train(run)
    finally:
        old.OUT, old.check, old.write = old_out, old_check, old_write
    if not (OUT / "frozen_selections.json").exists(): select()


def select():
    import torch
    configure(); p = check(); assert not (OUT / "frozen_selections.json").exists()
    selections = {}
    for run in p["runs"]:
        ident = run["id"]; folder = OUT / ident
        runtime = read(folder / "runtime.json")
        assert sha(folder / "endpoint.pt") == runtime["checkpoint_sha256"]
        model = base.previous.load_model(folder / "endpoint.pt").eval().requires_grad_(False)
        records = base.parent.evaluate(model, p["evaluation"]["development"], score_dir=folder / "development/scores")
        choice = base.parent.select(records)
        write(folder / "development/records.json", records); write(folder / "selection.json", choice)
        selections[ident] = dict(**run, threshold=choice["threshold"], eligible=choice["eligible"],
            checkpoint_sha256=runtime["checkpoint_sha256"], selection_sha256=sha(folder / "selection.json"),
            records_sha256=sha(folder / "development/records.json"))
        config = dict(schema="native512_detector_zoo_research_v1", arm="segformer_b0", threshold=choice["threshold"],
            checkpoint=str(folder / "endpoint.pt"), checkpoint_sha256=runtime["checkpoint_sha256"],
            protocol=str(OUT / "protocol.json"), protocol_sha256=sha(OUT / "protocol.json"),
            model_implementation_sha256=p["model_implementation_sha256"], line_models_sha256=p["line_models_sha256"],
            resize=False, tile_size=512, stride=384, research_only=True)
        write(OUT / f"{ident}_research_detector.json", config)
        print("DEV SELECT", ident, choice["threshold"], "eligible", choice["eligible"], flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
    write(OUT / "frozen_selections.json", selections)
    write(OUT / "selection_freeze.json", dict(created_utc=now(), selections_sha256=sha(OUT / "frozen_selections.json"),
        benchmark_previously_seen=True, candidate_regression_started=False))
    write(OUT / "status.json", dict(status="selected", selected_utc=now()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=("prepare","all","select")); args=parser.parse_args()
    {"prepare":prepare, "all":train_all, "select":select}[args.stage]()
