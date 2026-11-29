"""Three matched-order runs: unchanged R0 training plus a frozen clDice term."""
from __future__ import annotations
import argparse
import gc
import math
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
import numpy as np
from scripts.training import compare_scratch_research_candidates as old
from scripts.training import compare_matched_scratch_renderer as previous
from scripts.training import scratch_cldice as topology
from scripts.evaluation import evaluate_scratch_research_candidates as evaluator
from scripts.evaluation import scratch_gap_probe as gaps

OLD=old.OUT
OUT=ROOT/"artifacts/evaluations/segformer_cldice_comparison_20261025"
read,write,sha,rgb,gray,now=old.read,previous.write,old.sha,old.rgb,old.gray,old.now
base,models,configure=old.base,old.models,old.configure


def runs():return [dict(id=f"cldice_s{i+1}",arm="cldice",seed=s) for i,s in enumerate(old.SEEDS)]


def prepare():
    import torch
    configure();assert not (OUT/"protocol.json").exists(),"Preserve frozen experiment"
    p=old.check();assert read(OLD/"verification.json")["status"]=="passed"
    assert shutil.disk_usage(ROOT).free>8*2**30
    OUT.mkdir(parents=True,exist_ok=True)
    write(OUT/"iteration_before_experiment.json",read(ROOT/"docs/scratch_detector_iteration.json"))
    tests=topology.numeric_checks();gap_tests=gaps.numeric_checks();manifest=read(OLD/"training_manifest.json")
    coverage={};tick=time.perf_counter()
    for index,j in enumerate(manifest,1):
        cache=j["versions"]["r0"];assert sha(cache["path"])==cache["sha256"]
        with np.load(cache["path"]) as z:truth=z["truth"];ignore=z["ignore"]
        assert not (truth&ignore).any()
        skeleton=topology.skeleton_numpy(truth)
        assert np.all((skeleton==0)|(skeleton==1)) and not ((skeleton>0)&~truth).any()
        assert bool(skeleton.any())==bool(truth.any())
        path=OUT/"target_skeletons"/f'{j["key"]}.npz';path.parent.mkdir(exist_ok=True)
        if path.exists():
            with np.load(path) as z:assert np.array_equal(z["skeleton"],skeleton>0)
        else:np.savez_compressed(path,skeleton=skeleton>0)
        j["topology_cache"]=dict(path=str(path),sha256=sha(path),skeleton_digest=base.digest(skeleton>0),pixels=int(skeleton.sum()))
        item=coverage.setdefault(j["group"],dict(jobs=0,visible_pixels=0,skeleton_pixels=0))
        item["jobs"]+=1;item["visible_pixels"]+=int(truth.sum());item["skeleton_pixels"]+=int(skeleton.sum())
        if index%400==0:print("CLDICE PREFLIGHT",index,"/2284",round(time.perf_counter()-tick,1),"s",flush=True)
    # Integration check on fixed first training examples; no development/test scores.
    model=models.training_mode(base.previous.load_model(p["initialization"]["path"]))
    integrated=[]
    for group in ("control","legacy_lines","faint_dark","broken_bright"):
        j=next(j for j in manifest if j["group"]==group)
        with np.load(j["versions"]["r0"]["path"]) as z:image=z["image"];target=torch.from_numpy(z["truth"].astype(np.float32))[None,None].cuda();valid=torch.from_numpy((~z["ignore"]).astype(np.float32))[None,None].cuda()
        with np.load(j["topology_cache"]["path"]) as z:sk=torch.from_numpy(z["skeleton"].astype(np.float32))[None,None].cuda()
        logits=model(models.tensor(image,"cuda"));original=base.parent.loss_value(logits,target,valid,j["control"])
        extra=topology.loss(logits,target,valid,sk)
        g0=torch.autograd.grad(original,logits,retain_graph=True)[0]
        gx=torch.autograd.grad(extra,logits,retain_graph=True)[0]
        assert torch.isfinite(gx).all() and torch.count_nonzero(gx[valid==0])==0
        if j["control"]:assert float(extra)==0 and torch.count_nonzero(gx)==0
        else:assert float(gx.norm())>0 and torch.equal(topology.skeleton(target),sk)
        model.zero_grad(set_to_none=True);(original+topology.COEFFICIENT*extra).backward()
        integrated.append(dict(key=j["key"],group=group,original_loss=float(original.detach()),cldice_loss=float(extra.detach()),
            original_logit_gradient_norm=float(g0.norm()),weighted_cldice_logit_gradient_norm=float(topology.COEFFICIENT*gx.norm())))
    del model;gc.collect();torch.cuda.empty_cache()
    write(OUT/"training_manifest.json",manifest)
    write(OUT/"preflight.json",dict(status="passed",numeric=tests,gap_probe=gap_tests,coverage=coverage,integrated=integrated,
        original_r0_cache_checks=len(manifest),target_caches=len(manifest),training_started=False))
    selections=read(OLD/"frozen_selections.json")
    refs={i:dict(path=str(OLD/i),selection=selections[i],checkpoint_sha256=sha(OLD/i/"endpoint.pt"),
        runtime_sha256=sha(OLD/i/"runtime.json"),results={d:sha(OLD/i/d/"result.json") for d in evaluator.DATASETS})
        for i in [f"control_s{s}" for s in range(1,4)]}
    protocol=dict(schema="cldice_scratch_single_factor_v1",created_utc=now(),initialization=p["initialization"],
        parent_protocol=str(OLD/"protocol.json"),parent_protocol_sha256=sha(OLD/"protocol.json"),
        parent_manifest_sha256=sha(OLD/"training_manifest.json"),parent_verification_sha256=sha(OLD/"verification.json"),
        train=p["train"],evaluation=p["evaluation"],runs=runs(),seeds=p["seeds"],job_orders=p["job_orders"],epochs=4,
        parameters=3449569,training_conditions=p["training_conditions"],training_manifest_sha256=sha(OUT/"training_manifest.json"),
        preflight_sha256=sha(OUT/"preflight.json"),
        scripts={**p["scripts"],str(Path(__file__).resolve()):sha(__file__),str(Path(topology.__file__).resolve()):sha(topology.__file__),
            str(Path(gaps.__file__).resolve()):sha(gaps.__file__),str(Path(previous.__file__).resolve()):sha(previous.__file__),
            str(Path(evaluator.__file__).resolve()):sha(evaluator.__file__)},
        model_implementation_sha256=p["model_implementation_sha256"],line_models_sha256=p["line_models_sha256"],
        loss=dict(base="unchanged BCE pos_weight3 +0.5Dice on positives; BCE only controls",auxiliary="foreground soft-clDice",coefficient=.2,iterations=10,smoothing=1,
            control_policy="zero auxiliary on empty foreground; unchanged historical control BCE",
            ignore_policy="Ignored predictions retain detached contextual values for predicted morphology; ignored centers excluded from all sums. Target skeleton uses the known visible mask. No ignored-output gradient. Neighbouring known positions can depend on detached ignored context; this is an explicit partial-label adaptation, not a topology guarantee.",
            frozen_target="Independent OpenCV cross erosion /square dilation; tensor agreement checked; cached without changing R0 images, labels or ignores",
            selection="Single fixed engineering coefficient0.2; no coefficient search on the historical benchmark"),
        sources=dict(paper="https://arxiv.org/abs/2003.07311",code="https://github.com/jocpae/clDice",read_date="2026-10-25",
            reference_detail="Official foreground formula and morphological skeleton operations checked; official loss hardcodes10 skeleton iterations despite its iter_ argument. We explicitly use10."),
        reused_references=refs,reuse_reason="Identical common start, all2284R0 inputs, seeds/orders, optimizer reset, rates, original loss and endpoint rule; reuse frozen conventional continuation, not newly rerun controls.",
        historical_inputs=str(OLD/"evaluation_inputs.json"),historical_inputs_sha256=sha(OLD/"evaluation_inputs.json"),
        threshold_selection="Original12-source development grid/constraints, fixed epoch4 endpoint, thresholds frozen before new candidate benchmark outputs",
        evaluation_status="Historical54 background sources and existing3suites reused; repeated regression, not new source-blind confirmation",
        gap_probe=dict(sources=54,cases_per_source=4,widths=[1,2],gaps=[12,24],polarity=["bright","dark"],delta=24,
            tracks_per_case=2,seed="SHA256 cldice_gap_20261025:source_id",geometry="two separated gently curved tracks, each with one fully unpainted central gap, native512",
            metric="8-connected prediction within a fixed corridor touches both visible anchors across the known unpainted gap; also report both-anchor detection and selected gap fraction",
            eligibility="both visible anchors nonempty, no ignored pixel in gap band",scope="new fixed geometry stress probe on previously used54backgrounds; not a new independent-source test"),
        decision_rules=dict(primary="Mean faint source recall +1pp versus matched control, positive in>=2/3orders",
            retention="All local gains retained with regressions; never silently replace baseline",
            guardrails="fragment recall drop<=0.5pp; any old class recall drop<=1pp; old overall and R2precision drop<=0.5pp; each of4suites whole/noninjected Telea MSE increase<=1%; uninjected control wholeMSE increase<=1%; all development points eligible; gap source recall drop<=0.5pp; bridge rate increase<=1pp and gap-fill fraction increase<=0.5pp",
            next="No coefficient retuning on54sources after failure; inspect failures before deciding on a distinct structural candidate"),
        evaluation_spec=dict(datasets={"regression":702,"additive":216,"withheld":648,"gaps":216},precision="FP32,TF32off",telea_radius=3,
            fixed_threshold=.39,fixed_role="detection only",bootstrap="source54cluster,2000draws,seed2026102506; descriptive",
            examples="first historical source, all32positive cases, seed1; largest-truth256quadrant, top-left ties; gap full512views also saved",
            storage="reuse historical inputs and control outputs; save new float32scores/masks and fixed repair examples; deterministic repairs replayed",
            execution="3disjoint local workers, one per matched order; each evaluates new model on4suites and frozen control onnew gap probe"),
        new_real_annotations=0,product_default_changed=False)
    write(OUT/"protocol.json",protocol);(OUT/"protocol.sha256").write_text(sha(OUT/"protocol.json"),encoding="ascii")
    state=read(ROOT/"docs/scratch_detector_iteration.json")
    state["next_iteration"]=dict(status="cldice_prepared",experiment=OUT.name,training_started=False,requires_new_real_annotations=False,
        direction="原R0数据+固定clDice单因素；旧数据、非注入修复和新增固定断口测试共同检查。")
    write(ROOT/"docs/scratch_detector_iteration.json",state)
    write(OUT/"status.json",dict(status="prepared",created_utc=now()));print("CLDICE PREPARED",coverage,integrated,flush=True)


def check():
    p=read(OUT/"protocol.json");assert sha(OUT/"protocol.json")== (OUT/"protocol.sha256").read_text().strip()
    for name,key in (("protocol.json","parent_protocol_sha256"),("training_manifest.json","parent_manifest_sha256"),("verification.json","parent_verification_sha256")):
        assert sha(OLD/name)==p[key]
    for path,digest in p["scripts"].items():assert sha(path)==digest,path
    assert sha(p["initialization"]["path"])==p["initialization"]["sha256"]
    assert sha(OUT/"training_manifest.json")==p["training_manifest_sha256"] and sha(OUT/"preflight.json")==p["preflight_sha256"]
    return p


def train(run):
    import torch
    import psutil
    configure();p=check();folder=OUT/run["id"];folder.mkdir(exist_ok=True)
    if (folder/"runtime.json").exists():assert sha(folder/"endpoint.pt")==read(folder/"runtime.json")["checkpoint_sha256"];return
    jobs=read(OUT/"training_manifest.json");torch.manual_seed(run["seed"]);torch.cuda.manual_seed_all(run["seed"])
    model=models.training_mode(base.previous.load_model(p["initialization"]["path"]));bn=base.parent.base.frozen_digest(model)
    before=next(v for n,v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad).detach().cpu().clone()
    opt=models.optimizer(model);scaler=torch.amp.GradScaler("cuda",init_scale=256.);logs=[];history=[];first=1
    if (folder/"last.pt").exists():
        saved=torch.load(folder/"last.pt",map_location="cpu",weights_only=True)
        assert saved["protocol_sha256"]==sha(OUT/"protocol.json") and saved["run"]==run
        model.load_state_dict(saved["state_dict"]);opt.load_state_dict(saved["optimizer"]);scaler.load_state_dict(saved["scaler"])
        logs,history,first=saved["logs"],saved["history"],saved["epoch"]+1
        torch.set_rng_state(saved["rng_state"]);torch.cuda.set_rng_state(saved["cuda_rng_state"])
    tick=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for epoch in range(first,5):
        models.training_mode(model);losses=[];extras=[]
        factor=.1+.9*(1+math.cos(math.pi*(epoch-1)/3))/2
        for group,rate in zip(opt.param_groups,(5e-6,5e-5)):group["lr"]=rate*factor
        for index,j in enumerate(old.ordered_jobs(jobs,epoch,run["seed"]),1):
            cache=j["versions"]["r0"];aux=j["topology_cache"]
            assert sha(cache["path"])==cache["sha256"] and sha(aux["path"])==aux["sha256"]
            with np.load(cache["path"]) as z:image=z["image"];target=torch.from_numpy(z["truth"].astype(np.float32))[None,None].cuda();valid=torch.from_numpy((~z["ignore"]).astype(np.float32))[None,None].cuda()
            with np.load(aux["path"]) as z:sk=torch.from_numpy(z["skeleton"].astype(np.float32))[None,None].cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):logits=model(models.tensor(image,"cuda"))
            original=base.parent.loss_value(logits,target,valid,j["control"]);extra=topology.loss(logits,target,valid,sk)
            loss=original+topology.COEFFICIENT*extra;assert torch.isfinite(loss)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            scale=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()>=scale,"Skipped AMP update"
            losses.append(float(loss.detach()));extras.append(float(extra.detach()))
            logs.append(dict(key=j["key"],version="r0",cache_sha256=cache["sha256"],topology_sha256=aux["sha256"],
                loss=losses[-1],original_loss=float(original.detach()),auxiliary=extras[-1],grad_norm=float(norm)))
            if index==1 or index%150==0:
                write(OUT/"status.json",dict(status="training",run=run,epoch=epoch,index=index));print(run["id"],epoch,index,"loss",round(losses[-1],5),"clDice",round(extras[-1],5),flush=True)
            assert torch.cuda.max_memory_reserved()<6.5*2**30 and psutil.virtual_memory().available>2*2**30
        history.append(dict(epoch=epoch,mean_loss=float(np.mean(losses)),mean_auxiliary=float(np.mean(extras))))
        write(folder/"training_log.json",logs);write(folder/"history.json",history)
        torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=opt.state_dict(),scaler=scaler.state_dict(),logs=logs,history=history,
            epoch=epoch,run=run,rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state(),protocol_sha256=sha(OUT/"protocol.json")),folder/"last.pt")
    assert len(logs)==2284 and base.parent.base.frozen_digest(model)==bn
    assert not torch.equal(before,next(v for n,v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad).detach().cpu())
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},arm="segformer_b0",epoch=4,run=run,protocol_sha256=sha(OUT/"protocol.json")),folder/"endpoint.pt")
    write(folder/"runtime.json",dict(run=run,updates=len(logs),epochs=4,seconds=time.perf_counter()-tick,parameters=sum(v.numel() for v in model.parameters()),
        peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,checkpoint_sha256=sha(folder/"endpoint.pt"),encoder_updated=True,frozen_BN_unchanged=True,skipped_updates=0,completed_utc=now()))
    print("TRAIN COMPLETE",run["id"],read(folder/"runtime.json"),flush=True)
    del model,opt,scaler;gc.collect();torch.cuda.empty_cache()


def select():
    # Reuse the same selection implementation; only its output/check context differs.
    out,checker=previous.OUT,previous.check
    try:previous.OUT,previous.check=OUT,check;previous.select()
    finally:previous.OUT,previous.check=out,checker


def all_stages():
    if not (OUT/"protocol.json").exists():prepare()
    p=check()
    state=read(ROOT/"docs/scratch_detector_iteration.json");state["next_iteration"].update(status="cldice_training",training_started=True);write(ROOT/"docs/scratch_detector_iteration.json",state)
    for run in p["runs"]:train(run)
    if not (OUT/"frozen_selections.json").exists():select()


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("prepare","all","select"));args=parser.parse_args()
    {"prepare":prepare,"all":all_stages,"select":select}[args.stage]()
