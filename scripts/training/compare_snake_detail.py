"""Frozen six-run structural test; unchanged data/loss and matched adapter sizes."""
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
from scripts.training import compare_cldice_scratch_detector as prior
from photo_revival import snake_detail_models as detail
from photo_revival import native_detail_scratch_detection as adapter

OUT=ROOT/"artifacts/evaluations/segformer_snake_detail_20261025"
OLD,CLDICE=prior.OLD,prior.OUT
read,write,sha,rgb,gray,now=prior.read,prior.write,prior.sha,prior.rgb,prior.gray,prior.now
old,base,models,configure=prior.old,prior.base,prior.models,prior.configure


def runs():
    return [dict(id=f"{arm}_s{i+1}",arm=arm,seed=seed) for i,seed in enumerate(old.SEEDS)
        for arm in (("conv","snake") if i%2==0 else ("snake","conv"))]


def prepare():
    configure();assert not (OUT/"protocol.json").exists(),"Preserve frozen run"
    parent=prior.check();assert read(CLDICE/"verification.json")["status"]=="passed"
    preflight=read(OUT/"preflight.json");assert preflight["status"]=="passed" and preflight["model_sha256"]==sha(detail.__file__)
    assert shutil.disk_usage(ROOT).free>2*2**30
    write(OUT/"iteration_before_experiment.json",read(ROOT/"docs/scratch_detector_iteration.json"))
    jobs=read(OLD/"training_manifest.json")
    for j in jobs:
        c=j["versions"]["r0"];assert sha(c["path"])==c["sha256"]
    write(OUT/"training_manifest.json",jobs)
    inputs=read(CLDICE/"evaluation_inputs.json");assert len(inputs)==1782
    write(OUT/"evaluation_inputs.json",inputs)
    refs={}
    for i in range(1,4):
        ident=f"control_s{i}";ref=parent["reused_references"][ident]
        refs[ident]={**ref,"gap_result_path":str(CLDICE/ident/"gaps/result.json"),"gap_result_sha256":sha(CLDICE/ident/"gaps/result.json"),
            "gap_bridges_path":str(CLDICE/ident/"gaps/bridges.json"),"gap_bridges_sha256":sha(CLDICE/ident/"gaps/bridges.json")}
    p=dict(schema="snake_detail_matched_adapter_v1",created_utc=now(),runs=runs(),epochs=4,initialization=parent["initialization"],
        train=parent["train"],evaluation=parent["evaluation"],job_orders=parent["job_orders"],training_conditions=parent["training_conditions"],
        parent_protocol_sha256=sha(CLDICE/"protocol.json"),parent_verification_sha256=sha(CLDICE/"verification.json"),
        training_manifest_sha256=sha(OUT/"training_manifest.json"),evaluation_inputs_sha256=sha(OUT/"evaluation_inputs.json"),preflight_sha256=sha(OUT/"preflight.json"),
        scripts={**parent["scripts"],str(Path(__file__).resolve()):sha(__file__),str(Path(detail.__file__).resolve()):sha(detail.__file__),
            str(Path(adapter.__file__).resolve()):sha(adapter.__file__),str(ROOT/"scripts/diagnostics/check_snake_detail.py"):sha(ROOT/"scripts/diagnostics/check_snake_detail.py")},
        arms=dict(conv="3x3 16->12->16 ordinary convolutions, GroupNorm/GELU, residual projection",snake="7-point horizontal/vertical anchored cumulative perpendicular sampling,8 channels each, GroupNorm/GELU,residual projection"),
        initialization_rule=dict(common_backbone_and_head="Exact original512 endpoint",new_branch_seed=detail.INIT_SEED,
            projection="Zero output projection; baseline logits are exactly preserved before updates",orders="Same fixed adapter initialization across three orders; CUDA grid_sample backward may add nondeterminism, no independent-dataset claim"),
        model_parameters={a:preflight["resources"][a]["parameters"] for a in ("baseline","conv","snake")},
        operator=dict(kernel=7,extend_scope=1,active_offsets=12,coordinate_precision="FP32 even under AMP",padding="clamp to border",interpolation="bilinear align_corners=True",
            adaptation="Active perpendicular increments only, one shared predictor, GN2 offset channels, GN4 output, GELU, zero-output residual; not the complete official DSCNet"),
        unchanged=dict(data="All 2284 originalR0 jobs,571 sources,4epochs,controls571",loss="Original BCE pos_weight3+0.5Dice positives; BCE-only controls; no clDice or distance loss",
            optimizer="resetAdamW,wd1e-4,encoder5e-6/head5e-5,4epochcosine1->0.1,AMPforwardFP32loss,scale256,clip1,frozenBN",selection="fixedepoch4,original12development-source threshold grid/constraints"),
        reused_references=refs,
        decision_rules=dict(primary="snake faint source recall >=control+1pp and >=conv+0.5pp; gain positive in >=2/3 paired orders against each comparator",
            secondary="R2/additive/gap recall,precision and repair changes reported as partial gains; do not replace primary target",
            guardrails="Against each comparator: all selected development points eligible; fragment and gap recall drop<=0.5pp; any old class drop<=1pp; regression,R2,additive precision drop<=0.5pp; four suites whole/noninjected TeleaMSE increase<=1%; uninjectedcontrol MSE increase<=1%; bridge rate increase<=1pp,gap fill increase<=0.5pp",
            retention="Keep all endpoints and partial gains with regressions; no automatic production promotion; no benchmark-based retuning"),
        evaluation_spec=dict(datasets={"regression":702,"additive":216,"withheld":648,"gaps":216},telea_radius=3,precision="FP32 TF32off",fixed_threshold=.39,
            sources="571train/12dev/54historicalevaluation source/content/hash disjoint; all4suites previously seen",bootstrap="54source clusters,2000draws,seed2026102506,descriptive",
            storage="Save all masks/metric records and score digests; full FP32 scores/repairs for fixed first source only. Re-infer every row for exact score digest and metric/mask/repair replay. Reuse all frozen input files.",
            examples="first historical source,all32positive cases,seed1,largest-truth256quadrant,ties top-left; full512 gap views"),
        sources=dict(paper="https://arxiv.org/abs/2307.08388",code="https://github.com/YaoleiQi/DSCNet",operator="https://raw.githubusercontent.com/YaoleiQi/DSCNet/main/DSCNet_2D_opensource/Code/DRIVE/S3_DSConv_pro.py",read_date="2026-10-25"),
        new_real_annotations=0,product_default_changed=False)
    write(OUT/"protocol.json",p);(OUT/"protocol.sha256").write_text(sha(OUT/"protocol.json"),encoding="ascii")
    state=read(ROOT/"docs/scratch_detector_iteration.json");state["next_iteration"]=dict(status="snake_detail_prepared",experiment=OUT.name,training_started=False,requires_new_real_annotations=False)
    write(ROOT/"docs/scratch_detector_iteration.json",state);write(OUT/"status.json",dict(status="prepared"));print("PREPARED",p["model_parameters"],flush=True)


def check():
    p=read(OUT/"protocol.json");assert sha(OUT/"protocol.json")== (OUT/"protocol.sha256").read_text().strip()
    for name,key in (("protocol.json","parent_protocol_sha256"),("verification.json","parent_verification_sha256")):
        assert sha(CLDICE/name)==p[key]
    for name,key in (("training_manifest.json","training_manifest_sha256"),("evaluation_inputs.json","evaluation_inputs_sha256"),("preflight.json","preflight_sha256")):
        assert sha(OUT/name)==p[key]
    for path,digest in p["scripts"].items():assert sha(path)==digest,path
    assert sha(p["initialization"]["path"])==p["initialization"]["sha256"]
    return p


def train(run):
    import torch
    import psutil
    configure();p=check();folder=OUT/run["id"];folder.mkdir(exist_ok=True)
    if (folder/"runtime.json").exists():assert sha(folder/"endpoint.pt")==read(folder/"runtime.json")["checkpoint_sha256"];return
    model=models.training_mode(detail.initialize(run["arm"],p["initialization"]["path"]))
    torch.manual_seed(run["seed"]);torch.cuda.manual_seed_all(run["seed"])
    bn=base.parent.base.frozen_digest(model);initial_adapter={k:v.detach().cpu().clone() for k,v in model.detail_adapter.state_dict().items()}
    encoder_before=next(v for n,v in model.named_parameters() if n.startswith("encoder.")).detach().cpu().clone()
    opt=models.optimizer(model);scaler=torch.amp.GradScaler("cuda",init_scale=256.);logs=[];history=[];first=1
    if (folder/"last.pt").exists():
        saved=torch.load(folder/"last.pt",map_location="cpu",weights_only=True);assert saved["protocol_sha256"]==sha(OUT/"protocol.json") and saved["run"]==run
        model.load_state_dict(saved["state_dict"]);opt.load_state_dict(saved["optimizer"]);scaler.load_state_dict(saved["scaler"])
        logs,history,first=saved["logs"],saved["history"],saved["epoch"]+1
        torch.set_rng_state(saved["rng_state"]);torch.cuda.set_rng_state(saved["cuda_rng_state"])
    jobs=read(OUT/"training_manifest.json");tick=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for epoch in range(first,5):
        models.training_mode(model);losses=[];factor=.1+.9*(1+math.cos(math.pi*(epoch-1)/3))/2
        for group,lr in zip(opt.param_groups,(5e-6,5e-5)):group["lr"]=lr*factor
        for index,j in enumerate(old.ordered_jobs(jobs,epoch,run["seed"]),1):
            cache=j["versions"]["r0"];assert sha(cache["path"])==cache["sha256"]
            with np.load(cache["path"]) as z:image=z["image"];target=torch.from_numpy(z["truth"].astype(np.float32))[None,None].cuda();valid=torch.from_numpy((~z["ignore"]).astype(np.float32))[None,None].cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):logits=model(models.tensor(image,"cuda"))
            loss=base.parent.loss_value(logits,target,valid,j["control"]);assert torch.isfinite(loss)
            scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            scale=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()>=scale,"Skipped update"
            losses.append(float(loss.detach()));logs.append(dict(key=j["key"],version="r0",cache_sha256=cache["sha256"],loss=losses[-1],grad_norm=float(norm)))
            if index==1 or index%150==0:
                write(OUT/f'status_{run["arm"]}.json',dict(status="training",run=run,epoch=epoch,index=index));print(run["id"],epoch,index,round(losses[-1],5),flush=True)
            assert torch.cuda.max_memory_reserved()<6.5*2**30 and psutil.virtual_memory().available>1.5*2**30
        history.append(dict(epoch=epoch,mean_loss=float(np.mean(losses))))
        write(folder/"training_log.json",logs);write(folder/"history.json",history)
        torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=opt.state_dict(),scaler=scaler.state_dict(),logs=logs,history=history,
            epoch=epoch,run=run,rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state(),protocol_sha256=sha(OUT/"protocol.json")),folder/"last.pt")
    assert len(logs)==2284 and base.parent.base.frozen_digest(model)==bn
    assert not torch.equal(encoder_before,next(v for n,v in model.named_parameters() if n.startswith("encoder.")).detach().cpu())
    changed={k:not torch.equal(v,model.detail_adapter.state_dict()[k].detach().cpu()) for k,v in initial_adapter.items()};assert all(changed.values()),changed
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},epoch=4,run=run,protocol_sha256=sha(OUT/"protocol.json")),folder/"endpoint.pt")
    write(folder/"runtime.json",dict(run=run,updates=2284,epochs=4,parameters=sum(v.numel() for v in model.parameters()),seconds=time.perf_counter()-tick,
        checkpoint_sha256=sha(folder/"endpoint.pt"),peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,adapter_tensors_changed=changed,
        encoder_updated=True,frozen_BN_unchanged=True,skipped_updates=0,completed_utc=now()))
    print("TRAIN COMPLETE",run["id"],read(folder/"runtime.json"),flush=True);del model,opt,scaler;gc.collect();torch.cuda.empty_cache()


def select():
    import torch
    configure();p=check();selections={}
    for run in p["runs"]:
        ident=run["id"];folder=OUT/ident;r=read(folder/"runtime.json");assert sha(folder/"endpoint.pt")==r["checkpoint_sha256"]
        model=detail.load(folder/"endpoint.pt").eval().requires_grad_(False)
        records=base.parent.evaluate(model,p["evaluation"]["development"],score_dir=folder/"development/scores");choice=base.parent.select(records)
        write(folder/"development/records.json",records);write(folder/"selection.json",choice)
        selections[ident]=dict(**run,threshold=choice["threshold"],eligible=choice["eligible"],checkpoint_sha256=r["checkpoint_sha256"],selection_sha256=sha(folder/"selection.json"),records_sha256=sha(folder/"development/records.json"))
        write(OUT/f"{ident}_research_detector.json",dict(schema="native512_detail_branch_v1",arm=run["arm"],threshold=choice["threshold"],checkpoint=str(folder/"endpoint.pt"),checkpoint_sha256=r["checkpoint_sha256"],
            protocol=str(OUT/"protocol.json"),protocol_sha256=sha(OUT/"protocol.json"),model_sha256=sha(detail.__file__),line_models_sha256=sha(detail.lines.__file__),resize=False,tile_size=512,stride=384,research_only=True))
        print("SELECTED",ident,choice["threshold"],choice["eligible"],flush=True);del model;gc.collect();torch.cuda.empty_cache()
    write(OUT/"frozen_selections.json",selections);write(OUT/"selection_freeze.json",dict(created_utc=now(),selections_sha256=sha(OUT/"frozen_selections.json"),benchmark_previously_seen=True,candidate_regression_started=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("prepare","train","select"));parser.add_argument("--arm",choices=detail.ARMS);args=parser.parse_args()
    if args.stage=="prepare":prepare()
    elif args.stage=="select":select()
    else:
        for run in check()["runs"]:
            if run["arm"]==args.arm:train(run)
