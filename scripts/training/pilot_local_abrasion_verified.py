"""One equal-budget localized-texture exposure pilot; control is immutable reuse."""
from pathlib import Path
import json, math, time, sys, shutil
import numpy as np
import torch
import psutil
from scripts.data import native_local_abrasion_native as data
from scripts.diagnostics.experiment_preflight import check
from photo_revival import detector_zoo_models as models
from scripts.training.compare_segformer_scratch_lines import frozen_digest

base=data.base; ROOT=data.ROOT
OUT=ROOT/'artifacts/evaluations/local_abrasion_pilot_20261029_verified'
read,write,sha,digest=base.read,base.write,base.sha,base.digest
STEPS=1280


def freeze():
    assert not OUT.exists()
    p=base.frozen();dp=read(data.OUT/'protocol.json');audit=read(data.OUT/'audit.json')
    assert sha(data.OUT/'protocol.json')==(data.OUT/'protocol.sha256').read_text()
    for path,expected in dp['references'].items(): assert sha(ROOT/path)==expected
    control=read(base.OUT/'expanded/complete.json')
    assert control['updates']==STEPS and control['skipped_updates']==0 and sha(base.OUT/'expanded/endpoint.pt')==control['checkpoint_sha256']
    assert len(dp['jobs'])==STEPS
    for old,new in zip(p['jobs']['expanded'],dp['jobs']): assert all(new[k]==v for k,v in old.items())
    review=dict(status='inspected_qualified_for_bounded_hypothesis_test_not_realism_certified',
        inspected=['detail_0.png','detail_1.png','detail_2.png','detail_3.png','preview_train_240.png','preview_dev_18.png'],
        findings='Native-scale patches retain speckled, streaked and locally overlapping detail; original full-material shrink draft was not trained. Real heavy abrasion remains more severe/structured; no claim distribution is now matched.',
        oracle_warning='Pure-wear36conditions known-mask Telea meanMSE3.344802 vs input1.540704, only12/36 improve. Mixed72aggregate is confounded by easy lines. No oracle lower-bound claim; increasing recall alone cannot qualify the model.')
    assert read(data.OUT/'visual_review.json')==review
    plan=dict(p['source_roles'])
    resources=dict(estimated_new_bytes=70000000,max_new_bytes=150000000,minimum_free_bytes=5000000000,cache_retention='One new endpoint; old endpoint referenced in place. Scalar logs, binary masks, small fixed galleries, no RGB dataset copies or probability caches.')
    runs=[dict(id='control',arm='control',seed=base.SEED,updates=STEPS,execution='reuse_verified_expanded_endpoint'),dict(id='abrasion',arm='abrasion',seed=base.SEED,updates=STEPS,execution='new')]
    plan=dict(schema='scratch-experiment-plan-v1',stage='pilot',question='Does replacing320of1280matched slots with localized native-scale texture damage improve final repair and real dense wear without destroying texture?',
        decision_if_supported='Retain partial and overall repair gains with guardrails; real visual improvement required before considering further confirmation, never automatic promotion.',
        decision_if_rejected='Close this exact data recipe after one seed; no automatic more epochs, new cutoff or larger mask.',
        hypothesis_evidence=[base.rel(data.OUT/'audit.json'),'artifacts/evaluations/real_left_damage_diagnostic_20261029_verified/findings.json'],
        necessity='A distinct training exposure test after verified low real responses: changed local texture scale/appearance, not another threshold or hard-negative weight. Correct-mask repair can also fail, so only final repair can justify continuation.',
        pipeline='detect_then_repair',new_real_annotations=False,historical54_role='regression_only',teacher_is_ground_truth=False,
        source_lineage_check=dp['weak_reference_policy'],label_semantics=dp['weak_reference_policy'],sources=p['source_roles'],sources_verified_against_manifest=True,
        resources=resources,overwrite_historical_outputs=False,runs=runs,run_count=2,total_updates=2560,new_updates=1280,reused_updates=1280,
        comparison='same_budget_control',threshold_selection_split='selection',fixed_endpoint='1280updates from exact original512 initialization; no checkpoint selection.',
        prior_diagnostic=base.rel(data.OUT/'audit.json'),primary=dict(metric='relative_full_repair_mse_reduction_on_pure_wear_source_macro',unit='fraction',direction='increase',control_value=0.,minimum_effect=.1,
            effect_rationale='Zero reference means no relative improvement. Require10%gain and8/12sources, plus no-op comparison and real visible gains; not a statistical significance claim.'),
        guardrails=dict(injection_precision=dict(max_regression=1.,rationale='Diagnostic only under repair-first user instruction; no independent P/R veto.'),
            uninjected_change_mse=dict(max_regression=.05,rationale='No-injection controls may increase at most0.05 absoluteMSE; protects background.'),
            whole_repair_mse=dict(max_regression=.05,rationale='Retained point/line fullMSE<=control*1.05+0.05. Primary wear gain must also beat no repair.')),
        stop_conditions=['One new1280update arm. Reuse verified control. Stop on changed hashes, skipped/nonfinite updates, <4GiB availableRAM or <5GBdisk.','Fixed .95 primary,.8 secondary; no tuning on real photos or after viewing outputs. Exactly72new+48retention development conditions,3models;3historicalreal photos.','No extra seeds/54source confirmation unless a later independently justified plan.'],
        output_directory=base.rel(OUT),new_mechanistic_evidence='Native texture crop scale retains actual material details lost by shrink draft; source pool unchanged,320existing damage slots replaced; different from v4 full-image BOPBTL or stopped weak-line work.')
    errors=check(plan);assert not errors,errors
    # Fixed retention cases and real photographs from the already seen visual panel.
    visual=read(ROOT/'artifacts/evaluations/native_point_visual_comparison_20261029/entries.json')
    point=[e['row'] for e in visual if e['kind']=='synthetic']
    legacy=[]
    for sid in p['source_roles']['selection']:
        candidates=[r for r in p['line_regression'] if r['source_id']==sid and not r['control']]
        legacy.append(sorted(candidates,key=lambda r:r['id'])[0])
    refs={base.rel(Path(__file__)):sha(Path(__file__)),base.rel(data.OUT/'protocol.json'):sha(data.OUT/'protocol.json'),
        base.rel(Path(data.__file__)):sha(Path(data.__file__)),base.rel(base.OUT/'expanded/endpoint.pt'):control['checkpoint_sha256'],
        base.rel(base.OUT/'expanded/training_log.json'):sha(base.OUT/'expanded/training_log.json'),base.rel(Path(p['init']['checkpoint'])):p['init']['checkpoint_sha256']}
    OUT.mkdir();write(OUT/'plan.json',plan);write(OUT/'preflight.json',dict(status='passed',errors=[],new_updates=1280,reused_control_updates=1280))
    write(OUT/'protocol.json',dict(jobs=dp['jobs'],init=p['init'],runs=runs,training=p['training'],resources=resources,references=refs,
        evaluation=dp['evaluation'],point_retention=point,line_retention=legacy,real=[e for e in visual if e['kind']=='real'],
        thresholds=[.95,.8],primary_threshold=.95,repair='Telea radius3 predicted-mask only',
        retention_scope='24existing point/mixed conditions +12line conditions +12clean controls,12development sources. Not complete regression and not blind.',
        gates=dict(primary_relative_gain=.1,improving_sources=8,retention_relative_slack=.05,absolute_mse_slack=.05,real_visual_gain_required=True),
        source_roles=p['source_roles'],limitations=review))
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'))
    shutil.copy2(ROOT/'docs/scratch_detector_iteration.json',OUT/'iteration_before.json')
    print('Frozen1280new updates; control1280reused. Primary .95; no adaptive tuning.',flush=True)


def frozen():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text()
    for f,h in p['references'].items():assert sha(ROOT/f)==h,f
    assert shutil.disk_usage(ROOT).free>5_000_000_000
    return p


def train():
    p=frozen();base.configure();folder=OUT/'abrasion';assert not folder.exists();folder.mkdir()
    torch.manual_seed(base.SEED);torch.cuda.manual_seed_all(base.SEED)
    model=base.load_model(p['init']['checkpoint'],True);teacher=base.load_model(p['init']['checkpoint'])
    bn=frozen_digest(model);encoder=next(v for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad)
    before=encoder.detach().cpu().clone();optimizer=models.optimizer(model);scaler=torch.amp.GradScaler('cuda',init_scale=256.)
    refs={};logs=[];start=time.perf_counter();oldlogs=read(base.OUT/'expanded/training_log.json');audit={r['id']:r for r in read(data.OUT/'audit_rows.json') if r['split']=='train'}
    write(folder/'started.json',dict(updates=STEPS,protocol_sha256=sha(OUT/'protocol.json')))
    for job in p['jobs']:
        assert psutil.virtual_memory().available>4*2**30
        x,c,y,a,_=data.render(job);key=job['crop_id'];n=job['step']
        expected=audit[job['id']] if job.get('use_abrasion') else oldlogs[n-1]
        assert digest(x)==expected['input_sha256'] and digest(y)==expected['target_sha256'] and digest(a)==expected['anchor_sha256']
        if key not in refs:
            with torch.inference_mode():refs[key]=teacher(models.tensor(c,'cuda')).sigmoid()[0,0].cpu().numpy()
        ty=torch.from_numpy(y.astype(np.float32))[None,None].cuda();ta=torch.from_numpy(a.astype(np.float32))[None,None].cuda();tr=torch.from_numpy(refs[key])[None,None].cuda()
        factor=.1+.9*(1+math.cos(math.pi*(n-1)/(STEPS-1)))/2
        for group,lr in zip(optimizer.param_groups,(3e-5,3e-4)):group['lr']=factor*lr
        models.training_mode(model);optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):z=model(models.tensor(x,'cuda'))
        loss,pos,retain=base.loss_value(z,ty,ta,tr);assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        previous=scaler.get_scale();scaler.step(optimizer);scaler.update();assert scaler.get_scale()>=previous,'Skipped update'
        logs.append(dict(step=n,source_id=job['source_id'],use_abrasion=bool(job.get('use_abrasion')),input_sha256=digest(x),target_sha256=digest(y),anchor_sha256=digest(a),loss=float(loss),positive_loss=float(pos),reference_loss=float(retain),gradient_norm=float(norm),optimizer_update=True))
        if n%160==0:
            write(folder/f'progress_{n:04d}.json',dict(step=n,total=STEPS,seconds=time.perf_counter()-start))
            print(n,'/',STEPS,'loss',round(float(loss),5),'seconds',round(time.perf_counter()-start,1),flush=True)
    assert frozen_digest(model)==bn and not torch.equal(before,encoder.detach().cpu())
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},arm='segformer_b0',experiment_arm='abrasion',updates=STEPS,protocol_sha256=sha(OUT/'protocol.json')),folder/'endpoint.pt')
    write(folder/'training_log.json',logs);write(folder/'complete.json',dict(status='trained',updates=STEPS,skipped_updates=0,checkpoint_sha256=sha(folder/'endpoint.pt'),seconds=time.perf_counter()-start,
        unchanged_jobs_exactly_replayed=960,new_jobs_exactly_replayed=320,frozen_BN_unchanged=True,encoder_updated=True,teacher_forwards=len(refs)))
    config=dict(read(base.CONFIG));config.update(checkpoint=str(folder/'endpoint.pt'),checkpoint_sha256=sha(folder/'endpoint.pt'),protocol=str(OUT/'protocol.json'),protocol_sha256=sha(OUT/'protocol.json'),threshold=.95)
    write(OUT/'abrasion_research_detector.json',config);frozen();print('Trained and verified1280updates.',flush=True)


if __name__=='__main__':{'freeze':freeze,'train':train}[sys.argv[1]]()
