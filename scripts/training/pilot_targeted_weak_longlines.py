"""Two fixed endpoints, same supervised detector recipe; change170 training inputs only."""
from __future__ import annotations
import argparse
import copy
import gc
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import numpy as np
from scripts.diagnostics import prepare_weak_longline_inputs as data
from scripts.diagnostics.experiment_preflight import check
audit=data.audit
old=audit.train.old
models=audit.train.models
base,read,sha,digest=data.base,data.read,data.sha,data.digest
OUT=ROOT/'artifacts/evaluations/segformer_targeted_weak_longline_pilot_20261026'
CAP,RESERVE=72_000_000,10*2**30
SEED=2026102503


def size():return sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) if OUT.exists() else 0


def disk_check(extra=0):
    assert size()+extra<CAP and shutil.disk_usage(ROOT).free-extra>RESERVE


def write(name,value):
    f=OUT/name;assert not f.exists(),f
    content=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8');disk_check(len(content))
    f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(content)


def prepare():
    assert not OUT.exists();dp=data.frozen();parent=audit.train.frozen()
    assert read(data.OUT/'decision.json')['passed'] and read(data.OUT/'verification.json')['status']=='passed'
    plan=copy.deepcopy(read(audit.PARENT/'plan.json'))
    plan.update(id=OUT.name,stage='pilot',question='只弱化170个长线槽位、保持全部短断细弱及正常配额，能否提升R2共有主带召回且不牺牲检出精度或固定Telea结果？',
        decision_if_supported='保留本候选并总结小试收益；只有全部门槛成立才考虑另两种训练顺序，不替换产品默认。',
        decision_if_rejected='局部收益可保留；本固定配方不自动扩大比例、长训、改阈值或追加种子，先判失效是否否定覆盖解释。',
        hypothesis_evidence=[str((audit.OUT/'decision.json').relative_to(ROOT)),str((data.OUT/'analysis.json').relative_to(ROOT)),str((data.OUT/'verification.json').relative_to(ROOT))],
        label_semantics='truth=maxRGB注入差>=3；170条训练增强严格保持原truth/ignore和非truth像素，真值不进入推理；底图旧伤未知。',
        source_lineage_check='沿用原生512训练与12开发来源；170增强逐字节整数重放与独立36格统计通过，逐训练更新核对原cache及新image hash。',
        resources=dict(estimated_new_bytes=45_000_000,max_new_bytes=CAP,minimum_free_bytes=RESERVE,
            cache_retention='仅两个endpoint、标量日志、压缩二值mask和最多4张示例；输入变换按需内存重建。前置输入阶段另限8MB，总新增上限80MB。'),
        runs=[dict(id='control',arm='control',seed=SEED,updates=2284),dict(id='weak',arm='weak',seed=SEED,updates=2284)],run_count=2,total_updates=4568,
        comparison='same_budget_control',threshold_selection_split='selection',fixed_endpoint='固定4轮endpoint，不按开发效果挑epoch；顺序control→weak。',
        prior_diagnostic=str((data.OUT/'decision.json').relative_to(ROOT)),output_directory=str(OUT.relative_to(ROOT)),
        primary=dict(metric='R2 original same-sign visible main-band source-macro pixel recall at independently selected R0 workpoint',unit='fraction',direction='increase',
            control_value=.37242718922820395,minimum_effect=.03,effect_rationale='至少提升3个百分点，约恢复历史主带FN的4.8%；针对仅170/2284条输入的小试，实际比较用本轮新对照，不与旧权重混比。'),
        coverage=dict(primary_improving_sources_min=8,count=12,rule='R2主带各来源汇总TP/真值；严格提高算改善'),
        limits=['12来源重复开发探针，不是盲测；R2未进入训练。','一个训练顺序、4轮、原模型，不能证明真实照片泛化。',
                '训练增强用可见标签下限3保持几何，不声称真实成像分布。','模型参数量不变；局部收益保留不等于全部通过。'],
        stop_conditions=['任一hash、输入变换或来源不符即停','非有限loss/梯度、AMP跳步、显存>6.5GiB或可用RAM<2GiB即停',
                         '新增72MB或余量不足10GiB即停','只固定4轮和两臂，不扫描强度/比例/阈值，不重评54来源'])
    for key in ['coefficient','candidate_loss','normalization','paired_randomness','auxiliary_diagnostic']:
        plan.pop(key,None)
    plan['guardrails']['subgroup_recall']['scope']='R0/R1 each faint/short/broken/thick family'
    plan['guardrails']['main_repair_mse']=dict(max_regression=0.,unit='mse',scope='R2 same visible main-band mean regional MSE',rationale='主带召回收益不能靠增加主带修复残差换取')
    plan['training_change']=dict(changed_inputs=170,other_inputs=2114,loss='unchanged supervised loss, no paired auxiliary term',
        initialization=parent['initialization'],optimizer='AdamW reset,wd1e-4,encoder5e-6/head5e-5; epochcosine1→0.1; frozenBN; AMPforward/FP32loss,scaler256,clip1',
        input_protocol=str(data.OUT/'protocol.json'),input_records=str(data.OUT/'records.json'))
    errors=check(plan);assert not errors,errors
    dependencies=[Path(__file__),ROOT/'scripts/diagnostics/evaluate_targeted_weak_longlines.py',Path(data.__file__),Path(audit.__file__),
        Path(old.__file__),Path(old.base.parent.__file__),Path(old.base.previous.__file__),Path(models.__file__),Path(models.lines.__file__)]
    refs={str(data.OUT/f):sha(data.OUT/f) for f in ('protocol.json','records.json','analysis.json','verification.json','decision.json')}
    refs[str(audit.PARENT/'protocol.json')]=sha(audit.PARENT/'protocol.json');refs[parent['training_manifest']]=sha(parent['training_manifest'])
    refs[parent['initialization']['path']]=parent['initialization']['sha256']
    assert sha(parent['initialization']['path'])==parent['initialization']['sha256']
    OUT.mkdir(parents=True);write('plan.json',plan);write('reference_manifest.json',refs)
    write('protocol.json',dict(created_utc=base.now(),plan_sha256=sha(OUT/'plan.json'),reference_manifest_sha256=sha(OUT/'reference_manifest.json'),
        scripts={str(f):sha(f) for f in dependencies},initialization=parent['initialization'],runs=plan['runs'],sources=parent['sources'],
        training_manifest=parent['training_manifest'],evaluation=parent['evaluation'],cross_cases=parent['cross_cases'],
        input_protocol_sha256=sha(data.OUT/'protocol.json'),input_records_sha256=sha(data.OUT/'records.json')))
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'),encoding='ascii')
    write('preflight.json',dict(status='passed',errors=errors,input_verification_passed=True,budget_updates=4568,source_roles_unchanged=True))
    write('iteration_before_experiment.json',read(ROOT/'docs/scratch_detector_iteration.json'))
    write('policy_before_experiment.json',read(ROOT/'docs/experiment_retrospective_20261025.json'))
    print('PILOT FROZEN:2x2284 updates;R2 main recall gain>=3pp;all existing guards',flush=True)


def frozen():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text()
    for k in ('plan','reference_manifest'):assert sha(OUT/(k+'.json'))==p[k+'_sha256']
    for f,h in p['scripts'].items():assert sha(f)==h,f
    for f,h in read(OUT/'reference_manifest.json').items():assert sha(f)==h,f
    data.frozen();return p


def train_arm(run):
    import torch
    import psutil
    p=frozen();old.configure();folder=OUT/run['id'];assert not folder.exists(),'No silent resume or duplicate arm'
    jobs=read(p['training_manifest']);parent=read(audit.MATCHED/'protocol.json')
    altered={r['key']:r for r in read(data.OUT/'records.json')}
    source_rows={r['source_id']:r for r in parent['train']}
    torch.manual_seed(run['seed']);torch.cuda.manual_seed_all(run['seed'])
    model=models.training_mode(old.base.previous.load_model(p['initialization']['path']))
    bn=old.base.parent.base.frozen_digest(model)
    encoder_before=next(v for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad).detach().cpu().clone()
    opt=models.optimizer(model);scaler=torch.amp.GradScaler('cuda',init_scale=256.)
    folder.mkdir();write(run['id']+'/started.json',dict(utc=base.now(),run=run,protocol_sha256=sha(OUT/'protocol.json'),device=torch.cuda.get_device_name()))
    logs=[];tick=time.perf_counter();changed=0;torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,5):
        models.training_mode(model);factor=.1+.9*(1+math.cos(math.pi*(epoch-1)/3))/2
        for group,lr in zip(opt.param_groups,(5e-6,5e-5)):group['lr']=lr*factor
        ordered=old.ordered_jobs(jobs,epoch,run['seed'])
        assert [j['key'] for j in ordered]==[k for k in parent['job_orders'][str(run['seed'])] if k.startswith(f'e{epoch}_')]
        for index,j in enumerate(ordered,1):
            version='r1' if j['r1'] else 'r0';cache=j['versions'][version];assert sha(cache['path'])==cache['sha256']
            with np.load(cache['path']) as z:x,y,ignore=z['image'],z['truth'],z['ignore']
            changed_input=run['arm']=='weak' and j['key'] in altered
            if changed_input:
                spec=altered[j['key']];clean=base.render.transformed(base.image(source_rows[j['source_id']]['clean_path']),j)
                assert digest(clean)==spec['base_digest'];x,_=data.compress(x,clean,y,ignore,spec['peak'])
                assert digest(x)==spec['new_image_digest'];changed+=1
            else:assert digest(x)==cache['image_digest']
            assert digest(y)==cache['truth_digest'] and digest(ignore)==cache['ignore_digest']
            truth=torch.from_numpy(y)[None,None].cuda();ig=torch.from_numpy(ignore)[None,None].cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):logits=model(models.tensor(x,'cuda'))
            loss=old.base.parent.loss_value(logits,truth.float(),(~ig).float(),j['control']);assert torch.isfinite(loss)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            scale=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()>=scale,'AMP skipped update'
            logs.append(dict(key=j['key'],version=version,changed_input=changed_input,input_digest=digest(x),loss=float(loss.detach()),grad_norm=float(norm)))
            if index==1 or index%150==0:
                disk_check(30_000_000);print(run['id'],epoch,index,'loss',round(logs[-1]['loss'],5),flush=True)
            assert torch.cuda.max_memory_reserved()<6.5*2**30 and psutil.virtual_memory().available>2*2**30
    assert len(logs)==2284 and changed==(170 if run['arm']=='weak' else 0)
    assert old.base.parent.base.frozen_digest(model)==bn
    assert not torch.equal(encoder_before,next(v for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad).detach().cpu())
    disk_check(20_000_000)
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},arm='segformer_b0',epoch=4,run=run,protocol_sha256=sha(OUT/'protocol.json')),folder/'endpoint.pt')
    write(run['id']+'/training_log.json',logs)
    write(run['id']+'/runtime.json',dict(run=run,updates=2284,epochs=4,changed_inputs=changed,parameters=sum(v.numel() for v in model.parameters()),
        seconds=time.perf_counter()-tick,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,checkpoint_sha256=sha(folder/'endpoint.pt'),
        frozen_BN_unchanged=True,encoder_updated=True,skipped_updates=0,completed_utc=base.now()))
    print('TRAIN COMPLETE',run['id'],flush=True)
    del model,opt,scaler;gc.collect();torch.cuda.empty_cache()


def train_all():
    for run in frozen()['runs']:train_arm(run)


def select():
    import torch
    p=frozen();old.configure();choices={}
    for run in p['runs']:
        arm=run['id'];folder=OUT/arm;assert sha(folder/'endpoint.pt')==read(folder/'runtime.json')['checkpoint_sha256']
        model=old.base.previous.load_model(folder/'endpoint.pt').eval().requires_grad_(False)
        records=old.base.parent.evaluate(model,p['evaluation'],score_dir=None);choice=old.base.parent.select(records)
        write(arm+'/development_records.json',records);write(arm+'/selection.json',choice)
        choices[arm]=dict(threshold=choice['threshold'],eligible=choice['eligible'],checkpoint_sha256=sha(folder/'endpoint.pt'))
        print('SELECT',arm,choice['threshold'],'eligible',choice['eligible'],flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    write('frozen_selections.json',choices)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','train_all','select']);globals()[ap.parse_args().action]()
