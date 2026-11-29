"""One preregistered, matched two-arm pilot; reuse immutable native training pairs."""
from __future__ import annotations
import argparse
import gc
import json
import math
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from scripts.training import compare_scratch_research_candidates as old
from scripts.diagnostics import evaluate_cross_renderer_development as ev
from scripts.diagnostics.experiment_preflight import check

OUT = ROOT / 'artifacts/evaluations/segformer_paired_outside_pilot_20261025'
PRIOR = ROOT / 'artifacts/evaluations/segformer_faint_repair_attribution_20261025'
MATCHED = ev.MATCHED
SEED, WEIGHT, CAP, RESERVE = 2026102503, 1., 200_000_000, 10 * 2**30
read, sha, rgb, gray, models = old.read, old.sha, old.rgb, old.gray, old.models


def disk_check(extra=0):
    size = sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) if OUT.exists() else 0
    assert size + extra < CAP and shutil.disk_usage(ROOT).free - extra > RESERVE
    return size


def write(name, value):
    path = OUT / name
    assert not path.exists(), str(path)
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    disk_check(len(data)); path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)


def loss_value(logits, reference, truth, ignore):
    """Squared positive probability excess per visible injected pixel, lambda=1."""
    outside = ~truth & ~ignore
    p, q = logits.float().sigmoid(), reference.detach().float().sigmoid()
    excess = (p - q).relu()
    return (excess.square() * outside).sum() / truth.sum().clamp_min(1)


def paired_forward(model, image, clean):
    """Share stochastic masks; reference consumes no optimizer RNG or gradients."""
    import torch
    cpu_before, gpu_before = torch.get_rng_state(), torch.cuda.get_rng_state()
    with torch.autocast('cuda', dtype=torch.float16):
        logits = model(models.tensor(image, 'cuda'))
    cpu_after, gpu_after = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.set_rng_state(cpu_before); torch.cuda.set_rng_state(gpu_before)
    try:
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            reference = model(models.tensor(clean, 'cuda'))
    finally:
        torch.set_rng_state(cpu_after); torch.cuda.set_rng_state(gpu_after)
    return logits, reference


def prepare():
    assert not OUT.exists(), 'Fresh output required'
    p = read(MATCHED / 'protocol.json')
    assert sha(MATCHED / 'protocol.json') == (MATCHED / 'protocol.sha256').read_text().strip()
    for f, h in p['scripts'].items(): assert sha(f) == h, f
    assert sha(p['initialization']['path']) == p['initialization']['sha256']
    assert sha(MATCHED / 'training_manifest.json') == p['training_manifest_sha256']
    jobs = read(MATCHED / 'training_manifest.json')
    sources = read(ev.OUT / 'protocol.json')['sources']
    pools = {'train': p['train'], 'selection': list(sources.values()), 'regression': p['evaluation']['confirmation']}
    for field in ('source_id', 'content_group', 'clean_sha256'):
        sets = [set(r[field] for r in pool) for pool in pools.values()]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    plan = dict(schema='scratch-experiment-plan-v1', stage='pilot', id=OUT.name,
        question='同预算匹配多绘制训练中，仅加入支持外单向成对响应约束，能否降低细弱修复误差并保住检出？',
        decision_if_supported='主要收益和全部保护条件通过才进入另两个预先匹配训练顺序；单种子不替换产品或直接扩大训练。',
        decision_if_rejected='保留局部收益和失败证据；不追调权重或阈值，不自动扩种子；根据逐组失败机制重新判断。',
        hypothesis_evidence=[str((PRIOR / f).relative_to(ROOT)) for f in ('decision.json', 'posthoc_paired_background.json', 'final_verification.json')],
        pipeline='detect_then_repair', repair_control='Telea radius3; predicted mask only', new_real_annotations=False,
        teacher_is_ground_truth=False, historical54_role='regression_only',
        source_lineage_check='原生512裁块逐像素对原图；source/content_group/clean hash隔离；2284缓存hash及配对旋转翻转/支持外同像素核查。',
        label_semantics='truth为maxRGB差>=3；ignore包括低可见绘制支持和已有native-ignore；底图含未知旧伤，其预测只作停止梯度参照。',
        sources={k: sorted({r['source_id'] for r in v}) for k, v in pools.items()}, sources_verified_against_manifest=True,
        resources=dict(estimated_new_bytes=60_000_000, max_new_bytes=CAP, minimum_free_bytes=RESERVE,
            cache_retention='复用训练缓存；仅两个固定endpoint、标量日志、二值mask和少量图；不保存浮点分数或优化器，不下载。'),
        overwrite_historical_outputs=False,
        stop_conditions=['hash/配对区域/数值检查失败即停', 'AMP跳过更新或非有限值即停', '新增200MB或空余10GiB限制',
            '固定4epoch不挑端点；不以结果调系数/阈值规则；不评54回归来源'],
        runs=[dict(id=a, arm=a, seed=SEED, updates=2284) for a in ('control', 'paired')], run_count=2, total_updates=4568,
        comparison='same_budget_control', threshold_selection_split='selection', fixed_endpoint='epoch4 exactly, no checkpoint selection',
        prior_diagnostic=str((PRIOR / 'decision.json').relative_to(ROOT)), output_directory=str(OUT.relative_to(ROOT)),
        primary=dict(metric='R0/R1 faint_bright+faint_dark equal-case mean whole Telea MSE', unit='mse', direction='decrease',
            control_value=(.605085584852 + .711578581068)/2, minimum_effect=.03,
            effect_rationale='至少下降0.03（历史细弱均值约4.56%），约抵消旧版差距的40%；仅研究筛选线，不代表统计显著或真实照片收益。'),
        guardrails={
            'injection_precision': dict(max_regression=.005, unit='fraction', scope='each R0/R1/R2 pooled pixels', rationale='精确率最多下降0.5个百分点'),
            'injection_recall': dict(max_regression=.005, unit='fraction', scope='each R0/R1/R2 source macro', rationale='总体召回最多下降0.5个百分点'),
            'subgroup_recall': dict(max_regression=.01, unit='fraction', scope='R0/R1 each faint/short/thick family', rationale='关键子组召回最多下降1个百分点'),
            'uninjected_change_mse': dict(max_regression=.01, unit='relative_fraction', scope='each R0/R1/R2 outside-region MSE', rationale='支持外改动不能明显反弹；最多增加1%'),
            'whole_repair_mse': dict(max_regression=.01, unit='relative_fraction', scope='each R0/R1/R2 whole MSE', rationale='保留整体修复效果；最多增加1%'),
            'control_change_mse': dict(max_regression=.0001, unit='mse', scope='12 pre-injection controls', rationale='底图误改接近零时使用绝对容差0.0001'),
            'faint_dataset_mse': dict(max_regression=0., unit='mse', scope='each R0/R1 faint mean', rationale='合并改善不能掩盖其中一套细弱任务退步')},
        coverage=dict(primary_improving_sources_min=8, count=12, rule='R0/R1四个细弱病例平均后逐来源比较；严格下降才算改善'),
        coefficient=WEIGHT, candidate_loss='sum_outside relu(sigmoid(injected_logits)-sigmoid(stopgrad(base_logits)))^2 / max(visible_truth_pixels,1)',
        normalization='按可见注入面积归一避免全图平均稀释细划痕；系数1只试此值，不用开发结果校准；无注入控制图额外项为0。',
        paired_randomness='两分支同模型同训练模式/frozenBN，同旋转翻转和同随机掩码；参考无梯度且恢复主分支之后RNG；两组执行相同参考前向。',
        selection_rule='原compare_detector_zoo.select：legacy precision>=.95, fragments>=.90, normalFPR<=.002, controlArea<=.001；最大balanced recall，F1/threshold破同分；无可行点则仅诊断失败。',
        auxiliary_diagnostic='额外统一旧工作点0.77报告检出和修复，用来区分权重学习与工作点变化，不参与选阈值。',
        limits=['单训练顺序、12重复开发来源；不宣称泛化到真实素材。','R2不进训练/阈值选择，但已重复观察，不能称全新盲测。'])
    errors = check(plan); assert not errors, errors
    refs = {str(MATCHED / f): sha(MATCHED / f) for f in ('protocol.json', 'training_manifest.json')}
    refs.update({str(PRIOR / 'decision.json'): sha(PRIOR / 'decision.json'), str(ev.OUT / 'input_manifest.json'): sha(ev.OUT / 'input_manifest.json')})
    images, ignores = {}, {}
    for i, r in enumerate(list(p['train']) + list(sources.values()), 1):
        for path_key, hash_key in [('clean_path','clean_sha256'), ('ignore_path','ignore_sha256'), ('original_path','original_sha256')]:
            assert sha(r[path_key]) == r[hash_key]; refs[r[path_key]] = r[hash_key]
        im = rgb(r['clean_path']); raw = rgb(r['original_path']); l,t,rr,b = r['native_crop_box']
        assert np.array_equal(im, raw[t:b,l:rr]) and im.shape == (512,512,3) and r['resize'] is False
        images[r['source_id']], ignores[r['source_id']] = im, gray(r['ignore_path']) > 0
        if i % 150 == 0: print('SOURCE AUDIT', i, flush=True)
    support_checks = []
    for i, j in enumerate(jobs, 1):
        c = j['versions']['r1' if j['r1'] else 'r0']; assert sha(c['path']) == c['sha256']
        with np.load(c['path']) as z: x,y,ig = z['image'],z['truth'],z['ignore']
        clean = old.render.transformed(images[j['source_id']], j)
        native = old.render.transformed(ignores[j['source_id']], j)
        diff = np.abs(x.astype(np.int16)-clean.astype(np.int16)).max(2)
        assert np.array_equal(y, diff >= 3) and not (y & ig).any()
        assert np.array_equal(x[~y & ~ig], clean[~y & ~ig]) and not (native & ~y & ~ig).any()
        # Rebuild full support from the original deterministic renderer; matched R1 preserves it.
        _, traced_y, invisible, _, _ = old.render.trace_r0(images[j['source_id']], j)
        assert np.array_equal(y, traced_y) and np.array_equal(ig, invisible | (native & ~y))
        support_checks.append(dict(key=j['key'], base_digest=ev.digest(clean), outside_pixels=int((~y & ~ig).sum())))
        if i % 400 == 0: print('PAIR AUDIT', i, flush=True)
    for r in p['evaluation']['development']:
        for c in r['files'].values(): assert sha(c['path']) == c['sha256']; refs[c['path']] = c['sha256']
    OUT.mkdir(parents=True)
    write('plan.json', plan); write('reference_manifest.json', refs); write('pair_audit.json', support_checks)
    script_paths = [__file__, ev.__file__, old.__file__, old.render.__file__, old.base.__file__, old.base.previous.__file__,
        old.base.parent.__file__, models.__file__, models.lines.__file__]
    scripts = {**p['scripts'], **{str(Path(f)): sha(f) for f in script_paths}}
    protocol = dict(created_utc=ev.now(), plan_sha256=sha(OUT/'plan.json'), reference_manifest_sha256=sha(OUT/'reference_manifest.json'),
        pair_audit_sha256=sha(OUT/'pair_audit.json'), scripts=scripts, initialization=p['initialization'],
        training_conditions=p['training_conditions'], runs=plan['runs'], sources=sources,
        training_manifest=str(MATCHED/'training_manifest.json'), evaluation=p['evaluation']['development'],
        cross_cases=str(ev.OUT/'input_manifest.json'), coefficient=WEIGHT)
    write('protocol.json', protocol); (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'), encoding='ascii')
    write('preflight.json', dict(status='passed', errors=errors, source_count=583, pairs_verified=len(jobs), fresh_output_checked=True,
        free_bytes=shutil.disk_usage(ROOT).free, plans_frozen_before_training=True))
    write('iteration_before_experiment.json', read(ROOT/'docs/scratch_detector_iteration.json'))
    print('PREPARED: 2 x 2284 updates, lambda=1, cap200MB', flush=True)


def frozen():
    p = read(OUT/'protocol.json'); assert sha(OUT/'protocol.json') == (OUT/'protocol.sha256').read_text().strip()
    for name in ('plan','reference_manifest','pair_audit'): assert sha(OUT/(name+'.json')) == p[name+'_sha256']
    for f,h in p['scripts'].items(): assert sha(f) == h, f
    assert sha(p['initialization']['path']) == p['initialization']['sha256']
    return p


def numerical_check():
    import torch
    old.configure(); p = frozen()
    # Gradient isolation and one-sidedness on explicit logits.
    a = torch.tensor([2.,-2.,1.,2.], requires_grad=True)
    b = torch.tensor([0.,0.,0.,0.], requires_grad=True)
    y = torch.tensor([False,False,True,False]); ig = torch.tensor([False,False,False,True])
    loss = loss_value(a,b,y,ig); loss.backward()
    assert a.grad[0] > 0 and torch.equal(a.grad[1:],torch.zeros(3)) and b.grad is None
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    m = models.training_mode(old.base.previous.load_model(p['initialization']['path']))
    j = next(j for j in read(p['training_manifest']) if not j['control'])
    clean = old.render.transformed(rgb(next(r for r in read(MATCHED/'protocol.json')['train'] if r['source_id']==j['source_id'])['clean_path']),j)
    before = old.base.parent.base.frozen_digest(m)
    a,b = paired_forward(m,clean,clean)
    diff = float((a-b).abs().max()); assert diff == 0 and not b.requires_grad
    assert old.base.parent.base.frozen_digest(m)==before
    write('numerical_check.json', dict(status='passed', identical_input_max_logit_difference=diff,
        teacher_detached=True, gradient_zero_inside_truth_or_ignore=True, gradient_zero_when_injected_below_reference=True,
        frozen_bn_unchanged=True, stochastic_masks_shared=True))
    del m,a,b; gc.collect(); torch.cuda.empty_cache()


def train(run):
    import torch
    import psutil
    old.configure(); p = frozen(); folder = OUT/run['id']
    if (folder/'runtime.json').exists():
        assert sha(folder/'endpoint.pt') == read(folder/'runtime.json')['checkpoint_sha256']; return
    assert not folder.exists(), 'Incomplete arm requires audit; do not silently resume'
    assert read(OUT/'numerical_check.json')['status']=='passed'
    for f,h in read(OUT/'reference_manifest.json').items(): assert sha(f)==h, f
    jobs = read(p['training_manifest']); parent = read(MATCHED/'protocol.json')
    images = {r['source_id']:rgb(r['clean_path']) for r in parent['train']}
    torch.manual_seed(run['seed']); torch.cuda.manual_seed_all(run['seed'])
    model = models.training_mode(old.base.previous.load_model(p['initialization']['path']))
    bn = old.base.parent.base.frozen_digest(model)
    encoder_before = next(v for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad).detach().cpu().clone()
    opt = models.optimizer(model); scaler = torch.amp.GradScaler('cuda',init_scale=256.)
    logs=[]; tick=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,5):
        models.training_mode(model)
        factor=.1+.9*(1+math.cos(math.pi*(epoch-1)/3))/2
        for group,lr in zip(opt.param_groups,(5e-6,5e-5)): group['lr']=lr*factor
        ordered=old.ordered_jobs(jobs,epoch,run['seed'])
        assert [j['key'] for j in ordered] == [k for k in parent['job_orders'][str(run['seed'])] if k.startswith(f'e{epoch}_')]
        for index,j in enumerate(ordered,1):
            version='r1' if j['r1'] else 'r0'; cache=j['versions'][version]
            assert sha(cache['path'])==cache['sha256']
            with np.load(cache['path']) as z: x,y,ig=z['image'],z['truth'],z['ignore']
            clean=old.render.transformed(images[j['source_id']],j)
            truth=torch.from_numpy(y)[None,None].cuda(); ignore=torch.from_numpy(ig)[None,None].cuda()
            opt.zero_grad(set_to_none=True)
            if j['control']:
                with torch.autocast('cuda',dtype=torch.float16): logits=model(models.tensor(x,'cuda'))
                extra=logits.float().sum()*0
            else:
                logits,reference=paired_forward(model,x,clean)
                extra=loss_value(logits,reference,truth,ignore)
            original=old.base.parent.loss_value(logits,truth.float(),(~ignore).float(),j['control'])
            loss=original+(WEIGHT if run['arm']=='paired' else 0.)*extra
            assert torch.isfinite(loss)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            scale=scaler.get_scale(); scaler.step(opt); scaler.update(); assert scaler.get_scale()>=scale,'Skipped AMP update'
            logs.append(dict(key=j['key'],version=version,cache_sha256=cache['sha256'],loss=float(loss.detach()),
                supervised=float(original.detach()),auxiliary=float(extra.detach()),grad_norm=float(norm)))
            if index==1 or index%150==0:
                disk_check(30_000_000)
                print(run['id'],epoch,index,'loss',round(logs[-1]['loss'],5),'aux',round(logs[-1]['auxiliary'],6),flush=True)
            assert torch.cuda.max_memory_reserved()<6.5*2**30 and psutil.virtual_memory().available>2*2**30
    assert len(logs)==2284 and old.base.parent.base.frozen_digest(model)==bn
    assert not torch.equal(encoder_before,next(v for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad).detach().cpu())
    folder.mkdir(); disk_check(20_000_000)
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},arm='segformer_b0',epoch=4,run=run,
        protocol_sha256=sha(OUT/'protocol.json')),folder/'endpoint.pt')
    write(run['id']+'/training_log.json',logs)
    write(run['id']+'/runtime.json',dict(run=run,updates=len(logs),epochs=4,seconds=time.perf_counter()-tick,
        parameters=sum(v.numel() for v in model.parameters()),peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        checkpoint_sha256=sha(folder/'endpoint.pt'),encoder_updated=True,frozen_BN_unchanged=True,skipped_updates=0,completed_utc=ev.now()))
    print('TRAIN COMPLETE',run['id'],flush=True)
    del model,opt,scaler,images; gc.collect(); torch.cuda.empty_cache()


def select():
    import torch
    old.configure(); p=frozen(); choices={}
    for run in p['runs']:
        arm=run['id']; folder=OUT/arm
        assert sha(folder/'endpoint.pt')==read(folder/'runtime.json')['checkpoint_sha256']
        model=old.base.previous.load_model(folder/'endpoint.pt').eval().requires_grad_(False)
        records=old.base.parent.evaluate(model,p['evaluation'],score_dir=None)
        choice=old.base.parent.select(records)
        write(arm+'/development_records.json',records); write(arm+'/selection.json',choice)
        choices[arm]=dict(threshold=choice['threshold'],eligible=choice['eligible'],checkpoint_sha256=sha(folder/'endpoint.pt'))
        print('SELECT',arm,choice['threshold'],'eligible',choice['eligible'],flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
    write('frozen_selections.json',choices)
    # Ensure the extra reference computation did not change the old control recipe.
    new=torch.load(OUT/'control/endpoint.pt',map_location='cpu',weights_only=True)['state_dict']
    oldstate=torch.load(MATCHED/'matched_s1/endpoint.pt',map_location='cpu',weights_only=True)['state_dict']
    equal=all(torch.equal(new[k],oldstate[k]) for k in new)
    differences=max(float((new[k]-oldstate[k]).abs().max()) for k in new)
    write('historical_control_replay.json',dict(exact_state_match=equal,max_absolute_state_difference=differences,
        historical_threshold=read(MATCHED/'matched_s1/selection.json')['threshold'],new_threshold=choices['control']['threshold'],
        note='Fresh matched arm remains primary even if numerical replay differs; no outcome-dependent reruns.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['prepare','train','select','all']); args=parser.parse_args()
    if args.stage in ('prepare','all'): prepare()
    if args.stage in ('train','all'):
        if not (OUT/'numerical_check.json').exists(): numerical_check()
        for run in frozen()['runs']: train(run)
    if args.stage in ('select','all'): select()
