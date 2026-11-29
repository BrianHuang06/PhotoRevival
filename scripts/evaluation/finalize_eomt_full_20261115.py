"""Independent audit and report for the bounded full-parameter EoMT run."""
from pathlib import Path
import json,hashlib,argparse,re
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'artifacts/evaluations';OUT=BASE/'eomt_full_finetune_20261115';PARTIAL=BASE/'eomt_finetune_20261115'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def mask(p):return np.asarray(Image.open(p).convert('L'))>0
def counts(m,v,n):return dict(tp=int((m&v).sum()),positive=int(v.sum()),fp=int((m&n).sum()),normal=int(n.sum()),selected=int(m.sum()),ignored_selected=int((m&~(v|n)).sum()))
def aggregate(rr):
    d={k:sum(r[k] for r in rr) for k in rr[0]};d.update(recall=d['tp']/max(1,d['positive']),normal_fpr=d['fp']/max(1,d['normal']),trusted_precision=d['tp']/max(1,d['tp']+d['fp']));return d
def clusters(rows,a,b):
    sources=sorted({r['source'] for r in rows});v=[]
    for source in sources:
        rr=[r for r in rows if r['source']==source]
        v.append([sum(r[a]['tp'] for r in rr),sum(r[b]['tp'] for r in rr),sum(r[a]['positive'] for r in rr),sum(r[a]['fp'] for r in rr),sum(r[b]['fp'] for r in rr),sum(r[a]['normal'] for r in rr)])
    v=np.asarray(v,dtype='float64');ix=np.random.default_rng(2026111501).integers(0,len(sources),(10000,len(sources)));x=v[ix].sum(1)
    return dict(sources=len(sources),resamples=10000,recall_difference_pp_95=np.quantile(100*(x[:,0]-x[:,1])/x[:,2],[.025,.975]).tolist(),normal_fpr_difference_pp_95=np.quantile(100*(x[:,3]-x[:,4])/x[:,5],[.025,.975]).tolist())
def audit():
    p=read(OUT/'protocol.json');tr=read(OUT/'training_complete.json');parent=read(p['eval_parent_protocol']);rows=read(OUT/'records.json');byid={r['id']:r for r in rows};s=read(OUT/'summary.json');cal=read(OUT/'calibration.json');partialcal=read(PARTIAL/'calibration.json');lineage=read(OUT/'comparison_lineage.json')
    assert len(rows)==264 and len(byid)==264 and tr['updates']==2500
    assert sha(tr['endpoint'])==tr['endpoint_sha256']
    assert sha(ROOT/'scripts/training/finetune_eomt_full_20261115.py')==p['train_script_sha256']
    assert sha(ROOT/'scripts/training/finetune_eomt_20261115.py')==p['shared_train_script_sha256']
    assert sha(ROOT/'scripts/evaluation/evaluate_eomt_full_20261115.py')==p['evaluation_entry_sha256']
    assert sha(ROOT/'scripts/evaluation/evaluate_eomt_finetune_20261115.py')==p['eval_script_sha256']
    assert sha(p['parent_training_protocol'])==p['parent_training_protocol_sha256'] and sha(p['eval_parent_protocol'])==p['eval_parent_protocol_sha256']
    assert sha(p['schedule_path'])==p['schedule_sha256'] and sha(PARTIAL/'records.json')==p['partial_records_sha256']
    logs=read(OUT/'training_logs.json');assert len(logs)==2500 and [r['step'] for r in logs]==list(range(1,2501))
    assert all(np.isfinite(r['loss']) and np.isfinite(r['gradient']) for r in logs)
    for path,h in parent['assets'].items():assert sha(path)==h
    cp=cn=0;tiles=0
    for c in parent['cases']:
        d=OUT/'evaluation'/c['id'];old=PARTIAL/'evaluation'/c['id'];record=read(d/'record.json');prior=read(old/'record.json')
        assert record['protocol_sha256']==sha(OUT/'protocol.json') and record['input_sha256']==prior['input_sha256']==sha(c['input'])
        assert record['classes_sha256']==sha(d/'classes.png') and record['score_sha256']==sha(d/'score.npz') and record['argmax_sha256']==sha(d/'argmax.png')
        assert prior['classes_sha256']==sha(old/'classes.png') and prior['score_sha256']==sha(old/'score.npz')
        with np.load(d/'score.npz') as z:score=z['score']
        with np.load(old/'score.npz') as z:oldscore=z['score']
        cl=np.asarray(Image.open(d/'classes.png'));oldcl=np.asarray(Image.open(old/'classes.png'));assert score.shape==cl.shape==oldscore.shape
        rules=dict(argmax=np.isin(cl,p['primary_class_ids']),fixed05=score>=.5,calibrated=score>=cal['threshold'])
        oldrules=dict(argmax=np.isin(oldcl,p['primary_class_ids']),fixed05=oldscore>=.5,calibrated=oldscore>=partialcal['threshold'])
        for arm in rules:
            assert np.array_equal(mask(d/(arm+'.png')),rules[arm]) and np.array_equal(mask(old/(arm+'.png')),oldrules[arm])
        for item in lineage[c['id']].values():assert sha(item['path'])==item['sha256']
        if c['group']!='real':
            v=mask(c['mask']);n=mask(c['normal']) if c['group']=='line' else ~mask(c['alpha_support'])&mask(c['trusted_reference'])
            for arm in rules:
                assert counts(rules[arm],v,n)==byid[c['id']][arm]
                assert counts(oldrules[arm],v,n)==byid[c['id']]['partial_'+arm]
            if c['group']=='materials':
                current=mask(BASE/'all250_detector_repair_cfg1_20261114'/c['id']/'new_mask.png');assert counts(current,v,n)==byid[c['id']]['current']
                if c['source'] in p['calibration_sources']:cp+=int(rules['calibrated'][n].sum());cn+=int(n.sum())
        tiles+=record['tiles']
    assert cp/cn<=cal['normal_budget']+1e-12 and cal['normal_budget']==partialcal['normal_budget'] and cal['sources']==partialcal['sources']==p['calibration_sources']
    mat=[r for r in rows if r['group']=='materials'];group_rows=dict(all=mat,light=[r for r in mat if r['tone']=='light'],dark=[r for r in mat if r['tone']=='dark'],assessment=[r for r in mat if r['split']=='assessment'],assessment_light=[r for r in mat if r['split']=='assessment' and r['tone']=='light'],assessment_dark=[r for r in mat if r['split']=='assessment' and r['tone']=='dark'],line=[r for r in rows if r['group']=='line'])
    for name,rr in group_rows.items():
        for arm in ('argmax','fixed05','calibrated','partial_argmax','partial_fixed05','partial_calibrated'):
            assert aggregate([r[arm] for r in rr])==s[name][arm]
        if name!='line':assert aggregate([r['current'] for r in rr])==s[name]['current']
    assert s['line']['current']==read(BASE/'detector_mixed_windows_20261114/line_regression.json')['new_calibrated']
    import torch
    from safetensors import safe_open
    state=torch.load(tr['endpoint'],map_location='cpu',weights_only=True);assert state['protocol_sha256']==sha(OUT/'protocol.json') and state['updates']==2500
    changed=0
    with safe_open(str(Path(p['source']['path'])/'model.safetensors'),framework='pt',device='cpu') as original:
        for name,value in state['state_dict'].items():
            assert value.dtype==torch.float32 and torch.isfinite(value).all()
            assert value.shape==original.get_tensor(name).shape
            changed+=int(not torch.equal(value,original.get_tensor(name)))
    assert changed==len(state['state_dict'])==433 and sum(v.numel() for v in state['state_dict'].values())==314811410
    del state
    comparisons={};paired={}
    for arm in ('argmax','calibrated'):
        for comparator in ('current','partial_'+arm):
            key=arm+'_vs_'+comparator
            comparisons[key]={name:clusters(group_rows[name],arm,comparator) for name in ('all','assessment')}
            paired[key]=dict(more_damage_hits=sum(r[arm]['tp']>r[comparator]['tp'] for r in mat),more_normal_false_pixels=sum(r[arm]['fp']>r[comparator]['fp'] for r in mat),joint_no_worse=sum(r[arm]['tp']>=r[comparator]['tp'] and r[arm]['fp']<=r[comparator]['fp'] for r in mat))
    write(OUT/'source_uncertainty.json',comparisons);write(OUT/'paired_counts.json',paired)
    result=dict(passed=True,outputs=264,tiles=tiles,labeled_cases=256,full_and_partial_rules_recomputed=6,material_current_counts_recomputed=250,all433_endpoint_tensors_changed=True,all314811410_endpoint_parameters_fp32_finite=True,training_updates=2500,calibration_only10sources=True,production_changed=False,repair_inference=False)
    write(OUT/'independent_audit.json',result);print(json.dumps(result),flush=True)
def report():
    audit_result=read(OUT/'independent_audit.json');assert audit_result['passed']
    review=read(OUT/'visual_review.json');assert set(review['notes'])==set(read(OUT/'visual_selection.json'))
    s=read(OUT/'summary.json');p=read(OUT/'protocol.json');tr=read(OUT/'training_complete.json');cal=read(OUT/'calibration.json');partialcal=read(PARTIAL/'calibration.json');paired=read(OUT/'paired_counts.json');ci=read(OUT/'source_uncertainty.json')
    text=['# EoMT全量微调2500步对照（2026-11-15）','','## 结论','',review['conclusion'],'','## 配方与比较边界','','从相同作者权重重新开始，完成2500次更新。全部314,811,410参数、433参数张量更新；上一轮只更新62,073,874参数。567训练来源与29开发照片来源分离，250破损素材可重用，仍为已知素材/新照片开发结果，不是250张独立照片或真实破损盲测。','','严格沿用上一轮2500条顺序、裁块及张量：1000素材（亮暗各500）、1000历史细线回放、500可信正常图块；相同种子2026111501、512输入、batch1、BF16计算、FP32主参数/AdamW状态/损失。相同9类合并正负平衡BCE及仅可信未改区域0.1语义KL；相同固定教师与eval模式注意力行为。学习率按原分组：layers.*为3e-6，其余为3e-5，新增解冻嵌入归入后一组；50步预热、权重衰减0.01、梯度裁剪1。','','显存实现采用全24层非重入梯度检查点及AdamW foreach=False，未降低分辨率或改变标签，但不声称与另一计算内核逐位相同。此前3步可行性检查不计入本轮；正式训练重新加载作者权重、教师、优化器和种子。仅最终2500步端点，没有中途选择或延长。', '',f"训练耗时{tr['seconds']:.1f}秒，峰值实际分配显存{tr['peak_allocated_gib']:.3f}GiB，预留{tr['peak_reserved_gib']:.3f}GiB；全部433张量独立比对原作者权重均发生变化。",'','## 同条件评测','','264次新检测：全部250素材＋6固定细线＋8真实全图。沿用原生512、步长384、Hann重叠融合和FP32历史推理精度。此前部分微调及当前混合窗口SegFormer复用冻结输出并核验输入、掩膜和统计。SDXL修复未运行。','','主比较为相同17类argmax后9类破损并集；补充报告9类归一化总分固定0.5及按相同10来源正常误选预算独立校准。两版各自阈值不同，但选阈值方法和预算一致；19来源167例不参与选阈值。', '',f"部分版阈值{partialcal['threshold']:.9f}，全量版{cal['threshold']:.9f}；共同10来源正常误选预算{100*cal['normal_budget']:.4f}%。",'']
    labels={'all':'全部250','light':'亮色125','dark':'暗色125','assessment':'19来源167例','assessment_light':'19来源亮色83','assessment_dark':'19来源暗色84','line':'细划痕6例'}
    arms=('current','partial_argmax','argmax','partial_calibrated','calibrated')
    for key,title,dec in [('recall','破损像素召回率（%）',2),('normal_fpr','可信正常像素误选率（%）',4)]:
        text+=['## '+title,'','| 范围 | 当前SegFormer | 最后4层固定 | 全量固定 | 最后4层校准 | 全量校准 |','|---|---:|---:|---:|---:|---:|']
        for group,g in s.items():text.append('| '+labels[group]+' | '+' | '.join(f'{100*g[a][key]:.{dec}f}' for a in arms)+' |')
        text.append('')
    text+=['## 固定0.5补充结果','','| 范围 | 最后4层召回% | 全量召回% | 最后4层正常误选% | 全量正常误选% |','|---|---:|---:|---:|---:|']
    for group,g in s.items():text.append(f"| {labels[group]} | {100*g['partial_fixed05']['recall']:.2f} | {100*g['fixed05']['recall']:.2f} | {100*g['partial_fixed05']['normal_fpr']:.4f} | {100*g['fixed05']['normal_fpr']:.4f} |")
    text+=['','上述指标按像素汇总，召回是明显已知注入区域的覆盖，误选以可信未注入区域为分母；淡纹理及不可信位置忽略。不是语义修复成功率。真实8图没有人工真值，只作目视检查。6细线是固定诊断控制，非总体准确率。','','## 逐例和来源不确定性','']
    for key,d in paired.items():text.append(f"- {key}：{d['more_damage_hits']}/250例命中增加，{d['more_normal_false_pixels']}/250例正常误选增加，{d['joint_no_worse']}/250例两项均不变差。")
    for key,groups in ci.items():
        for group,d in groups.items():
            a,b=d['recall_difference_pp_95'];c,e=d['normal_fpr_difference_pp_95'];text.append(f'- {key}/{group}：召回差95%区间[{a:.3f}, {b:.3f}]个百分点；正常误选率差[{c:.4f}, {e:.4f}]个百分点。')
    text+=['','按照片来源聚类重采样10000次，描述重复开发数据不确定性，不消除开发选择偏差。','','## 目视检查','',f"查看预定{len(review['notes'])}张对照：8真实、6固定素材、6细线，加上各亮暗相对当前/部分版收益和误选极端样例，去重。缩略全图检查不是逐像素人工盲审。",'']
    for cid,note in review['notes'].items():text.append(f'- {cid}：{note}')
    text+=['','## 交付','','264份新输出哈希和类别/分数转掩膜核验；256有标签例对全量/部分版各三种规则独立重算；250例当前掩膜统计复算。2500训练日志、完整FP32端点和全部433张量变化验证通过。生产默认未改变，未接入修复、未自动扩展训练。','','[全部对照图](../artifacts/evaluations/eomt_full_finetune_20261115/index.html) · [分组统计](../artifacts/evaluations/eomt_full_finetune_20261115/summary.json) · [逐例统计](../artifacts/evaluations/eomt_full_finetune_20261115/records.json)','']
    path=ROOT/'docs/eomt_full_finetune_20261115.md';path.write_text('\n'.join(text),encoding='utf-8')
    for link in re.findall(r'src="([^"]+)"',(OUT/'index.html').read_text(encoding='utf-8')):assert (OUT/link).exists()
    completion=dict(status='completed_research_only',updates=2500,outputs=264,reviewed=len(review['notes']),report_sha256=sha(path),endpoint_sha256=tr['endpoint_sha256'],production_changed=False,repair_inference=False)
    write(OUT/'completion.json',completion)
    main=read(ROOT/'docs/research_mainline.json');main['eomt_full_finetune']=dict(completion,report='docs/eomt_full_finetune_20261115.md',assessment=s['assessment'],line=s['line']);write(ROOT/'docs/research_mainline.json',main)
    entry='- EoMT full2500 completed (2026-11-15): `docs/eomt_full_finetune_20261115.md`;all314.81M/433 tensors updated from same author init, exact partial2500 schedule/recipe with checkpointing and foreach=False, final D checkpoint.264 fresh detections and partial/current comparators independently verified;'+str(len(review['notes']))+'boards reviewed. See report for fixed/calibrated light/dark/6line/normal results and visual decision. Same10source budget,19source assessment. No repair inference, promotion or automatic extension.\n\n'
    agents=ROOT/'AGENTS.md';txt=agents.read_text(encoding='utf-8')
    if entry not in txt:agents.write_text(txt.replace('# Project training conventions\n\n','# Project training conventions\n\n'+entry,1),encoding='utf-8')
    print(json.dumps(completion),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['audit','report']);args=parser.parse_args()
    audit() if args.stage=='audit' else report()
