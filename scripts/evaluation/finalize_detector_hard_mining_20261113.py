"""Recompute comparisons and record retention acceptance without promotion."""
import re
from pathlib import Path
from collections import Counter
import numpy as np
from photo_revival.training.supervision_lora_trainer import read,write,sha
from scripts.training.train_detector_hard_mining_20261113 import OUT,ROOT,CASES,arr,counts,total

def main():
    prior=ROOT/'artifacts/evaluations/material_detector_retention_20261113'
    p=read(OUT/'protocol.json');s=read(OUT/'summary.json');r=read(OUT/'line_regression.json');previous=read(prior/'summary.json');previous_line=read(prior/'line_regression.json')
    assert read(OUT/'verification.json')['passed']
    assert sha(ROOT/'scripts/training/train_detector_hard_mining_20261113.py')==p['script_sha256']
    assert sha(p['prior_candidate_config'])==p['prior_candidate_config_sha256']
    for cfg in [read(p['baseline_config']),read(p['prior_candidate_config']),read(OUT/'detector.json')]:assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
    assert sha(ROOT/'scripts/data/prepare_detector_hard_examples_20261113.py')==p['preparation_script_sha256']
    assert sha(OUT/'mining_plan.json')==p['mining_plan_sha256']
    schedule=read(OUT/'schedule.json');assert sha(OUT/'schedule.json')==p['schedule_sha256']
    assert Counter(x['row']['tone'] for x in schedule if x['kind']=='material')==dict(light=500,dark=500)
    assert read(OUT/'preparation_verification.json')['replay_byte_identical']
    logs=read(OUT/'training.json')['logs'];assert len(logs)==2500
    assert Counter(x['kind'] for x in logs)==dict(material=1000,replay=1000,clean=500)
    assert p['calibration_sources']==read(prior/'protocol.json')['calibration_sources']
    records=read(OUT/'records.json');assert len(records)==750
    for split in ['all','calibration','assessment']:
        for arm in ['old','new_fixed','new_calibrated']:
            assert s['metrics'][split][arm]==total([a for a in records if a['arm']==arm and (split=='all' or a['split']==split)])
        assert s['metrics'][split]['old']==previous['metrics'][split]['old']
    rows=[a for a in read(CASES) if a['group']=='materials']
    for a in rows[::25]:
        with np.load(OUT/a['id']/'score.npz') as z:score=z['score']
        trust=arr(a['trusted_reference'],'L')>0;normal=(arr(a['alpha_support'],'L')==0)&trust;vis=arr(a['mask'],'L')>0
        mask=arr(OUT/a['id']/'new_calibrated.png','L')>0
        assert np.array_equal(mask,score>=s['calibrated_threshold'])
        c=counts(score,vis,normal,trust,s['calibrated_threshold']);saved=next(q for q in records if q['id']==a['id'] and q['arm']=='new_calibrated')
        assert all(c[k]==saved[k] for k in c)
    a=s['metrics']['assessment'];pr=previous['metrics']['assessment']['new_calibrated'];new=a['new_calibrated']
    accept=dict(material_beats_original=new['recall']>a['old']['recall'],material_beats_prior=new['recall']>pr['recall'],normal_fpr_within_old_110pct=new['normal_fpr']<=a['old']['normal_fpr']*1.1,line_recall_within_2pp=r['new_calibrated']['recall']>=r['old']['recall']-.02)
    write(OUT/'acceptance.json',dict(checks=accept,numeric_pass=all(accept.values()),visual_acceptance='see visual_review.json; numerical results alone insufficient',production_changed=False))
    config=read(OUT/'detector.json');config['threshold']=s['calibrated_threshold'];write(OUT/'detector_calibrated.json',config)
    text=['# 检测器取样与难例改进对照（2026-11-13）','','本轮训练和原始hard010、上一轮细线保留候选进行比较。保持同一SegFormer架构，原始hard010初始化、学习率、随机种子、监督损失、教师蒸馏、2500次更新预算和样本类型顺序均与上一轮一致。主要变量为素材取样和可信正常难例。只评估最终端点，没有追加训练或替换生产模型。','','## 实际取样修正','','核对上一轮清单发现：1000次素材更新均为light版本，500条素材对重复两遍。每份素材虽都出现，但暗色版本未进入该轮检测器训练。本轮改为1000条不同素材对：完整图light/dark及原生细节light/dark，每份素材四类各一次；亮暗各500次。第一遍每素材完整图明暗各一次，第二遍每素材细节图明暗各一次。阶段与视图类型相联，不能宣称已单独隔离所有取样因素。','','每张1024训练图在固定九个重叠512窗口上选择，分为细、稀疏、一般漏检、密集四类，每类250次；筛选依据上一轮冻结候选在训练图上的低分明显破损，先按类别过滤，再按平均难度及遗漏量选窗。thin仅为局部宽度代理，包含小点，不等于人工完整划痕分类。没有穷尽每份素材全部划痕。','','500次干净监督从500个已有可信训练来源中取最困难的窗口，按可信区域内最高1024个分数的均值排序。参考允许微小原有旧痕，不确定区域忽略。没有把检测器预测直接当成真实破损标签，也没有声称500个窗口全部经过新人工逐像素复核。1000次细线回放的缓存张量、位置与训练顺序保持不变，没有新增绘制细线。','','训练使用CUDA BF16前向、FP32主参数/优化器/损失；非零更新及有限梯度检查通过。难例筛选不使用校准、评估或实拍图片；同源隔离沿用既有数据集分组。当前仍为已知素材、反复使用的开发照片，不是未知素材盲测。','','## 同条件检测结果','','阈值仍在固定10来源校准，使正常误选预算匹配原始旧模型；19来源只用于本轮阈值之外的评估。校准候选阈值为'+f"{s['calibrated_threshold']:.8f}"+'。严格精确率以明显破损为目标，注入淡纹算非目标，但不等同于正常内容。','']
    for split,label in [('assessment','19来源评估'),('all','全部250例，含阈值校准集')]:
        text+=['### '+label,'','| 模型/工作点 | 明显破损覆盖率 | 严格精确率 | 正常区域误选率 |','|---|---:|---:|---:|']
        for name,m in [('原始hard010 / 0.1',s['metrics'][split]['old']),('上一轮保留候选 / 校准',previous['metrics'][split]['new_calibrated']),('本轮取样难例候选 / 校准',s['metrics'][split]['new_calibrated']),('上一轮 / 同阈值0.1',previous['metrics'][split]['new_fixed']),('本轮 / 同阈值0.1',s['metrics'][split]['new_fixed'])]:
            text.append(f"| {name} | {m['recall']:.2%} | {m['precision']:.2%} | {m['normal_fpr']:.3%} |")
        text.append('')
    by_tone={};previous_records=read(prior/'records.json')
    text+=['## 明暗素材分组（19来源评估）','','两组不是相同照片/素材的严格明暗配对，仅作描述性分组。','','| 组别 | 模型 | 覆盖率 | 正常误选率 |','|---|---|---:|---:|']
    for tone in ['light','dark']:
        ids={q['id'] for q in rows if q['tone']==tone};by_tone[tone]={}
        for name,source,arm in [('original',records,'old'),('prior',previous_records,'new_calibrated'),('current',records,'new_calibrated')]:
            m=total([q for q in source if q['split']=='assessment' and q['arm']==arm and q['id'] in ids]);by_tone[tone][name]=m
            text.append(f"| {tone} | {name} | {m['recall']:.2%} | {m['normal_fpr']:.3%} |")
    write(OUT/'by_tone.json',by_tone);text.append('')
    text+=['## 六例细线回归','','固定历史诊断子集，不能当作总体准确率。','', '| 模型/工作点 | 细线覆盖率 | 正常区域误选率 |','|---|---:|---:|']
    for name,m in [('原始旧模型',r['old']),('上一轮 / 校准',previous_line['new_calibrated']),('本轮 / 校准',r['new_calibrated']),('上一轮 / 0.1',previous_line['new_fixed']),('本轮 / 0.1',r['new_fixed'])]:text.append(f"| {name} | {m['recall']:.2%} | {m['normal_fpr']:.3%} |")
    text+=['','## 预定验收','','| 条件 | 结果 |','|---|---|']
    for k,label in [('material_beats_original','素材覆盖超过原始旧模型'),('material_beats_prior','素材覆盖超过上一轮保留候选'),('normal_fpr_within_old_110pct','正常误选不超过原始旧模型的110%'),('line_recall_within_2pp','细线覆盖比原始旧模型下降不超过2个百分点')]:text.append(f"| {label} | {'通过' if accept[k] else '未通过'} |")
    text+=['','本轮改动包含明暗平衡、视图覆盖、窗口难例和正常来源多样性，结果不能归因于单一因素。实拍没有金标准，仅作新旧自动选区视觉对照；没有运行修复推理。视觉结论见报告末尾。','','[新旧选区对照](../artifacts/evaluations/detector_hard_mining_20261113/index.html) · [完整数值](../artifacts/evaluations/detector_hard_mining_20261113/summary.json) · [训练取样核对](../artifacts/evaluations/detector_hard_mining_20261113/preparation_verification.json)','']
    report=ROOT/'docs/detector_hard_mining_20261113.md';report.write_text('\n'.join(text),encoding='utf-8')
    write(OUT/'numeric_verification.json',dict(passed=True,reaggregated_records=750,independent_mask_checks=10,baseline_and_prior_hashes_unchanged=True,training_kind_counts=dict(Counter(x['kind'] for x in logs)),report_sha256=sha(report)))
    print({'checks':accept,'assessment':a,'lines':r})
if __name__=='__main__':main()
