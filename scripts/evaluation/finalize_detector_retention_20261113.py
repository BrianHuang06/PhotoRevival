"""Recompute comparisons and record retention acceptance without promotion."""
import re
from pathlib import Path
from collections import Counter
import numpy as np
from photo_revival.training.supervision_lora_trainer import read,write,sha
from scripts.training.train_detector_retention_20261113 import OUT,ROOT,CASES,arr,counts,total

def main():
    prior=ROOT/'artifacts/evaluations/material_detector_20261113_v2'
    p=read(OUT/'protocol.json');s=read(OUT/'summary.json');r=read(OUT/'line_regression.json');previous=read(prior/'summary.json');previous_line=read(prior/'line_regression.json')
    assert read(OUT/'verification.json')['passed']
    assert sha(ROOT/'scripts/training/train_detector_retention_20261113.py')==p['script_sha256']
    assert sha(p['prior_candidate_config'])==p['prior_candidate_config_sha256']
    for cfg in [read(p['baseline_config']),read(p['prior_candidate_config']),read(OUT/'detector.json')]:assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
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
    text=['# 检测器细划痕保留与素材改进（2026-11-13）','','本轮按用户要求训练同一SegFormer检测器，同时检查原有细划痕能力和素材效果。原始hard010、上一轮素材候选均保留；没有改动SDXL＋LoRA、生产配置或默认检测器。','','训练从原始hard010重新开始，固定两遍2500更新：1000次原始素材监督、1000次历史细线层回放、500次可信近干净负样本。素材来自250份用户原始文件，每遍每素材完整视图及细节视图各一个512原生裁块，背景在1024工作尺度下取窗。没有把1024整图缩为512。并非遍历全部素材划痕。','','历史回放复用32组已保存的细线alpha/paint层；原来的背景文件不存在，因此放在本次训练参考照片上重建。没有新画随机细线，也不是字节相同的旧训练图。旧模型冻结，仅在回放上提供截断到[-12,12]的logit蒸馏约束，权重0.1，正负分别平均；同时有明确正负监督，避免单纯复制旧模型错误。六个既有诊断细线样例从未参与训练。','','新旧比较沿用10个照片来源校准阈值、19个来源评估的划分。训练照片来源与评估隔离；这些仍是已反复使用的开发数据和已知素材，不能称为盲测或未知素材泛化。阈值由校准来源的正常区域误选预算决定，不能根据19来源成绩重新挑选。新阈值为'+f"{s['calibrated_threshold']:.8f}"+'。所有校准阈值均为各自模型的研究配置，不能直接比较其数值大小来判断模型好坏。','','## 素材检测比较','','覆盖率=命中的明显损伤像素/全部明显损伤；正常误选率=选中的可信未注入像素/全部可信未注入像素。严格精确率把注入淡纹视为非目标，但淡纹不能全部称为正常误检。参考允许轻微旧痕，故不是实拍人工金标准。','']
    for split,label in [('assessment','19来源评估'),('all','全250例（包含校准集）')]:
        text+=['### '+label,'','| 模型/工作点 | 明显损伤覆盖 | 严格精确率 | 正常区域误选 |','|---|---:|---:|---:|']
        ms=s['metrics'][split]
        for name,m in [('原始hard010 / 0.1',ms['old']),('上一轮素材候选 / 校准',previous['metrics'][split]['new_calibrated']),('本轮保留候选 / 校准',ms['new_calibrated']),('本轮保留候选 / 同阈值0.1',ms['new_fixed'])]:text.append(f"| {name} | {m['recall']:.2%} | {m['precision']:.2%} | {m['normal_fpr']:.3%} |")
        text.append('')
    text+=['## 六例旧细线回归','','这是同背景固定诊断子集，覆盖率不是总体准确率。校准阈值带来的变化与训练本身应分开看。','','| 模型/工作点 | 细线覆盖 | 严格精确率 | 正常区域误选 |','|---|---:|---:|---:|']
    for name,m in [('原始hard010 / 0.1',r['old']),('上一轮 / 0.1',previous_line['new_fixed']),('上一轮 / 校准',previous_line['new_calibrated']),('本轮 / 0.1',r['new_fixed']),('本轮 / 校准',r['new_calibrated'])]:text.append(f"| {name} | {m['recall']:.2%} | {m['precision']:.2%} | {m['normal_fpr']:.3%} |")
    text+=['','## 预先定义的数值验收','','| 条件 | 结果 |','|---|---|']
    for k,label in [('material_beats_original','素材覆盖超过原始旧模型'),('material_beats_prior','素材覆盖超过上一轮候选'),('normal_fpr_within_old_110pct','正常误选不超过旧模型的110%'),('line_recall_within_2pp','细线覆盖比旧模型下降不超过2个百分点')]:text.append(f"| {label} | {'通过' if accept[k] else '未通过'} |")
    text+=['','本轮同时改变回放、蒸馏、学习率与预算，不能把收益单独归因于某一个组件。BF16前向、FP32主参数/优化器/损失；检查非零参数更新、有限梯度、各素材每遍非空监督及冻结模型哈希。最终端点评估，没有按评估成绩选检查点或自动追加训练。','','[新旧素材及实拍选区对照](../artifacts/evaluations/material_detector_retention_20261113/index.html) · [完整指标](../artifacts/evaluations/material_detector_retention_20261113/summary.json) · [细线回归](../artifacts/evaluations/material_detector_retention_20261113/line_regression.json)','']
    report=ROOT/'docs/detector_retention_20261113.md';report.write_text('\n'.join(text),encoding='utf-8')
    write(OUT/'numeric_verification.json',dict(passed=True,reaggregated_records=750,independent_mask_checks=10,baseline_and_prior_hashes_unchanged=True,training_kind_counts=dict(Counter(x['kind'] for x in logs)),report_sha256=sha(report)))
    print({'checks':accept,'assessment':a,'lines':r})
if __name__=='__main__':main()
