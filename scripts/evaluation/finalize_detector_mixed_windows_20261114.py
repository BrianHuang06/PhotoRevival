"""Matched order-only experiment audit; report all group regressions."""
from collections import Counter
import numpy as np
from photo_revival.training.supervision_lora_trainer import read,write,sha
from scripts.training.train_detector_mixed_windows_20261114 import OUT,ROOT,CASES,arr,counts,total

def main():
    prior=ROOT/'artifacts/evaluations/detector_interleave_20261114'
    p=read(OUT/'protocol.json');s=read(OUT/'summary.json');old=read(prior/'summary.json')
    assert read(OUT/'order_verification.json')['passed']
    assert sha(ROOT/'scripts/training/train_detector_mixed_windows_20261114.py')==p['script_sha256']
    assert sha(ROOT/'scripts/data/prepare_detector_mixed_windows_20261114.py')==p['preparation_script_sha256']
    assert sha(OUT/'schedule.json')==p['schedule_sha256']
    for cfg in [read(p['baseline_config']),read(p['prior_candidate_config']),read(OUT/'detector.json')]: assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
    assert len(read(OUT/'training.json')['logs'])==2500
    assert read(OUT/'implementation_check.json')['nonzero_update']
    records=read(OUT/'records.json');pr=read(prior/'records.json');rows=[r for r in read(CASES) if r['group']=='materials']
    assert len(records)==750
    for split in ['all','calibration','assessment']:
        for arm in ['old','new_fixed','new_calibrated']:
            assert total([r for r in records if r['arm']==arm and (split=='all' or r['split']==split)])==s['metrics'][split][arm]
        assert s['metrics'][split]['old']==old['metrics'][split]['old']
    for r in rows[::25]:
        with np.load(OUT/r['id']/'score.npz') as z:score=z['score']
        trust=arr(r['trusted_reference'],'L')>0;normal=(arr(r['alpha_support'],'L')==0)&trust;vis=arr(r['mask'],'L')>0
        assert np.array_equal(arr(OUT/r['id']/'new_calibrated.png','L')>0,score>=s['calibrated_threshold'])
        c=counts(score,vis,normal,trust,s['calibrated_threshold']);rec=next(x for x in records if x['id']==r['id'] and x['arm']=='new_calibrated')
        assert all(c[k]==rec[k] for k in c)
    lines=read(OUT/'line_regression.json');plines=read(prior/'line_regression.json');tones={}
    for tone in ['light','dark']:
        ids={r['id'] for r in rows if r['tone']==tone};tones[tone]={}
        for name,recs,arm in [('original',records,'old'),('prior',pr,'new_calibrated'),('current',records,'new_calibrated')]:
            tones[tone][name]=total([r for r in recs if r['arm']==arm and r['split']=='assessment' and r['id'] in ids])
    write(OUT/'by_tone.json',tones)
    n=s['metrics']['assessment']['new_calibrated'];o=s['metrics']['assessment']['old']
    gates=dict(light_not_regressed=tones['light']['current']['recall']>=tones['light']['prior']['recall'],dark_not_regressed=tones['dark']['current']['recall']>=tones['dark']['prior']['recall'],line_retention=lines['new_calibrated']['recall']>=lines['old']['recall']-.02,normal_fpr=n['normal_fpr']<=o['normal_fpr']*1.1)
    write(OUT/'acceptance.json',dict(checks=gates,numeric_pass=all(gates.values()),production_changed=False))
    cfg=read(OUT/'detector.json');cfg['threshold']=s['calibrated_threshold'];write(OUT/'detector_calibrated.json',cfg)
    text=['# 检测器仅调整穿插顺序的对照（2026-11-14）','','本轮只重新排列上一轮的1000个素材训练项。每连续四个素材位置包含完整亮、完整暗、细节亮、细节暗，并轮换四类的先后位置；各类别内部保持原相对顺序。1000个细线回放和500个可信正常训练项保留在原来的准确位置。2500条训练项（含原裁剪位置和标签）多重集合完全相同；原epoch字段仅用于素材覆盖核对，不决定优化器或学习率。','','原始hard010初始化、随机种子、学习率、损失、蒸馏、BF16/FP32策略、2500次更新预算保持一致。训练函数和评估函数源码与上一轮完全相同，并在训练前核验全部输入文件哈希。没有重新挖掘难例，没有新样本，没有普通/难例混合比例调整。只使用最终端点。','','阈值沿用相同规则：10来源校准，正常误选预算匹配原始旧模型；另外19来源报告结果。这是多轮使用的已知素材开发集，不是新的盲测。单随机种子结果不能证明跨种子稳定收益。',f"本轮校准阈值{s['calibrated_threshold']:.8f}，上一轮{old['calibrated_threshold']:.8f}。同0.1阈值另列作控制，不能直接把不同模型分数当相同置信度。",'','## 19来源素材评估','','| 指标 | 原始旧模型 | 上一轮穿插候选 | 本轮普通难例混合候选 |','|---|---:|---:|---:|']
    for label,key in [('覆盖率','recall'),('严格精确率','precision'),('正常误选率','normal_fpr'),('F1','f1')]:
        vals=[o[key],old['metrics']['assessment']['new_calibrated'][key],n[key]];text.append('| '+label+' | '+' | '.join(f'{v:.3%}' for v in vals)+' |')
    text+=['','## 明暗及细线分组','','| 指标 | 原始旧模型 | 上一轮 | 本轮 |','|---|---:|---:|---:|']
    for tone in ['light','dark']:text.append('| '+tone+'覆盖 | '+' | '.join(f"{tones[tone][k]['recall']:.2%}" for k in ['original','prior','current'])+' |')
    text.append('| 六线覆盖 | '+' | '.join(f"{x['recall']:.2%}" for x in [lines['old'],plines['new_calibrated'],lines['new_calibrated']])+' |')
    text+=['','六线是固定诊断控制，不能替代真实细线标注；明暗组不是同图同素材严格配对。','','## 全250例与同0.1阈值控制','','| 范围/工作点 | 上轮覆盖 | 本轮覆盖 | 上轮正常误选 | 本轮正常误选 |','|---|---:|---:|---:|---:|']
    for split,arm in [('all','new_calibrated'),('assessment','new_fixed'),('all','new_fixed')]:
        a=old['metrics'][split][arm];b=s['metrics'][split][arm];text.append(f"| {split}/{arm} | {a['recall']:.2%} | {b['recall']:.2%} | {a['normal_fpr']:.3%} | {b['normal_fpr']:.3%} |")
    text+=['','## 预先冻结的联合门槛','']+[f"- {k}: {'通过' if v else '未通过'}" for k,v in gates.items()]
    text+=['','数值及训练核验已完成。真实图片自动选区对照与视觉结论追加在报告末尾；实拍没有人工真值，本轮没有修复推理。生产/默认模型未改动。','','[对照图](../artifacts/evaluations/detector_mixed_windows_20261114/index.html) · [顺序核验](../artifacts/evaluations/detector_mixed_windows_20261114/order_verification.json) · [数值](../artifacts/evaluations/detector_mixed_windows_20261114/summary.json)','']
    text[0]='# 普通/难例窗口混合检测器对照（2026-11-14）'
    text[2]='本轮沿用上一轮穿插后的2500条训练顺序与来源。1000素材位置中500保留原难例窗口、500改用稳定哈希选定的普通有效窗口；500可信正常位置中250保留难例、250改用普通可信窗口。亮暗各500，每个素材四类仍全部出现；1000细线回放的样本及位置完全不变。只改变750条记录的裁剪坐标，没有新增图片或重新挖掘最难窗口。'
    text[4]='原始hard010初始化、随机种子、学习率、损失、蒸馏、BF16/FP32策略、2500更新预算不变，训练和评估函数与上一轮完全一致。普通窗口不按模型得分排序；从同一9格候选中排除原难例窗口，选择满足非空有效监督的窗口。只使用最终端点，没有自动延长训练。当前mining_mode字段继承自历史记录，对普通窗口不代表实际选窗规则，实际规则见window_changes.json和mining_plan.json。'
    text[6]='沿用同一10来源阈值校准与19来源开发评估。已知素材和反复使用开发来源，不是新盲测；单种子不能证明稳定泛化。检测门槛用于诊断，最终还必须比较同模型CFG1/1024修复的亮暗残留、正常误改及视觉效果。'
    (ROOT/'docs/detector_mixed_windows_20261114.md').write_text('\n'.join(text),encoding='utf-8')
    write(OUT/'numeric_verification.json',dict(passed=True,records_reaggregated=750,independent_mask_checks=10,baseline_and_prior_weights_unchanged=True))
    print(dict(assessment=n,tones=tones,lines=lines,gates=gates),flush=True)
if __name__=='__main__':main()
