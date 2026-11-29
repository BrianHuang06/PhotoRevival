"""Publish completed detector+repair findings only after numeric and visual audits."""
import json,hashlib,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'artifacts/evaluations';DET=BASE/'detector_fusion_20261116';REP=BASE/'fusion_repair_cfg1_20261116'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=read(DET/'protocol_v2.json');t=read(DET/'training_complete.json');s=read(DET/'summary.json');v=read(DET/'evaluation_verification.json');review=read(DET/'visual_review.json')
    assert read(DET/'independent_audit.json')['passed'] and set(review['notes'])==set(read(DET/'visual_selection.json'))
    text=['# 冻结双检测器融合实验（2026-11-16）','','## 结论','',review['conclusion'],'','## 配方与边界','',
        '冻结当前混合窗口SegFormer及全量微调2500步EoMT；只训练'+str(t['trainable_parameters'])+'参数的融合模块。输入RGB与两模型连续置信度，采用全分辨率16/半分辨率24/四分之一32通道局部特征，预测空间门控和有界残差。属于置信度融合原型，没有抽取两个骨干内部特征，也尚未蒸馏成单检测器。',
        '', '沿用之前完全相同的2500样本顺序、裁片及来源：1000素材（亮暗各500）、1000历史细划痕回放、500可信正常裁片。训练来源与29个开发来源分开。真实监督为明显合成变化与可信正常区域，忽略浅纹理/不确定区域；没有把两模型合并结果当真值。回放样本加0.1概率一致性约束。',
        '', '融合模块BF16自动混合精度，主参数/AdamW/损失FP32；冻结检测器及检测评测FP32，与历史推理一致。学习率0.0003、50步预热、权重衰减0.0001、梯度裁剪1、批量1、最终2500步端点。三步检查后重新初始化正式训练；完整权重摘要验证两个教师前后不变且无梯度。',
        '', f"正式训练{t['seconds']:.1f}秒，峰值分配显存{t['peak_allocated_gib']:.3f}GiB。初始检查因half命名与框架方法冲突，在首次更新前失败；原脚本和协议保留，使用v2修正，详见implementation_amendment.json。", 
        '', '评测复现检查暴露两个数值实现差异：EoMT的官方预处理与训练中等价的CUDA归一化有微小舍入差异；历史SegFormer检测阶段cudnn.allow_tf32=True，训练时为False。最终v4评测恢复各教师历史推理设置（SegFormer仅前向启用该开关，EoMT/融合关闭），逐例原掩膜复现；FP32张量/训练权重未变。原v2/v3失败和amendment均保留，未重训或修改阈值规则。存在记录在案的微小训练/推理数值差异。',
        '', '训练时教师对这些训练照片并非样本外预测，可能使融合模块过度相信训练集置信度；当前结果不能替代样本外堆叠或新增来源验证。已用的250例来自29个重复开发来源，损伤素材已知，不能视为250张独立照片或真实破损盲测。本轮没有常数平均、同误检预算的简单融合或模块消融对照，因此不能把收益单独归因于门控结构，也不据此宣称方法原创性。',
        '', '检测原生512窗口、步长384；融合输出概率按Hann窗口合并。阈值仅用原10来源按当前检测器正常误检预算确定；19来源167例单列。原两模型掩膜及汇总复现通过。另保存固定0.5结果，不用它选模型或修复掩膜。',
        '', '## 检测结果','','| 范围 | 当前检出率 | EoMT检出率 | 融合检出率 | 当前正常误检 | EoMT正常误检 | 融合正常误检 |','|---|---:|---:|---:|---:|---:|---:|']
    for name,g in s.items():text.append('| '+name+' | '+' | '.join(f"{100*g[a][k]:.4f}%" for k in ('recall','normal_fpr') for a in ('current','eomt','fusion'))+' |')
    ignored=s['all']['fusion']['ignored_selected'];selected=s['all']['fusion']['selected']
    text+=['','检出率为明显破损像素召回；正常误检率分母为可信未改区域。忽略区域不当作正常；这些不是修复成功率。6条线控制是有限的历史细线回归，不代表全部真实划痕。',
        '',f'融合总选区{selected:,}像素，其中{ignored:,}像素（{100*ignored/selected:.2f}%）属于浅变化或不确定标签区，没有计入可信TP/FP。不能把这些像素全部视为正确或错误，也不能用正常误检率概括它们的改动风险；仍需结合全破损误差和原像素视觉检查。本轮6组细线控制仅评测检测，未另跑其修复；修复范围为250素材与8真实图。',
        '', '## 预先规定的检测检查','']
    text += [f'- {name}：'+('通过' if ok else '未通过') for name,ok in v['gates'].items()]
    text+=['','逐例比较与来源聚类10000次区间见paired_uncertainty.json；区间是重复开发的探索性统计，不能消除选择偏差。','','## 视觉检查','']+[f'- {cid}：{note}' for cid,note in review['notes'].items()]
    text+=['','[全部检测对照](../artifacts/evaluations/detector_fusion_20261116/index.html) · [训练协议](../artifacts/evaluations/detector_fusion_20261116/protocol_v2.json) · [修复评测](fusion_repair_cfg1_20261116.md)','']
    detreport=ROOT/'docs/detector_fusion_20261116.md';detreport.write_text('\n'.join(text),encoding='utf-8')
    a=read(REP/'analysis.json');rv=read(REP/'verification.json');rr=read(REP/'visual_review.json');assert rv['passed'] and set(rr['notes'])==set(read(REP/'review_selection.json')['unique'])
    text=['# 冻结双检测器融合接入SDXL修复（2026-11-16）','','## 结论','',rr['conclusion'],'','## 配对实验','',
        f"全部250素材＋8真实输入；同一原始SDXL Inpainting＋最新全素材LoRA，CFG1、长边1024、strength0.95、实际28步、seed42。融合自动掩膜，不使用真值引导推理，无膨胀；原尺寸仅掩膜内写回。融合{rv['new_inferences']}份新推理、{rv['passthrough']}份空掩膜直通；当前检测器与全量EoMT共516份先前输出逐份核验后复用，另重跑两份当前检测器亮暗探针，逐像素完全复现。", 
        '', '全部774份输出的输入/掩膜/输出哈希、参数、掩膜外不变均核验；750份素材指标独立重算，原两臂分组均值完全复现。8真实图无真值，视觉检查，不报告真实修复准确率。',
        '', '250例为重复使用的29个来源、已知破损素材；10来源校准、19来源167例单列。这是开发比较，非独立盲测。',
        '', '## 融合相对两个原模型的误差变化','','| 范围 | 对照 | 明显破损MSE | 全破损MSE | 正常MAE | 破损改善/变差 | 正常改善/变差 | 两项均不变差 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for name,g in a['groups'].items():
        for comp,z in g['comparisons'].items():
            c=z['counts'];text.append(f"| {name} | {comp} | {z['changes_pct']['visible_damage_mse']:+.2f}% | {z['changes_pct']['all_damage_mse']:+.2f}% | {z['changes_pct']['normal_mae']:+.2f}% | {c.get('damage_better',0)}/{c.get('damage_worse',0)} | {c.get('normal_better',0)}/{c.get('normal_worse',0)} | {c.get('both_no_worse',0)} |")
    text+=['','负值表示误差降低。按图等权，在三臂共同的明显破损/有效破损/可信正常区域计分。正常MAE尺度0–255，整区平均可能稀释局部误修；不能仅靠平均值宣称质量通过。','','## 来源聚类不确定性','','| 范围 | 对照 | 明显破损变化95%区间 | 正常变化95%区间 |','|---|---|---:|---:|']
    for name in ('all','assessment','light','dark'):
        for comp,z in a['groups'][name]['comparisons'].items():
            x=z['bootstrap']['visible_damage_mse']['relative_change_pct_95pct'];y=z['bootstrap']['normal_mae']['relative_change_pct_95pct'];text.append(f'| {name} | {comp} | [{x[0]:+.2f}%, {x[1]:+.2f}%] | [{y[0]:+.2f}%, {y[1]:+.2f}%] |')
    gates={}
    for group in ('all','light','dark','assessment'):
        for comp,z in a['groups'][group]['comparisons'].items():
            gates[group+'_vs_'+comp+'_damage']=z['changes_pct']['visible_damage_mse']<0
            gates[group+'_vs_'+comp+'_normal']=z['changes_pct']['normal_mae']<=0
    write(REP/'acceptance.json',dict(numeric_gates=gates,passed=sum(gates.values()),total=len(gates),visual_quality_accepted=rr['quality_accepted'],promotion=False))
    text+=['','10000次来源聚类重采样；重复开发的探索性区间。逐来源/逐例数据、掩膜新增/移除区域收益、残留与正常误修像素分别保存在analysis.json、region_benefit.json、residual_attribution.json。',
        '', f"按预定误差方向检查全部、亮色、暗色与19来源，对两个原模型的明显破损误差下降及正常误差不升，共通过{sum(gates.values())}/{len(gates)}项；详细结果见acceptance.json。数字检查不能替代视觉结构保真。",
        '', '## 视觉检查','',f"按预定规则查看{len(rr['notes'])}例原像素裁片，真实图另看整图。裁片按三臂自动掩膜并集密度选择，与修复输出无关；不能代表每张图的全部区域。这是非盲定性检查。",'']+[f'- {cid}：{note}' for cid,note in rr['notes'].items()]
    text+=['','[可筛选250例三模型对照](../artifacts/evaluations/fusion_repair_cfg1_20261116/comparison.html) · [全部修复含真实图](../artifacts/evaluations/fusion_repair_cfg1_20261116/index.html) · [代表与失败裁片](../artifacts/evaluations/fusion_repair_cfg1_20261116/review.html) · [检测报告](detector_fusion_20261116.md)','']
    repreport=ROOT/'docs/fusion_repair_cfg1_20261116.md';repreport.write_text('\n'.join(text),encoding='utf-8')
    links=0
    for folder,names in [(DET,['index.html']),(REP,['index.html','review.html'])]:
        for name in names:
            for target in re.findall(r'(?:src|href)="([^"]+)"',(folder/name).read_text(encoding='utf-8')):assert (folder/target).exists();links+=1
    for folder,report,vis,extra in [(DET,detreport,review,dict(outputs=264,training_updates=2500)),(REP,repreport,rr,dict(outputs=774,new_inferences=rv['new_inferences'],passthrough=rv['passthrough'],baseline_reused=516,reproduction_probes=2))]:
        write(folder/'completion.json',dict(completed=True,report_sha256=sha(report),quality_accepted=vis['quality_accepted'],reviewed=len(vis['notes']),production_changed=False,**extra))
    write(REP/'execution.json',dict(completed=258,total=258,status='completed_research_only'))
    mainpath=ROOT/'docs/research_mainline.json';mainstate=read(mainpath);mainstate['detector_fusion_20261116']=dict(detector_report=str(detreport),repair_report=str(repreport),training=t,detector=s,repair_all=a['groups']['all'],repair_assessment=a['groups']['assessment'],quality_accepted=rr['quality_accepted'],production_changed=False);write(mainpath,mainstate)
    entry='- Frozen detector fusion complete (2026-11-16): `docs/detector_fusion_20261116.md`, `docs/fusion_repair_cfg1_20261116.md`;38,482-parameter confidence fusion2500 BF16 updates, both full EoMT/current SegFormer frozen and full-state verified.264 detections/6line/normal plus all250+8real SDXL CFG1/1024;774 matched outputs,516 verified reuse,2 exact reproduction probes. See reports for light/dark,19source,source-cluster uncertainty and visual decision. Known-material repeated development;no production replacement or automatic extension.\n\n'
    path=ROOT/'AGENTS.md';content=path.read_text(encoding='utf-8')
    if entry not in content:path.write_text(content.replace('# Project training conventions\n\n','# Project training conventions\n\n'+entry,1),encoding='utf-8')
    print(json.dumps(dict(completed=True,links_verified=links,detector=read(DET/'completion.json'),repair=read(REP/'completion.json'))))

if __name__=='__main__':main()
