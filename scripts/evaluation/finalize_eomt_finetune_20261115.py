"""Independent final audit; requires qualitative review notes after viewing boards."""
from pathlib import Path
import hashlib,json,re
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'artifacts/evaluations';OUT=BASE/'eomt_finetune_20261115'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def mask(p):return np.asarray(Image.open(p).convert('L'))>0
def uncertainty(rows,arm):
    sources=sorted({r['source'] for r in rows});values=[]
    for source in sources:
        rr=[r for r in rows if r['source']==source]
        values.append([sum(r[arm]['tp'] for r in rr),sum(r['current']['tp'] for r in rr),sum(r[arm]['positive'] for r in rr),sum(r[arm]['fp'] for r in rr),sum(r['current']['fp'] for r in rr),sum(r[arm]['normal'] for r in rr)])
    v=np.asarray(values,dtype='float64');ix=np.random.default_rng(2026111501).integers(0,len(sources),(10000,len(sources)));a=v[ix].sum(1)
    return dict(recall_difference_pp_95=np.quantile(100*(a[:,0]-a[:,1])/a[:,2],[.025,.975]).tolist(),normal_fpr_difference_pp_95=np.quantile(100*(a[:,3]-a[:,4])/a[:,5],[.025,.975]).tolist(),sources=len(sources),resamples=10000,scope='Exploratory source-cluster resampling of repeated development data, not blind generalization')
def main():
    p=read(OUT/'protocol.json');training=read(OUT/'training_complete.json');s=read(OUT/'summary.json');rows=read(OUT/'records.json');cal=read(OUT/'calibration.json');review=read(OUT/'visual_review.json');dest=OUT/'evaluation'
    assert training['updates']==2500 and sha(training['endpoint'])==training['endpoint_sha256']
    assert sha(ROOT/'scripts/training/finetune_eomt_20261115.py')==p['train_script_sha256']
    assert sha(ROOT/'scripts/evaluation/evaluate_eomt_finetune_20261115.py')==p['eval_script_sha256']
    assert set(review['notes'])==set(read(OUT/'visual_selection.json'))
    parent=read(p['eval_parent_protocol']);assert sha(p['eval_parent_protocol'])==p['eval_parent_protocol_sha256'];byid={r['id']:r for r in rows};cp=cn=0
    for c in parent['cases']:
        d=dest/c['id'];rec=read(d/'record.json');assert rec['protocol_sha256']==sha(OUT/'protocol.json') and rec['input_sha256']==sha(c['input'])
        assert rec['classes_sha256']==sha(d/'classes.png') and rec['score_sha256']==sha(d/'score.npz')
        with np.load(d/'score.npz') as z:score=z['score']
        cl=np.asarray(Image.open(d/'classes.png'));assert score.shape==cl.shape
        assert np.array_equal(mask(d/'argmax.png'),np.isin(cl,p['primary_class_ids']))
        assert np.array_equal(mask(d/'fixed05.png'),score>=.5) and np.array_equal(mask(d/'calibrated.png'),score>=cal['threshold'])
        if c['group']!='real':
            v=mask(c['mask']);n=mask(c['normal']) if c['group']=='line' else ~mask(c['alpha_support'])&mask(c['trusted_reference'])
            for arm in ('argmax','fixed05','calibrated'):
                m=mask(d/(arm+'.png'));assert int(m[v].sum())==byid[c['id']][arm]['tp'] and int(m[n].sum())==byid[c['id']][arm]['fp']
            if c['group']=='materials' and c['source'] in p['calibration_sources']:cp+=int((score[n]>=cal['threshold']).sum());cn+=int(n.sum())
    assert cp/cn<=cal['normal_budget']+1e-12
    material=[r for r in rows if r['group']=='materials'];bounds={}
    for name,rr in [('all',material),('assessment',[r for r in material if r['split']=='assessment'])]:bounds[name]={arm:uncertainty(rr,arm) for arm in ('argmax','calibrated')}
    write(OUT/'source_uncertainty.json',bounds)
    sources={source:{arm:{k:sum(r[arm][k] for r in material if r['source']==source) for k in ('tp','positive','fp','normal')} for arm in ('current','pretrained','argmax','fixed05','calibrated')} for source in sorted({r['source'] for r in material})};write(OUT/'per_source.json',sources)
    differences={}
    for arm in ('argmax','calibrated'):
        differences[arm]=dict(more_damage_hits_cases=sum(r[arm]['tp']>r['current']['tp'] for r in material),more_normal_false_pixels_cases=sum(r[arm]['fp']>r['current']['fp'] for r in material),joint_no_worse_cases=sum(r[arm]['tp']>=r['current']['tp'] and r[arm]['fp']<=r['current']['fp'] for r in material))
    write(OUT/'paired_counts.json',differences)
    lines=['# EoMT自有数据微调2500步（2026-11-15）','','## 实验与监督','','从现有作者EoMT–DINOv3权重重新开始，完成2500次更新；之前3步实现检查单独进行，正式运行重载初始权重、优化器及种子。沿用当前混合窗口SegFormer的相同2500条训练顺序、裁块坐标及回放张量：1000素材（亮暗各500）、1000细划痕回放、500可信正常图块。567训练来源与29开发来源不重合，4634训练资产哈希核验。破损素材可重用，所以是已知素材/新照片开发，不是未知素材泛化。','','冻结前20层，更新最后4层及查询、归一化、上采样、掩膜与类别输出参数，共62,073,874个可训练参数。CUDA BF16前向；主参数、AdamW状态、概率归一化、损失FP32，无GradScaler。层学习率3e-6、输出部分3e-5，50步线性预热，权重衰减0.01，梯度裁剪1。保持eval模式的原始注意力掩膜行为但正常反向传播。','','对17类语义分数归一化后，将9类相关损伤合并，以正/负分别取均值的二元损失监督；淡纹理及不可信位置不进损失，不编造细分类标签。原作者冻结模型作为软约束，仅在完全可信未改像素组成的128网格上使用0.1权重语义KL，不把作者漏检的注入区域当负标签。该约束不保证保住所有粗损伤能力，须看控制组与真实图。', '',f"实现检查峰值显存{read(OUT/'implementation_check.json')['peak_allocated_gib']:.2f}GiB；正式训练{training['seconds']:.1f}秒，峰值{training['peak_allocated_gib']:.2f}GiB。参数更新、有限梯度、冻结补丁嵌入及FP32参数/优化器检查通过。仅评最终2500步端点，无延长训练或中途择优。",'','## 推理与决策规则','','全部250素材＋6细线＋8真实图，采用与未训练EoMT相同原生512、步长384及Hann重叠语义分数融合。FP32推理用于与作者历史推理精确匹配，属于推理例外，不改变训练BF16政策。修复模型未运行。','','固定argmax是主要同规则比较：17类取最大类别，再取固定9类损伤并集。另报告训练所监督的归一化9类总分≥0.5，以及仅用原有10来源校准的阈值。分数不是经验证的概率。校准规则使10来源正常误选率不高于当前检测器，不使用19评估来源选阈值；评估来源不保证同样预算。两个决策规则不能混称只换权重。', '',f"校准阈值={cal['threshold']:.9f}；10来源正常误选预算={100*cal['normal_budget']:.4f}%，实际={100*cal['achieved']:.4f}%。",'','## 召回率（%）','','| 范围 | 当前SegFormer | 未训练EoMT | 微调argmax | 微调0.5 | 微调校准 |','|---|---:|---:|---:|---:|---:|']
    for name,g in s.items():lines.append('| '+name+' | '+' | '.join(f"{100*g[a]['recall']:.2f}" for a in ('current','pretrained','argmax','fixed05','calibrated'))+' |')
    lines+=['','## 可信正常区域误选率（%）','','| 范围 | 当前SegFormer | 未训练EoMT | 微调argmax | 微调0.5 | 微调校准 |','|---|---:|---:|---:|---:|---:|']
    for name,g in s.items():lines.append('| '+name+' | '+' | '.join(f"{100*g[a]['normal_fpr']:.4f}" for a in ('current','pretrained','argmax','fixed05','calibrated'))+' |')
    lines+=['','召回是已知明显注入像素的覆盖比例，正常误选率以可信无注入区域为分母，二者均按像素汇总。忽略区域另外记录，不等于最终修复准确率。6细线是固定诊断控制而非独立实拍总体。19来源167例及其明暗分组优先用于解释，全部数据仍有重复开发偏差。','','## 逐例与来源不确定性','']
    for arm,d in differences.items():lines.append(f"- {arm}相对当前：{d['more_damage_hits_cases']}/250例命中增加，{d['more_normal_false_pixels_cases']}/250例正常误选增加，{d['joint_no_worse_cases']}/250例命中和正常误选均不变差。")
    for name,arms in bounds.items():
        for arm,d in arms.items():lines.append(f"- {name}/{arm}：召回差95%区间{d['recall_difference_pp_95']}个百分点；正常误选率差95%区间{d['normal_fpr_difference_pp_95']}个百分点。")
    lines+=['','上述区间对照片来源聚类重采样10000次，描述重复开发数据的不确定性，不能消除开发选择偏差。','','## 视觉核查','',f"已查看预定{len(review['notes'])}张全图对照，涵盖8真实、固定6素材和亮暗收益/误选极端样例；全图缩略检查不是逐像素盲审。",'']
    lines += [f'- {cid}：{note}' for cid,note in review['notes'].items()]
    lines+=['','## 判断','',review['conclusion'],'','## 交付核验','','264份输出及输入哈希、类别转掩膜、0.5与校准分数转掩膜均核验；256例有标签图的三种决策TP/FP独立重算一致；原有当前/未训练EoMT统计复现。训练日志2500条，最终端点存D盘，生产默认保持不变。没有修复推理、真实GT成功率或自动扩展。','','[全部264例对照](../artifacts/evaluations/eomt_finetune_20261115/index.html) · [分组数值](../artifacts/evaluations/eomt_finetune_20261115/summary.json) · [逐例记录](../artifacts/evaluations/eomt_finetune_20261115/records.json)','']
    report=ROOT/'docs/eomt_finetune_20261115.md';report.write_text('\n'.join(lines),encoding='utf-8')
    assert len(read(OUT/'training_logs.json'))==2500
    for u in re.findall(r'src="([^"]+)"',(OUT/'index.html').read_text(encoding='utf-8')):assert (OUT/u).exists()
    completion=dict(status='completed_not_promoted',training_updates=2500,outputs=264,reviewed=len(review['notes']),independent_label_checks=256,report_sha256=sha(report),endpoint_sha256=training['endpoint_sha256'],repair_inference=False,production_changed=False)
    write(OUT/'completion.json',completion)
    d=read(ROOT/'docs/research_mainline.json');d['eomt_finetune']=dict(completion,report='docs/eomt_finetune_20261115.md',assessment=s['assessment'],line=s['line']);write(ROOT/'docs/research_mainline.json',d)
    a=ROOT/'AGENTS.md';txt=a.read_text(encoding='utf-8');g=s['assessment'];entry=f"- EoMT2500 finetune complete (2026-11-15): `docs/eomt_finetune_20261115.md`;62.07M trainable last4blocks+segmentation params, BF16/FP32 state, same2500 mixed-window rows, final checkpoint on D.264 native512 FP32 detections verified, {len(review['notes'])}boards reviewed.19-source recall current/argmax/calibrated={100*g['current']['recall']:.2f}/{100*g['argmax']['recall']:.2f}/{100*g['calibrated']['recall']:.2f}%,normalFPR={100*g['current']['normal_fpr']:.4f}/{100*g['argmax']['normal_fpr']:.4f}/{100*g['calibrated']['normal_fpr']:.4f}%.See report for light/dark,6line and visual retention. Fixed argmax versus supplementary9-class-score threshold calibrated only10sources;not same decision rule. No repair inference,promotion or automatic extension.\n\n"
    if entry not in txt:a.write_text(txt.replace('# Project training conventions\n\n','# Project training conventions\n\n'+entry,1),encoding='utf-8')
    print(json.dumps(completion))
if __name__=='__main__':main()
