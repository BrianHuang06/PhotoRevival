"""Render source-backed report and comparison gallery after analysis and visual review."""
import sys,json,html
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import train_real_red_fusion_20261118 as t
np=t.np;read,write=t.read,t.write;OUT=t.OUT;ARMS=('fusion','control','candidate')
NAMES={'fusion':'训练前融合','control':'仅旧数据续训','candidate':'加入真实标注'}
def pct(v):return f'{100*v:.3f}%'
def ci_text(v):return '基数过小，无法稳定估计' if v is None else f'[{v[0]:+.2f}%, {v[1]:+.2f}%]'
def group_name(v):
    names={'original250':'原素材250例','assessment':'原集评估167例／19来源','expanded96':'扩展细划痕96例','identity24':'无新增破损24例','legacy6':'历史细线6例','expanded_low':'扩展低强度48例','expanded_high':'扩展高强度48例','train':'训练来源','calibration':'保留校准来源','heldout_current_round':'本轮留出来源','existing_real_diagnostic_only':'现有真实诊断来源'}
    if v in names:return names[v]
    for suffix,label in (('_light','·亮色'),('_dark','·暗色')):
        if v.endswith(suffix):return names.get(v[:-len(suffix)],v[:-len(suffix)])+label
    return v

def detailed_repair_tables(ra):
    lines=['','## 细划痕、正常内容保护与残留','',
           '下表为相对训练前融合的变化。负数表示修复误差降低；宽度是固定可见掩膜的操作性估计，不能等同物理划痕宽度。低/高对比度定义沿用冻结评测，原集与扩展集分别报告。','',
           '|范围|区域|案例数 / 来源数|训练前 MSE|真实标注 MSE|变化|','|---|---|---:|---:|---:|---:|']
    labels={'thin':'全部细划痕','thin_width_le3':'宽度≤3像素','thin_width_3to6':'宽度3–6像素','thin_width_gt6_fragment':'宽度>6像素的碎片','thin_lowcontrast':'低对比度细划痕','thin_highcontrast':'高对比度细划痕'}
    for cohort in ('original250','assessment','expanded96'):
        for key,label in labels.items():
            z=ra['groups'][cohort]['regions'].get(key)
            if z:
                lines.append(f"|{cohort}|{label}|{z['cases']} / {z['sources']}|{z['fusion']['case_mean_mse']:.4f}|{z['candidate']['case_mean_mse']:.4f}|{z['comparisons']['fusion']['change_pct']:+.2f}%|")
    lines+=['','|范围|模型|正常 MAE|正常误检率|正常明显变化像素 / 正常总像素|','|---|---|---:|---:|---:|']
    for cohort in ('original250','assessment','expanded96','identity24'):
        for arm in ARMS:
            z=ra['groups'][cohort]['normal'][arm]
            lines.append(f"|{group_name(cohort)}|{NAMES[arm]}|{z['case_mean_mae']:.7f}|{100*z['fpr']:.6f}%|{z['harm24']:,} / {z['pixels']:,}|")
    lines+=['','正常明显变化指与参考的最大通道差≥24，不等同人工认定的语义损伤。identity24 是24个来源的无新增破损输入；极小基数时百分比变化不稳定，应看绝对误差和实际图像。','',
            '|范围|模型|原可见损伤漏检|已检测但残差≥24|已检测且残差<24|','|---|---|---:|---:|---:|']
    for cohort in ('original250','assessment','expanded96'):
        z=ra['groups'][cohort]['regions']['visible'];n=z['pixels']
        for arm in ARMS:
            a=z[arm];lines.append('|'+cohort+'|'+NAMES[arm]+'|'+'|'.join(pct(a[k]/n) for k in ('missed','selected_residual','below24'))+'|')
    lines+=['','以上三项以同一批原可见损伤像素为分母；残差<24只是像素阈值诊断，不是修复成功率。','']
    lines+=['|范围|比较对象|损伤误差改善 / 退步 / 持平|正常误差改善 / 退步 / 持平|两者均不变差|','|---|---|---:|---:|---:|']
    for cohort in ('original250','assessment','expanded96'):
        for other in ('fusion','control'):
            c=ra['groups'][cohort]['regions']['visible']['comparisons'][other]['counts']
            damage=' / '.join(str(c.get('damage_'+k,0)) for k in ('better','worse','equal'))
            normal=' / '.join(str(c.get('normal_'+k,0)) for k in ('better','worse','equal'))
            lines.append(f"|{cohort}|{NAMES[other]}|{damage}|{normal}|{c.get('both_no_worse',0)}|")
    lines+=['','同一照片来源有多个素材条件，以上是案例数，不能当成独立照片数；均不变差也不等于达到视觉修复标准。','']
    return lines

def detection_intervals():
    rows=read(OUT/'detection_records.json');real=read(OUT/'real_positive_coverage.json');out={}
    groups={'assessment':[r for r in rows if r['group']=='materials' and r['split']=='assessment'],'original250':[r for r in rows if r['group']=='materials'],'expanded96':[r for r in rows if r['group']=='expanded'],'legacy6':[r for r in rows if r['group']=='line']}
    for group,rr in groups.items():
        sources=sorted({r['source'] for r in rr});sample=np.random.default_rng(20261118).integers(0,len(sources),(10000,len(sources)))
        out[group]={}
        for comparator in ('fusion','control'):
            out[group][comparator]={}
            for metric,num,den in [('recall','tp','positive'),('normal_fpr','fp','normal')]:
                vals=[]
                for s in sources:
                    sub=[r for r in rr if r['source']==s]
                    denominator=sum(r['candidate'][den] for r in sub)
                    vals.append([sum(r[comparator][num] for r in sub),sum(r['candidate'][num] for r in sub),denominator])
                z=np.array(vals,dtype=float)[sample].sum(1);valid=z[:,2]>0
                out[group][comparator][metric+'_difference95']=np.quantile((z[valid,1]-z[valid,0])/z[valid,2],[.025,.975]).tolist()
    for role in real['groups']:
        rr=[r for r in real['rows'] if r['role']==role and r['positive_pixels']];samples=np.random.default_rng(20261118).integers(0,len(rr),(10000,len(rr)))
        out['real_'+role]={}
        for comparator in ('fusion','control'):
            dif=np.array([r['candidate']['labeled_positive_recall']-r[comparator]['labeled_positive_recall'] for r in rr])
            out['real_'+role][comparator]=dict(source_mean_difference=float(dif.mean()),source_mean_difference95=np.quantile(dif[samples].mean(1),[.025,.975]).tolist(),sources=len(rr))
    write(OUT/'detection_source_intervals.json',out)
    return out

def main():
    intervals=detection_intervals();ds=read(OUT/'detection_summary.json');real=read(OUT/'real_positive_coverage.json');ra=read(OUT/'repair_analysis.json');ver=read(OUT/'independent_verification.json');training=read(OUT/'training_complete.json')
    review=read(OUT/'visual_review.json') if (OUT/'visual_review.json').exists() else dict(complete=False,decision='视觉复查尚未完成，不能给出质量验收。')
    lines=['# 真实划痕部分标注续训与完整修复评测（2026-11-18）','',review['decision'],'',
    '## 训练与比较边界','',
    '- 真实标注 v2：15 个有正例的训练来源，200,209 个标注像素；104 个原生 512 窗口覆盖全部训练正例。每步按来源均衡加入一个真实窗口。未标像素 255 忽略，不是正常负例。',
    '- 两组均从原融合模块终点继续训练 2500 步，学习率 3e-5、BF16 前向、FP32 参数/优化器/损失；SegFormer 与全量 EoMT 均冻结。融合模块 38,482 参数。',
    '- 对照组保持原 1000 素材/1000 细线回放/500 可信正常样本及损失；新标注组额外加入 0.25 × 真实正例 BCE。两组初始权重、更新数、旧样本顺序和优化器一致。对照用于分辨额外训练与新监督收益。',
    '- 只评最终终点，不选最佳检查点。原 10 个来源按相同正常区域误检预算分别校准；19 个评估来源独立列出。真实校准照片未用于阈值选择。',
    '- 414 个唯一检测输入：原 384 +30 张历史整图；真实标注来源共 38 张，其中 8 张已包含在原诊断集。250 例不是 250 张独立照片。',
    '- 修复两组各 378 例，对照训练前融合结果；SDXL + 同一 LoRA、CFG=1、长边1024、strength=.95、28实际步、seed42。全部使用自动掩膜，真实标注不作为推理掩膜。','',
    '## 检测结果','', '|范围|训练前召回|仅旧数据召回|真实标注召回|训练前正常误检|仅旧数据正常误检|真实标注正常误检|','|---|---:|---:|---:|---:|---:|---:|']
    for name,g in ds.items():
        lines.append('|'+group_name(name)+'|'+'|'.join('—' if name=='identity24' else pct(g[a]['recall']) for a in ARMS)+'|'+'|'.join(f"{100*g[a]['normal_fpr']:.6f}%" for a in ARMS)+'|')
    lines+=['','## 真实照片：仅已标正例的覆盖率','', '|用途|有正例来源数|训练前：像素汇总 / 来源平均|仅旧数据：像素汇总 / 来源平均|真实标注：像素汇总 / 来源平均|','|---|---:|---:|---:|---:|']
    for name,g in real['groups'].items():lines.append('|'+group_name(name)+'|'+str(g['positive_sources'])+'|'+'|'.join(pct(g[a]['micro_recall'])+' / '+pct(g[a]['source_mean_recall']) for a in ARMS)+'|')
    lines+=['','以上不是真实照片整体准确率，也不能计算真实误检率或精确率。训练来源只反映拟合；留出正例只有3个来源，置信区间不足以证明普遍泛化。诊断组包含大面积破损 D038，必须同时看来源平均，不能仅看像素汇总。','',
    '## 同参数修复结果','', '|范围|训练前可见损伤 MSE|仅旧数据 MSE|真实标注 MSE|相对训练前|相对仅旧数据|训练前正常 MAE|仅旧数据正常 MAE|真实标注正常 MAE|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,g in ra['groups'].items():
        if name=='identity24':continue
        z=g['regions']['visible'];lines.append('|'+group_name(name)+'|'+'|'.join(f"{z[a]['case_mean_mse']:.4f}" for a in ARMS)+'|'+'|'.join(f"{z['comparisons'][a]['change_pct']:+.2f}%" for a in ('fusion','control'))+'|'+'|'.join(f"{g['normal'][a]['case_mean_mae']:.6f}" for a in ARMS)+'|')
    lines+=['','MSE、MAE均按每个案例先算再等权平均；像素值范围0–255，越低越好。可见损伤范围沿用合成时 input/reference 最大通道差≥24 的固定定义。正常区域为可信参考且未叠加破损素材的像素。不是语义修复成功率。','',
    '## 来源聚类区间与细划痕','']
    for name in ('assessment','original250','expanded96'):
        g=ra['groups'][name];z=g['regions']['visible'];th=g['regions'].get('thin');lines.append(f'- {name}：')
        for other in ('fusion','control'):
            ci=z['comparisons'][other]['bootstrap_mse']['relative_pct95'];nc=g['normal_comparisons'][other]['bootstrap']['relative_pct95'];lines.append(f"  - 相对{NAMES[other]}：可见损伤 MSE 变化95%来源聚类区间 {ci_text(ci)}；正常 MAE 变化区间 {ci_text(nc)}。")
        if th:lines.append('- 该范围细划痕召回：'+ '；'.join(NAMES[a]+' '+pct(th[a]['recall']) for a in ARMS)+'。')
    lines+=['','区间以来源为聚类单位，重复开发与标注误差不在该区间内。原集和扩展集不混合计算。']
    lines+=detailed_repair_tables(ra)
    lines+=[
    '## 核验、视觉结果与限制','',
    f"- 两个底层检测器全状态不变；两组各 {training['updates']} 次更新。旧模型384个案例掩膜复现一致。",
    f"- 新两组修复输出756个，训练前对照378个。新执行 {ver['fresh_repairs']}，精确掩膜复用 {ver['exact_mask_reuse']}，空掩膜直通 {ver['empty_passthroughs']}；2例完整修复精确复现探针通过。保存图像/掩膜/参数来源和掩膜外不变检查通过，旧模型关键指标精确重算一致。",
    '- 新标注是助手审阅、图像对比度辅助的部分正例，不是独立人工金标准；仍可能漏标或误标。未标处不能作为负例。',
    '- 本轮来源ID分离、文件哈希与感知相似筛查通过；感知哈希不保证任意裁剪近重复均被发现，历史使用痕迹使这些资料不能称为盲测。',
    '- 原始模型、标注历史和生产默认均保留；本轮不自动推广。','',review['decision'],'']
    lines+=['- 首次修复启动在推理前发生依赖冲突；v1 日志保留，v2 仅移除引入 EoMT 依赖的训练模块导入。训练权重、推理参数、掩膜、评价定义均未改变。详见 repair_runtime_amendment_v2.json。','']
    if review.get('complete'):
        lines+=['### 实际视觉复查','']+['- '+x for x in review.get('findings',[])]+['']
    lines+=['## 文件','',
            '- 当前研究权重：`D:/PhotoRevivalData/experiments/real_red_fusion_20261118/candidate.pt`；旧数据续训对照：同目录 `control.pt`。',
            '- 对比图册：`artifacts/evaluations/real_red_fusion_20261118/index.html`。',
            '- 冻结训练/修复协议、逐例结果、来源区间、核验和视觉记录：`artifacts/evaluations/real_red_fusion_20261118/`。','']
    (ROOT/'docs/real_red_fusion_20261118.md').write_text('\n'.join(lines),encoding='utf8')
    records=[]
    for name in ('detector_visual_selection.json','detector_material_visual_selection.json','repair_visual_selection.json'):
        if (OUT/name).exists():
            for r in read(OUT/name):
                r=dict(r)
                r['gallery_group']='真实照片检测' if name=='detector_visual_selection.json' else '素材与细线检测' if name=='detector_material_visual_selection.json' else '真实照片修复' if r['id'].startswith('real_') else '原素材修复' if r['id'].startswith('material_') else '扩展细划痕与无新增破损对照'
                records.append(r)
    groups=list(dict.fromkeys(r['gallery_group'] for r in records))
    options='<option value="">全部对比图</option>'+''.join('<option>'+html.escape(g)+'</option>' for g in groups)
    body=''.join('<article data-group="'+html.escape(r['gallery_group'])+'"><h3>'+html.escape(r['id'])+'</h3><a href="'+Path(r['path']).as_uri()+'"><img loading="lazy" src="'+Path(r['path']).as_uri()+'"></a></article>' for r in records)
    controls='<label>查看范围：<select onchange="document.querySelectorAll(\'article\').forEach(x=>x.hidden=this.value!==\'\' &amp;&amp; x.dataset.group!==this.value)">'+options+'</select></label>'
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>真实标注续训对比</title><style>body{font:16px system-ui;background:#eef1f4;color:#172033;padding:24px;max-width:1400px;margin:auto}article{background:white;padding:16px;margin:20px 0;border-radius:10px}img{max-width:100%;height:auto}p{line-height:1.7}select{font:inherit;padding:8px;max-width:100%}article[hidden]{display:none}</style><h1>真实划痕标注续训：同条件对比</h1><p>'+html.escape(review['decision'])+'</p><p>检测图：部分正例标注 / 训练前 / 旧数据续训 / 加真实标注。素材检测图另有参考与输入，请按各列标题阅读。修复图：参考（真实照片为输入） / 输入 / 训练前 / 旧数据续训 / 加真实标注。</p><p>图中 Original fusion=训练前，Replay-only=仅旧数据续训，Real labels=加入真实标注。点击图片可打开原尺寸。图册是预先规定的代表例与最差回归例复查，不代表逐张人工检查全部输出。</p>'+controls+body,encoding='utf8')
    print('REPORT_WRITTEN',flush=True)

if __name__=='__main__':main()
