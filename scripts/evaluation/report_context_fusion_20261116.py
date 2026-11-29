"""Deliver verified full-cohort comparisons with explicit evidence boundaries."""
import sys,html,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p
OUT=ROOT/'artifacts/evaluations/context_fusion_20261116';ARMS=('current','eomt','fusion','candidate')
NAMES=dict(current='SegFormer',eomt='全量EoMT',fusion='原融合',candidate='背景融合')
def pc(v):return '—' if v is None else f'{v:+.2f}%'
def ci(v):return '—' if v is None else '['+', '.join(pc(x) for x in v)+']'
def main():
    data=p.read(OUT/'repair_analysis.json');v=p.read(OUT/'independent_verification.json');review=p.read(OUT/'visual_review.json');sel=p.read(OUT/'visual_selection.json');pr=p.read(OUT/'repair_protocol.json');det=p.read(OUT/'detection_summary.json');tr=p.read(OUT/'training_complete.json')
    assert v['passed'] and tr['passed'] and tr['updates']==2500
    assert set(review['notes'])=={r['id'] for r in sel['records']}
    for r in sel['records']:assert p.sha(r['path'])==r['sha256']
    assert p.read(OUT/'repair_reproduction.json')['exact']
    groups=data['groups'];gates={}
    for scope in ('assessment','expanded96'):
        g=groups[scope];r=g['regions']['visible']
        gates[scope+'_repair_improves']=r['candidate']['case_mean_mse']<r['fusion']['case_mean_mse']
        for tone in ('light','dark'):
            z=groups[scope+'_'+tone]['regions']['visible'];gates[scope+'_'+tone+'_recall_retained']=z['candidate']['recall']>=z['fusion']['recall']
        z=g['regions']['thin'];gates[scope+'_thin_recall_retained']=z['candidate']['recall']>=z['fusion']['recall']
        for metric in ('fpr','case_mean_mae'):gates[scope+'_normal_'+metric+'_no_worse']=g['normal']['candidate'][metric]<=g['normal']['fusion'][metric]
    p.write(OUT/'acceptance.json',dict(numeric_gates=gates,numeric_all_pass=all(gates.values()),visual_pass=review['visual_pass'],promoted=False))
    lines=['# 局部背景统计融合实验（2026-11-16）','',review['conclusion'],'',
    '## 改动与控制','',
    '在现有融合模块中加入图像自身的局部亮度均值、相对周围的有符号亮度差和纹理起伏，使用7、21、63像素窗口，共9个特征，经零初始化1×1投影加入原细节分支。只增加144个参数，总计38,626。原融合已经具有多尺度邻域特征，本实验检验显式局部统计是否有额外收益，不声称原版完全不看背景，也不是对文献算法的逐项复现。',
    '', '窗口均值包含受损像素，并非推理时可获得的干净背景真值。训练前原模块参数及输出完全一致，新增分支梯度非零；正式训练从相同原始初始化重新开始，样本/顺序/2500步/学习率/损失/精度与原融合保持一致。两个检测器全状态前后校验不变。只训练融合，不重训SDXL。额外参数与特征共同改变，不能单独归因于某一个统计量。','',
    '## 评测范围与隔离','',
    '384个检测输入：原250素材、6历史细线控制、8真实照片，加上一轮已建立的96稀疏素材细痕和24原样照片。378例接入修复；历史6细线只用于检测诊断。原250与扩展96分别报告，不能合成一个泛化分数。仅原10来源校准正常误检预算；原19来源167例单列，扩展24来源不用于阈值选择。近期训练来源分离，但照片和素材均有历史开发接触，不能称盲测。本轮没有新增消耗保留照片。',
    '', '原250包含123例/28来源/39,625个规则细痕像素；扩展96绑定24照片与24已知素材，各有亮/暗×两档透明度。细痕为上一轮固定形态代理标签，不是完整人工标注。短碎片、弯曲网络、与大片磨损粘连的细线可能遗漏。部分扩展痕迹落在装裱边缘，稀疏小区域比例波动较大。沿用原标签和可信正常区域，不按本轮结果改样本。',
    '', '全部检测使用原生512窗口、步长384；历史SegFormer与EoMT各自精度/预处理设置复现。三个原模型的384组掩膜逐像素一致，四个模型推理前后状态不变。候选仅以原10来源正常误检预算定阈值。修复使用同一SDXL Inpainting＋全素材LoRA，CFG=1、长边1024、strength=0.95、实际28步、seed=42，只在自动掩膜内写回，没有真值掩膜参与推理。',
    '', f"378份候选结果：{v['fresh_repairs']}次新实际修复，{v['empty_passthroughs']}份新空掩膜直通，{v['exact_mask_reuse']}份与已有自动掩膜逐像素相同而复用；1134份对照输出均核查参数、输入、掩膜、记录与输出哈希。另2个旧融合修复探针逐像素复现。全部输出重算误差和掩膜外不变，原三个模型的旧指标精确复现。",'',
    '## 检测与修复主结果','','召回为可见破损像素汇总；MSE是同一区域逐例等权RGB均方误差（0–255尺度），正常MAE为逐例等权绝对误差。百分比变化为误差相对变化，负值更好，不是修复成功率。','',
    '| 范围 | 模型 | 召回 | 可见MSE | 正常误检 | 正常MAE |','|---|---|---:|---:|---:|---:|']
    for key in ('original250','assessment','expanded96','identity24'):
        g=groups[key]
        for arm in ARMS:
            r=g['regions'].get('visible');n=g['normal'][arm]
            lines.append(f"| {key} ({g['cases']}例/{g['sources']}来源) | {NAMES[arm]} | "+(f"{100*r[arm]['recall']:.2f}% | {r[arm]['case_mean_mse']:.3f}" if r else '— | —')+f" | {100*n['fpr']:.6f}% | {n['case_mean_mae']:.6f} |")
    lines+=['','### 相对原融合的配对变化','','| 范围 | 可见MSE变化/来源聚类95%区间 | 正常MAE变化/区间 | 破损更好/更差/相同 | 两项都不差 |','|---|---|---|---|---:|']
    for key in ('original250','assessment','expanded96','original250_light','original250_dark','assessment_light','assessment_dark','expanded96_light','expanded96_dark','expanded_low','expanded_high'):
        g=groups[key];r=g['regions']['visible']['comparisons']['fusion'];n=g['normal_comparisons']['fusion'];ct=r['counts']
        lines.append(f"| {key} | {pc(r['change_pct'])} / {ci(r['bootstrap_mse']['relative_pct95'])} | {pc(n['change_pct'])} / {ci(n['bootstrap']['relative_pct95'])} | {ct.get('damage_better',0)}/{ct.get('damage_worse',0)}/{ct.get('damage_equal',0)} | {ct['both_no_worse']} |")
    lines+=['','区间按照片来源聚类重抽样10,000次，保留同来源条件相关性。它描述这批开发来源的波动，不涵盖新素材、真实破损或历史训练接触的不确定性。','',
    '### 细痕、亮暗、对比与宽度','','| 范围/区域 | 有效例/来源/像素 | 原融合召回 | 背景融合召回 | 修复MSE变化比原融合 |','|---|---:|---:|---:|---:|']
    for key in ('original250','assessment','expanded96'):
        for region in ('thin','thin_light','thin_dark','thin_lowcontrast','thin_highcontrast','thin_width_le3','thin_width_3to6','thin_width_gt6_fragment'):
            r=groups[key]['regions'].get(region)
            if r:lines.append(f"| {key}/{region} | {r['cases']}/{r['sources']}/{r['pixels']} | {100*r['fusion']['recall']:.2f}% | {100*r['candidate']['recall']:.2f}% | {pc(r['comparisons']['fusion']['change_pct'])} |")
    lines+=['','### 历史6细线控制','','该组只有4个来源，不能替代以上123例与新增96例。','']
    lines+=['| 模型 | 历史细线召回 | 正常误检 |','|---|---:|---:|']
    for arm in ARMS:
        z=det['legacy6'][arm];lines.append(f"| {NAMES[arm]} | {100*z['recall']:.2f}% | {100*z['normal_fpr']:.6f}% |")
    lines+=['','### 剩余破损与正常误修','','残留定义为相对参考的最大RGB误差≥24；低于阈值不等于语义修复成功。漏检和已选中残留分别统计，正常误修仅统计可信未改动区域。','',
    '| 范围 | 模型 | 漏检像素 | 漏检且残留 | 检出但残留 | 正常误修≥24像素 | 不确定区域选中 |','|---|---|---:|---:|---:|---:|---:|']
    for key in ('original250','assessment','expanded96'):
        g=groups[key]
        for arm in ARMS:
            r=g['regions']['visible'][arm];n=g['normal'][arm];lines.append(f"| {key} | {NAMES[arm]} | {r['missed']} | {r['missed_residual']} | {r['selected_residual']} | {n['harm24']} | {n['ignored_selected']} |")
    native_count=sum(not r['id'].endswith('__whole') for r in sel['records'])
    lines+=['','## 视觉复核与决定','',review['detail'],'',f"预定数值门槛通过{sum(gates.values())}/{len(gates)}项；完整逐项结果见acceptance.json。门槛使用点估计，同时须结合上面的来源区间与视觉检查，数值达标不自动等于质量通过。",'',f"共复核{native_count}个原生256像素裁片，另补8张真实照片整图缩览；固定6素材、全部8真实、扩展每来源稳定哈希代表及24原样，加上预定最差回退与正常密集区域。完整选择、位置、图像哈希和逐项观察见visual_selection.json与visual_review.json。",'',
    '## 交付','', '- [完整逐例比较](../artifacts/evaluations/context_fusion_20261116/comparison.html)', '- [机器可读完整分析](../artifacts/evaluations/context_fusion_20261116/repair_analysis.json)', '- [独立核验](../artifacts/evaluations/context_fusion_20261116/independent_verification.json)', '', '研究权重保留在D:/PhotoRevivalData/experiments/context_fusion_20261116/endpoint.pt。未替换生产模型、默认阈值或修复参数，没有自动延长训练。']
    doc=ROOT/'docs/context_fusion_20261116.md';doc.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    def url(path):
        try:value=os.path.relpath(path,OUT).replace('\\','/')
        except ValueError:value=Path(path).resolve().as_uri()
        return html.escape(value,quote=True)
    cards=[]
    for c in pr['cases']:
        lin=pr['lineage'][c['id']];imgs=[('输入',c['input'])]
        if 'target' in c:imgs.append(('参考',c['target']))
        imgs += [(NAMES[a],lin[a]['output']) for a in ARMS[:-1]]+[(NAMES['candidate'],str(OUT/'repair'/c['id']/'candidate.png'))]
        figs=''.join(f'<figure><a href="{url(path)}"><img loading="lazy" src="{url(path)}"></a><figcaption>{name}</figcaption></figure>' for name,path in imgs)
        masks=' '.join(f'<a href="{url(lin[a]["mask"])}">{NAMES[a]}掩膜</a>' for a in ARMS[:-1])+f' <a href="{url(lin["candidate_mask"])}">背景融合掩膜</a>'
        cards.append(f'<section><h2>{html.escape(c["id"])}</h2><p>{html.escape(c.get("source") or c["id"])} · {c["scope"]}</p><div>{figs}</div><p>{masks}</p></section>')
    page='<!doctype html><meta charset="utf-8"><title>局部背景融合完整对比</title><style>body{font:16px system-ui;margin:24px;background:#eee;color:#222}section{background:white;padding:16px;margin:20px 0}div{display:flex;gap:8px;flex-wrap:wrap}figure{margin:0;flex:1;min-width:150px;max-width:330px}img{width:100%}h2{font-size:18px}</style><h1>局部背景融合 · 378例完整对比</h1><p>'+html.escape(review['conclusion'])+'</p><p>点击图片查看原尺寸。真实照片没有干净参考；素材合成配对开发集不是盲测。</p>'+''.join(cards)
    (OUT/'comparison.html').write_text(page,encoding='utf-8')
    p.write(OUT/'completion.json',dict(passed=True,updates=2500,detections=384,repairs=378,baselines=1134,visual_crops=native_count,real_overviews=8,report=str(doc),report_sha256=p.sha(doc),gallery_sha256=p.sha(OUT/'comparison.html'),production_changed=False))
    print(str(doc),flush=True)
if __name__=='__main__':main()
