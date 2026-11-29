"""Publish only complete expanded detection+repair audits and recorded visual review."""
import sys,html,re,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p
from scripts.evaluation.preview_thin_expansion_20261116 import board
OUT=p.OUT;ARMS=p.ARMS
NAMES=dict(current='当前SegFormer',eomt='全量EoMT',fusion='融合')
LABELS=dict(thin='全部规则细痕',thin_light='亮色细痕',thin_dark='暗色细痕',thin_lowcontrast='可见变化24–47',thin_highcontrast='可见变化≥48',thin_width_le3='估计宽度≤3px',thin_width_3to6='估计宽度>3至6px',thin_width_gt6_fragment='碎片宽度估计>6px')
def pct(x):return '—' if x is None else f'{100*x:.2f}%'
def ci(x):return '—' if x is None else f'[{x[0]:+.2f}%, {x[1]:+.2f}%]'
def region_table(g):
    lines=['| 分项 | 有效例/来源 | 像素 | 当前召回 | EoMT召回 | 融合召回 | 融合修复误差比当前 | 比EoMT |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,label in LABELS.items():
        if key not in g['regions']:continue
        r=g['regions'][key];changes=[r['comparisons'][a]['case_mean_mse_change_pct'] for a in ('current','eomt')]
        lines.append(f"| {label} | {r['cases']}/{r['sources']} | {r['pixels']:,} | "+' | '.join(pct(r[a]['recall']) for a in ARMS)+' | '+' | '.join('—' if v is None else f'{v:+.2f}%' for v in changes)+' |')
    return lines
def main():
    old=p.read(OUT/'existing_analysis.json');new=p.read(OUT/'new_analysis.json');v=p.read(OUT/'independent_verification.json');review=p.read(OUT/'visual_review.json');sel=p.read(OUT/'new_visual_selection.json');es=p.read(OUT/'existing_visual_selection.json')
    required={r['id'] for r in es+sel['damage']+sel['identity']+sel['supplementary_normal']};assert set(review['notes'])==required
    assert v['passed'] and v['new_outputs']==360 and v['existing_outputs']==750
    assert p.read(OUT/'donor_lineage_audit.json')['passed'] and p.read(OUT/'donor_lineage_audit.json')['donors']==24
    assert p.read(OUT/'existing_reproduction_audit.json')['passed']
    assert p.read(OUT/'repair_reproduction.json')['exact'] and p.read(OUT/'detector_reproduction.json')['all_three_masks_exact']
    for path,h in p.read(OUT/'existing_visual_verification.json')['hashes'].items():assert p.sha(path)==h
    text=['# 扩展细痕检测与修复评测（2026-11-16）','',review['conclusion'],'',
        '## 这次补足了什么','',
        '原6组历史程序细线仅覆盖4个照片来源，旧97.05%不能概括用户素材细痕能力。本轮不改模型、不改阈值、不训练，将两个不同分布分别评测，不混成一个“细划痕准确率”。原250例全破损及真实照片结论仍见[此前完整修复评测](fusion_repair_cfg1_20261116.md)；本轮独立重算原全体指标一致，以下细痕分项不会替代全破损结果。','',
        '- 原250素材输入全部保留：独立重核750份已有修复输出，在其中123例、28来源的39,625个可见细长像素上分项统计；其余破损继续属于破损，不作为正常负例。',
        '- 新增24照片来源、24种原素材细痕，亮/暗×原透明度0.5/1.0，共96破损输入，再加24原样输入；三个检测器共360份匹配结果。96例共37,915个可见细痕像素，单例最少7、中位247.5、最多3,838；22例不足100像素，其中5例不足20。这些稀疏小区域的逐例比例容易波动，因此同时报告像素汇总和逐例平均，不单看一个百分比。',
        f"- 新增{v['fresh_repairs']}次实际修复、{v['empty_mask_passthroughs']}份空掩膜直通，另1份旧融合修复探针逐像素复现；新旧合计1110份主输出完成核验。原6组历史控制仅作背景记录，没有混入新分数。",'',
        '新增照片：建筑8、户外7、单人肖像5、其他4。这里只按照片内容分类，没有独立的人脸/头发区域人工标注，不能据此声称每类局部背景均已充分覆盖。部分痕迹落在照片装裱边缘（如000728代表裁片），保留并明确记录，不能把这些结果都解释成图像主体内部修复能力。','',
        '## 数据、形态标签和隔离','',
        '细痕定义在1024工作尺度：可见变化maxRGB≥24；8连通域面积≥20、骨架长度≥20、协方差长短轴比≥4、面积/骨架长度≤6像素、骨架局部宽度90分位≤8、骨架长度/主轴长度≤1.5。原250例按该规则筛出细长区域，存在短细磨痕、弯线和断续痕，不能全部叫作完整长划痕。这是可复核的形态代理标签，不是完整人工细划痕真值；很短、交叉网络、复杂弯曲及与大片磨损粘连的细线可能被排除。',
        '', '初版形态规则在预测前视觉检查发现细长但枝状的大片磨损混入，v2增加骨架/主轴约束。v1清单保留，未看检测结果来改标签。新对照从原素材alpha≥32的同类组件提取，保持位置、像素尺度与原透明度，不画线、不扩张、不平滑；使用白/黑叠加、两档透明度，实际可见区域由输入与参考差分确定。形态提取截断了部分淡边并去掉其他磨损，因此新集是稀疏受控细痕，不能等同未经处理的真实照片破损。',
        '', '亮暗分项采用实际像素亮度变化方向；强弱分项采用实际maxRGB变化24–47/≥48，不能与透明度0.5/1.0条件混为一谈。宽度按可见连通域面积/骨架估计；6个新案例共72像素在很短碎片中估计>6，另列碎片桶，不误计入3–6。模型输入和主要细痕结果未改变。',
        '', '24个参考来源与近期检测器显式微调样本、SDXL LoRA训练来源及原29评测来源的来源ID/内容组分离；pHash≤6筛查没有候选冲突，但不能排除所有裁剪/同场景异版。参考按内容类型均衡和稳定哈希排序，在预测前检查36个候选；排除明显划痕、版画、非普通照片和多图拼贴等5个候选后取前24。参考外缘48像素不计可信正常，允许轻微原有颗粒/细迹。',
        '', '历史61保留来源中，24个进入本轮模型评测、12个仅做候选视觉复核、25个本轮未视觉复核或模型评测。原transfer账本的37remaining只代表未模型评测，另有reserve_accounting_amendment明确区分12个已复核来源，不能把这37个全部称为未接触保留集。它们均有历史引用，初始化/预训练接触史无法完全排除，因此不称新盲测。24种破损素材也已知；一照片绑定一素材、各有4条件，96例不是96个独立照片/素材组合。新旧差异同时含照片来源、稀疏程度和形态提取变化，不单独归因于泛化或密度。','',
        '## 固定推理与验证','',
        '当前SegFormer、全量EoMT及融合权重/阈值原样固定，检测原生512窗口/步长384。全部新360掩膜重新推理并按固定阈值核对；三个模型全状态前后摘要相同。修复为原SDXL Inpainting＋最新全素材LoRA，CFG1、长边1024、strength0.95、实际28步、seed42，BF16 UNet/FP32 VAE，仅自动掩膜内写回，无真值引导推理。',
        '', '原合并入口因EoMT的Transformers版本覆盖修复依赖，在任何新修复前加载失败；保留原入口及明确amendment，修复v2独立进程恢复原SDXL依赖。旧融合探针逐像素复现通过后才进行新批次。所有主输出哈希、输入、掩膜、阈值、实际步数和掩膜外不变均核查；素材合成使用独立公式逐像素重组一致。','',
        '## 原250例内部细痕','']+region_table(old['groups']['all'])+['','### 原19来源单列','']+region_table(old['groups']['assessment'])+['','## 新96例稀疏素材细痕','']+region_table(new['groups']['all_damage'])
    text+=['','### 新集亮暗与合成强度条件','','| 条件 | 例数 | 当前召回 | EoMT召回 | 融合召回 | 融合修复误差比当前 | 比EoMT |','|---|---:|---:|---:|---:|---:|---:|']
    for key in ('light','dark','low','high','light_low','light_high','dark_low','dark_high'):
        g=new['groups'][key];r=g['regions']['thin'];text.append(f"| {key} | {g['cases']} | "+' | '.join(pct(r[a]['recall']) for a in ARMS)+' | '+' | '.join(f"{r['comparisons'][a]['case_mean_mse_change_pct']:+.2f}%" for a in ('current','eomt'))+' |')
    text+=['','召回率为像素汇总；修复变化为逐例等权细痕MSE均值相对变化，负值更好，均不是修复成功率。缺少该细痕分项的案例不进入其分母，表中明确有效例/来源数。完整逐例、逐图平均召回和像素加权误差保存在JSON。','',
        '### 相比未修复输入','','| 范围 | 模型 | 输入细痕MSE | 修复细痕MSE | 相比输入变化 |','|---|---|---:|---:|---:|']
    for label,data,g in [('原250中的细痕',old,old['groups']['all']),('新96细痕',new,new['groups']['all_damage'])]:
        rr=[r['regions']['thin'] for r in data['cases'] if 'thin' in r['regions']]
        input_mean=sum(r['input_sse']/(3*r['pixels']) for r in rr)/len(rr)
        for a in ARMS:
            output_mean=g['regions']['thin'][a]['case_mean_mse']
            text.append(f'| {label} | {NAMES[a]} | {input_mean:.3f} | {output_mean:.3f} | {100*(output_mean/input_mean-1):+.2f}% |')
    text+=['','上表输入和输出均按同一有效案例等权平均，避免用像素加权输入误差与逐例平均输出误差混比。误差下降仍不等于所有细痕已经消失。','',
        '## 正常保护','','| 范围 | 模型 | 可信正常误检率 | 正常MAE（0–255） | ≥24误修像素 | 不确定区域选中像素 |','|---|---|---:|---:|---:|---:|']
    for label,g in [('原250',old['groups']['all']),('新96破损',new['groups']['all_damage']),('新24原样',new['groups']['identity'])]:
        for arm in ARMS:
            n=g['normal'][arm];text.append(f"| {label} | {NAMES[arm]} | {100*n['fpr']:.6f}% | {n['case_mean_mae']:.6f} | {n['harm24']:,} | {n['ignored_selected']:,} |")
    text+=['','| 正常保护范围 | 融合对照 | 正常MAE变化 | 来源聚类95%区间 |','|---|---|---:|---|']
    for label,g in [('新96破损',new['groups']['all_damage']),('新24原样',new['groups']['identity'])]:
        for a,z in g['normal_comparisons'].items():
            absolute=z['bootstrap_mae']['mean_difference_95']
            text.append(f"| {label} | {NAMES[a]} | {z['case_mean_mae_change_pct']:+.2f}% | 相对{ci(z['bootstrap_mae']['relative_change_pct_95'])}；绝对[{absolute[0]:+.7f}, {absolute[1]:+.7f}] |")
    text+=['','正常误检分母为参考可信且不受合成影响的区域；不确定区包括淡变化和被排除的参考区域，不把它们全算正确或全算错误。正常误差均值很小仍可能掩盖局部错误，近零基数不宜只看百分比。原样参考有轻微旧迹，因此这里测的是对既有内容的保护，不是人工真实正常金标准。原样EoMT的基数尤其小，部分来源重采样为零，故该对照不报相对区间，用绝对误差及误修像素理解。','',
        '## 逐图与来源聚类区间','','| 范围 | 模型 | 像素召回 | 逐图平均召回 | 逐图平均细痕MSE |','|---|---|---:|---:|---:|']
    for label,g in [('原250细痕',old['groups']['all']),('原19来源细痕',old['groups']['assessment']),('新96细痕',new['groups']['all_damage'])]:
        r=g['regions']['thin']
        for a in ARMS:text.append(f"| {label} | {NAMES[a]} | {pct(r[a]['recall'])} | {pct(r[a]['case_mean_recall'])} | {r[a]['case_mean_mse']:.3f} |")
    text+=['','| 范围 | 融合对照 | 细痕MSE变化95%区间 | 逐例改善/变差/相等 | 细痕与正常均不变差 |','|---|---|---:|---:|---:|']
    for label,g in [('原250细痕',old['groups']['all']),('原19来源细痕',old['groups']['assessment']),('新96细痕',new['groups']['all_damage'])]:
        for a,z in g['regions']['thin']['comparisons'].items():
            c=z['counts'];text.append(f"| {label} | {NAMES[a]} | {ci(z['bootstrap_mse']['relative_change_pct_95'])} | {c.get('damage_better',0)}/{c.get('damage_worse',0)}/{c.get('damage_equal',0)} | {c['both_no_worse']} |")
    uncertainty=p.read(OUT/'new_detection_uncertainty.json')
    current_ci=uncertainty['current']['pixel_recall_difference_pp_95'];eomt_ci=uncertainty['eomt']['pixel_recall_difference_pp_95']
    macro_ci=new['groups']['all_damage']['regions']['thin']['comparisons']['current']['bootstrap_recall']['mean_difference_95']
    text+=['',f"新96例的像素汇总召回率差（融合减对照）来源聚类95%区间：对当前[{current_ci[0]:+.2f}, {current_ci[1]:+.2f}]个百分点，对EoMT[{eomt_ci[0]:+.2f}, {eomt_ci[1]:+.2f}]个百分点。前者跨零；但按每图等权，融合比当前的平均召回差95%区间为[{100*macro_ci[0]:+.2f}, {100*macro_ci[1]:+.2f}]个百分点，未跨零，提示逐图细痕保留能力存在退步。两种统计权重不同，不能以像素汇总区间跨零掩盖逐图下降；修复误差是否变差需单独看上面的MSE区间。",'',
        '来源聚类重采样10000次，seed20261116；同来源各条件共同重采样。这是重复开发的探索性区间，不能消除历史选择偏差，也不证明语义还原正确。','',
        '## 残留归因','','| 范围 | 模型 | 漏检像素 | 检出但仍误差≥24 | 已低于24 |','|---|---|---:|---:|---:|']
    for label,g in [('原250细痕',old['groups']['all']),('新96细痕',new['groups']['all_damage'])]:
        for a in ARMS:
            z=g['regions']['thin'][a];text.append(f"| {label} | {NAMES[a]} | {z['missed']:,} | {z['selected_residual']:,} | {z['below24']:,} |")
    text+=['','低于24是像素误差条件，不是视觉成功。漏检区因仅掩膜内写回而不改变；检出后的残留和正常结构误修仍必须单列。','',
        '## 视觉检查与交付','',f"逐来源检查原250集的28个代表裁片；新集检查{len(sel['damage'])}个预定代表/回归裁片和全部24原样控制裁片。新破损代表按来源内稳定哈希选取，再加入两对照各3个破损回归和正常误修案例；裁片按真值细痕密度选取，原样控制按三臂选区并集密度选取。另检查{len(sel['supplementary_normal'])}个正常误修重点裁片，以自动选区并集与可信正常区域交集的密度定位，避免细痕中心裁片漏掉附近误修。非盲定性检查，不等于逐像素人工标注全部案例。",'',review['visual_summary'],'',
        '[完整图片对照](../artifacts/evaluations/thin_expansion_20261116/v2/comparison.html) · [逐例视觉记录](../artifacts/evaluations/thin_expansion_20261116/v2/visual_review.json) · [新集指标](../artifacts/evaluations/thin_expansion_20261116/v2/new_analysis.json) · [原250分项指标](../artifacts/evaluations/thin_expansion_20261116/v2/existing_analysis.json)','']
    report=ROOT/'docs/thin_expansion_20261116.md';report.write_text('\n'.join(text),encoding='utf-8')
    gallery(old,new,review)
    for r in es+sel['damage']+sel['identity']+sel['supplementary_normal']:assert p.sha(r['path'])==review['hashes'][r['id']]
    completion=dict(completed=True,training=False,production_changed=False,quality_accepted=review['quality_accepted'],existing_cases=250,new_cases=120,new_photo_sources=24,new_donors=24,old_repair_outputs_verified=750,new_repair_outputs_verified=360,actual_new_inferences=v['fresh_repairs'],empty_mask_passthroughs=v['empty_mask_passthroughs'],reviewed=len(required),report_sha256=p.sha(report),gallery_sha256=p.sha(OUT/'comparison.html'))
    p.write(OUT/'completion.json',completion);p.write(OUT/'task_status.json',dict(stage='completed_research_only',completion=completion))
    ap=ROOT/'AGENTS.md';content=ap.read_text(encoding='utf-8');entry='- Expanded fine-mark evaluation complete (2026-11-16): `docs/thin_expansion_20261116.md`;all250 re-audited750 repairs,123cases/28sources/39625 operational thin pixels;24 additional recent-training-disjoint historical-reserve sources x24 user donors x4tone/alpha conditions=96 +24identity,360 matched outputs. Frozen3detectors+SDXL CFG1/1024. Source-cluster intervals,normal protection,residual attribution,visual decisions in report. Old6controls only4sources;97.05% must not generalize.24 reserve sources model-evaluated,12 review-only,25 not reviewed/evaluated this round;known donors/historical exposure,no blind claim,no training/tuning/promotion.\n\n'
    if entry not in content:ap.write_text(content.replace('# Project training conventions\n\n','# Project training conventions\n\n'+entry,1),encoding='utf-8')
    state=ROOT/'docs/research_mainline.json';s=p.read(state);s['thin_expansion_20261116']=dict(report=str(report),**completion);p.write(state,s);print(p.json.dumps(completion))
def gallery(old,new,review):
    oldcs={c['id']:c for c in p.read(p.REP/'protocol.json')['cases']};newcs={c['id']:c for c in p.read(OUT/'cases.json')};inv={r['id']:r for r in p.read(OUT/'morphology_inventory.json')};cards=[]
    for scope,data,cs in [('existing',old,oldcs),('new',new,newcs)]:
        for r in data['cases']:
            c=cs[r['id']];d=p.REP/c['id'] if scope=='existing' else OUT/'new'/c['id'];truth=p.mask(inv[c['id']]['thin']) if scope=='existing' else p.mask(c['visible']);path=board(c,d,truth,scope=='existing')
            reg=r['regions'].get('thin');stats='；'.join(NAMES[a]+': '+('细痕MSE '+f"{reg[a]['sse']/(3*reg['pixels']):.2f}" if reg else '本例无规则细痕')+' / 正常MAE '+f"{r['normal'][a]['absolute_error_sum']/(3*r['normal_pixels']):.6f}" for a in ARMS)
            links=' / '.join([f'<a href="{html.escape(Path(c[k]).as_uri())}">{label}</a>' for k,label in [('target','完整参考'),('input','完整输入')]]+[f'<a href="{html.escape((d/(a+".png")).as_uri())}">{NAMES[a]}完整图</a>' for a in ARMS]+[f'<a href="{html.escape((d/(a+"_mask.png")).as_uri())}">{NAMES[a]}检测区域</a>' for a in ARMS])
            note=review['notes'].get(c['id'],'未列入预定人工视觉检查；数值与输出已核验。')
            normal_id=c['id']+'__normal'
            if normal_id in review['notes']:
                detail=(OUT/'visuals'/normal_id/'native.png').relative_to(OUT).as_posix()
                links+=f' / <a href="{detail}">正常误修重点裁片</a>'
                note+=' 正常区域复核：'+review['notes'][normal_id]
            cards.append(f'<article data-scope="{scope}" data-tone="{r["tone"]}" data-thin="{int(reg is not None)}"><h3>{html.escape(c["id"])}</h3><p>{html.escape(str(r["source"]))} · {scope} · {r.get("strength") or "原素材"}</p><p>{stats}</p><div class="pan"><img loading="lazy" src="{Path(path).relative_to(OUT).as_posix()}"></div><p>{html.escape(note)}</p><p>{links}</p></article>')
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>扩展细痕评测</title><style>body{font:16px/1.7 system-ui;background:#f3f5f7;color:#172333;margin:24px}main{max-width:1560px;margin:auto}article{padding:18px;background:white;margin:20px 0;border-radius:12px}select,input{padding:9px;margin:5px;border:1px solid #aaa;border-radius:6px}.pan{overflow:auto}img{max-width:none}nav{position:sticky;top:0;background:#f3f5f7;padding:8px}a{color:#145cad}small{color:#596675}</style><main><h1>扩展细痕：当前检测器 / EoMT / 融合</h1><p>原250例＋新96破损与24原样对照；同一SDXL LoRA、CFG1、1024。裁片依次为参考、输入、原集细痕标签（新集无此列）、当前、EoMT、融合。保留原像素，可横向滚动。</p><p>SUMMARY</p><small>形态代理标签不是完整人工真值；新集是提取原素材后的稀疏控制，有历史曝光，不是盲测。无规则细痕不等于没有破损。细痕MSE越低越好，正常MAE越低越好。</small><nav><select id="scope"><option value="">全部370例</option value="existing">原250</option><option value="new">新增120</option></select><select id="tone"><option value="">全部亮暗</option value="light">亮色</option><option value="dark">暗色</option><option value="identity">原样控制</option></select><select id="thin"><option value="">全部形态</option value="1">含规则细痕</option><option value="0">无规则细痕</option></select><input id="q" placeholder="搜索照片或素材编号"><span id="count"></span></nav>CARDS<script>const ids=['scope','tone','thin'];function filter(){let n=0;const q=document.getElementById('q').value.toLowerCase();document.querySelectorAll('article').forEach(a=>{const ok=ids.every(k=>!document.getElementById(k).value||a.dataset[k]===document.getElementById(k).value)&&a.textContent.toLowerCase().includes(q);a.hidden=!ok;n+=ok});document.getElementById('count').textContent=n+'例'}document.querySelectorAll('select,input').forEach(x=>x.addEventListener('input',filter));filter();</script></main></html>'''.replace('SUMMARY',html.escape(review['conclusion'])).replace('CARDS',''.join(cards))
    (OUT/'comparison.html').write_text(page,encoding='utf-8');assert page.count('<article ')==370
    for target in re.findall(r'src="([^"]+)"',page):assert (OUT/target).exists()
if __name__=='__main__':main()
