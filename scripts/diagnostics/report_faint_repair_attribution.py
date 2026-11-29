"""Save the attribution decision and a standalone local evidence report."""
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.diagnostics import attribute_faint_repair as run
from scripts.diagnostics.report_legacy_renderer_development import table, fmt, pct, NAMES

OUT, read, write = run.OUT, run.read, run.write


def main():
    assert not (OUT / 'decision.json').exists()
    a = read(OUT / 'analysis.json'); p = read(OUT / 'protocol.json'); post = read(OUT / 'posthoc_paired_background.json')
    assert all(a[d]['faint']['matched_vs_legacy']['positive_gap_removed_by_support_intervention'] for d in ('r0', 'r1_matched'))
    decision = {'status': 'completed_verified_no_training', 'created_utc': run.now(),
        'main_finding': 'R0/R1细弱子集上，匹配版相对旧版的平均修复劣势，在保留可见检出像素、仅删除完整注入支持外选区后消失。支持外误选是本轮平均差距的主要可解释来源。',
        'scope': '12重复开发来源、第一训练顺序；每个R0/R1细弱子集24例；使用合成支持的顺序干预，不是可部署方法或训练提升。',
        'faint_results': {d: {'legacy_raw_mse': a[d]['faint']['arms']['legacy']['predicted']['repair']['whole_mse'],
            'matched_raw_mse': a[d]['faint']['arms']['matched']['predicted']['repair']['whole_mse'],
            'legacy_inside_support_mse': a[d]['faint']['arms']['legacy']['inside_support']['repair']['whole_mse'],
            'matched_inside_support_mse': a[d]['faint']['arms']['matched']['inside_support']['repair']['whole_mse'],
            'matched_gap_before': a[d]['faint']['matched_vs_legacy']['matched_minus_comparator_mse']['predicted'],
            'matched_gap_after': a[d]['faint']['matched_vs_legacy']['matched_minus_comparator_mse']['inside_support'],
            'matched_worse_sources_before': a[d]['faint']['matched_vs_legacy']['matched_worse_sources_before'],
            'matched_worse_sources_after': a[d]['faint']['matched_vs_legacy']['matched_worse_sources_after_support_clip']} for d in ('r0', 'r1_matched')},
        'repair_limit': '可见真值掩膜的Telea在R0细弱5/24、R1细弱4/24病例劣于不修复；R0细弱暗痕均值也变差。不能把真值修复当作误差下界，不能靠增加召回或扩大掩膜保证修复改善。',
        'research_priority': '保留匹配多绘制检出能力，优先研究注入诱发的支持外响应；旧版继续作为低误改对照。检测标签仍保留精确可见划痕，不将修复难点改标正常。',
        'new_mechanistic_evidence': ['两套细弱任务的平均差距在支持裁剪后反转；576次可见TP保持检查通过。',
            '事后配对检查：R0/R1细弱的支持外选中像素99.69%/99.73%在同模型未注入底图上未被选中；这些新增响应承载约98.8%的直接支持外改动误差。'],
        'next_question': '在不压制注入区召回的前提下，约束同一张图未注入区域的响应增量，能否减少实际可部署预测的误选？',
        'next_action': '先冻结一个同预算成对一致性小试：保持现有多绘制训练配方、初始化、样本、更新次数和阈值选择规则；候选仅在已知合成支持外约束注入后高于同模型底图参照的响应，底图分支停止梯度。保留原监督，底图预测不当真值；常规同预算分支作主要对照，旧版作附加对照。训练前必须完整登记权重、预算、主要收益和R0/R1/R2检出及修复保护条件。',
        'training_ready': False, 'training_started': False, 'product_default_changed': False, 'all_existing_checkpoints_retained': True,
        'previous_gate_preserved': '上轮全体R2的支持外加权门槛不变；本轮没有将4.979%改成通过，也未启动原负样本加权配方。成对响应约束是基于本轮新机制证据另行设计的假设。',
        'limits': a['limits'], 'analysis_sha256': run.sha(OUT / 'analysis.json')}
    write('decision.json', decision)
    write('next_experiment_brief.json', {'status': 'design_only_not_ready_to_train', 'question': decision['next_question'],
        'proposed_single_change': 'Add an outside-support one-sided consistency term comparing injected probability to detached same-model pre-injection probability; keep existing supervised losses.',
        'label_scope': 'Synthetic injection support and existing native-ignore only; base prediction is not a human normal label or scratch truth.',
        'comparison': 'Matched same-budget multi-renderer control, same initialization, order, updates and threshold-selection rule; no model download or extra annotations.',
        'primary_target': 'Reduce R0/R1 faint predicted-mask Telea error without sacrificing visible injection recall; choose feasible effect before training, from this diagnostic rather than its oracle gain as a promise.',
        'required_guardrails': ['R0/R1/R2 visible recall and precision', 'R1 overall repair benefit retained', 'R2 whole and outside repair errors', 'per-source and faint/short/thick subgroup checks'],
        'unresolved_before_training': ['loss weight and sampling frequency', 'matched update count and resource budget', 'primary effect and guardrail tolerances', 'paired augmentation and detach numerical verification'],
        'new_evidence': str((OUT / 'decision.json').relative_to(ROOT)), 'training_started': False})
    overview = []
    shared_rows = []
    for dataset, label in [('r0', 'R0 细弱'), ('r1_matched', 'R1 细弱')]:
        d = a[dataset]['faint']
        for arm in ('legacy', 'matched'):
            v = d['arms'][arm]
            overview.append([label, NAMES[arm], pct(v['predicted']['source_macro_recall']),
                fmt(v['predicted']['repair']['whole_mse']), fmt(v['inside_support']['repair']['whole_mse']), fmt(v['visible_only']['repair']['whole_mse'])])
        shared_rows.append([label, fmt(d['shared']['no_repair']['repair']['whole_mse']), fmt(d['shared']['oracle_visible']['repair']['whole_mse']),
            str(d['shared']['oracle_visible']['worse_than_input']) + '/24', fmt(d['shared']['oracle_support']['repair']['whole_mse'])])
    main_table = table(['任务（各24例）', '方法', '可见划痕召回', '原预测→Telea', '仅保留支持内选区', '仅保留可见真阳性'], overview)
    shared_table = table(['任务', '不修复', '可见真值→Telea', '真值修复反而更差', '完整渲染支持→Telea'], shared_rows)
    details = ''
    for dataset, label in [('r0', 'R0'), ('r1_matched', 'R1')]:
        rows = []
        for group in run.GROUPS:
            d = a[dataset]['groups'][group]
            for arm in run.ARMS:
                v = d['arms'][arm]
                rows.append([group, NAMES[arm], pct(v['predicted']['source_macro_recall']), fmt(v['predicted']['repair']['whole_mse']), fmt(v['inside_support']['repair']['whole_mse']), fmt(v['visible_only']['repair']['whole_mse'])])
        details += '<details><summary>' + label + '：全部三类、四模型</summary>' + table(['类型', '模型', '召回率', '原预测MSE', '支持内MSE', '可见TP MSE'], rows) + '</details>'
    terms = []
    for dataset, label in [('r0', 'R0细弱'), ('r1_matched', 'R1细弱')]:
        for arm in ('legacy', 'matched'):
            d = a[dataset]['faint']['arms'][arm]['attribution']
            terms.append([label, NAMES[arm], fmt(d['outside_removal_effect']), fmt(d['subvisible_removal_effect']), fmt(d['incomplete_visible_mask_gap']), fmt(d['oracle_vs_input'])])
    terms_table = table(['任务', '模型', '去支持外的误差下降', '再去低可见区的下降', '部分可见−完整可见', '完整可见−不修复'], terms)
    images = ''.join('<figure><figcaption>' + escape(i) + '</figcaption><a href="examples/' + i + '.png"><img loading="lazy" width="2048" height="1088" src="examples/' + i + '.png" alt="原图、输入、可见标签、原预测及不同固定掩膜下Telea结果"></a></figure>' for i in p['examples'])
    html = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>细弱划痕：检测误选与修复代价</title><style>
    *{box-sizing:border-box}body{margin:0;background:#eff3ef;color:#193a2a;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1240px;margin:auto;padding:36px 24px 64px}h1{font-size:34px;line-height:1.35;margin:12px 0}h2{font-size:24px;margin:0 0 16px}h3{font-size:18px}header{padding:24px 0}section{padding:24px;background:white;border:1px solid #d9e3db;border-radius:16px;margin:20px 0}p{margin:10px 0}.tag{font-size:13px;font-weight:700;letter-spacing:.08em;color:#54765e}.lead{font-size:20px}.muted,figcaption{font-size:14px;color:#5b6f61}.callout{padding:16px;background:#e9f4ec;border-left:4px solid #278652}.warn{background:#fbf2e1;border-left-color:#aa762c}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:11px 13px;border-bottom:1px solid #e0e7e1;text-align:left;white-space:nowrap}th{background:#f4f7f3}details{margin:16px 0}summary{font-weight:650;cursor:pointer}a{color:#176b48}figure{margin:24px 0}img{width:100%;height:auto;display:block;margin-top:8px;border-radius:8px}code{overflow-wrap:anywhere}@media(max-width:650px){main{padding:20px 12px}section{padding:16px}h1{font-size:27px}}
    </style></head><body><main><header><div class="tag">PHOTOREVIVAL · 2026-10-25 · 固定掩膜诊断</div><h1>细弱划痕的修复代价，来自哪里？</h1><p class="lead">这轮平均退步主要来自划痕范围外的选区；精确检出本身也不能保证 Telea 总是改善。</p><p>12开发来源 × R0/R1 × 细弱亮痕、细弱暗痕、短亮线 = 72例。固定四模型阈值与Telea半径3，没有训练。</p></header>
    <section><h2>关键证据：保住检出，删除支持外选区</h2><p class="callout">两套细弱任务中，匹配版原本比旧版更差的平均修复误差，经过相同的支持裁剪后均反转。裁剪没有减少任何已检出的可见注入像素。</p>__MAIN__<p>R0：匹配版相对旧版的误差差距从 +0.0762 变为 −0.0045；R1 从 +0.0723 变为 −0.0268。正值表示匹配版更差。匹配版仍更差的来源数分别从8/12降为5/12、从7/12降为2/12，不能说每张照片都解决了。</p><p class="muted">“支持”是已知合成划痕触及的完整范围，包含可见与低可见像素；“可见TP”只保留模型已经正确检出的可见像素。表中后两列使用真实部署无法取得的标签，仅用于解释；不是已训练出的收益或修复误差下界。</p></section>
    <section><h2>正确标签也会遇到修复算子的限制</h2>__SHARED__<p>可见真值修复在平均上优于不修复，但R0有5/24、R1有4/24细弱病例变差。R0细弱暗痕12例的平均误差甚至由不修复的0.5307升至真值修复的0.6178。短亮线参照中，真值修复在两套任务均为12/12改善。</p><p class="warn callout">完整渲染支持不是“越全越好”的修复掩膜：把低可见区域一并填补，细弱平均误差升至约1.878，高于不修复。检测标签仍应忠实描述可见划痕，不能为了降低修复误差把难修划痕改标正常。</p><p>部分已检出可见像素的修复误差可以低于修复全部可见像素；这反映弱损伤与Telea插值代价的取舍，不能据此要求检测器故意漏检。</p></section>
    <section><h2>下一步的具体改进方向</h2><p>优先研究<b>同图注入前后的支持外响应约束</b>：训练时，同一张底图里没有加入划痕的位置，不应因别处加入划痕而凭空多报。保留原检测监督，划痕内不施加这项约束。</p><p>补充的事后检查发现，R0/R1细弱任务的支持外选中像素中，99.69%/99.73%在同模型未注入底图上没有被选中；这些新增选区承载约98.8%的直接支持外改动误差。底图预测只是参照，不是真人正常标注。</p><p>下一小试只增加这一项约束，固定初始化、数据、更新预算及阈值规则，另设同预算控制。主要目标是减少实际预测带来的细弱误改，同时保护R0/R1/R2检出和整图修复。损失权重、更新预算与保护容差须在训练前冻结；本轮尚未开始训练。</p><p class="muted">本轮没有更改上一轮4.979%/5%的全体R2加权小试门槛。新方向依据这里的细弱归因和成对响应证据另行设计。</p><details><summary>有顺序的误差分解</summary><p>原预测相对不修复的误差 = 去支持外的效果 + 再去低可见区的效果 + 部分可见选区与完整可见标签的差距 + 完整可见标签相对不修复的代价。</p>__TERMS__<p>这些差值可能为负；总和精确相等，但分配依赖干预顺序和Telea邻域。移除支持外掩膜还可能改变划痕内插值，不能把各项当成互不相关的独立因果贡献。</p></details>__DETAILS__</section>
    <section><h2>推理前固定的六张对照图</h2><p>按来源顺序固定细弱明暗和短亮线例子，没有按结果选图。点击查看2048×1088原尺寸。</p>__IMAGES__</section>
    <section><h2>复核与文件</h2><p>复用144份R0、4份R1分数；只补140次R1推理，另8次缓存抽查。288份原预测和修复全部与此前一致；1080组掩膜/修复独立回放逐像素一致，576次裁剪保持可见TP。保留288份紧凑二值掩膜，没有新浮点分数缓存。</p><p>无下载、无新增真实标注、无历史54来源或R2重评。资源硬上限50 MB。来源重复用于开发、只有第一训练顺序，不能当作新盲测或真实照片准确率。</p><p><a href="analysis.json">全部分组与来源指标</a> · <a href="decision.json">本轮决定</a> · <a href="plan.json">冻结计划</a> · <a href="protocol.json">冻结协议</a> · <a href="verification.json">独立回放核验</a> · <a href="posthoc_paired_background.json">成对底图补充检查</a> · <a href="next_experiment_brief.json">下一小试待定稿简案</a> · <a href="../segformer_legacy_renderer_development_20261025/index.html">四模型总体对照</a></p></section>
    </main></body></html>'''
    replacements = {'__MAIN__': main_table, '__SHARED__': shared_table, '__TERMS__': terms_table, '__DETAILS__': details, '__IMAGES__': images}
    for k,v in replacements.items(): html = html.replace(k,v)
    run.store('index.html', html.encode('utf-8'))
    class Audit(HTMLParser):
        def __init__(self): super().__init__(); self.paths=[]; self.images=0; self.sections=0
        def handle_starttag(self, tag, attrs):
            attrs=dict(attrs)
            if tag=='a': self.paths.append(attrs['href'])
            if tag=='img': self.paths.append(attrs['src']); self.images+=1
            if tag=='section': self.sections+=1
    audit=Audit(); audit.feed(html)
    assert audit.images==6 and audit.sections==5 and not any(k in html for k in replacements)
    assert all('://' not in x and (OUT/x).is_file() for x in audit.paths)
    write('report_verification.json', {'static_links_passed': True, 'images': 6, 'sections': 5, 'browser_layout_verified': False,
        'analysis_sha256': run.sha(OUT/'analysis.json'), 'script_sha256': run.sha(__file__)})
    print('REPORT READY', OUT/'index.html', 'MB', round(run.size()/1e6,2))


if __name__=='__main__': main()
