"""Write the decision and small standalone report for the completed study."""
from datetime import datetime, timezone
from html import escape
from html.parser import HTMLParser
import hashlib
import json
from pathlib import Path
import shutil
import statistics

ROOT = Path(__file__).resolve().parents[2]
REL = 'artifacts/evaluations/segformer_cross_renderer_development_20261025'
OUT = ROOT / REL
PRIOR = ROOT / 'artifacts/evaluations/segformer_retention_feasibility_20261025'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def table(headings, rows):
    return '<div class="scroll"><table><thead><tr>' + ''.join('<th>' + escape(str(x)) + '</th>' for x in headings) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + escape(str(x)) + '</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def run():
    assert not (OUT / 'decision.json').exists()
    a = read(OUT / 'analysis.json'); p = read(OUT / 'protocol.json'); plan = read(OUT / 'plan.json')
    assert not a['decision']['eligible_to_design_one_matched_pilot'], 'Reassess narrative if results differ'
    r1, r2 = a['r1_matched'], a['r2_withheld']
    old = read(PRIOR / 'analysis.json')
    concentration = sorted(r2['source_rows'], key=lambda r: r['outside_mse_delta'])
    leaders = concentration[:2]
    posthoc = {'scope': 'Post-hoc description only; all12 sources remain in primary metrics; no coefficient/threshold selection.',
        'all12_mean_outside_mse_delta': statistics.mean(r['outside_mse_delta'] for r in concentration),
        'two_largest_improving_sources': [{'source_id': r['source_id'], 'outside_mse_delta': r['outside_mse_delta']} for r in leaders],
        'remaining10_mean_outside_mse_delta': statistics.mean(r['outside_mse_delta'] for r in concentration[2:]),
        'r0_groups_by_whole_mse_increase': sorted([{'group': g,
            'recall_delta_pp': 100 * (d['matched']['source_macro_recall'] - d['control']['source_macro_recall']),
            'whole_mse_delta': d['matched']['repair']['whole_mse'] - d['control']['repair']['whole_mse']} for g, d in old['groups'].items()], key=lambda x: -x['whole_mse_delta']),
        'r1_faint': {g: r1['groups'][g] for g in ('faint_bright', 'faint_dark')}}
    write(OUT / 'posthoc_error_concentration.json', posthoc)
    decision = {'schema': 'cross-renderer-development-decision-v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'completed_no_training', 'criteria_unchanged': True, 'frozen_gate_result': a['decision'],
        'retain': '现有几何匹配多绘制候选及完整收益/退步证据；R1/R2的检出收益值得保留。',
        'do_not_promote': 'R0已有回退；R1支持外误改/精确率仍差；R2平均支持外改善由少数来源贡献。12开发来源一个训练顺序不足以替换主线。',
        'training_decision': '当前支持外难负样本加权小试不启动；预设R2删除新增支持外响应的整图改善门槛为5%，实际4.9792386%。',
        'near_gate_interpretation': '4.979%与5%的差距不能证明方法科学上无效；这里遵守事先设定的工程启动规则，不能事后调门槛、挑来源或追加种子追过线。',
        'next_question': '原R0任务回退和R1细弱划痕误改，主要来自掩膜错误，还是Telea对正确检出弱损伤的修改代价？',
        'next_action': '先对原12开发来源R0/R1的faint_bright、faint_dark、short_bright做一次固定掩膜修复归因：现有预测、已知可见注入真值、不修复；固定Telea3。只读现有数据，R1输入按已冻结生成规则重放，流式指标，不重跑检测器、不训练。',
        'next_action_scope': '该归因只决定下一训练应着重掩膜还是修复目标；真值掩膜仍只是合成诊断，不能用于真实推理或冒充模型效果。',
        'next_action_not_executed': True, 'new_real_annotations': 0, 'training_updates': 0,
        'main_candidate_changed': False, 'production_default_changed': False,
        'historical54_role': 'regression_only_not_scored_this_run',
        'report': REL + '/index.html', 'analysis': REL + '/analysis.json'}
    write(OUT / 'decision.json', decision)
    names = {'frozen': '冻结原生基线', 'control': '同预算常规续训', 'matched': '几何匹配多绘制'}
    f = lambda x: f'{x:.6f}'
    main = []
    for label, values in [('原R0（复用）', old['damaged']), ('匹配外观R1（新评估）', r1['selected']), ('未训练绘制R2（新评估）', r2['selected'])]:
        for arm, c in values.items():
            main.append([label, names[arm], p['checkpoints'][arm]['threshold'], f"{c['source_macro_recall']*100:.3f}%", f"{c['pixel_precision']*100:.3f}%", f(c['repair']['whole_mse']), f(c['repair']['outside_mse'])])
    controls = [[names[arm], old['controls'][arm]['counts']['fp'], f(old['controls'][arm]['repair']['whole_mse'])] for arm in names]
    common = []
    for label, d in [('R1', r1), ('R2', r2)]:
        for arm, c in d['common039_detection_only'].items():
            common.append([label, names[arm], f"{100*c['source_macro_recall']:.3f}%", f"{100*c['pixel_precision']:.3f}%"])
    source_rows = [[r['source_id'], f"{r['recall_delta_pp']:+.3f}", f"{r['whole_mse_delta']:+.6f}", f"{r['outside_mse_delta']:+.6f}"] for r in r2['source_rows']]
    groups = []
    for label, d in [('R1', r1), ('R2', r2)]:
        for group, values in d['groups'].items():
            c, m = values['control'], values['matched']
            groups.append([label, group, f"{100*c['source_macro_recall']:.2f}%", f"{100*m['source_macro_recall']:.2f}%", f(c['repair']['whole_mse']), f(m['repair']['whole_mse'])])
    interventions = []
    for label, d in [('R1', r1), ('R2', r2)]:
        interventions.append([label, '多绘制实际预测', f(d['selected']['matched']['repair']['whole_mse']), '实际结果'])
        for name, title in [('remove_new_outside', '只删支持外新增选区'), ('remove_all_outside', '删全部合格支持外选区')]:
            interventions.append([label, title, f(d['interventions'][name]['whole_mse']), f"{d['intervention_deltas'][name]['whole_vs_matched_percent']:+.4f}%（仅诊断）"])
    faint = []
    for group in ('faint_bright', 'faint_dark'):
        c, m = r1['groups'][group]['control'], r1['groups'][group]['matched']
        faint.append([group, f"{100*(m['source_macro_recall']-c['source_macro_recall']):+.2f}", f(c['repair']['whole_mse']), f(m['repair']['whole_mse'])])
    gate_rows = [['R2召回至少 +3 个百分点', f"{r2['deltas_vs_control']['recall_pp']:+.4f}", '通过'],
        ['R2精确率下降不超过 1 个百分点', f"{r2['deltas_vs_control']['precision_pp']:+.4f}", '通过'],
        ['R2召回至少 8/12 来源提高', '12/12', '通过'],
        ['仅删除新增支持外选区：R2整图改善至少5%', f"{-r2['intervention_deltas']['remove_new_outside']['whole_vs_matched_percent']:.7f}%", '未通过'],
        ['同一诊断干预：R1整图退步不超过1%', f"{r1['intervention_deltas']['remove_new_outside']['whole_vs_matched_percent']:+.7f}%", '通过']]
    examples = ''.join(f'<figure><a href="examples/{escape(ident)}.png"><img src="examples/{escape(ident)}.png" loading="lazy" width="2048" height="1088" alt="{escape(ident)} 的输入、标签、自动修复和诊断干预对照"></a><figcaption>{escape(ident)} · 点击按原尺寸查看；右下图使用已知合成支持，仅供诊断。</figcaption></figure>' for ident in p['examples'])
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>跨绘制开发评估 · PhotoRevival</title><style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f4;color:#233832;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1180px;margin:auto;padding:32px 24px 64px}h1{font-size:clamp(27px,4vw,40px);line-height:1.3;max-width:900px}h2{font-size:23px;margin:0 0 16px}.tag{font-size:13px;letter-spacing:.1em;color:#557368}.lede{font-size:19px;max-width:940px}.muted,figcaption,footer{color:#63766d;font-size:14px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:26px 0}.card,section{border:1px solid #dce5df;background:#fff;border-radius:12px;padding:24px}.card strong{font-size:32px;display:block;color:#176959}section{margin:20px 0}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}td,th{padding:11px 12px;border-bottom:1px solid #e0e8e2}th{text-align:left;background:#eef4f0}tr:hover{background:#f5f8f5}a{color:#166957;text-underline-offset:3px}.note{border-left:4px solid #a57638;padding:15px 18px;background:#fff5e8;margin:20px 0}details{margin:18px 0}summary{cursor:pointer;color:#166957;font-weight:600}li{margin:8px 0}img{max-width:100%;height:auto;display:block;border-radius:6px}figure{margin:24px 0}figcaption{margin-top:7px}code{overflow-wrap:anywhere}footer{overflow-wrap:anywhere}@media(max-width:680px){main{padding:22px 14px}.cards{grid-template-columns:1fr}.card,section{padding:18px}.lede{font-size:17px}}</style>
<main><p class="tag">PHOTOREVIVAL · 2026-10-25 · 已完成 / 200 MB 上限</p><h1>跨绘制检出收益得到支持，<br>误改问题仍需按类型处理</h1><p class="lede">用原 12 个开发来源生成 288 个新输入，复用三个已有模型。在未用于训练的绘制挑战 R2 上，多绘制模型召回由 18.06% 提高到 26.59%，整图修复误差降低 17.10%。收益值得保留，但当前难负样本加权训练的启动条件没有全部满足。</p>
<p class="muted">自动检测 → 预测掩膜 → 固定 Telea 半径3；原生512 RGB；不新增真实标注；本轮训练0步、下载0，全部输出约25 MB。</p><div class="cards"><div class="card"><strong>+8.53 个百分点</strong>R2 来源宏平均召回<br><span class="muted">12/12 来源方向为正</span></div><div class="card"><strong>−17.10%</strong>R2 整图修复 MSE<br><span class="muted">12/12 来源整图改善</span></div><div class="card"><strong>4.979% / 5%</strong>新增误改删除诊断 / 启动门槛<br><span class="muted">不事后改规则启动训练</span></div></div>
<section><h2>三类输入呈现不同取舍</h2><p>R0 是原有绘制任务；R1 保持R0可见几何、完整绘制范围及笔画极性强度分布，改变外观；R2 是已有生成器的双极性、有限横截面、含断续轨迹的未训练绘制。R1/R2各12来源×12类型。三组阈值沿用0.39/0.53/0.77，未重新调参。</p>MAIN_TABLE
<p>R1 上召回提高16.24个百分点、整图误差降低75.92%，但精确率下降2.11个百分点、支持外误差增加100.97%。R2 上召回和精确率同时改善。原 R0 的召回及修复回退仍在，不能因为新增挑战变好就替换主线。</p><p class="muted">召回先按每来源汇总TP/FN再均值；精确率按像素汇总。MSE采用0–255 RGB，按病例取均值，越低越好；支持外MSE是在各病例完整绘制范围及已有ignore以外计算的条件均值。合成外区域不是人证正常。</p>
<details><summary>共同阈值0.39：分数尺度补充</summary>COMMON_TABLE<p>共同阈值下R2召回仍提高，但精确率略低。分数未经校准，不能把固定数值阈值视为各模型同一置信水平。本项只测检出，不重跑修复、不选新阈值。</p></details>
<details><summary>未注入底图：复用上轮12张配对对照</summary>CONTROL_TABLE<p>复用已有底图结果及缓存，六次模型冒烟重放分数与缓存完全一致。底图改动小不代表注入之后也安全。</p></details>
<p>不修复的R1整图MSE为43.508735，R2为0.596076。R2中冻结基线、常规续训、多绘制分别仍有52、47、30个病例修复后比不修复更差（各144例）。本轮结果不是“检测已经准确”，26.59%的挑战召回仍有很大漏检空间。</p></section>
<section><h2>平均误改下降，不代表多数来源都下降</h2><p>R2 支持外MSE平均下降28.07%，但有8/12来源变差。大幅改善主要来自 image-007 和 image-373；事后描述中，其余10来源的平均支持外MSE变化为 +0.007898。主结果始终包含全部12来源，不删除这些样本重算排名。</p>SOURCE_TABLE
<p>相对常规续训，R2新选中17,731个可见注入像素，同时丢失549个；支持外新增2,918像素，其中2,885在配对底图上未被多绘制模型选中。新增选区修复误差的60.19%来自距完整支持超过8像素的位置，不能把问题全部归于划痕紧邻边界。</p>
<details><summary>全部划痕类型的检出与修复</summary>GROUP_TABLE</details></section>
<section><h2>已知支持的删除诊断：有空间，但不是已实现的模型收益</h2>INTERVENTION_TABLE
<p>这两种干预保持可见注入区的预测掩膜和TP数量不变，只改变合成支持外的选区。实际训练中共享权重仍可能伤害召回；Telea插值也会因邻域变化而改变注入区修复值。</p><div class="note"><b>干预使用真实照片上不可得的合成支持。</b>它不是部署方案、不是新模型提升，也不是严格的数学上界。删除全部支持外选区的结果不能替代预先规定的“只删除新增选区”门槛。</div>GATE_TABLE
<p>R2 的4.9792386%仅比5%少0.0207614个百分点，这不能证明该方向科学上无效。它说明本轮工程启动条件未全部满足：保留证据，当前加权小试不启动，也不通过改门槛、挑来源或追加训练顺序追过线。</p></section>
<section><h2>后续目标：细弱划痕的修复代价，而非继续全局提高召回</h2><p>R1细弱明/暗划痕的召回都提高了，但两类整图修复误差反而增加。R0的短亮线、粗亮线和弱亮线也是修复回退较多的类型。这个现象值得先分清：掩膜有错，还是固定Telea对正确检出的弱损伤仍会产生修改代价。</p>FAINT_TABLE
<ol><li>保留现有原生主线和多绘制候选，权重与产品默认不变。</li><li>下一步只做一次固定掩膜修复归因：原12开发来源R0/R1中的细弱明痕、细弱暗痕、短亮线，比较现有预测掩膜、已知可见注入真值掩膜和不修复，Telea半径仍为3。</li><li>这一步复用现有结果及生成参数，不重跑检测器、不训练、不新增真实标注；结果用于确定下一训练目标，不继续扩张全局负样本权重搜索。</li></ol><p class="muted">上述下一步尚未执行。真值掩膜仍仅为合成诊断，不进入真实检测流程。</p></section>
<section><h2>四个预先固定的例图</h2><p>按来源排序前两张，各取固定R1/R2条件；选择规则在模型推理前冻结。没有挑选最好结果。右下诊断图不算自动模型输出。</p>EXAMPLES</section>
<section><h2>执行与存储核验</h2><p>144次旧R0生成逐像素重放、288个新输入hash推理前冻结并再次核验、12原图裁块逐像素一致、3端点hash一致；6次旧缓存冒烟分数完全一致。新输入共864次推理，含冒烟共870次；训练更新0。</p><p>仅4个样例保存12张float32分数图。其余输入与分数流式处理，保存指标和重现参数。额外独立重放4样例×3模型×2阈值的计数及20次Telea结果，整图MSE误差小于4×10⁻¹⁵。</p><p>同12开发来源、一个预定训练顺序；来源重复使用，不是新盲测，不代表真实照片准确率。本轮没有重评历史54来源，不能用开发集R2改善否定此前54来源的修复回退。12开发裁块已有ignore均为空，训练未知区域的效果仍未实测。</p><p>LINKS</p></section><footer>数值依据：analysis.json；事前规则：plan.json / protocol.json；新增来源集中度分析单列posthoc_error_concentration.json。静态本地报告，无外部资源。</footer></main></html>'''
    replacements = {'MAIN_TABLE': table(['任务', '模型', '阈值', '注入召回', '注入精确率', '整图 MSE', '支持外 MSE'], main),
        'COMMON_TABLE': table(['任务', '模型', '召回', '精确率'], common),
        'CONTROL_TABLE': table(['模型', '底图选中像素', '底图改动MSE'], controls),
        'SOURCE_TABLE': table(['R2来源', '召回变化/百分点', '整图MSE变化', '支持外MSE变化'], source_rows),
        'GROUP_TABLE': table(['任务', '类型', '对照召回', '多绘制召回', '对照整图MSE', '多绘制整图MSE'], groups),
        'INTERVENTION_TABLE': table(['任务', '掩膜', '整图MSE', '相对多绘制实际输出'], interventions),
        'GATE_TABLE': table(['事前开发门槛', '实际', '判定'], gate_rows),
        'FAINT_TABLE': table(['R1类型', '召回变化/百分点', '对照整图MSE', '多绘制整图MSE'], faint), 'EXAMPLES': examples}
    links = ['plan.json', 'protocol.json', 'input_manifest.json', 'preflight.json', 'execution_verification.json', 'analysis.json', 'records.json', 'example_replay_verification.json', 'posthoc_error_concentration.json', 'decision.json']
    replacements['LINKS'] = ' · '.join(f'<a href="{name}">{name}</a>' for name in links)
    for key, value in replacements.items(): html = html.replace(key, value)
    (OUT / 'index.html').write_text(html, encoding='utf-8')
    registry_path = ROOT / 'docs/scratch_detector_iteration.json'
    current = read(registry_path); before = read(OUT / 'iteration_before_experiment.json')
    assert current == before, 'Concurrent registry edit; merge deliberately'
    current['last_completed_diagnostic'] = {'id': 'segformer_cross_renderer_development_20261025', 'status': 'completed_verified_no_training',
        'report': REL + '/index.html', 'decision': REL + '/decision.json', 'analysis': REL + '/analysis.json',
        'verification': REL + '/execution_verification.json', 'training_updates': 0, 'new_case_inference_calls': 864, 'smoke_inference_calls': 6,
        'new_real_annotations': 0, 'storage_cap_bytes': 200_000_000}
    current['next_iteration'] = {'status': 'fixed_mask_repair_attribution_design_required', 'requires_new_real_annotations': False,
        'direction': decision['next_question'], 'previous_diagnostic': REL + '/decision.json',
        'stage': decision['next_action'], 'not_yet_executed': True, 'training_ready': False,
        'outside_weighting_pilot_status': 'not_started_frozen_diagnostic_entry_gate_not_met',
        'near_gate_note': decision['near_gate_interpretation'], 'historical54_role': 'regression_only', 'main_candidate_preserved': True}
    write(registry_path, current)
    class Audit(HTMLParser):
        def __init__(self): super().__init__(); self.paths = []; self.images = 0; self.sections = 0
        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == 'a': self.paths.append(attrs['href'])
            if tag == 'img': self.paths.append(attrs['src']); self.images += 1
            if tag == 'section': self.sections += 1
    audit = Audit(); audit.feed(html)
    assert audit.images == 4 and audit.sections == 6
    assert all((OUT / path).is_file() and '://' not in path for path in audit.paths)
    assert all(key not in html for key in replacements)
    total = sum(path.stat().st_size for path in OUT.rglob('*') if path.is_file())
    assert total < plan['resources']['max_new_bytes']
    changed = {k for k in current if current[k] != before.get(k)}
    assert changed == {'last_completed_diagnostic', 'next_iteration'}
    write(OUT / 'final_verification.json', {'status': 'passed', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'checked_report_local_paths': len(audit.paths), 'report_images': audit.images, 'report_sections': audit.sections,
        'four_fixed_montages_visually_reviewed': True, 'html_ui_preview': 'not_attempted; prior file-protocol browser policy rejection respected',
        'html_validation_scope': 'static content/links/image verification; not browser layout QA',
        'mainline_and_candidate_registry_fields_preserved': True, 'no_training': True, 'no_downloads': True,
        'new_bytes_before_final_record': total, 'free_bytes': shutil.disk_usage(ROOT).free,
        'artifact_sha256': {str(path.relative_to(ROOT)): sha(path) for path in OUT.rglob('*') if path.is_file()},
        'summary_script_sha256': sha(ROOT / 'scripts/diagnostics/summarize_cross_renderer_development.py'), 'report_script_sha256': sha(__file__)})
    print(json.dumps({'status': 'completed', 'output_bytes': sum(path.stat().st_size for path in OUT.rglob('*') if path.is_file()),
        'cross_renderer_gain_retained': True, 'training_started': False, 'report': str(OUT / 'index.html')}, ensure_ascii=False))


if __name__ == '__main__':
    run()
