"""Render the completed cache diagnostic and record its decision, without training."""
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REL = 'artifacts/evaluations/segformer_retention_feasibility_20261025'
OUT = ROOT / REL


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def run():
    assert not (OUT / 'decision.json').exists()
    a = read(OUT / 'analysis.json'); s = read(OUT / 'supplementary_analysis.json')
    p = read(OUT / 'protocol.json'); v = read(OUT / 'verification.json')
    registry_path = ROOT / 'docs/scratch_detector_iteration.json'
    registry = read(registry_path)
    write(OUT / 'iteration_before_diagnostic_decision.json', registry)
    decision = {
        'schema': 'scratch-diagnostic-decision-v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'completed_no_training', 'prior_plan': 'artifacts/reviews/experiment_retrospective_20261025/next_diagnostic_plan.json',
        'evidence': [REL + '/' + f for f in ['analysis.json', 'supplementary_analysis.json', 'training_label_audit.json', 'verification.json']],
        'supported': '当前R0开发工作点存在注入触发的支持外有害新增响应；既有合成支持可把直接约束与注入真阳性分开。',
        'not_supported': '未证明模仿旧模型分数优于原负类监督，也未证明任何新损失能保留R1/R2收益。',
        'closed_recipe': '不启动全图旧模型模仿或双向支持外分数保持；也不因近边像素较多而重开已失败的局部距离系数搜索。',
        'retained_hypothesis': '在合成完整支持外、已有ignore之外，对高响应负样本重新分配监督权重；覆盖近邻和远离注入的响应。它重分配现有监督，不增加真人正常标签。',
        'pilot_entry': {
            'harmful_extra_responses_localized': True,
            'synthetic_support_gate_can_preserve_direct_positive_mask_choices': True,
            'actual_shared_weight_training_can_preserve_recall': 'unknown',
            'R1_R2_development_evidence': 'missing',
            'training_launch_ready': False,
        },
        'next_step': '先在原12开发来源冻结R1/R2跨绘制挑战及来源/生成种子/支持语义，复用3个已存endpoint评估，不训练；再决定是否登记一个同预算难负样本加权小试。',
        'next_step_requirements': [
            '先记录协议和输入hash，后评估；R0作为原任务保护集，R1/R2标为开发诊断，不能称新盲测。',
            '沿用本次frozen/control_s1/matched_s1，阈值0.39/0.53/0.77；共同0.39只作分数尺度诊断，不在历史54来源选择参数。',
            '同时报告注入召回/精确率、未注入底图改动、支持外改动、整图修复MSE与不修复对照；Telea半径固定3。',
            '跨绘制开发证据若不能显示值得保留的检出收益，就停止这条约束训练，不追加系数或训练顺序。',
            '若进入小试，冻结一个候选和同预算多绘制对照、一个训练顺序、损失归一化/加权参数、终点和开发收益/保护门槛，并通过experiment_preflight；本记录未给出可直接执行的训练配方。',
            '原生坐标、全部绘制支持及已有ignore先核验；只存流式汇总和固定少量例图，不下载模型或复制全量预测缓存。',
        ],
        'limits': [
            '只有12开发来源、144注入病例和12底图、一个预定训练顺序；不能当独立重复或真实照片准确率。',
            '12开发裁块已有native-ignore全为空，不能实测训练ignore区域的效果；23训练样本分层核查只验证标签语义。',
            '删除支持外新增掩膜的6.13%整图改善需要已知合成支持，是诊断干预，不是可部署算法、训练收益或严格上界。',
            '分数并未校准；26.95%方向冲突仅指新增soft-target BCE项对输出logit的方向，不代表总损失或模型参数会反向更新。',
            '已核验当前父实验13个脚本hash；本次不把历史54结果拿来选阈值或新配方系数。',
        ],
        'main_candidate_changed': False, 'production_default_changed': False,
        'training_updates': 0, 'detector_inference_calls': 0, 'new_real_annotations': 0, 'downloads': 0,
    }
    write(OUT / 'decision.json', decision)
    names = {'frozen': '冻结原生基线', 'control': '同预算常规续训', 'matched': '几何匹配多绘制'}
    fmt = lambda x: f'{x:.6f}'
    def table(heads, rows):
        return '<div class="scroll"><table><thead><tr>' + ''.join('<th>' + escape(str(x)) + '</th>' for x in heads) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + escape(str(x)) + '</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table></div>'
    main_rows = []
    for arm, cell in a['damaged'].items():
        main_rows.append([names[arm], p['thresholds'][arm], f"{cell['source_macro_recall']*100:.3f}%", f"{cell['pixel_precision']*100:.3f}%", fmt(cell['repair']['outside_mse']), fmt(cell['repair']['whole_mse']), fmt(a['controls'][arm]['repair']['whole_mse'])])
    common_rows = [[names[k], f"{x['source_macro_recall']*100:.3f}%", f"{x['pixel_precision']*100:.3f}%", x['counts']['fp'], x['base_control_selected_pixels']] for k, x in s['common039_detection'].items()]
    intervention_rows = [['多绘制实际预测', fmt(a['damaged']['matched']['repair']['whole_mse']), fmt(a['damaged']['matched']['repair']['outside_mse']), '实际输出'],
        ['支持外换成旧模型掩膜', fmt(a['swap_teacher_outside']['whole_mse']), fmt(a['swap_teacher_outside']['outside_mse']), '仅诊断，需合成支持'],
        ['仅删除支持外新增选区', fmt(a['remove_extra_outside']['whole_mse']), fmt(a['remove_extra_outside']['outside_mse']), '仅诊断，需合成支持']]
    distance_rows = [[label, x['pixels'], f"{100*x['pixel_share']:.2f}%", f"{100*x['error_share']:.2f}%"] for label, x in zip(['距支持 0–2 像素', '距支持 >2–8 像素', '距支持 >8 像素'], s['posthoc_distance_to_synthetic_support']['control'].values())]
    source_rows = []
    for source in a['source_rows']:
        d = source['damaged']; c = d['control']; m = d['matched']
        source_rows.append([source['source_id'], f"{100*(m['source_macro_recall']-c['source_macro_recall']):+.3f}", fmt(c['repair']['whole_mse']), fmt(m['repair']['whole_mse']), fmt(c['repair']['outside_mse']), fmt(m['repair']['outside_mse'])])
    group_rows = []
    for group, d in a['groups'].items():
        c = d['control']; m = d['matched']
        group_rows.append([group, f"{100*c['source_macro_recall']:.2f}%", f"{100*m['source_macro_recall']:.2f}%", fmt(c['repair']['whole_mse']), fmt(m['repair']['whole_mse'])])
    examples = read(OUT / 'examples.json')
    example_html = ''.join(f'<figure><a href="{escape(e["path"])}" target="_blank"><img loading="lazy" src="{escape(e["path"])}" width="2048" height="1088" alt="{escape(e["id"])}：底图、合成输入、标签、响应和固定Telea对照"></a><figcaption>{escape(e["id"])} · 点击按原尺寸查看。右下图仅为需合成支持的诊断干预。</figcaption></figure>' for e in examples)
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>多绘制检测器：保持约束可行性诊断</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f1f4f3;color:#20332f;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1180px;margin:auto;padding:36px 24px 70px}h1{font-size:clamp(26px,4vw,40px);line-height:1.3;max-width:850px;margin:12px 0 20px}h2{font-size:23px;margin:0 0 16px}h3{font-size:18px}p{margin:10px 0}.tag{letter-spacing:.1em;font-size:13px;color:#48736a}.lede{font-size:19px;max-width:930px}.muted,figcaption{color:#60706b;font-size:14px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:28px 0}.card,section{background:#fff;border:1px solid #d9e2df;border-radius:12px;padding:24px}.card strong{font-size:32px;display:block;color:#a4452d}.card span{font-size:14px}section{margin:20px 0}.callout{border-left:4px solid #247565;background:#eaf4ee;padding:14px 18px;margin:18px 0}.warn{background:#fff5e9;border-color:#b77c3c}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}th{text-align:left;background:#edf3f0;color:#355b50}td,th{padding:12px;border-bottom:1px solid #e3e9e6}tbody tr:hover{background:#f3f7f4}a{color:#146754;text-underline-offset:3px}ul,ol{padding-left:24px}li{margin:8px 0}code{background:#edf2ef;padding:2px 4px;overflow-wrap:anywhere}figure{margin:22px 0}img{max-width:100%;height:auto;display:block;background:#17201c;border-radius:6px}figcaption{margin-top:7px}details{margin:18px 0}summary{cursor:pointer;color:#146754;font-weight:600}footer{font-size:13px;color:#60706b;overflow-wrap:anywhere}@media(max-width:680px){main{padding:22px 14px 50px}.cards{grid-template-columns:1fr}.card,section{padding:18px}.card strong{font-size:28px}.lede{font-size:17px}}</style>
<main><div class="tag">PHOTOREVIVAL · 2026-10-25 · 已完成无训练诊断</div><h1>有必要压住新增误改，<br>但不能直接照搬旧模型输出</h1>
<p class="lede">12 个开发来源、156 个既有输入的缓存复核表明：多绘制模型的部分有害响应由加入划痕触发，既发生在近边，也发生在远处。停止直接模仿旧模型的配方；下一步先补齐开发集的跨绘制证据，再决定是否做一个针对高响应负样本的同预算小试。</p>
<p class="muted">本次训练 0 步 · 检测器推理 0 次 · 下载 0 · 新真实标注 0 · 沿用自动检测 → 预测掩膜 → Telea（半径 3）</p>
<div class="cards"><div class="card"><strong>−0.927 个百分点</strong><span>原有 R0 注入召回：多绘制相对同预算续训</span></div><div class="card"><strong>+16.55%</strong><span>同一比较下，支持外区域修复 MSE</span></div><div class="card"><strong>46.10%</strong><span>新增选区误差中，距合成支持超过 8 像素的份额</span></div></div>
<section><h2>本轮结果：空白底图好，并不代表注入后也安全</h2><p>三组使用各自此前已冻结的开发阈值。144 个注入病例中，多绘制的整图修复 MSE 比同预算续训增加 3.45%，12 个来源里有 11 个变差；支持外 MSE 有 10 个来源变差。12 张未注入底图的改动则更小。</p>MAIN_TABLE
<p class="muted">MSE 按 0–255 RGB 计算，越低越好。召回先汇总每个来源的 TP/FN，再在 12 来源间平均；精确率按像素汇总。支持外 MSE 先在各病例对应区域求均值，再平均；“底图改动”相对原底图，不等同于真人确认的误修。</p>
<p>不修复的注入图整图 MSE 为 INPUT_MSE。三种检测后修复方案平均都有明显帮助，但逐例仍分别有 8、8、7 个病例比不修复更差。这里的结论是多绘制没有改善这批 R0 任务的综合平衡。</p>
<details><summary>共同阈值 0.39：分数尺度检查</summary>COMMON_TABLE<p>同一阈值下，多绘制与常规续训的召回接近，但精确率更低、支持外检出更多。各模型分数未经概率校准；共同阈值只作诊断，不替代已冻结工作点，也不据此重新选阈值。本次没有共同阈值的修复重跑。</p></details>
<details><summary>逐来源结果：不只看总体平均</summary>SOURCE_TABLE</details><details><summary>12 类划痕结果</summary>GROUP_TABLE</details></section>
<section><h2>新增响应在哪里，造成多少代价</h2><p>相对同预算续训，多绘制在完整合成支持以外新增了 <b>5,531</b> 个选中像素，其中 <b>5,510（99.62%）</b> 在对应未注入底图上没有被多绘制模型选中。这支持“注入改变了区域外响应”的观察，不能据此把所有这些像素认定为真实正常结构。</p>DISTANCE_TABLE
<p>约 65.96% 的新增像素在支持附近 2 像素内，但距离超过 8 像素的部分贡献了 46.10% 的新增选区误差。因此，单纯继续调整边界距离权重不能覆盖全部问题。距离分档是看到主结果后的描述性补充，未用于选择训练参数。</p>
<p class="muted">“新增选区误差”是 matched 选中而 control 未选中的支持外像素，对整图误差增加的贡献。它不等于所有净增误差：移除旧选区带来 −0.055871 的贡献，双方都选中处变化 +0.005555，新增选区 +0.072279，合计 +0.021963。</p></section>
<section><h2>旧模型只能作参照，不能直接变成老师答案</h2><p>如果知道合成完整支持，并仅删除支持外、旧模型没有选中的新增掩膜，整图 MSE 可从 1.276862 降到 1.198619（−6.13%），匹配多绘制模型在注入区的 TP 数不变。若把支持外掩膜全部换回旧模型，整图只下降 1.15%。</p>INTERVENTION_TABLE
<div class="callout warn"><b>这是掩膜干预诊断，不是模型已经提升。</b>它使用真实照片上不可得的合成支持，既不是可部署方案，也不是严格上界。保持注入区掩膜不变仍可能改变 Telea 的插值结果；实际训练的共享权重也可能影响注入召回。</div>
<p>更不能在全图套用旧输出：多绘制已检出的可见注入中，有 <b>1,838</b> 个像素被旧模型漏掉。真正的支持外约束应排除全部注入支持及已有忽略区，这些像素没有被本次掩膜干预压掉。</p>
<p>对 23 个按类型、绘制版本、已有忽略区有无选出的训练样本核查发现，拟约束的支持外区域已被原损失作为负类监督。负类 BCE 对输出的导数为 <code>p</code>，软教师 BCE 为 <code>p−t</code>：当旧分数 t 比当前分数 p 高时，额外教师项会推动响应上升。本批开发像素中这一情况占 <b>26.95%</b>，对应教师项绝对导数的 17.22%。</p>
<p class="muted">上述导数已用独立有限差分核查，误差小于 6×10⁻¹¹；负类 Dice 方向也核查为压低响应。这些只描述输出层单项损失，不代表合并总损失或参数梯度，更不能推断训练后的实际收益。23 样本核查不冒充全部训练数据审计。</p></section>
<section><h2>执行决定与下一步</h2><ol><li><b>保留原生 SegFormer 主线和现有多绘制证据。</b>本次不更新权重、不改变产品默认检测器。</li><li><b>停止当前直接模仿旧模型的训练配方。</b>不重开全图教师约束或局部距离系数搜索。</li><li><b>下一步先做原 12 开发来源的 R1/R2 跨绘制诊断。</b>先冻结来源、生成种子、支持定义和输出预算，评估已有三个端点；原 R0 作保护集，历史 54 来源仍只作回归。</li><li><b>满足条件后只开一个同预算小试。</b>候选方向是对支持外高响应负样本重点加权，完整注入支持和已有 ignore 不加该约束。先冻结加权方式、训练终点、检出及修复门槛；未显示跨绘制保留价值则停止，不扩成三训练顺序矩阵。</li></ol>
<div class="callout">当前缺口很明确：这次缓存全是原 R0 绘制，无法证明新增约束能保住 R1/R2 收益。新增训练仍未达到启动条件；这是诊断后的结论，不是训练中断。</div></section>
<section><h2>固定例图</h2><p>例图规则在统计前固定：按来源排序第一张取 control、thin_bright、faint_dark，第二张取 faint_bright。原生 512 像素裁块，没有为展示挑最好案例。绿为已知可见注入，红为相对旧模型的支持外新增响应，蓝为旧模型检出的注入。</p>EXAMPLE_HTML</section>
<section><h2>核验范围与证据</h2><p>468 份分数缓存校验 hash，156 次合成重放一致，12 个原图坐标裁块逐像素一致，13 个父实验脚本 hash 一致；四个区域互斥且完整，MSE 分解误差小于 6×10⁻¹⁴。12 个开发裁块已有 native-ignore 均为空，不能借此声称已验证对训练忽略区的效果。底图本来可能有未标真实破损。</p><p>仅一个预定训练顺序，不是多次独立重复；未测真实照片准确率，未将历史 54 来源用于调参。初始诊断及补充分别调用固定 Telea 780 和 144 次（空掩膜直接返回输入），没有调用检测器。</p><p>EVIDENCE_LINKS</p></section>
<footer>生成依据：protocol.json / analysis.json / supplementary_analysis.json / decision.json。初始协议与原始结果保留；补充距离分解明确标作事后分析。报告只读取本地结果，没有外部资源。</footer></main></html>'''
    evidence = ['protocol.json', 'verification.json', 'analysis.json', 'supplementary_analysis.json', 'training_label_audit.json', 'records.json', 'posthoc_distance_records.json', 'decision.json']
    replacements = {'MAIN_TABLE': table(['方案', '阈值', '注入召回', '注入精确率', '支持外 MSE', '整图 MSE', '底图改动 MSE'], main_rows),
        'INPUT_MSE': fmt(s['input_whole_mse']),
        'COMMON_TABLE': table(['方案', '注入召回', '注入精确率', '支持外检出像素', '底图检出像素'], common_rows),
        'SOURCE_TABLE': table(['来源', '召回变化/百分点', '对照整图', '多绘制整图', '对照支持外', '多绘制支持外'], source_rows),
        'GROUP_TABLE': table(['类型', '对照召回', '多绘制召回', '对照整图 MSE', '多绘制整图 MSE'], group_rows),
        'DISTANCE_TABLE': table(['位置', '新增像素数', '占新增像素', '占新增选区误差'], distance_rows),
        'INTERVENTION_TABLE': table(['掩膜', '整图 MSE', '支持外 MSE', '适用范围'], intervention_rows),
        'EXAMPLE_HTML': example_html, 'EVIDENCE_LINKS': ' · '.join(f'<a href="{x}">{x}</a>' for x in evidence)}
    for key, value in replacements.items():
        html = html.replace(key, value)
    (OUT / 'index.html').write_text(html, encoding='utf-8')
    registry['last_completed_diagnostic'] = {'id': 'segformer_retention_feasibility_20261025', 'status': 'completed_verified_no_training',
        'report': REL + '/index.html', 'decision': REL + '/decision.json', 'analysis': REL + '/analysis.json',
        'verification': REL + '/verification.json', 'supplement': REL + '/supplementary_analysis.json',
        'training_updates': 0, 'detector_inference_calls': 0, 'new_real_annotations': 0}
    registry['next_iteration'] = {'status': 'cross_renderer_development_design_required_before_pilot', 'requires_new_real_annotations': False,
        'direction': '先补齐原12开发来源R1/R2跨绘制诊断，再决定支持外难负样本加权小试。',
        'previous_diagnostic': REL + '/decision.json',
        'stage': 'R1/R2开发诊断尚未执行；先冻结来源、生成种子、支持定义、指标和缓存预算；训练配方尚未登记。',
        'not_yet_executed': True, 'training_ready': False,
        'closed_recipe': '全图旧模型模仿/双向支持外分数保持，不直接重开局部距离系数。',
        'main_candidate_preserved': True, 'historical54_role': 'regression_only'}
    write(registry_path, registry)
    print(json.dumps({'report': str(OUT / 'index.html'), 'decision': str(OUT / 'decision.json'), 'training_updates': 0}, ensure_ascii=False))


if __name__ == '__main__':
    run()
