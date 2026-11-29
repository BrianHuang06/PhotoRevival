"""Publish a compact local comparison and preserve the experiment decision."""
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.diagnostics import evaluate_legacy_renderer_development as run

OUT, read, write = run.OUT, run.read, run.write
NAMES = {'frozen': '原生冻结基线', 'control': '普通续训对照', 'legacy': '旧版多绘制', 'matched': '匹配多绘制'}
DATASETS = {'r0': 'R0 · 原任务', 'r1_matched': 'R1 · 匹配外观', 'r2_withheld': 'R2 · 未参与训练的绘制方式'}


def fmt(x, digits=4):
    return '—' if x is None else f'{x:.{digits}f}'


def pct(x):
    return '—' if x is None else f'{100*x:.2f}%'


def table(head, rows):
    return '<div class="scroll"><table><thead><tr>' + ''.join('<th>' + escape(x) + '</th>' for x in head) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + escape(str(x)) + '</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def main():
    assert not (OUT / 'decision.json').exists()
    a = read(OUT / 'analysis.json'); p = read(OUT / 'protocol.json'); strata = read(OUT / 'posthoc_strata.json')
    assert a['r1_matched']['dominance']['matched_over_legacy']
    assert not any(a['all_three_tasks_dominance'].values())
    decision = {
        'status': 'completed_verified_comparison_no_training', 'created_utc': run.now(),
        'main_finding': '匹配多绘制在R1的四项主要均值均优于旧版；R0/R2各有取舍，没有一方在三个任务全面占优。',
        'research_priority': '继续以匹配多绘制作为跨绘制改进对象，同时保留旧版作为R0/R2低误改对照；原生冻结基线和普通续训继续参照。',
        'preserve_all_checkpoints': True, 'change_product_default': False, 'training_started': False,
        'r1_matched_vs_legacy': {'recall_pp': -a['r1_matched']['legacy_vs_matched']['source_macro_recall_pp'],
            'precision_pp': -a['r1_matched']['legacy_vs_matched']['pixel_precision_pp'],
            'whole_mse_reduction_percent': 100 * (1 - a['r1_matched']['selected']['matched']['repair']['whole_mse'] / a['r1_matched']['selected']['legacy']['repair']['whole_mse']),
            'whole_mse_better_sources': 11, 'outside_mse_better_sources': 12},
        'r2_legacy_vs_matched': a['r2_withheld']['legacy_vs_matched'],
        'r0_legacy_vs_matched': a['r0']['legacy_vs_matched'],
        'exceptions': ['R1平均改善不代表每个类别/病例改善：细弱明暗子集匹配版检出更高，但精确率和修复误差较差；修复比输入更差的病例旧版5/144，匹配版9/144。',
            'R2两版宏平均召回近似相同，但类别不同：匹配版更易检出低对比细线，旧版对两像素高对比线更好。事后分层只解释，不作为新门槛。',
            '同数值0.39阈值时旧版部分召回更高、精确率较低，不能将冻结工作点结果解释为校准无关的结构优劣。'],
        'next_question': 'R0/R1细弱划痕中，匹配版相对旧版增加的修复误差有多少来自支持外误选，有多少来自正确检出后的Telea修改？',
        'next_action': '先预登记小范围固定掩膜归因，比较现有预测、仅诊断地去除支持外响应、可见注入真值掩膜与不修复，固定Telea3；优先复用缓存，缺失的R1分数仅在预先指定子集补推理。结果再决定是否有必要训练；尚未执行。',
        'no_training_gate_change': '不改上轮4.979%/5%的支持外加权门槛；本轮只是补测旧权重，不能追溯否定或启动该小试。',
        'limits': p['limitations'], 'analysis_sha256': run.sha(OUT / 'analysis.json')}
    assert a['r1_matched']['source_directions_legacy_vs_matched']['whole_mse_lower'] == 1
    assert a['r1_matched']['source_directions_legacy_vs_matched']['outside_mse_lower'] == 0
    write('decision.json', decision)
    comparison = ''
    for dataset, label in DATASETS.items():
        rows = []
        for arm, name in NAMES.items():
            m = a[dataset]['selected'][arm]
            rows.append([name, str(p['thresholds'][arm]), pct(m['source_macro_recall']), pct(m['pixel_precision']), fmt(m['repair']['whole_mse']), fmt(m['repair']['outside_mse']), f"{m['worse_than_input_cases']}/144"])
        comparison += '<h3>' + label + '</h3>' + table(['方法', '冻结阈值', '来源平均召回 ↑', '像素精确率 ↑', '整图修复误差 ↓', '未注入区误差 ↓', '比不修复更差'], rows)
        comparison += '<p class="muted">不修复时的整图误差：' + fmt(a[dataset]['input_whole_mse']) + '。三个任务分别比较，不混合其误差排名。</p>'
    common_rows = [[DATASETS[d], NAMES[arm], pct(a[d]['common039_detection_only'][arm]['source_macro_recall']), pct(a[d]['common039_detection_only'][arm]['pixel_precision'])] for d in DATASETS for arm in NAMES]
    common = table(['任务', '方法', '0.39召回率', '0.39精确率'], common_rows)
    strata_names = {'r1_faint': 'R1 细弱明暗', 'r2_width1_delta6': 'R2 1像素／低对比6', 'r2_width2_delta24': 'R2 2像素／对比24'}
    strata_rows = [[strata_names[k], NAMES[arm], pct(item['metrics'][arm]['source_macro_recall']), pct(item['metrics'][arm]['pixel_precision']), fmt(item['metrics'][arm]['repair']['whole_mse']), fmt(item['metrics'][arm]['repair']['outside_mse'])] for k, item in strata['strata'].items() for arm in ('legacy', 'matched')]
    breakdown = table(['子集（各24例）', '方法', '召回率', '精确率', '整图误差', '未注入误差'], strata_rows)
    controls = table(['方法', '未注入底图改动MSE', '选中像素数', '发生改动的底图'], [[NAMES[arm], fmt(a['r0_controls']['selected'][arm]['repair']['whole_mse'], 6), str(a['r0_controls']['selected'][arm]['counts']['fp']), str(a['r0_controls']['selected'][arm]['worse_than_input_cases']) + '/12'] for arm in NAMES])
    examples = ''.join('<figure><figcaption>' + escape(ident) + '</figcaption><a href="examples/' + ident + '.png"><img loading="lazy" width="2048" height="1088" src="examples/' + ident + '.png" alt="同一输入的划痕标签、旧版和匹配版检测掩膜及Telea修复对照"></a></figure>' for ident in p['examples'])
    html = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>旧版与匹配多绘制 · 同条件补测</title><style>
    *{box-sizing:border-box}body{margin:0;background:#eef2ef;color:#18342a;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1200px;margin:auto;padding:36px 24px 72px}header{padding:28px 0}h1{font-size:34px;line-height:1.3;margin:12px 0}h2{font-size:24px;margin:0 0 16px}h3{margin:24px 0 10px}p{margin:10px 0}section{background:#fff;border:1px solid #d7e2da;border-radius:16px;padding:24px;margin:20px 0}.tag{font-size:13px;font-weight:700;letter-spacing:.08em;color:#426c56}.muted,figcaption{color:#566a5e;font-size:14px}.lead{font-size:20px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:12px;text-align:left;border-bottom:1px solid #dfe7e2;white-space:nowrap}th{background:#f4f7f4}a{color:#186c50}figure{margin:24px 0}img{width:100%;height:auto;display:block;margin-top:8px;border-radius:8px}details{margin:18px 0}summary{cursor:pointer;font-weight:650}.callout{padding:16px 20px;background:#eaf4ed;border-left:4px solid #2c8058}.warn{background:#fbf4e7;border-left-color:#aa782d}code{overflow-wrap:anywhere}@media(max-width:650px){main{padding:20px 12px}section{padding:16px}h1{font-size:27px}}
    </style></head><body><main><header><div class="tag">PHOTOREVIVAL · 2026-10-25 · 已有权重补测</div><h1>旧版与匹配多绘制，哪一个更值得继续？</h1><p class="lead">匹配版保住了 R1 的明显优势；旧版在 R0、R2 的未注入区域改动更少。</p><p>同一12开发来源 · 原生512像素 · 每个注入任务144例 · 另12个未注入底图 · 检测→预测掩膜→Telea半径3</p></header>
    <section><h2>本轮决定</h2><p class="callout">继续以匹配多绘制作为跨绘制改进对象，同时保留旧版作低误改对照。没有一方在 R0、R1、R2 的四项主要均值全面占优。</p><p>R1：匹配版相对旧版召回提高 <b>2.59个百分点</b>、精确率提高 <b>9.19个百分点</b>、整图修复误差下降 <b>36.18%</b>。12来源中11个整图误差更低，12个未注入区误差均更低。</p><p>R2：旧版与匹配版召回仅差 <b>0.026个百分点</b>；旧版精确率高 <b>3.45个百分点</b>、未注入误差低 <b>24.77%</b>，整图误差则高 <b>1.56%</b>。按来源看，整图误差各有6个来源更好，旧版有8个来源未注入误差更低。</p><p>R0：两版召回近似相同；旧版未注入误差低28.99%，整图误差高2.43%。普通续训仍有更高的原任务召回和更低的整图误差。</p><p class="muted">这是已有模型的新增对照证据，本轮训练0步；研究优先级与产品默认分开记录。</p></section>
    <section><h2>同一病例、同一修复设置</h2>__COMPARISON__<p class="muted">召回先在每个来源内汇总像素，再对12来源取平均；精确率合并像素计算；MSE为病例平均，越低越好。精确率仅针对合成注入标签；“未注入”不等于真人确认无损。</p><details><summary>共同0.39阈值的检测补充</summary><p>仅作敏感性检查，没有重选阈值或重算该阈值的修复。相同数值阈值不代表相同校准。旧版在部分任务召回更高，但精确率较低；主结论限定于既有工作点。</p>__COMMON__</details><details><summary>12个未注入底图</summary>__CONTROLS__<p>无注入目标，召回与精确率不作评价。底图改动小不保证加入划痕后不会扩张到未注入区域。</p></details></section>
    <section><h2>平均数没有说明的取舍</h2><p class="warn callout">R1整体进步很大，但细弱明暗子集的匹配版仍有“检出更多、修复误差更高”的问题。下一步先解释这项代价。</p>__BREAKDOWN__<p>R1修复比不修复更差的病例：旧版5/144，匹配版9/144。R2则旧版24/144、匹配版30/144。胜负病例数与误差幅度回答不同问题，必须同时保留。</p><p class="muted">上表是在查看完整分组结果后挑出的解释性子集；没有从总体移除任何病例，也不用于更改启动门槛或挑阈值。R2的相近总召回掩盖了宽度与强度上的差异。</p><p>下一问题：用固定预测掩膜、诊断性去除支持外选区、可见注入真值掩膜和不修复对照，分清误检与 Telea 本身的修改代价。优先复用缓存，必要时只补指定子集推理；该下一步尚未执行。</p></section>
    <section><h2>上一轮预先指定的四个例子</h2><p>沿用原例图，不按本轮胜负挑选。点击可查看2048×1088原尺寸对照。</p>__EXAMPLES__</section>
    <section><h2>证据范围与资源</h2><p>R0复用156份旧版分数缓存；R1/R2重放288份冻结输入，只为旧版新增288次推理；另2次缓存抽查。所有输入hash相同，缓存抽查分数完全一致，12项既有汇总复算一致，16组例图检测与修复回放一致。</p><p>本轮使用第一预定训练顺序和重复访问的12开发来源；不代表独立盲测。R1采用匹配版训练的绘制规则，旧版训练采用另一绘制配方；R2绘制方式对两版均未用于训练。历史54来源、三次训练均值与本轮不能直接拼接排名。</p><p>无模型下载、无新增真实标注、无权重复制。仅保存4个新分数图和4张对照图，输出硬上限50 MB。先检测再修复的流程不变。</p><p><a href="analysis.json">完整分组与来源数据</a> · <a href="decision.json">执行决定</a> · <a href="protocol.json">冻结协议</a> · <a href="plan.json">资源与比较规则</a> · <a href="verification.json">指标核验</a> · <a href="posthoc_strata.json">事后分层</a> · <a href="execution_verification.json">执行记录</a> · <a href="../segformer_cross_renderer_development_20261025/index.html">上一轮报告</a></p></section>
    </main></body></html>'''
    for marker, value in {'__COMPARISON__': comparison, '__COMMON__': common, '__CONTROLS__': controls, '__BREAKDOWN__': breakdown, '__EXAMPLES__': examples}.items(): html = html.replace(marker, value)
    run.store('index.html', html.encode('utf-8'))
    class Audit(HTMLParser):
        def __init__(self): super().__init__(); self.paths = []; self.images = 0; self.sections = 0
        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == 'a': self.paths.append(attrs['href'])
            if tag == 'img': self.paths.append(attrs['src']); self.images += 1
            if tag == 'section': self.sections += 1
    audit = Audit(); audit.feed(html)
    assert audit.images == 4 and audit.sections == 5
    assert all('://' not in x and (OUT / x).is_file() for x in audit.paths)
    write('report_verification.json', {'static_links_passed': True, 'images': audit.images, 'sections': audit.sections,
        'browser_render_verified': False, 'analysis_sha256': run.sha(OUT / 'analysis.json'), 'script_sha256': run.sha(__file__),
        'new_bytes_so_far': run.size(), 'free_bytes': shutil.disk_usage(ROOT).free})
    print('REPORT', OUT / 'index.html', 'bytes', run.size())


if __name__ == '__main__':
    main()
