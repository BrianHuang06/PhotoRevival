"""Report and register the bounded source-coverage pilot after independent checks."""
from pathlib import Path
from html import escape
from html.parser import HTMLParser
import argparse
import ast
import copy
import json
import math
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.evaluation import evaluate_native_point_coverage as ev

exp, data, OUT = ev.exp, ev.data, ev.OUT
read, write, sha, rel, image, digest = ev.read, ev.write, ev.sha, ev.rel, ev.image, ev.digest
LABELS = {'line': '原线状模型', 'control': '8来源候选', 'expanded': '570来源候选',
          'control_union': '原线状＋8来源', 'expanded_union': '原线状＋570来源'}


def number(x, percent=False):
    return '—' if x is None else (f'{x * 100:.2f}%' if percent else f'{x:.4f}')


def preview_arrays(row, assets):
    import cv2
    import numpy as np
    x, clean, labels = ev.load(row)
    masks = ev.masks(row, assets)
    repairs = [cv2.inpaint(x, masks[arm], 3, cv2.INPAINT_TELEA) for arm in ('line', 'control_union', 'expanded_union')]
    target = x.astype(float).copy()
    for key, color in [('ignore_any', [255, 160, 0]), ('line_visible', [0, 220, 120]),
                       ('spot_visible', [255, 40, 70]), ('visible_overlap', [220, 55, 245])]:
        target[labels[key]] = .35 * target[labels[key]] + .65 * np.array(color)
    overlays = []
    for arm in ('line', 'control_union', 'expanded_union'):
        overlay = x.astype(float).copy()
        pred = masks[arm] > 0
        overlay[pred] = .35 * overlay[pred] + .65 * np.array([20, 165, 255])
        overlays.append(overlay.astype('uint8'))
    return [x, clean, *repairs], [target.astype('uint8'), clean, *overlays]


def report():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    p = exp.frozen()
    verify = read(OUT / 'verification.json')
    assert verify['status'] == 'passed'
    summary = read(OUT / 'analysis.json')
    decision = read(OUT / 'interpretation.json')
    localization = read(OUT / 'error_localization.json')
    bands = localization['summary']['expanded_union/all']['macro']
    near_share = bands['within3']['share_of_false_selected_pixels'] + bands['over3_to8']['share_of_false_selected_pixels']
    normal_small = summary['control_union']['matched_control']['macro']['normal_proxy_selection']
    normal_broad = summary['expanded_union']['matched_control']['macro']['normal_proxy_selection']
    mix_small, mix_broad = [summary[a]['matched_mixed']['macro'] for a in ('control_union', 'expanded_union')]
    rows = read(OUT / 'evaluation_manifest.json')
    records = read(OUT / 'evaluation_records.json')
    assets = {(a['arm'], a['input_pixel_sha256']): a for a in read(OUT / 'predictions.json')}
    native = [r for r in rows if r['kind'] == 'native_v2']
    chosen = []
    for i, sid in enumerate(sorted({r['source_id'] for r in native})[:6]):
        fam = (*data.TRAIN_FAMILIES, data.HELDOUT_FAMILY)[i % 3]
        row = next(r for r in native if r['source_id'] == sid and r['family'] == fam
            and r['density'] == ('sparse' if i % 2 == 0 else 'dense')
            and r['layout'] == ('separated' if i % 2 == 0 else 'crossing')
            and r['condition'] == ('line_then_spot' if i % 2 == 0 else 'spot_then_line'))
        chosen.append((row, '前6个来源按预设形态/密度/布局轮换，非按分数挑选'))
    indexed = {(r['id'], r['arm']): r for r in records}
    worst = sorted(decision['source_changes'], key=lambda sid: -decision['source_changes'][sid]['full_mse'])[:2]
    for sid in worst:
        candidates = [r for r in native if r['source_id'] == sid and ev.belongs(r, 'matched_mixed') and r['id'] not in {q[0]['id'] for q in chosen}]
        def increase(r):
            a, b = [indexed[r['id'], arm]['regions']['full']['sse'] for arm in ('expanded_union', 'control_union')]
            return a - b
        chosen.append((max(candidates, key=increase), '结果后诊断：来源整图退步最大之一，再选该来源退步最大的条件；不用于总体估计'))
    previews = []
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 18)
    small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 16)
    titles = ['损伤输入', '注入前弱参考', '原线状 → Telea', '原线状＋8来源 → Telea', '原线状＋570来源 → Telea']
    for i, (row, selection) in enumerate(chosen, 1):
        top, bottom = preview_arrays(row, assets)
        canvas = Image.new('RGB', (2612, 1168), '#eef3f7')
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), f'{row["source_id"]} | {row["family"]} | {row["density"]}/{row["layout"]} | {row["condition"]}', font=font, fill='#183044')
        for col in range(5):
            left = 10 + col * 520
            draw.text((left, 48), titles[col], font=small, fill='#183044')
            draw.text((left, 606), ['新增破损标签：绿线／红点', '参考可能含原生瑕疵', '蓝：预测修复范围', '蓝：预测修复范围', '蓝：预测修复范围'][col], font=small, fill='#183044')
            canvas.paste(Image.fromarray(top[col]), (left, 78))
            canvas.paste(Image.fromarray(bottom[col]), (left, 636))
        path = OUT / 'previews' / f'{i:02d}.png'
        path.parent.mkdir(exist_ok=True)
        assert not path.exists()
        canvas.save(path)
        previews.append({'id': i, 'case_id': row['id'], 'path': rel(path), 'sha256': sha(path), 'selection': selection})
    write(OUT / 'previews.json', previews)
    def table(subset):
        lines = []
        for arm in ev.ARMS:
            m = summary[arm][subset]['macro']
            cells = [LABELS[arm], number(m['spot_selection'], True), number(m['line_selection'], True), number(m['precision'], True),
                     number(m['spot_mse']), number(m['outside_support_mse']), number(m['full_mse'])]
            lines.append('<tr>' + ''.join('<td>' + c + '</td>' for c in cells) + '</tr>')
        return '<div class="scroll"><table><tr><th>方案</th><th>点召回</th><th>线召回</th><th>总体精确率</th><th>点区域MSE</th><th>未注入区MSE</th><th>整图MSE</th></tr>' + ''.join(lines) + '</table></div>'
    source_rows = ''.join('<tr><td>' + escape(sid) + '</td>' + ''.join(f'<td>{v[k] * (100 if k in ("spot_selection", "precision") else 1):+.4f}</td>' for k in ('spot_selection', 'precision', 'spot_mse', 'outside_support_mse', 'full_mse')) + '</tr>' for sid, v in decision['source_changes'].items())
    guards = ''.join(f'<tr><td>{escape(k)}</td><td class="{"ok" if passed else "fail"}">{"通过" if passed else "未通过"}</td></tr>' for k, passed in decision['checks'].items())
    images = ''.join(f'<figure><figcaption>{q["id"]:02d} · {escape(q["selection"])}</figcaption><a href="previews/{q["id"]:02d}.png"><img loading="lazy" src="previews/{q["id"]:02d}.png" alt="输入、弱参考和三组固定Telea修复及预测掩码"></a></figure>' for q in previews)
    result = '预设检查全部通过，保留研究候选，仍需独立确认。' if decision['all_gates_passed'] else '存在未通过的预设检查，保留结果与权重作为研究证据，不替换默认。'
    slices = ''.join(f'<details><summary>{s}</summary>{table(s)}</details>' for s in ev.SUBSETS if s not in ('matched_mixed', 'heldout_mixed', 'legacy_line'))
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>8与570来源点状／混合训练对照</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#eef2f6;color:#193148;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:1250px;margin:auto;padding:32px 24px 60px}}h1{{font-size:32px;line-height:1.3}}h2{{margin-top:32px}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}.cards>div,.notice{{background:white;border:1px solid #dae2e8;border-radius:12px;padding:18px}}.cards strong{{font-size:28px;display:block}}.notice{{border-left:5px solid #bd7928}}table{{border-collapse:collapse;background:white;width:100%}}td,th{{padding:9px 12px;border-bottom:1px solid #dbe3ea;text-align:right;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}.scroll{{overflow:auto}}.ok{{color:#177252}}.fail{{color:#b04729}}a{{color:#1767aa}}figure{{margin:22px 0;background:white;border:1px solid #dae2e8}}figcaption{{padding:10px}}img{{display:block;width:100%;height:auto}}details{{margin:15px 0}}summary{{cursor:pointer;font-weight:650}}small{{color:#51677b}}@media(max-width:650px){{.cards{{grid-template-columns:1fr 1fr}}h1{{font-size:26px}}}}</style><main>
<p>2026-10-27 · 先检测，再用预测掩码进入固定Telea</p><h1>扩大独立来源，是否改善点状与混合破损？</h1>
<div class="cards"><div><strong>8 → 570</strong>训练来源</div><div><strong>1,280 × 2</strong>等预算更新</div><div><strong>{decision['primary_delta'] * 100:+.2f} pp</strong>合并后匹配混合点召回差</div><div><strong>{decision['improving_sources']} / 12</strong>点召回改善来源</div></div>
<p class="notice">{result} 两组使用同一架构、初始化、损伤种子、训练顺序、损失与阈值；唯一计划变量是背景来源范围及由此改变的重复次数。每个来源至少获得一次点状训练。本轮是一个种子的有限试验，12张开发照片曾多次使用，未运行54回归照片，不是新盲测或真实照片标注评估。</p>
<h2>收益与不足需要分开看</h2><p>在无新增损伤控制图上，合并预测的未注入区误选率从{normal_small * 100:.4f}%降到{normal_broad * 100:.4f}%，来源扩充有明显的背景保持收益。但匹配混合图点区域修复MSE变化{(mix_broad['spot_mse'] / mix_small['spot_mse'] - 1) * 100:+.2f}%，整图MSE变化{(mix_broad['full_mse'] / mix_small['full_mse'] - 1) * 100:+.2f}%；不能用控制图改善替代混合修复有效的结论。</p>
<h2>匹配外观：同图线点混合</h2>{table('matched_mixed')}
<p>主比较为“原线状＋570来源”对“原线状＋8来源”。合并取两个预测掩码的并集，不依赖真值选权重。点／线召回指最终二值掩码对各类已知可见像素的覆盖率，不是类别识别准确率。每个来源先汇总计数与误差，再等权平均。</p>
<h2>未参与训练的软斑外观</h2>{table('heldout_mixed')}
<p>soft_pit不在训练中，但与训练生成器共享混合与标签代码，只能检验这项有限外观变化。它不代表真实污渍、撕裂或大面积缺失。</p>
<h2>旧原生线状条件回归</h2>{table('legacy_line')}
<p>旧线状数据沿用原truth/ignore。该部分未注入区统计排除truth与ignore的并集，比新版严格按合成支持区定义的区域更保守，不能跨数据集直接比较绝对MSE。</p>
<h2>全部来源的主比较差值</h2><div class="scroll"><table><tr><th>来源</th><th>点召回Δpp</th><th>精确率Δpp</th><th>点MSEΔ</th><th>未注入MSEΔ</th><th>整图MSEΔ</th></tr>{source_rows}</table></div>
<p>正召回差表示改善，负MSE差表示改善。未只展示平均值或挑选较好的来源。</p>
<h2>结果后的误选定位：下一步先看哪里</h2><p>复用已有掩码，检查96个匹配形态组的192个混合条件，没有追加模型调用或训练。按来源汇总，570来源合并预测中，{bands['within3']['share_of_false_selected_pixels'] * 100:.1f}%的未注入区误选位于合成支持区3像素内，{bands['over3_to8']['share_of_false_selected_pixels'] * 100:.1f}%位于3–8像素，{bands['beyond8']['share_of_false_selected_pixels'] * 100:.1f}%超过8像素。距离区间由SciPy与OpenCV两种实现核验。</p>
<p>约{near_share * 100:.1f}%集中在8像素内，支持优先检查破损邻域过度检出，而不是直接加量或长训；位置相关仍不等于因果证明。下一项应固定570来源数据，先验证局部掩码外扩对修复的贡献，再决定是否需要训练时的局部约束。测试真值只能用于离线诊断，不能用于实际推理选掩码或权重。<a href="error_localization.json">误选定位与限制</a></p>
<h2>预先固定的通过条件</h2><table><tr><th>检查</th><th>结果</th></tr>{guards}</table>
<details><summary>展开稀疏／密集、分离／相交、单类及控制结果</summary>{slices}</details>
<h2>监督与公平性</h2><p>两组从同一原生512 SegFormer-B0权重开始，仍为3,449,569参数。无缩放、无旋转翻转；AdamW重置、同学习率和余弦衰减、同随机种子与1,280步。没有按开发分数挑checkpoint或阈值，阈值均为0.39，Telea半径3。8来源来自此前混合诊断训练池，570来源来自已核验v2训练池，均未混入开发或隔离来源。</p>
<p>已知新增可见破损使用阳性BCE；未注入且不在既有不确定区的像素，约束其接近初始模型对注入前底图的软响应。两项各自按像素数归一化、权重均1。参考响应仅在内存中保存，既不是人工正常标签，也不是损伤真值；可能保留初始模型错误。这轮不能单独证明软约束有效，8来源对照也不是历史4来源纹理实验的重跑。</p>
<h2>核验与成本</h2><p>2,560次训练输入和监督掩码独立回放；{verify['binary_masks_verified']:,}份二值预测、{verify['repair_score_rows_independently_verified']:,}条修复计分及来源汇总复核通过。另重放{verify['unique_reference_gpu_replays']}份初始软响应、{verify['evaluation_gpu_replays']}次预测。两组无跳过更新。只保存两个终点权重、二值掩码和少量预览，没有下载或保存浮点分数、优化器、全量输入／修复图。最终存储与哈希见completion.json。</p>
<h2>像素预览</h2><p>前6张按预定来源顺序与类型轮换；后2张明确用于查看退步。上排为输入、弱参考及三种修复，下排为新增破损标签与预测掩码。点击查看原尺寸。</p>{images}
<p><a href="plan.json">预设计划</a> · <a href="protocol.json">冻结协议</a> · <a href="analysis.json">完整计分</a> · <a href="interpretation.json">通过条件</a> · <a href="verification.json">独立核验</a> · <a href="control/complete.json">8来源训练记录</a> · <a href="expanded/complete.json">570来源训练记录</a></p>
<small>本轮保留研究权重，不更改产品默认。历史数据和停止的弱长线方向保持原状态。HTML及图像文件经静态检查，未声称浏览器渲染测试。</small></main></html>'''
    with (OUT / 'index.html').open('x', encoding='utf-8') as f:
        f.write(html)
    write(OUT / 'report_provenance.json', {'report_sha256': sha(OUT / 'index.html'),
        'script_sha256': sha(Path(__file__)), 'verification_sha256': sha(OUT / 'verification.json')})
    print('Eight previews and report ready.', flush=True)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(v for k, v in attrs if k in ('href', 'src') and v)


def finalize():
    import numpy as np
    from PIL import Image
    p = exp.frozen()
    assert not (OUT / 'completion.json').exists()
    v = read(OUT / 'verification.json')
    assert v['status'] == 'passed'
    assert read(OUT / 'visual_review.json')['status'] == 'reviewed'
    for name, h in v['hashes'].items():
        assert sha(OUT / name) == h
    assert sha(Path(ev.__file__)) == v['evaluator_sha256']
    assert sha(ROOT / 'scripts/evaluation/verify_native_point_coverage.py') == v['verifier_sha256']
    rp = read(OUT / 'report_provenance.json')
    assert sha(Path(__file__)) == rp['script_sha256'] and sha(OUT / 'index.html') == rp['report_sha256']
    rows = {r['id']: r for r in read(OUT / 'evaluation_manifest.json')}
    error = read(OUT / 'error_localization.json')
    assert all(sha(ROOT / name) == h for name, h in error['references'].items())
    scored = {(r['id'], r['arm']): r for r in read(OUT / 'evaluation_records.json')}
    located = read(OUT / 'error_localization_records.json')
    assert len(located) == 576
    for r in located:
        expected = scored[r['group_id'] + '__' + r['condition'], r['arm']]['regions']['normal_proxy']
        assert sum(b['selected'] for b in r['bands'].values()) == expected['selected']
        assert sum(b['pixels'] for b in r['bands'].values()) == expected['pixels']
    for key, item in error['summary'].items():
        arm, density = key.split('/')
        matching = [r for r in located if r['arm'] == arm and (density == 'all' or r['density'] == density)]
        for sid, values in item['per_source'].items():
            rr = [r for r in matching if r['source_id'] == sid]
            total = sum(sum(b['selected'] for b in r['bands'].values()) for r in rr)
            for band, actual in values.items():
                selected = sum(r['bands'][band]['selected'] for r in rr)
                pixels = sum(r['bands'][band]['pixels'] for r in rr)
                assert selected == actual['selected'] and pixels == actual['pixels']
                assert math.isclose(actual['false_selection_rate'], selected / pixels, rel_tol=1e-12)
                expected_share = selected / total if total else None
                assert actual['share_of_false_selected_pixels'] == expected_share
        for band, values in item['macro'].items():
            for metric, actual in values.items():
                samples = [r[band][metric] for r in item['per_source'].values() if r[band][metric] is not None]
                assert math.isclose(actual, sum(samples) / len(samples), rel_tol=1e-12)
    assets = {(a['arm'], a['input_pixel_sha256']): a for a in read(OUT / 'predictions.json')}
    for q in read(OUT / 'previews.json'):
        assert sha(ROOT / q['path']) == q['sha256']
        with Image.open(ROOT / q['path']) as im:
            board = np.asarray(im)
        top, bottom = preview_arrays(rows[q['case_id']], assets)
        for j in range(5):
            left = 10 + 520 * j
            assert np.array_equal(board[78:590, left:left + 512], top[j])
            assert np.array_equal(board[636:1148, left:left + 512], bottom[j])
    parser = Links()
    parser.feed((OUT / 'index.html').read_text(encoding='utf-8'))
    assert all((OUT / link).is_file() for link in parser.links)
    iteration_path, policy_path, notes_path = [ROOT / 'docs' / n for n in ('scratch_detector_iteration.json', 'experiment_retrospective_20261025.json', 'scratch_detection.md')]
    before, policy_before = read(OUT / 'iteration_before.json'), read(OUT / 'policy_before.json')
    assert read(iteration_path) == before and read(policy_path) == policy_before
    notes = notes_path.read_text(encoding='utf-8')
    with (OUT / 'scratch_detection_before.md').open('x', encoding='utf-8') as f:
        f.write(notes)
    interpretation = read(OUT / 'interpretation.json')
    summary = read(OUT / 'analysis.json')
    cm, em = [summary[a]['matched_mixed']['macro'] for a in ('control_union', 'expanded_union')]
    checkpoints = {}
    for arm in ('control', 'expanded'):
        path = OUT / arm / 'endpoint.pt'
        checkpoints[arm] = {'path': rel(path), 'sha256': sha(path), 'parameters': 3449569,
            'scope': 'research_only_not_default', 'threshold': .39}
        write(OUT / (arm + '_research_detector.json'), {**p['init'], 'checkpoint': str(path),
            'checkpoint_sha256': sha(path), 'protocol': str(OUT / 'protocol.json'), 'protocol_sha256': sha(OUT / 'protocol.json'),
            'experiment_arm': arm, 'research_only': True, 'real_validation': 'not evaluated in this pilot'})
    decision = {'id': OUT.name, 'status': 'completed_verified_research_only_not_promoted', 'completed_date': '2026-10-27',
        'report': rel(OUT / 'index.html'), 'protocol': rel(OUT / 'protocol.json'), 'verification': rel(OUT / 'verification.json'),
        'interpretation': rel(OUT / 'interpretation.json'), 'decision_record': rel(OUT / 'decision.json'),
        'checkpoints': checkpoints, 'training_updates': 2560, 'updates_per_arm': 1280,
        'source_counts': {'control': 8, 'expanded': 570}, 'evaluation_sources': 12,
        'primary_delta': interpretation['primary_delta'], 'improving_sources': interpretation['improving_sources'],
        'point_mse_reduction_vs_control': 1 - em['spot_mse'] / cm['spot_mse'],
        'full_mse_change_vs_control': em['full_mse'] / cm['full_mse'] - 1,
        'checks': interpretation['checks'], 'all_gates_passed': interpretation['all_gates_passed'],
        'downloads': 0, 'new_real_annotations': 0, 'historical54_pixels_read': False,
        'product_default_changed': False, 'automatic_followup': False,
        'scope': interpretation['comparison_scope'], 'one_seed_only': True,
        'error_localization': rel(OUT / 'error_localization.json'),
        'retained_gain': {'control_normal_proxy_selection_small': summary['control_union']['matched_control']['macro']['normal_proxy_selection'],
            'control_normal_proxy_selection_expanded': summary['expanded_union']['matched_control']['macro']['normal_proxy_selection'],
            'warning': 'No-injection improvement does not establish mixed-damage repair quality.'},
        'retention_reason': 'Preserve both bounded endpoints and measured benefits/failures; no automatic scaling or default replacement.'}
    write(OUT / 'decision.json', decision)
    iteration, policy = copy.deepcopy(before), copy.deepcopy(policy_before)
    iteration['iteration_history'].append(decision)
    iteration['retained_research_experiments'].append(decision)
    iteration['last_completed_experiment'] = decision
    iteration['last_completed_research'] = decision
    iteration['last_completed_diagnostic'] = decision
    failed = [k for k, value in interpretation['checks'].items() if not value]
    iteration['next_iteration'] = {'status': 'native_point_coverage_pilot_closed_review_tradeoffs_before_new_work',
        'evidence': rel(OUT / 'decision.json'), 'failed_gates': failed, 'no_automatic_training': True,
        'reason': 'Expanded data greatly improves no-injection controls but mixed errors remain. Posthoc76.6%of false selections lie within8pixels of synthetic support. Prioritize bounded boundary/repair attribution before a training-local-constraint plan; no automatic longer training or threshold search.',
        'next_question': 'Does excess predicted area near synthetic damage account for the observed mixed-repair regression? Diagnostic ground truth must not become an inference-time mask selector.',
        'main_candidate_preserved': True, 'product_default_changed': False,
        'stopped_weak_longline_direction_remains_stopped': True}
    policy['rules'].append({'id': 'matched_source_coverage_and_soft_reference_limits',
        'rule': '评估来源扩充时固定初始化、更新预算、损伤种子与监督；同预算下更多来源必然减少重复，不能用训练损失直接判断优劣。初始响应只作软保留约束，不可称正常真值，也不可由本轮单独推断该损失收益。无注入控制误选显著下降不保证混合场景正常区受保护；先定位误选距合成支持区的分布并检验修复影响，再决定局部约束，不自动加量长训。位置关联不当作因果证据，诊断真值不得参与实际推理选权重或掩码。',
        'evidence': rel(OUT / 'decision.json')})
    policy['last_applied_experiment'] = rel(OUT / 'decision.json')
    policy['last_applied_diagnostic'] = rel(OUT / 'verification.json')
    assert iteration['current_iteration_candidate'] == before['current_iteration_candidate']
    assert iteration['research_priority'] == before['research_priority']
    assert policy['latest_user_direction_decision'] == policy_before['latest_user_direction_decision']
    details = f'同预算8→570来源，匹配混合合并点召回变化{interpretation["primary_delta"] * 100:+.3f}pp，{interpretation["improving_sources"]}/12来源改善，点区域MSE变化{(em["spot_mse"] / cm["spot_mse"] - 1) * 100:+.2f}%，整图MSE变化{(em["full_mse"] / cm["full_mse"] - 1) * 100:+.2f}%。未通过项：{", ".join(failed) if failed else "无"}。'
    banner = '> 2026-10-27 原生点状／混合来源扩充对照已完成核验：' + details + ' 保留两组研究权重，默认不变。入口：`artifacts/evaluations/native_point_coverage_pilot_20261027/index.html`。\n\n'
    assert notes.startswith('# 自动划痕检测\n\n')
    notes = notes.replace('# 自动划痕检测\n\n', '# 自动划痕检测\n\n' + banner, 1)
    notes += '\n\n## 2026-10-27：原生点状／混合来源扩充同预算对照\n\n' + details + '\n\n两组从同一原生512 SegFormer-B0开始，各1280步，同损伤形态、强度、位置种子和顺序，仅8来源与570来源及重复次数不同。训练已知新增可见损伤为阳性，未注入区域以初始模型对底图的软响应保留，非硬正常标签。原线状权重冻结，评估三个单模型及两种预测掩码并集，阈值0.39、Telea3，无真值选权重。720新版条件＋156旧线状/控制，12旧开发来源；54未运行。二值掩码1584、修复计分4380、2560训练输入独立复核，另570参考响应和12次预测重放。参数仍3449569；无下载、无浮点分数盘缓存。\n\n这只隔离共同新配方下的来源覆盖，不是旧4来源纹理实验的重跑，也不是软约束消融。完整匹配/留出、稀疏/密集、分离/交叠及各来源结果见报告；保留有用收益与失败，不因点召回上升自动提升默认或长训。\n'
    notes += '\n无注入控制误选率由1.8282%降至0.0021%，但匹配混合精确率仅52.59%，点修复MSE比8来源高12.83%；软斑留出召回下降3.99pp。结果后定位复用了192混合条件：未注入区误选的57.39%在支持区3像素内、19.19%在3–8像素、23.43%超过8像素，均按来源汇总；SciPy/OpenCV距离分档一致，576条定位行与独立计分的正常代理区域总数一致。下一步优先小规模验证局部外扩是否导致修复退步，不能把邻近分布直接当因果或在推理时用真值裁掩码。\n'
    for path, content in ((iteration_path, iteration), (policy_path, policy)):
        path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    notes_path.write_text(notes, encoding='utf-8')
    script_paths = [Path(exp.__file__), Path(ev.__file__), Path(__file__), ROOT / 'scripts/evaluation/verify_native_point_coverage.py',
        ROOT / 'scripts/diagnostics/diagnose_native_point_coverage_errors.py']
    for path in script_paths:
        ast.parse(path.read_text(encoding='utf-8'))
    write(OUT / 'delivery_verification.json', {'status': 'passed', 'preview_panels_verified': 80,
        'local_report_links_checked': len(parser.links), 'browser_render_tested': False,
        'posthoc_location_rows_checked_against_independent_scores': len(located),
        'historical_main_and_stopped_direction_preserved': True,
        'documents_after_sha256': {rel(path): sha(path) for path in (iteration_path, policy_path, notes_path)}})
    exp.frozen()
    total = sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())
    free = shutil.disk_usage(ROOT).free
    assert total < p['resources']['max_new_bytes'] and free > p['resources']['minimum_free_bytes']
    write(OUT / 'completion.json', {'status': 'completed_verified_research_only_not_promoted', 'training_updates': 2560,
        'downloads': 0, 'product_default_changed': False, 'bytes_before_completion': total, 'disk_free_bytes': free,
        'artifact_hashes': {rel(q): sha(q) for q in sorted(OUT.rglob('*')) if q.is_file()},
        'script_hashes': {rel(q): sha(q) for q in script_paths}})
    print(json.dumps({'status': 'completed', 'bytes': sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file()),
        'primary_delta': interpretation['primary_delta'], 'all_gates_passed': interpretation['all_gates_passed']}), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['report', 'finalize'])
    {'report': report, 'finalize': finalize}[ap.parse_args().phase]()
