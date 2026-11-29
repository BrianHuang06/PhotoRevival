"""Verified paired mixed-damage readout and eight preselected native previews."""
from pathlib import Path
import html
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.evaluation import evaluate_mixed_damage as exp
from scripts.evaluation.report_spot_detection_smallfit import table

OUT = exp.OUT
read, write, sha, rel = exp.read, exp.write, exp.sha, exp.rel
NAMES = {'line': '仅线状模型', 'spot': '仅点状模型', 'union': '直接合并', 'routed': '旧形状规则合并'}


def pct(value):
    return '—' if value is None else f'{value * 100:.2f}%'


def num(value):
    return '—' if value is None else f'{value:.3f}'


def report():
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    p = exp.frozen()
    verification = read(OUT / 'verification.json')
    assert verification['status'] == 'passed' and not (OUT / 'index.html').exists()
    for name, h in verification['hashes'].items():
        assert sha(OUT / name) == h
    analysis = read(OUT / 'analysis.json')
    pairs = read(OUT / 'paired_analysis.json')
    a = analysis['development']
    metrics = {arm: a[arm]['mixed']['macro'] for arm in exp.ARMS}
    base = metrics['line']
    effects = {}
    for arm in ('spot', 'union', 'routed'):
        m = metrics[arm]
        sources = a[arm]['mixed']['per_source']
        b_sources = a['line']['mixed']['per_source']
        effects[arm] = {
            'point_recall_gain_pp': (m['spot_selection'] - base['spot_selection']) * 100,
            'point_mse_reduction': 1 - m['spot_mse'] / base['spot_mse'],
            'visible_mse_reduction': 1 - m['any_mse'] / base['any_mse'],
            'full_mse_relative_change': m['full_mse'] / base['full_mse'] - 1,
            'improved_point_recall_sources': sum(v['spot_selection'] > b_sources[s]['spot_selection'] for s, v in sources.items()),
            'improved_full_mse_sources': sum(v['full_mse'] < b_sources[s]['full_mse'] for s, v in sources.items()),
        }
    interpretation = {
        'status': 'verified_partial_point_gain_with_false_edit_regression', 'effects_vs_line': effects,
        'context_on_exact_unchanged_visible_pixels': {
            'line_model_line_delta_pp': pairs['development']['line']['line_unchanged_visible_all']['macro']['delta'] * 100,
            'spot_model_point_delta_pp': pairs['development']['spot']['spot_unchanged_visible_all']['macro']['delta'] * 100,
        },
        'conclusion': '两专家合并在全部12开发来源提高点状召回，损伤区修复也改善，但点状分支引入明显未注入区误改。收益并非不存在；总体收益受少数来源的大幅退步和稀疏场景代价限制。旧形状规则减少部分误改，却进一步损失点状覆盖，不能解决取舍。',
        'next_candidate': '优先验证点状分支的同底图配对监督：无新增损伤、仅线、仅点、混合共同约束点状类别，并继续冻结线状权重。与同预算点状续训对照，单独检查稀疏点、密集点、纹理来源和两类保留；先冻结必要性、损失定义和预算，再决定是否训练。',
        'next_candidate_is_proposal_not_started': True,
        'do_not_infer': ['不能把本轮合成划痕98%以上召回与旧弱划痕结果直接比较：绘制外观和难度不同。',
            '不能根据开发真值挑选单张图权重或损伤类型；推理阶段必须自动产生掩码。',
            '8个训练池来源的本轮分数不是新数据拟合成绩；没有进行新训练。',
            '未注入区是参考内容保留代理，部分原生损伤未知，不是人审真实误检率。'],
        'training_updates': 0, 'downloads': 0, 'product_default_changed': False,
        'automatic_followup': False, 'stopped_weak_longline_direction_remains_stopped': True,
    }
    write(OUT / 'interpretation.json', interpretation)
    dataset = {r['id']: r for r in read(ROOT / p['manifest'])}
    rows = {(r['id'], r['arm']): r for r in read(OUT / 'evaluation_records.json')}
    assets = exp.mask_index()
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 20)
    small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)
    boards = []
    for i, rid in enumerate(p['preview_input_ids'], 1):
        r = dataset[rid]
        x, clean, m = exp.data.load_case(r)
        masks = exp.masks_for(r, assets, p['rule'])
        title = f'{r["role"]} | {r["source_id"]} | {r["density"]} / {r["layout"]} / {r["condition"]}'
        canvas = Image.new('RGB', (3132, 1192), '#f2f5f8')
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), title, fill='#172b43', font=font)
        panels = [x]
        truth = x.astype(float).copy()
        for key, color in [('ignore_any', [255, 150, 0]), ('line_visible', [10, 220, 110]),
                           ('spot_visible', [255, 55, 55]), ('visible_overlap', [220, 60, 250]),
                           ('ambiguous_visible', [255, 220, 0])]:
            truth[m[key]] = .35 * truth[m[key]] + .65 * np.array(color)
        panels.append(truth.astype('uint8'))
        repaired = [clean, None]
        top_titles = ['输入：混合破损', '标签：绿线 / 红点 / 紫交叠']
        bottom_titles = ['注入前底图：修复参考', '图例与本图指标']
        for arm in exp.ARMS:
            mask = masks[arm]
            pred = mask > 0
            overlay = x.astype(float).copy()
            for region, color in [(m['any_visible'] & pred, [0, 220, 100]),
                                  (~m['any_visible'] & ~m['ignore_any'] & pred, [255, 0, 190]),
                                  (m['any_visible'] & ~pred, [255, 210, 0]),
                                  (m['ignore_any'] & pred, [20, 140, 255])]:
                overlay[region] = .3 * overlay[region] + .7 * np.array(color)
            panels.append(overlay.astype('uint8'))
            result = cv2.inpaint(x, mask, 3, cv2.INPAINT_TELEA)
            assert exp.digest(result) == rows[rid, arm]['repair_pixel_sha256']
            repaired.append(result)
            top_titles.append(NAMES[arm] + '：检测')
            bottom_titles.append(NAMES[arm] + '：Telea')
        for j in range(6):
            left = 10 + j * 520
            draw.text((left, 52), top_titles[j], font=small, fill='#172b43')
            draw.text((left, 624), bottom_titles[j], font=small, fill='#172b43')
            canvas.paste(Image.fromarray(panels[j]), (left, 92))
            if repaired[j] is not None:
                canvas.paste(Image.fromarray(repaired[j]), (left, 660))
        text_lines = ['预测图：绿=检出；黄=漏检', '粉=可评区域误选；蓝=忽略区选中', '所有修复均来自对应预测掩码', '', '本图：点召回 / 未注入区MSE']
        for arm in exp.ARMS:
            rr = rows[rid, arm]['regions']
            text_lines.append(NAMES[arm])
            text_lines.append(f'{pct(exp.ratio(rr["spot"]["selected"], rr["spot"]["pixels"]))} / {num(exp.ratio(rr["outside_support"]["sse"], 3 * rr["outside_support"]["pixels"]))}')
        for j, line in enumerate(text_lines):
            draw.text((540, 677 + 31 * j), line, font=small, fill='#172b43')
        path = OUT / 'previews' / f'{i:02d}.png'
        path.parent.mkdir(exist_ok=True)
        assert not path.exists()
        canvas.save(path)
        boards.append({'id': f'{i:02d}', 'input_id': rid, 'title': title, 'path': rel(path), 'sha256': sha(path),
            'selection': 'All eight preview IDs frozen before inference; not chosen for outcome.', 'native_panel_size': 512})
    write(OUT / 'previews.json', boards)

    summary_rows = [[NAMES[arm], pct(metrics[arm]['line_selection']), pct(metrics[arm]['spot_selection']),
        pct(metrics[arm]['precision']), num(metrics[arm]['spot_mse']), num(metrics[arm]['outside_support_mse']), num(metrics[arm]['full_mse'])] for arm in exp.ARMS]
    source_rows = []
    for sid in a['line']['mixed']['per_source']:
        ss = {arm: a[arm]['mixed']['per_source'][sid] for arm in exp.ARMS}
        source_rows.append([sid, num(ss['line']['full_mse']), num(ss['union']['full_mse']), num(ss['routed']['full_mse']),
            num(ss['union']['outside_support_mse']), pct(ss['line']['spot_selection']), pct(ss['union']['spot_selection'])])
    strata = []
    for subset in p['slices']:
        if subset.startswith('mixed_'):
            for arm in ('line', 'union', 'routed'):
                m = a[arm][subset]['macro']
                strata.append([subset.removeprefix('mixed_'), NAMES[arm], pct(m['line_selection']), pct(m['spot_selection']),
                    pct(m['precision']), num(m['full_mse']), num(m['outside_support_mse'])])
    body = ['''<header><div class="eyebrow">PHOTO REVIVAL · 2026-10-27 · 固定权重 / 无训练</div>
    <h1>混合破损：补检收益与误改代价</h1>
    <p>两份已有SegFormer权重，阈值均为0.39。比较仅线状、仅点状、直接合并、旧形状规则过滤后合并。
    全部使用预测掩码进入半径3的Telea，没有按真值选权重，也没有调阈值。</p></header>
    <section class="callout"><strong>点状检出和破损区修复有实质收益，但当前组合仍未解决误改。</strong>
    直接合并把混合图的点状召回30.26%提高到56.45%，点状区域修复误差下降41.28%；
    未注入区MSE却从0.053增加到16.341，整图MSE上升6.38%。
    12个来源全部点状召回改善，8个来源整图修复改善；少数来源的大幅退步不能被平均改善个数掩盖。</section>''',
    '<h2>混合场景：12个既有开发来源</h2>',
    table(['方法', '线召回', '点召回', '总体精确率', '点状修复MSE↓', '未注入区MSE↓', '整图MSE↓'], summary_rows),
    '<p class="note">全部按来源等权平均；来源内汇总像素计数与误差。总体精确率使用总可见损伤，合法的另一类不算误检。'
    '两份模型都是二值检测器，分类型召回不代表输出了可靠类别。未注入区代价衡量保留原参考内容，原图可能仍有旧损伤。</p>',
    '<h2>混合本身改变了多少检出</h2><p>在单类和混合图中均可见、且该像素RGB完全未变的相同位置上，'
    f'线状模型线召回变化{interpretation["context_on_exact_unchanged_visible_pixels"]["line_model_line_delta_pp"]:+.2f}个百分点，'
    f'点状模型点召回变化{interpretation["context_on_exact_unchanged_visible_pixels"]["spot_model_point_delta_pp"]:+.2f}个百分点。'
    '这说明周围新增破损会影响响应，但点状分支在无新增破损底图上也有大量响应，不能把全部问题归给交叠遮挡。</p>',
    table(['方法', '仅线图线召回', '仅点图点召回', '底图候选率', '底图修复MSE↓'],
        [[NAMES[arm], pct(a[arm]['line_only']['macro']['line_selection']), pct(a[arm]['spot_only']['macro']['spot_selection']),
          pct(a[arm]['control']['macro']['normal_proxy_selection']), num(a[arm]['control']['macro']['full_mse'])] for arm in exp.ARMS]),
    '<h2>稀疏、密集和交叠分别看</h2>',
    table(['场景', '方法', '线召回', '点召回', '总体精确率', '整图MSE↓', '未注入区MSE↓'], strata),
    '<p>直接合并在密集两组的整图误差低于仅线状，在稀疏两组反而更高。旧规则合并虽减少未注入区代价，'
    '但混合点召回降到49.99%，整图MSE比仅线状高9.69%；不继续扩大形状规则搜索。</p>',
    '<h2>所有开发来源，不只看均值</h2>',
    table(['来源', '线状整图MSE', '直接合并整图MSE', '规则合并整图MSE', '直接合并未注入MSE', '线状点召回', '合并点召回'], source_rows),
    '<p>image-373与image-272的误改尤为明显。两种组合都保留为部分收益对照，不替换默认。'
    '本轮的程序线条较容易，不能把98%以上线召回当成之前弱划痕任务的新成绩。</p>',
    '<h2>下一步的依据</h2><p>' + html.escape(interpretation['next_candidate']) + '</p>'
    '<p>此处为下一方案建议，尚未训练。优先解决点状分支对参考纹理的额外选区；当前证据不支持只调混合权重或继续筛面积。</p>',
    '<h2>预先固定的八组图像</h2><p>每格原生512像素。上排为输入、类别标签、四组预测；预测图绿为检出、黄为漏检、粉为可评区域误选、蓝为忽略区选中。'
    '下排为注入前参考、图例和四组Telea修复。点击查看原尺寸。</p>']
    for b in boards:
        href = 'previews/' + Path(b['path']).name
        body.append(f'<figure><figcaption>{html.escape(b["title"])}</figcaption><a href="{href}"><img src="{href}" alt="{html.escape(b["title"])}" loading="lazy"></a></figure>')
    body += ['<h2>核验、来源与边界</h2><p>20底图、80组配对、400逻辑条件，去重后240输入。8训练池来源与12历史开发来源分开报告；'
        '历史54与封存测试未使用。两模型480次主推理，另外20次重放一致；1600条掩码/Telea指标、2560条配对记录、来源汇总和门槛独立核验通过。'
        '只保存二值预测与少量预览，没有新增权重或分数缓存。</p><ul>' + ''.join('<li>' + html.escape(x) + '</li>' for x in p['limitations']) + '</ul>',
        '<p><a href="protocol.json">冻结协议</a> · <a href="analysis.json">全部分组指标</a> · <a href="paired_analysis.json">同位置配对指标</a> · '
        '<a href="decision.json">门槛结论</a> · <a href="verification.json">独立核验</a> · <a href="interpretation.json">结论与下一步依据</a></p>']
    css = '''body{margin:0;background:#f4f6f8;color:#182c42;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1320px;margin:auto;padding:34px 24px 80px}.eyebrow,.note{color:#58697c;font-size:14px}h1{font-size:34px;line-height:1.4}h2{margin-top:42px;font-size:23px}.callout{padding:22px;background:#e8eff7;border-left:5px solid #387ab0}strong{display:block;margin-bottom:7px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}th,td{text-align:right;white-space:nowrap;border-bottom:1px solid #dfe6ee;padding:10px 12px}th{background:#e7edf4}th:first-child,td:first-child{text-align:left}figure{margin:28px 0;padding:12px;background:white}figcaption{font-weight:650;margin-bottom:8px}img{width:100%;height:auto;display:block}a{color:#1768a8}@media(max-width:600px){main{padding:18px 12px}h1{font-size:27px}}'''
    (OUT / 'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>混合破损固定权重对照</title><style>' + css + '</style><main>' + ''.join(body) + '</main></html>', encoding='utf-8')
    exp.frozen()
    print('Report and8preselected native boards written.', flush=True)


if __name__ == '__main__':
    report()
