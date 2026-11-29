"""Report verified endpoint results; no fitting, threshold search or inference."""
from pathlib import Path
import html
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.training import pilot_spot_detection_smallfit as exp

OUT = exp.OUT
read, write, sha, rel = exp.read, exp.write, exp.sha, exp.rel


def pct(x):
    return f'{100*x:.2f}%'


def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>' + ''.join(
        f'<th>{html.escape(str(x))}</th>' for x in headers
    ) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{html.escape(str(x))}</td>' for x in row) + '</tr>'
        for row in rows
    ) + '</tbody></table></div>'


def render():
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    p = exp.frozen()
    v = read(OUT / 'verification.json')
    assert v['status'] == 'passed'
    for name, key in [('analysis.json', 'analysis_sha256'), ('decision.json', 'decision_sha256'),
                      ('evaluation_records.json', 'evaluation_sha256')]:
        assert sha(OUT / name) == v[key]
    assert not (OUT / 'index.html').exists()
    a, d = read(OUT / 'analysis.json'), read(OUT / 'decision.json')
    records = read(OUT / 'evaluation_records.json')
    indexed = {(r['arm'], r['kind'], r['id']): r for r in records}
    out_images = OUT / 'boards'
    out_images.mkdir(exist_ok=True)
    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    font = ImageFont.truetype(str(font_path), 19)
    small = ImageFont.truetype(str(font_path), 16)
    board_records = []

    def mask(record):
        item = record['mask']
        assert sha(ROOT / item['path']) == item['sha256']
        return exp.image(ROOT / item['path'], True)

    def overlay(x, selected, ignored=None):
        result = x.astype(float).copy()
        if ignored is not None:
            result[ignored] = .55*result[ignored] + .45*np.array([255, 175, 0])
        result[selected] = .45*result[selected] + .55*np.array([255, 40, 70])
        return result.clip(0, 255).astype('uint8')

    def board(key, title, panels, selection, related):
        assert len(panels) == 8
        canvas = Image.new('RGB', (2088, 1168), '#f2f4f7')
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), title, font=font, fill='#10243a')
        for i, (label, array) in enumerate(panels):
            x, y = 12+(i % 4)*520, 48+(i//4)*558
            draw.text((x, y), label, font=small, fill='#10243a')
            assert array.shape == (512, 512, 3)
            canvas.paste(Image.fromarray(array), (x, y+30))
        dest = out_images / (key+'.png')
        assert not dest.exists()
        canvas.save(dest)
        board_records.append({'id': key, 'title': title, 'path': rel(dest),
                              'sha256': sha(dest), 'selection': selection, 'related': related,
                              'panel_size': [512, 512], 'image_resized': False})

    cases = {r['id']: r for r in p['train']+p['heldout']}
    selected = read(exp.data.OUT / 'previews.json')
    for i, chosen in enumerate(selected, 1):
        r = cases[chosen['id']]
        x, clean, support, native, target, ignored, *_ = exp.data.arrays(r)
        rr = {arm: indexed[arm, 'point', r['id']] for arm in a}
        mm = {arm: mask(rr[arm]) for arm in a}
        repaired = {arm: cv2.inpaint(x, mm[arm], 3, cv2.INPAINT_TELEA) for arm in a}
        role = '训练来源' if chosen['role'] == 'fit' else '留出来源'
        board(f'{i:02d}', f'{role} | {r["source_id"]} | {r["level"]} | {r["id"]}', [
            ('输入图', x), ('红：点状目标；橙：忽略区', overlay(x, target, ignored)),
            (f'原模型掩码 R={pct(rr["frozen"]["recall"])}', overlay(x, mm['frozen'] > 0)),
            (f'点状分支掩码 R={pct(rr["spot"]["recall"])}', overlay(x, mm['spot'] > 0)),
            ('合成前底图（参考）', clean), ('原模型 → Telea', repaired['frozen']),
            ('同预算线状续训 → Telea', repaired['control']), ('点状分支 → Telea', repaired['spot'])
        ], 'Same six cases fixed in the subset preview before model training.', r['id'])

    worst = max((r for r in records if r['arm'] == 'spot' and r['kind'] == 'point_control'
                 and r['cohort'] == 'heldout'), key=lambda r: r['selected_valid']/r['valid_pixels'])
    x = exp.image(ROOT / worst['input_path'])
    mm = {arm: mask(indexed[arm, 'point_control', worst['id']]) for arm in a}
    board('07', '失败示例 | 无新增损伤底图 | '+worst['source_id'], [
        ('无新增损伤底图（可能有既有损伤）', x), ('原模型掩码', overlay(x, mm['frozen'] > 0)),
        ('线状续训掩码', overlay(x, mm['control'] > 0)), ('点状分支掩码', overlay(x, mm['spot'] > 0)),
        ('原底图', x), ('原模型 → Telea', cv2.inpaint(x, mm['frozen'], 3, cv2.INPAINT_TELEA)),
        ('线状续训 → Telea', cv2.inpaint(x, mm['control'], 3, cv2.INPAINT_TELEA)),
        ('点状分支 → Telea', cv2.inpaint(x, mm['spot'], 3, cv2.INPAINT_TELEA))
    ], 'Post-hoc failure illustration: maximum point-branch control FPR among twelve heldout backgrounds; not representative sampling.', worst['id'])

    line = p['line_regression'][0]
    x, clean = exp.image(line['files']['input']['path']), exp.image(line['clean_path'])
    target = exp.image(line['files']['truth']['path'], True) > 0
    ignored = exp.image(line['files']['ignore']['path'], True) > 0
    mm = {arm: mask(indexed[arm, 'line', line['id']]) for arm in a}
    board('08', '线状回归示例 | 固定协议第一条 | '+line['id'], [
        ('输入图', x), ('红：线状真值；橙：忽略区', overlay(x, target, ignored)),
        ('原模型掩码', overlay(x, mm['frozen'] > 0)), ('点状分支掩码', overlay(x, mm['spot'] > 0)),
        ('注入前底图', clean), ('原模型 → Telea', cv2.inpaint(x, mm['frozen'], 3, cv2.INPAINT_TELEA)),
        ('线状续训 → Telea', cv2.inpaint(x, mm['control'], 3, cv2.INPAINT_TELEA)),
        ('点状分支 → Telea', cv2.inpaint(x, mm['spot'], 3, cv2.INPAINT_TELEA))
    ], 'First line-regression case in frozen protocol, not selected by performance.', line['id'])
    write(OUT / 'boards.json', board_records)

    for arm in ('control', 'spot'):
        config = dict(p['init'])
        config.pop('crop_arm', None)
        config.update(experiment_arm=arm, checkpoint=str((OUT/arm/'endpoint.pt').resolve()),
                      checkpoint_sha256=sha(OUT/arm/'endpoint.pt'), protocol=str((OUT/'protocol.json').resolve()),
                      protocol_sha256=sha(OUT/'protocol.json'), research_only=True,
                      validation_scope='Synthetic 512 point-like subset; not validated for real photographs or arbitrary resolutions.')
        write(OUT / (arm+'_research_detector.json'), config)

    h = a['spot']['heldout']
    f, c = a['frozen']['heldout'], a['control']['heldout']
    interpretation = {
        'status': 'retained_point_learning_gain_not_promoted',
        'point_recall_gain_vs_frozen_pp': 100*(h['source_macro_recall']-f['source_macro_recall']),
        'point_recall_gain_vs_control_pp': 100*(h['source_macro_recall']-c['source_macro_recall']),
        'point_mse_reduction_vs_frozen': 1-h['point_mse']/f['point_mse'],
        'point_mse_reduction_vs_control': 1-h['point_mse']/c['point_mse'],
        'whole_mse_reduction_vs_frozen': 1-h['full_mse']/f['full_mse'],
        'heldout_sources_improved': d['improving_heldout_sources'],
        'line_recall_loss_pp': 100*(a['frozen']['line']['source_macro_recall']-a['spot']['line']['source_macro_recall']),
        'line_precision_loss_pp': 100*(a['frozen']['line']['precision']-a['spot']['line']['precision']),
        'conclusion': 'Same architecture can learn substantial point-like detection and repair benefits under this training package. Limited-background fitting leaves a large transfer gap, false-positive repair cost and line regression. It is evidence of task-data mismatch, not a proven universal detector or a clean causal isolation of morphology.',
        'next_decision': 'Retain both endpoints and frozen line reference. No automatic continuation. Before any future training, separate training-side false-positive structure errors from boundary halos and assess whether a broader source-disjoint point curriculum can reduce false edits while preserving the line branch. Do not use heldout labels as new training labels.',
        'scope_limits': p['limitations']+[
            'Existing512 crops may have upstream resizing; this is not original-photo native-pixel transfer.',
            'Point-evaluable precision excludes ignored other damage; controls are not human-certified damage-free.',
            'Point-instance count is dominated by dense clusters; sparse-heldout215 components and mixed100 are small subgroups.',
            'Threshold .39 inherited; it is not calibrated for this point branch. No threshold optimization was performed.',
            '12development sources were reused historically; possible shared texture assets prevent independent texture-generalization claims.',
            'Only one deterministic order, four fitting backgrounds and640updates per arm; no universal architecture ranking.'
        ],
        'product_default_changed': False, 'automatic_next_experiment': False,
    }
    write(OUT / 'interpretation.json', interpretation)

    arms = ('frozen', 'control', 'spot')
    labels = ('原模型', '同预算线状续训', '点状分支')
    rows = []
    for label, key, kind in [
        ('点状像素召回 ↑', 'source_macro_recall', 'pct'),
        ('点状实例召回（覆盖≥50%）↑', 'source_macro_instance_recall50', 'pct'),
        ('点状可评区域精确率 ↑', 'pixel_precision', 'pct'),
        ('点状区域 Telea MSE ↓', 'point_mse', 'num'),
        ('全图 Telea MSE ↓', 'full_mse', 'num'),
        ('未注入区域 Telea MSE ↓', 'uninjected_mse', 'num'),
        ('无新增损伤底图候选率 ↓', 'control_fpr', 'small'),
        ('底图经 Telea 后 MSE ↓', 'control_mse', 'num')
    ]:
        fmt = pct if kind == 'pct' else (lambda x: f'{100*x:.4f}%') if kind == 'small' else (lambda x: f'{x:.4f}')
        rows.append([label]+[fmt(a[arm]['heldout'][key]) for arm in arms])

    body = [f'''<header><div class="eyebrow">PHOTO REVIVAL · 2026-10-27 · 有限小样本诊断</div>
    <h1>点状破损能学会，但误检与线状退化仍是障碍</h1>
    <p>同一 SegFormer，参数量均为 3,449,569。4 个训练来源 / 12 张图；12 个留出来源 / 36 张图。
    两组各 640 步，阈值固定 0.39，检测 → 预测掩码 → Telea（半径 3）。</p></header>
    <section class="callout"><strong>保留研究权重，默认检测器不变。</strong>
    留出点状召回 {pct(f['source_macro_recall'])} → {pct(h['source_macro_recall'])}；
    点状修复 MSE 下降 {pct(interpretation['point_mse_reduction_vs_frozen'])}，12/12 来源召回改善。
    但精确率仅 {pct(h['pixel_precision'])}，底图候选率升至 {pct(h['control_fpr'])}，线状精确率从
    {pct(a['frozen']['line']['precision'])} 降至 {pct(a['spot']['line']['precision'])}。
    本轮结束，不自动长训或扩量。</section>''']
    body += ['<h2>留出来源：收益与代价</h2>', table(['指标', *labels], rows),
             '<p class="note">召回先在每个来源汇总三个强度，再对来源等权平均；精确率与底图候选率按像素汇总。MSE 使用 0–255 RGB，越低越好。'
             '点状精确率只统计可评区域，其他合成损伤被忽略，不能解释为全图点状语义准确率。底图可能含既有损伤，因此底图候选率是合成协议下的误检代理。</p>']
    body += ['<h2>为什么先做这一步</h2><p>旧模型几乎漏掉现有纹理合成图中的点状损伤。'
             '原架构已有细节分支；先检验对应训练数据能否让它学会点状，比直接换更大网络更能定位问题。'
             '继续线状训练的同预算对照只把留出召回提高到 2.02%，点状训练提高到 44.03%，支持任务数据需要对齐。'
             '两组破损输入和忽略语义不同，因此比较的是训练方案，不能把全部差异归因于单一几何因素。</p>']
    fit_rows = [[labels[i], pct(a[arm]['train']['source_macro_recall']), pct(a[arm]['train']['pixel_precision']),
                 pct(a[arm]['train']['source_macro_instance_recall50']), pct(a[arm]['train']['min_case_recall']),
                 pct(a[arm]['train']['min_case_precision'])] for i, arm in enumerate(arms)]
    body += ['<h2>拟合、迁移、能力保留分开判断</h2>',
             table(['训练来源', '宏平均召回', '汇总精确率', '宏平均实例召回', '最差图召回', '最差图精确率'], fit_rows),
             '<p>训练点状召回 87.16%，留出 44.03%，存在明显迁移差距；训练集也未达到“每张图三项均≥90%”的完整拟合标准。'
             '640 步未达标不能证明架构学不会。冻结的拟合、留出综合保护、线状保留三组门槛均未全过。</p>',
             table(['线状回归（同12来源144张）', '召回', '精确率', 'Telea 全图 MSE'],
                   [[labels[i], pct(a[arm]['line']['source_macro_recall']), pct(a[arm]['line']['precision']),
                     f'{a[arm]["line"]["full_mse"]:.4f}'] for i, arm in enumerate(arms)]),
             '<p>不能用点状权重直接替换线状权重，也不能未经验证就合并两者掩码；额外误选会传递到修复。</p>']
    source_rows = []
    for sid, item in h['per_source'].items():
        source_rows.append([sid, pct(f['per_source'][sid]['recall']), pct(c['per_source'][sid]['recall']),
                           pct(item['recall']), pct(item['precision']), f'{item["point_mse"]:.2f}',
                           f'{item["uninjected_mse"]:.2f}'])
    body += ['<h2>全部12个留出来源</h2>', table(['来源', '原召回', '续训召回', '点状召回', '点状精确率', '点状MSE', '未注入MSE'], source_rows)]
    strata = [[key, f'{value["components"]:,}', pct(value['pixel_recall']), pct(value['instance_recall50'])]
              for key, value in h['strata'].items()]
    body += ['<h2>点状分层（汇总计数）</h2>', table(['分层', '组件数', '像素召回', '实例召回'], strata),
             '<p class="note">这里按组件/像素汇总，不是来源宏平均。密集点簇占主导，稀疏点只有215个，混合明暗100个；'
             '不能将本轮结论概括为已解决所有孤立点。面积 1–9 / 10–64 / 65–256 均为像素。</p>']
    body += ['<h2>原尺寸对照图</h2><p>点击展开原尺寸；各格为未经缩放的512×512图。前六组在训练前固定，包含四组训练来源与两组留出来源。'
             '第七组按留出底图最高误检率选择，明确展示失败；第八组为冻结线状协议第一条。掩码由模型自动预测，未手工补边。</p>']
    for item in board_records:
        href = Path(item['path']).relative_to(Path(rel(OUT))).as_posix()
        body.append(f'<figure><figcaption>{html.escape(item["title"])}</figcaption><a href="{href}"><img loading="lazy" src="{href}" alt="{html.escape(item["title"])}"></a></figure>')
    body += ['<h2>数据与结论边界</h2><ul>'
             '<li>在旧纹理合成图里筛选可见的8连通组件：面积≤256、最大跨度≤32、长宽比≤3、填充率≥0.2，最大RGB差≥3。其它损伤忽略，未当作正常背景训练。</li>'
             '<li>这是几何点状子集，含短碎划痕；不是新增的人工语义标注。已核查旧原生不确定区记录，本次选中48图没有匹配的旧忽略标记；不能视为人审确认无真实损伤。不新增真实标注。</li>'
             '<li>四个拟合来源与十二个留出来源互不重叠，但后者曾多轮使用，且可能共享合成纹理资源；不称为全新盲测或纹理域外泛化。</li>'
             '<li>复用既有512图，无本轮缩放；上游可能已缩放，不能宣称原照片原生像素泛化。54个历史回归来源本轮未使用。</li>'
             '<li>本轮只验证 Telea 固定对照，没有用真值掩码修复，也没有再跑 A 修复头。</li></ul>',
             '<h2>保存与核验</h2><p>保存两份最终权重、二值掩码、标量日志和对照图；无优化器续训状态、浮点预测分数缓存或新数据下载。'
             '独立复核1280条训练输入、660组掩码与Telea结果；9组CPU/GPU掩码逐像素相等。'
             '来源隔离、标签几何与输入哈希已核验。数值核验通过不等于模型达到了应用门槛。</p>',
             '<p><a href="protocol.json">冻结协议</a> · <a href="analysis.json">完整指标</a> · <a href="decision.json">门槛判定</a> · '
             '<a href="verification.json">独立核验</a> · <a href="interpretation.json">解释与限制</a> · '
             '<a href="spot_research_detector.json">点状研究配置</a> · <a href="boards.json">图片选择记录</a></p>']
    style = '''body{margin:0;background:#f4f6f8;color:#172b43;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1200px;margin:auto;padding:38px 24px 80px}header{padding:28px 0}.eyebrow{font-size:13px;letter-spacing:.06em;color:#52657a}h1{font-size:34px;line-height:1.4}h2{margin-top:42px;font-size:23px}.callout{background:#e8f0f7;border-left:5px solid #3675a5;padding:20px 24px}.note{color:#57677b;font-size:14px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}th,td{padding:10px 14px;border-bottom:1px solid #dfe5eb;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#e8edf3}figure{margin:28px 0;background:white;padding:12px}figcaption{font-weight:650;margin-bottom:8px}img{width:100%;height:auto;display:block}a{color:#1666a1}strong{display:block;margin-bottom:8px}@media(max-width:600px){main{padding:18px 12px}h1{font-size:27px}}'''
    (OUT / 'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>点状破损小样本诊断</title><style>'+style+'</style><main>'+''.join(body)+'</main></html>', encoding='utf-8')
    exp.frozen()
    print(json.dumps({'report': rel(OUT/'index.html'), 'boards': len(board_records),
                      'total_bytes': sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file()),
                      'point_repair_reduction': interpretation['point_mse_reduction_vs_frozen']}, ensure_ascii=False))


if __name__ == '__main__':
    render()
