"""Present verified results; never run training or change frozen evaluators."""
from pathlib import Path
import hashlib
import html
import json
import zipfile
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'artifacts/evaluations/sdxl_train1024_20261111'
OUT = RUN / 'evaluation_v3'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    summary = read(OUT / 'metrics_summary.json')
    verified = read(OUT / 'delivery_verification.json')
    protocol = read(OUT / 'protocol.json')
    execution = read(OUT / 'execution.json')
    assert verified['passed'] and verified['outputs'] == 372
    assert all((OUT / (arm + '_complete.json')).exists() for arm in ('base', 'old512', 'new1024'))
    assert execution['status'] == 'computed_visual_review_pending', execution
    assert sha(OUT / 'protocol.json') == verified['protocol_sha256'] == summary['protocol_sha256']
    train = verified['training']
    checkpoint = Path(read(protocol['config'])['output_dir']) / 'final'
    assert sha(checkpoint / 'adapter_model.safetensors') == train['adapter_sha256']
    assert train['optimizer_steps'] == 568 and train['resolution'] == 1024
    visual = read(OUT / 'visual_review.json')
    visual['numerical_evaluation_pending'] = False
    write(OUT / 'visual_review.json', visual)
    accepted = summary['numerical_gate_passed'] and visual['visual_guard_passed']
    completion = dict(status='completed', quality_accepted=accepted,
        numerical_gate_passed=summary['numerical_gate_passed'], visual_guard_passed=visual['visual_guard_passed'],
        outputs=372, validation_sources=29, validation_cases=116, real_photos=8,
        fresh_corrected_inferences=326, verified_reused_outputs=46,
        training_samples=2272, training_sources=568, optimizer_updates=568,
        checkpoint=str(checkpoint), adapter_sha256=train['adapter_sha256'],
        training_protocol_sha256=sha(RUN / 'protocol_v2.json'),
        evaluation_protocol_sha256=sha(OUT / 'protocol.json'),
        original_synthetic_metrics_invalid=True, production_changed=False,
        blind_test=False, automatic_training_extension=False,
        decision='Retain research checkpoint; repair improves but normal-content false edits and incomplete repairs fail acceptance.')
    write(OUT / 'completion.json', completion)
    names = {'input': '未修复输入', 'base': '基础SDXL', 'old512': '旧512训练LoRA', 'new1024': '新1024训练LoRA'}
    metrics = [('all_damage_mse', '全部破损MSE'), ('damage_mse', '命中破损MSE'), ('normal_mae', '选中正常MAE'),
               ('all_normal_mae', '全部正常MAE'), ('boundary_normal_mae', '正常边界MAE')]
    table = '| 指标（越低越好） | 未修复输入 | 基础SDXL | 旧512训练LoRA | 新1024训练LoRA |\n|---|---:|---:|---:|---:|\n'
    for key, label in metrics:
        table += '| ' + label + ' | ' + ' | '.join(f"{summary['means'][a][key]:.4f}" for a in names) + ' |\n'
    kind_table = '| 场景 | 指标 | 基础SDXL | 旧LoRA | 新LoRA | 相对旧LoRA |\n|---|---|---:|---:|---:|---:|\n'
    for kind, label in [('bright_thin', '亮细痕'), ('dark_thin', '暗细痕'), ('white_loss', '白色缺损'), ('identity', '原样近干净')]:
        key = 'normal_mae' if kind == 'identity' else 'all_damage_mse'
        values = [summary['per_kind'][kind][a][key] for a in ('base', 'old512', 'new1024')]
        change = (values[2] / values[1] - 1) * 100
        kind_table += '| ' + label + ' | ' + dict(metrics)[key] + ' | ' + ' | '.join(f'{v:.2f}' for v in values) + f' | {change:+.2f}% |\n'
    changes = {}
    for arm in ('input', 'base', 'old512'):
        changes[arm] = {key: summary['comparisons']['new1024_vs_' + arm][key]['percent_change'] for key, _ in metrics}
    old = changes['old512']; base = changes['base']; inp = changes['input']
    result_text = (
        f"正式1024训练和全部372份对照输出已完成并核验。新模型相对旧LoRA，全部破损MSE变化{old['all_damage_mse']:+.2f}%，"
        f"命中破损MSE变化{old['damage_mse']:+.2f}%，选中正常MAE变化{old['normal_mae']:+.2f}%；"
        f"相对基础SDXL分别为{base['all_damage_mse']:+.2f}%、{base['damage_mse']:+.2f}%、{base['normal_mae']:+.2f}%。"
        f"相对未修复输入，全部破损MSE变化{inp['all_damage_mse']:+.2f}%。数值门槛{'通过' if summary['numerical_gate_passed'] else '未通过'}，"
        "真实照片视觉门槛未通过；保留研究权重，不替换网页模型。所有结果均来自修正版验证。"
    )
    report_path = ROOT / 'docs/sdxl_train1024_20261111.md'
    report = report_path.read_text(encoding='utf-8')
    old_status = '当前状态：1024正式训练完成；首版开发验证发现合成颜色错误，现已修正并正在重跑受影响的对照推理。训练及8张真实照片结果不受影响。'
    report = report.replace(old_status, '当前状态：训练、修正版三模型推理、372份输出核验及全部8张真实照片视觉复查完成；质量验收未通过。训练及真实照片结果不受首版验证合成错误影响。')
    report = report.replace('87组受损开发样本中位数100%、合并覆盖69.339%。', '修正版87组受损开发样本中位数100%、合并覆盖76.887%；其中亮细线99.982%、暗细线99.932%、白缺口66.900%。')
    report = report.replace('**开发验证纠错：上段开发覆盖69.339%及首版开发MSE结果均属于已作废版本，不作为最终结论。**', '**开发验证纠错：首版开发覆盖69.339%及首版开发MSE结果均已作废，上段已改用修正版覆盖。**')
    report = report.replace('评测计划：全部116组开发输入和8张历史真实整图', '完成评测：全部116组开发输入和8张历史真实整图')
    stale = '执行文件：`scripts/data/prepare_sdxl_1024_20261111.py`、`scripts/training/train_sdxl_1024_20261111.py`、`scripts/evaluation/evaluate_sdxl_1024_20261111.py`。新实验协议将在数据核验完成后、训练开始前固定实现及输入哈希。'
    report = report.replace(stale, '实际正式训练入口为`train_sdxl_1024_20261111_v2.py`，最终评估入口为`evaluate_sdxl_1024_20261111_v3.py`。两者使用各自冻结协议；原始失败入口不作为新运行默认。')
    visual_lines = '\n'.join('- **' + cid + '**：' + note for cid, note in visual['cases'].items())
    ci_lines = []
    for key in ('all_damage_mse', 'damage_mse', 'normal_mae'):
        c = summary['comparisons']['new1024_vs_old512'][key]
        lo, hi = c['paired_source_bootstrap95']
        ci_lines.append(f"{dict(metrics)[key]}差值{c['difference']:+.4f}，来源配对bootstrap95%区间[{lo:.4f}, {hi:.4f}]，{c['improved_sources']}/{c['sources']}来源改善")
    insert = '\n' + result_text + '\n\n' + table + '\n' + kind_table + '\n按29个来源等权：先在同来源有效案例间取均值，再平均来源；空区域不作为零误差。RGB数值范围0–255。'
    insert += '全部正常区域均值会被大量未改像素稀释，不能替代选中正常区域指标。\n\n' + '；'.join(ci_lines) + '。正常误差变化的区间包含零，不宣称显著退步，但其均值未达到预定不变差门槛。\n\n'
    insert += '真实照片复查：\n\n' + visual_lines + '\n\n所有输出在自动掩膜之外逐像素保持原图。掩膜内部可能是被误检的正常内容，所以“掩膜外未改”不等于“所有正常内容未改”。\n\n'
    insert += '结果入口：[完整对照与参考图](../artifacts/evaluations/sdxl_train1024_20261111/evaluation_v3/index.html) · [照片结果包](../artifacts/evaluations/sdxl_train1024_20261111/evaluation_v3/restored_photos.zip) · [最终核验](../artifacts/evaluations/sdxl_train1024_20261111/evaluation_v3/delivery_verification.json) · [完成及质量决定](../artifacts/evaluations/sdxl_train1024_20261111/evaluation_v3/completion.json)。\n\n'
    paragraphs = report.split('\n\n', 2)
    report = '\n\n'.join(paragraphs[:2]) + '\n' + insert + paragraphs[2]
    report_path.write_text(report, encoding='utf-8')

    # Presentation only: include targets for all paired cases and put real failures first.
    def link(path):
        path = Path(path)
        try: return path.relative_to(OUT).as_posix()
        except ValueError: return path.resolve().as_uri()
    def figure(path, label):
        url = html.escape(link(path), quote=True)
        return f'<figure><a href="{url}" target="_blank"><img loading="lazy" src="{url}" alt="{html.escape(label)}"></a><figcaption>{html.escape(label)}</figcaption></figure>'
    cards = []
    for r in read(OUT / 'real_cases.json'):
        dest = OUT / 'real' / r['id']
        pictures = figure(dest / 'input.png', '原图') + ''.join(figure(dest / (a + '.png'), names[a]) for a in ('base', 'old512', 'new1024'))
        note = html.escape(visual['cases'][r['id']])
        extra = f'<a href="{link(dest / "overlay.png")}">查看自动检测区域</a>'
        if (dest / 'detail_comparison.jpg').exists(): extra += f' · <a href="{link(dest / "detail_comparison.jpg")}">局部放大对比</a>'
        cards.append(f'<article><h3>{r["id"]}</h3><p>{note}</p><div class="images">{pictures}</div><p>{extra}</p></article>')
    validation_cards = []
    for r in read(Path(protocol['release']) / 'validation.json'):
        dest = OUT / 'validation' / r['id']
        pictures = figure(r['target'], '近干净参考') + figure(r['input'], '合成破损输入')
        pictures += ''.join(figure(dest / (a + '.png'), names[a]) for a in ('base', 'old512', 'new1024'))
        validation_cards.append(f'<article><h3>{r["id"]}</h3><div class="images">{pictures}</div></article>')
    table_html = '<table><thead><tr><th>指标（越低越好）</th>' + ''.join('<th>' + n + '</th>' for n in names.values()) + '</tr></thead><tbody>'
    for key, label in metrics[:3]: table_html += '<tr><th>' + label + '</th>' + ''.join(f'<td>{summary["means"][a][key]:.2f}</td>' for a in names) + '</tr>'
    table_html += '</tbody></table>'
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>1024重训与真实照片测试</title><style>body{font:16px/1.7 system-ui,sans-serif;margin:24px auto;padding:0 20px;max-width:1600px;color:#26323d;background:#f7f8fa}h1,h2{line-height:1.3}header,article{background:white;padding:22px;margin:20px 0;border:1px solid #dce2e8;border-radius:10px}.status{background:#fff0df;padding:16px;border-left:5px solid #bd691d}.images{display:flex;align-items:flex-start;gap:8px;overflow:auto}figure{flex:1;min-width:180px;margin:0}img{width:100%;height:auto}figcaption{font-size:14px}table{border-collapse:collapse;width:100%;overflow:auto}th,td{border-bottom:1px solid #ddd;text-align:right;padding:10px}th:first-child{text-align:left}a{color:#175eb0}summary{cursor:pointer;font-size:22px;font-weight:600}@media(max-width:700px){.images{display:grid;grid-template-columns:1fr 1fr}figure{min-width:0}table{font-size:12px}th,td{padding:5px}}</style><header><h1>1024重训与推理测试</h1>'
    page += '<p>568张原始近干净照片＋原Resource Boy纹理；2272组训练配对、568次更新。固定hard010检测器 → 原版SDXL＋LoRA。</p><p class="status">已完成训练与372份对照核验。修补有所改善，宽缺口、残痕和正常内容误修仍存在；未通过质量验收，网页模型未替换。</p>'
    page += '<p>' + html.escape(result_text) + '</p>' + table_html
    page += '<p>三个模型统一按1024推理。29来源／116例开发验证＋8张历史真实照片；不是盲测。训练预算等条件同时改变，不能把收益全部归因于分辨率。</p><p>首版开发合成颜色错误已纠正；本页只展示修正版。真实照片和训练未受影响。</p><p><a href="restored_photos.zip">下载8张真实照片结果及对照</a> · <a href="../../../../docs/sdxl_train1024_20261111.md">完整报告</a> · <a href="completion.json">完成记录</a></p></header><h2>真实照片完整流程</h2>'
    page += ''.join(cards) + '<details><summary>展开116组开发验证（含近干净参考）</summary>' + ''.join(validation_cards) + '</details></html>'
    (OUT / 'index.html').write_text(page, encoding='utf-8')

    preview = Image.new('RGB', (1024, 556), 'white'); draw = ImageDraw.Draw(preview)
    for j, arm in enumerate(('input', 'new1024')):
        im = ImageOps.contain(Image.open(OUT / 'real/D071' / (arm + '.png')), (504, 512))
        preview.paste(im, (j * 512 + (512 - im.width) // 2, 0))
        draw.text((j * 512 + 8, 528), ['Original', '1024-trained LoRA (residual damage remains)'][j], fill='black')
    preview.save(OUT / 'D071_before_after.jpg', quality=97)

    state_path = ROOT / 'docs/research_mainline.json'; state = read(state_path)
    state['active_1024_training_run'].update(status='completed_quality_not_accepted', evaluation_completed=True,
        quality_accepted=accepted, numerical_gate_passed=summary['numerical_gate_passed'], visual_guard_passed=visual['visual_guard_passed'],
        final_outputs=372, corrected_validation_dataset=protocol['release'],
        gallery=str((OUT / 'index.html').relative_to(ROOT)).replace('\\', '/'),
        completion=str((OUT / 'completion.json').relative_to(ROOT)).replace('\\', '/'))
    write(state_path, state)
    defaults_path = ROOT / 'configs/sdxl_research_defaults.json'; defaults = read(defaults_path)
    defaults.update(new_training_completed=True, last_run_quality_accepted=accepted, automatic_training_extension=False,
        latest_completed_report='docs/sdxl_train1024_20261111.md')
    write(defaults_path, defaults)
    agent_path = ROOT / 'AGENTS.md'; agents = agent_path.read_text(encoding='utf-8')
    note = f"- Completed1024 retraining (2026-11-11): `docs/sdxl_train1024_20261111.md`;568 sources/2272 samples/568 updates, BF16 rank8. Corrected evaluation_v3 completed372 outputs; all hashes, recomputed metrics and mask-only writeback verified. New vs old: all-damage MSE{old['all_damage_mse']:+.2f}%, selected damage{old['damage_mse']:+.2f}%, selected normal MAE{old['normal_mae']:+.2f}%. Numerical and visual acceptance failed; partial repair gains, broad gaps and normal-content false edits persist. Keep final research checkpoint, no promotion or automatic extension. Original invalid synthetic metrics remain withdrawn.\n\n"
    agents = agents.replace('# Project training conventions\n\n', '# Project training conventions\n\n' + note, 1)
    agent_path.write_text(agents, encoding='utf-8')
    readme_path = ROOT / 'README.md'; readme = readme_path.read_text(encoding='utf-8')
    headline = f"**1024重训及推理测试已完成：** 568张原始照片＋原纹理素材，2272样本／568次更新；修正版三模型共372份输出已核验。新模型相比旧LoRA全部破损误差{old['all_damage_mse']:+.2f}%，选中正常误差{old['normal_mae']:+.2f}%。细痕有所改善，但宽缺口及正常内容误修仍在，未通过验收，网页未替换。[完整对照](artifacts/evaluations/sdxl_train1024_20261111/evaluation_v3/index.html) · [结果包](artifacts/evaluations/sdxl_train1024_20261111/evaluation_v3/restored_photos.zip) · [报告](docs/sdxl_train1024_20261111.md)。\n\n"
    readme = readme.replace('# 尘拂光回（PhotoRevival）\n\n', '# 尘拂光回（PhotoRevival）\n\n' + headline, 1)
    readme = readme.replace('旧512实验保留，新1024监督训练需同步准备数据与尺寸条件；本次未开训，网页未替换。', '旧512实验保留，新1024监督训练已完成数据与尺寸条件对齐并完成上述一轮测试；网页未替换。')
    readme_path.write_text(readme, encoding='utf-8')
    portable_page = page.split('<header>', 1)[0] + '<header><h1>8张真实照片：1024重训结果</h1><p>' + html.escape(result_text) + '</p>' + table_html + '<p>左到右：原图、基础SDXL、旧512训练LoRA、新1024训练LoRA。点击图片查看原尺寸。配对开发验证的完整图像保留在项目结果目录；本包交付真实照片。</p></header>' + ''.join(cards).replace('real/', '') + '</html>'
    with zipfile.ZipFile(OUT / 'restored_photos.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('index.html', portable_page)
        for r in read(OUT / 'real_cases.json'):
            dest = OUT / 'real' / r['id']
            for name in ('input.png', 'mask.png', 'overlay.png', 'base.png', 'old512.png', 'new1024.png', 'comparison.jpg', 'detail_comparison.jpg'):
                if (dest / name).exists(): z.write(dest / name, f'{r["id"]}/{name}')
        for name in ('protocol.json', 'metrics_summary.json', 'delivery_verification.json', 'completion.json', 'visual_review.json', 'corrected_detector_coverage.json'):
            z.write(OUT / name, name)
        for name in ('protocol_v2.json', 'implementation_amendment.json', 'evaluation_invalidation.json'):
            z.write(RUN / name, 'lineage/' + name)
        z.write(report_path, 'report.md')
    with zipfile.ZipFile(OUT / 'restored_photos.zip') as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist()))
        count = len(z.namelist())
    write(OUT / 'final_delivery.json', dict(passed=True, archive_files=count,
        archive_sha256=sha(OUT / 'restored_photos.zip'), gallery_sha256=sha(OUT / 'index.html'),
        report_sha256=sha(report_path), completion_sha256=sha(OUT / 'completion.json'),
        frozen_evaluation_protocol_unchanged=sha(OUT / 'protocol.json') == summary['protocol_sha256']))
    execution.update(status='completed', visual_review_completed=True, quality_accepted=accepted)
    write(OUT / 'execution.json', execution)
    write(RUN / 'agent_handoff.json', dict(status='completed', current_session=None,
        report=str(report_path), final_delivery=str(OUT / 'final_delivery.json'), quality_accepted=accepted,
        production_changed=False, remaining=[]))
    print(json.dumps(completion, ensure_ascii=False))


if __name__ == '__main__':
    main()
