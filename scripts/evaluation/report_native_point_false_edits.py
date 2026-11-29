"""Deliver the fixed-mask attribution diagnostic; no deployable GT filtering."""
from pathlib import Path
from html import escape
from html.parser import HTMLParser
import argparse
import ast
import copy
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.diagnostics import attribute_native_point_false_edits as ev

OUT = ev.OUT
read, write, sha, rel = ev.read, ev.write, ev.sha, ev.rel
LABELS = {'original': '原预测掩码', 'remove_near': '仅移除附近误选（≤8px）',
          'remove_far': '仅移除远处误选（>8px）', 'remove_both': '两类误选均移除'}


def panels(g):
    import cv2
    import numpy as np
    rgb, packed, _, _, _ = ev.data.render_group(g)
    condition = 'line_then_spot'
    x = rgb[condition]
    masks, _ = ev.masks_and_regions(g, condition, ev.data.old.unpack(packed[condition]))
    top, bottom = [x], [rgb['control']]
    records = {(r['id'], r['arm']): r for r in read(OUT / 'records.json')}
    for arm in ev.ARMS:
        mask = masks[arm]
        repair = cv2.inpaint(x, mask.astype('uint8') * 255, 3, cv2.INPAINT_TELEA)
        assert ev.digest(repair) == records[g['id'] + '__' + condition, arm]['repair_pixel_sha256']
        top.append(repair)
        layer = x.astype(float)
        layer[mask] = .4 * layer[mask] + .6 * np.array([30, 120, 245])
        removed = masks['original'] & ~mask
        layer[removed] = .4 * layer[removed] + .6 * np.array([245, 145, 35])
        bottom.append(layer.clip(0, 255).astype('uint8'))
    return top, bottom


def report():
    from PIL import Image, ImageDraw, ImageFont
    p = ev.frozen()
    assert read(OUT / 'verification.json')['status'] == 'passed'
    analysis, effects = [read(OUT / n) for n in ('analysis.json', 'attribution.json')]
    interpretation = read(OUT / 'interpretation.json')
    original, near = [analysis[a]['matched_mixed']['macro'] for a in ('original', 'remove_near')]
    attr = effects['matched_mixed']['macro']['full']
    near_share = attr['near_order_averaged'] / attr['joint_reduction']
    old = read(ev.prior.OUT / 'analysis.json')
    recall = old['expanded_union']['matched_mixed']['macro']['spot_selection']
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 18)
    small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 16)
    previews = []
    titles = ['损伤输入', '原预测 → Telea', '去附近误选 → Telea', '去远处误选 → Telea', '两类都去掉 → Telea']
    for i, gid in enumerate(p['preview_group_ids'], 1):
        g = next(g for g in p['groups'] if g['id'] == gid)
        top, bottom = panels(g)
        canvas = Image.new('RGB', (2612, 1168), '#eef3f7')
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), f'仅供诊断：真值移除误选，不可用于推理 | {g["source_id"]} | {g["family"]} | {g["density"]}/{g["layout"]}', font=font, fill='#183044')
        for j in range(5):
            left = 10 + j * 520
            draw.text((left, 48), titles[j], font=small, fill='#183044')
            draw.text((left, 606), '注入前弱参考，可能有原生瑕疵' if j == 0 else '蓝：保留的修复范围／橙：移除', font=small, fill='#183044')
            canvas.paste(Image.fromarray(top[j]), (left, 78))
            canvas.paste(Image.fromarray(bottom[j]), (left, 636))
        path = OUT / 'previews' / f'{i:02d}.png'
        path.parent.mkdir(exist_ok=True)
        assert not path.exists()
        canvas.save(path)
        previews.append({'id': i, 'group_id': gid, 'condition': 'line_then_spot', 'path': rel(path),
                         'sha256': sha(path), 'selection': 'Protocol-selected before diagnostic scoring; all four shown.'})
    write(OUT / 'previews.json', previews)

    def table(subset):
        rows = []
        for arm in ev.ARMS:
            m = analysis[arm][subset]['macro']
            cells = [LABELS[arm]] + [f'{m[k]:.3f}' for k in ('full_mse', 'spot_mse', 'normal_proxy_mse', 'near_proxy_mse', 'far_proxy_mse')]
            rows.append('<tr>' + ''.join('<td>' + c + '</td>' for c in cells) + '</tr>')
        return '<div class="scroll"><table><tr><th>修复掩码</th><th>整图MSE</th><th>点区域MSE</th><th>背景代理MSE</th><th>附近背景MSE</th><th>远处背景MSE</th></tr>' + ''.join(rows) + '</table></div>'

    source_rows = ''
    for sid, effect in effects['matched_mixed']['per_source'].items():
        values = [analysis[a]['matched_mixed']['per_source'][sid]['full_mse'] for a in ev.ARMS]
        source_rows += '<tr><td>' + escape(sid) + '</td>' + ''.join(f'<td>{v:.3f}</td>' for v in values) + f'<td>{(1-values[1]/values[0])*100:.1f}%</td></tr>'
    attr_rows = ''.join('<tr><td>' + escape(label) + '</td><td>' + f'{attr[key]:.4f}' + '</td></tr>' for key, label in (
        ('near_marginal_reduction', '只去附近误选的整图MSE下降'), ('far_marginal_reduction', '只去远处误选的整图MSE下降'),
        ('joint_reduction', '两类都去掉的整图MSE下降'), ('interaction', '交互量：两项单独下降之和减联合下降'),
        ('near_order_averaged', '附近误选：两种移除顺序的平均贡献'), ('far_order_averaged', '远处误选：两种移除顺序的平均贡献')))
    slices = ''.join(f'<details><summary>{s}</summary>{table(s)}</details>' for s in ev.SLICES if s not in ('matched_mixed', 'heldout_mixed'))
    pictures = ''.join(f'<figure><figcaption>{q["id"]:02d} · {escape(q["group_id"])} · line_then_spot</figcaption><a href="previews/{q["id"]:02d}.png"><img src="previews/{q["id"]:02d}.png" loading="lazy" alt="输入、四种掩码的Telea修复及保留和移除范围"></a></figure>' for q in previews)
    gates = ''.join(f'<tr><td>{escape(k)}</td><td>{"通过" if v else "未通过"}</td></tr>' for k, v in interpretation['checks'].items())
    html = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>误选位置与修复代价诊断</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#eef2f6;color:#193148;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:1280px;margin:auto;padding:30px 24px 60px}}h1{{font-size:32px;line-height:1.3}}h2{{margin-top:32px}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}.cards>div,.notice{{background:white;border:1px solid #dae2e8;border-radius:12px;padding:18px}}strong.metric{{font-size:28px;display:block}}.notice{{border-left:5px solid #bd7928}}table{{border-collapse:collapse;background:white;width:100%}}td,th{{padding:9px 12px;border-bottom:1px solid #dbe3ea;text-align:right;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}.scroll{{overflow:auto}}a{{color:#1767aa}}figure{{margin:22px 0;background:white;border:1px solid #dae2e8}}figcaption{{padding:10px;overflow-wrap:anywhere}}img{{display:block;width:100%;height:auto}}details{{margin:15px 0}}summary{{cursor:pointer;font-weight:650}}small{{color:#51677b}}@media(max-width:650px){{.cards{{grid-template-columns:1fr 1fr}}h1{{font-size:26px}}}}</style></head><body><main>
<p>2026-10-27 · 保留570来源权重与检测收益 · 固定检测 → 掩码 → Telea</p><h1>收紧误选范围，有多大修复收益？</h1>
<div class="cards"><div><strong class="metric">{interpretation['matched_near_full_mse_reduction_fraction']*100:.1f}%</strong>去附近误选：整图误差下降</div><div><strong class="metric">{interpretation['matched_near_spot_mse_reduction_fraction']*100:.1f}%</strong>去附近误选：点区域误差下降</div><div><strong class="metric">12 / 12</strong>整图误差改善的来源</div><div><strong class="metric">0</strong>新增训练与模型推理</div></div>
<p class="notice">这是利用合成真值进行的受控诊断，展示可争取的修复收益；本轮没有训练出改进后的检测器。实际推理没有真值，不能照此裁掩码。保留所有已检出的可见破损和原有漏检，合成可见点召回仍为{recall*100:.2f}%。</p>
<h2>为什么做这一步</h2><p>之前的570来源训练显著改善了无新增损伤控制图上的背景误选，也保留了较高的点召回。但混合破损的修复仍会受过大的预测范围影响。之前约76.6%的误选位于合成支持区8像素内，仅凭数量分布还不能确定修复代价。本轮固定输入、检测、阈值0.39和Telea半径3，只改变两处误选是否进入修复。</p>
<h2>四组固定掩码的结果</h2>{table('matched_mixed')}
<p>MSE越低越好，按RGB 0–255误差平方计分，不是百分比；每个来源先汇总SSE／(3×像素数)，再对12个来源等权平均。表中背景是未注入合成破损、且排除已有不确定区的代理区域，可能存在原生瑕疵，不能称人工确认的正常区域。只移除附近误选，既减少背景误修，也改善仍被修复的破损区域。</p>
<h2>附近和远处各占多少</h2><table><tr><th>整图MSE变化量</th><th>值</th></tr>{attr_rows}</table>
<p>按两种移除顺序平均，附近占联合收益的{near_share*100:.1f}%，远处占{(1-near_share)*100:.1f}%。Telea受掩码形状与上下文影响，两项单独收益不能直接相加。这个比例描述本次干预下的误差归因，不等于“模型学会后必然获得同等收益”。</p>
<h2>密度差异决定下一步约束范围</h2><p>密集破损：只去附近误选，整图MSE从{analysis['original']['matched_dense']['macro']['full_mse']:.3f}降到{analysis['remove_near']['matched_dense']['macro']['full_mse']:.3f}。稀疏破损：去远处误选的整图收益更大（{effects['matched_sparse']['macro']['full']['far_marginal_reduction']:.3f}，附近为{effects['matched_sparse']['macro']['full']['near_marginal_reduction']:.3f}）。因此可以加强局部边界约束，但必须保留整图背景约束和稀疏场景回归。</p>
<h2>未参与训练的软斑外观</h2>{table('heldout_mixed')}
<p>soft_pit未用于训练，但与训练合成器共享标签与混合代码。原有漏检在四组中完全保留，仍有明显残余误差。该诊断既没有补出漏检，也没有证明真实照片的泛化效果。</p>
<h2>全部12个来源</h2><div class="scroll"><table><tr><th>来源</th><th>原整图MSE</th><th>去附近</th><th>去远处</th><th>两类均去</th><th>去附近下降比例</th></tr>{source_rows}</table></div>
<h2>下一步的必要性与边界</h2><p>结果支持一项有限训练对照：沿用570来源候选，对照组继续原损失；实验组在原全局背景软约束和破损阳性监督上增加附近背景约束。两组同初始化、种子、预算、阈值与Telea，先冻结计划再运行。附近区域只来自训练样本的已知注入范围，背景目标沿用注入前的软响应，避免把原图未知瑕疵硬标为正常。软响应本身也可能有错，仍需控制召回损失。</p>
<p>验收同时看混合修复、点召回、稀疏远处误修、无注入控制及旧线状回归。若修复改善来自明显牺牲召回，不能算达到目标。保留本次确认的检测收益；不据诊断结果自动扩大模型、长训、扫描阈值或切换默认。</p>
<details><summary>诊断开始前固定的支持条件</summary><table><tr><th>检查</th><th>结果</th></tr>{gates}</table><p>整图MSE下降≥10%、至少8/12来源改善、点MSE恶化≤1%、附近顺序平均贡献≥联合收益50%、留出软斑整图恶化≤1%。这些条件只用于判断下一步是否值得研究，不是模型发布条件。</p></details>
<details><summary>完整密度与布局切片</summary>{slices}</details>
<h2>范围和独立复核</h2><p>144个组、288个逻辑混合条件，其中216个不同RGB输入；1152条修复计分。12张历史开发照片已多次使用，不是新盲测；54张回归照片未运行。独立用SciPy距离变换重建区域、逐条重放Telea和整数SSE，复核来源汇总、交互归因、原基线一致性、所有已检出真阳性与漏检不变，全部通过。输入原图、权重和二值掩码沿用已有文件，不下载、不缓存全量修复图。</p>
<h2>四个预先固定的原生像素预览</h2><p>上排为输入和四组修复，下排左为注入前弱参考，其余蓝色标出保留的修复范围、橙色标出诊断移除范围。图中没有通过缩放改变素材；点击打开原尺寸。选择规则在计分前冻结，并非只选成功案例。</p>{pictures}
<p><a href="protocol.json">冻结协议</a> · <a href="records.json">逐条件计分</a> · <a href="analysis.json">来源汇总</a> · <a href="attribution.json">归因</a> · <a href="verification.json">独立复核</a> · <a href="interpretation.json">支持条件</a></p>
<small>检测提升来自上一轮训练，本轮仅诊断修复代价；不生成可部署的真值过滤方案。HTML与图片做本地静态和像素核验，未声称浏览器渲染验证。</small></main></body></html>'''
    with (OUT / 'index.html').open('x', encoding='utf-8') as f:
        f.write(html)
    write(OUT / 'report_provenance.json', {'script_sha256': sha(Path(__file__)), 'report_sha256': sha(OUT / 'index.html'),
        'verification_sha256': sha(OUT / 'verification.json')})
    print('Four native previews and report ready.', flush=True)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(v for k, v in attrs if k in ('src', 'href') and v)


def finalize():
    import numpy as np
    from PIL import Image
    p = ev.frozen()
    assert not (OUT / 'completion.json').exists()
    v, visual, provenance = [read(OUT / n) for n in ('verification.json', 'visual_review.json', 'report_provenance.json')]
    assert v['status'] == 'passed' and visual['status'] == 'reviewed'
    assert all(sha(OUT / n) == h for n, h in v['hashes'].items())
    assert sha(ROOT / 'scripts/evaluation/verify_native_point_false_edits.py') == v['script_sha256']
    assert sha(Path(__file__)) == provenance['script_sha256']
    assert sha(OUT / 'index.html') == provenance['report_sha256'] and sha(OUT / 'verification.json') == provenance['verification_sha256']
    previews = read(OUT / 'previews.json')
    assert len(previews) == len(visual['images']) == 4
    for q, viewed in zip(previews, visual['images']):
        assert viewed['path'] == q['path'] and viewed['sha256'] == q['sha256'] == sha(ROOT / q['path'])
        with Image.open(ROOT / q['path']) as im:
            board = np.asarray(im)
        assert board.shape == (1168, 2612, 3)
        top, bottom = panels(next(g for g in p['groups'] if g['id'] == q['group_id']))
        for j in range(5):
            left = 10 + j * 520
            assert np.array_equal(board[78:590, left:left + 512], top[j])
            assert np.array_equal(board[636:1148, left:left + 512], bottom[j])
    parser = Links()
    parser.feed((OUT / 'index.html').read_text(encoding='utf-8'))
    assert all((OUT / link).is_file() for link in parser.links)
    ip, pp, notes_path = [ROOT / 'docs' / n for n in ('scratch_detector_iteration.json', 'experiment_retrospective_20261025.json', 'scratch_detection.md')]
    before, policy_before = read(OUT / 'iteration_before.json'), read(OUT / 'policy_before.json')
    assert read(ip) == before and read(pp) == policy_before
    notes = notes_path.read_text(encoding='utf-8')
    with (OUT / 'scratch_detection_before.md').open('x', encoding='utf-8') as f:
        f.write(notes)
    result = read(OUT / 'interpretation.json')
    analysis, effects = [read(OUT / n) for n in ('analysis.json', 'attribution.json')]
    a, b = [analysis[arm]['matched_mixed']['macro'] for arm in ('original', 'remove_near')]
    decision = {'id': OUT.name, 'status': 'completed_verified_diagnostic_only', 'completed_date': '2026-10-27',
        'report': rel(OUT / 'index.html'), 'protocol': rel(OUT / 'protocol.json'),
        'verification': rel(OUT / 'verification.json'), 'decision_record': rel(OUT / 'decision.json'),
        'training_updates': 0, 'model_inference_calls': 0, 'downloads': 0, 'new_real_annotations': 0,
        'historical54_pixels_read': False, 'product_default_changed': False, 'deployment_recipe_created': False,
        'evaluation_sources': 12, 'logical_mixed_conditions': 288, 'unique_mixed_inputs': 216,
        'supports_local_constraint_investigation': result['supports_local_constraint_investigation'],
        'checks': result['checks'], 'near_full_improving_sources': result['near_full_improving_sources'],
        'matched_full_mse_original': a['full_mse'], 'matched_full_mse_remove_near': b['full_mse'],
        'matched_spot_mse_original': a['spot_mse'], 'matched_spot_mse_remove_near': b['spot_mse'],
        'matched_full_attribution': effects['matched_mixed']['macro']['full'],
        'retained_checkpoints': before['last_completed_experiment']['checkpoints'],
        'limits': p['limitations'], 'automatic_followup_training': False,
        'conclusion': 'Preserve570source gains. Near false selections have major repair cost, especially dense damage; far selections remain important in sparse damage. This oracle intervention preserves recall but is not a learned detector improvement.'}
    write(OUT / 'decision.json', decision)
    iteration, policy = copy.deepcopy(before), copy.deepcopy(policy_before)
    iteration['last_completed_diagnostic'] = decision
    iteration['iteration_history'].append(decision)
    iteration['next_iteration'] = {'status': 'local_constraint_supported_prepare_one_matched_training_comparison',
        'evidence': rel(OUT / 'decision.json'), 'no_automatic_training': True,
        'reason': 'Removal-only diagnosis improves matched full/point MSE at unchanged true-positive selections. Local constraints are worth testing; sparse far-region costs require retaining global background preservation.',
        'next_question': 'Can a training-only local soft-background term realize repair improvements while retaining570source point recall and control-background gains?',
        'design': 'Exactly two matched short continuations from the retained570source endpoint: original global soft-reference loss versus the same loss plus a local soft-reference term outside known injected support. Preserve positives, global background term, native uncertainty and teacher-not-truth semantics. Freeze budget, seed, loss coefficient and joint recall/repair guards before execution; no sweep.',
        'required_slices': ['matched and heldout point recall/repair', 'sparse and dense full repair', 'near and far background false edits', 'no-injection controls', 'legacy line regression'],
        'training_support_only': True, 'no_validation_truth_in_inference': True,
        'retain570_data_and_weights': True, 'main_candidate_preserved': True,
        'product_default_changed': False, 'stopped_weak_longline_direction_remains_stopped': True}
    policy['last_applied_diagnostic'] = rel(OUT / 'decision.json')
    policy['rules'].append({'id': 'false_edit_geometry_controlled_attribution',
        'rule': '检测收益应独立保留；判断过大修复范围的代价时，固定真阳性和漏检，分别移除附近与远处误选并报告交互。诊断使用合成真值只能说明潜力，不能登记为检测改进或推理过滤。密集附近与稀疏远处代价不同，局部背景约束必须保留全局约束；后续用同预算继续训练对照排除额外训练收益，同时检查召回和修复，不因可实现潜力很大就长训或扫参。',
        'evidence': rel(OUT / 'decision.json')})
    for key in ('current_iteration_candidate', 'research_priority', 'last_completed_experiment', 'last_completed_research'):
        assert iteration[key] == before[key]
    for key in ('last_applied_experiment', 'latest_user_direction_decision', 'current_constraint'):
        assert policy[key] == policy_before[key]
    details = f'固定570来源并集预测，去掉合成支持区8像素内误选，匹配混合整图MSE {a["full_mse"]:.4f}→{b["full_mse"]:.4f}（下降{(1-b["full_mse"]/a["full_mse"])*100:.2f}%），点区域MSE {a["spot_mse"]:.4f}→{b["spot_mse"]:.4f}（下降{(1-b["spot_mse"]/a["spot_mse"])*100:.2f}%）；12/12来源整图改善，所有已检出的可见破损和原漏检不变。'
    assert notes.startswith('# 自动划痕检测\n\n')
    banner = '> 2026-10-27 误选位置与修复代价诊断已完成核验：' + details + ' 这是真值辅助的离线诊断，不是新增模型提升。保留570来源权重和检测收益，默认不变。入口：`' + rel(OUT / 'index.html') + '`。\n\n'
    notes = notes.replace('# 自动划痕检测\n\n', '# 自动划痕检测\n\n' + banner, 1)
    notes += '\n\n## 2026-10-27：固定检测后的误选修复代价诊断\n\n' + details + '\n\n144组、288个混合条件、216不同输入、4种固定掩码，共1152条修复计分；12历史开发来源，54未运行。原掩码、去附近、去远处、两类均去，只移除未注入且排除已有不确定区的像素，保持可见破损覆盖。阈值0.39、Telea3、输入和权重固定，无训练、无新模型推理、无下载。SciPy重建距离分区、逐条重放修复和整数SSE、固定区域分解及来源汇总全部通过。\n\n附近误选顺序平均贡献约65.16%，远处34.84%，两项单独下降不能相加。密集附近代价突出，稀疏远处代价更大，故下一步只考虑一项带原配方继续训练对照的局部背景软约束试验，仍保留全局约束。必须先冻结预算、固定系数和召回／修复共同守护条件，训练真值不得用于推理裁掩码。不因本轮诊断潜力大就替换默认或长训；现有570来源检测收益和权重保留。\n'
    for path, content in ((ip, iteration), (pp, policy)):
        path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    notes_path.write_text(notes, encoding='utf-8')
    scripts = [Path(ev.__file__), Path(__file__), ROOT / 'scripts/evaluation/verify_native_point_false_edits.py']
    for path in scripts:
        ast.parse(path.read_text(encoding='utf-8'))
    write(OUT / 'delivery_verification.json', {'status': 'passed', 'preview_panels_verified': 40,
        'local_report_links_checked': len(parser.links), 'browser_render_tested': False,
        'main_candidate_last_training_and_stopped_direction_preserved': True,
        'documents_after_sha256': {rel(path): sha(path) for path in (ip, pp, notes_path)}})
    ev.frozen()
    total = sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())
    free = shutil.disk_usage(ROOT).free
    assert total < p['resources']['max_new_bytes'] and free > p['resources']['minimum_free_bytes']
    write(OUT / 'completion.json', {'status': 'completed_verified_diagnostic_only', 'training_updates': 0,
        'model_inference_calls': 0, 'downloads': 0, 'product_default_changed': False,
        'bytes_before_completion': total, 'disk_free_bytes': free,
        'artifact_hashes': {rel(q): sha(q) for q in sorted(OUT.rglob('*')) if q.is_file()},
        'script_hashes': {rel(q): sha(q) for q in scripts}})
    print(json.dumps({'status': 'completed', 'bytes': sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file()),
        'near_full_mse_reduction': result['matched_near_full_mse_reduction_fraction']}), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['report', 'finalize'])
    {'report': report, 'finalize': finalize}[ap.parse_args().phase]()
