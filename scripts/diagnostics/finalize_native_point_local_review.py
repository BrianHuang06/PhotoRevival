"""Validate the necessity review and close the proposed repeated training recipe."""
from pathlib import Path
from html.parser import HTMLParser
import ast
import copy
import json
import math
import shutil
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.diagnostics import review_native_point_local_constraint as review

OUT = review.OUT
read, write, sha, rel = review.read, review.write, review.sha, review.rel


def finish():
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    p = read(OUT / 'protocol.json')
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text().strip()
    assert not (OUT / 'completion.json').exists()
    for path, h in p['references'].items():
        assert sha(ROOT / path) == h, path
    rows, summary = read(OUT / 'records.json'), read(OUT / 'summary.json')
    assert len(rows) == len(p['jobs']) == 32 and len({r['source_id'] for r in rows}) == 32
    # Independently reconstruct label geometry and the normalization denominator.
    for j, r in zip(p['jobs'], rows):
        rgb, packed, _, _, _ = review.base.data.render_group(j)
        assert review.digest(rgb[j['condition']]) == r['input_sha256']
        lab = review.base.data.old.unpack(packed[j['condition']])
        support = lab['line_support'] | lab['spot_support']
        normal = ~(support | lab['native_uncertainty'])
        dist = cv2.distanceTransform((~support).astype('uint8'), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        bands = {'near': normal & (dist <= 8), 'far': normal & (dist > 8)}
        total_pixels = int(normal.sum())
        mass = math.fsum(b['absolute_logit_gradient_sum'] for b in r['bands'].values())
        assert math.isclose(mass / total_pixels, r['background_gradient_mass_after_normalization'], rel_tol=1e-12)
        for name, band in bands.items():
            b = r['bands'][name]
            assert b['pixels'] == np.count_nonzero(band)
            assert 0 <= b['selected_target_below_threshold'] <= b['selected'] <= b['pixels']
            assert 0 <= b['selected_push_down'] <= b['selected']
            for key, value in {
                'share_of_global_background_abs_gradient': b['absolute_logit_gradient_sum'] / mass,
                'share_of_background_pixels': b['pixels'] / total_pixels,
                'selection_rate': b['selected'] / b['pixels'],
                'extra_unit_local_term_to_existing_band_gradient_ratio': total_pixels / b['pixels']}.items():
                assert math.isclose(b[key], value, rel_tol=1e-12), key
    # Autograd verifies the derivative and the effect of region-wise normalization.
    z = torch.linspace(-5, 5, 48, dtype=torch.float64).requires_grad_()
    target = torch.linspace(.01, .99, 48, dtype=torch.float64).flip(0)
    band = torch.arange(48) % 7 == 0
    all_loss = F.binary_cross_entropy_with_logits(z, target)
    local_loss = F.binary_cross_entropy_with_logits(z[band], target[band])
    ga, = torch.autograd.grad(all_loss, z, retain_graph=True)
    gl, = torch.autograd.grad(local_loss, z)
    assert torch.allclose(ga, (z.detach().sigmoid() - target) / len(z), atol=1e-14, rtol=1e-12)
    assert torch.allclose(gl[band], ga[band] * len(z) / int(band.sum()), atol=1e-14, rtol=1e-12)
    assert not gl[~band].any()
    bands = [r['bands']['near'] for r in rows]
    median = lambda key: statistics.median(b[key] for b in bands)
    assert math.isclose(summary['near_gradient_share_median'], median('share_of_global_background_abs_gradient'), rel_tol=1e-12)
    assert math.isclose(summary['near_pixel_share_median'], median('share_of_background_pixels'), rel_tol=1e-12)
    assert math.isclose(summary['unit_local_term_extra_gradient_multiplier_median'], median('extra_unit_local_term_to_existing_band_gradient_ratio'), rel_tol=1e-12)
    assert summary['near_dominates_existing_background_gradient_cases'] == sum(b['share_of_global_background_abs_gradient'] >= .5 for b in bands)
    assert summary['near_selected_target_below_threshold_fraction'] == sum(b['selected_target_below_threshold'] for b in bands) / sum(b['selected'] for b in bands)
    density = {}
    for name in ('sparse', 'dense'):
        subset = [r['bands']['near'] for r in rows if r['density'] == name]
        assert len(subset) == 16
        density[name] = {'cases': len(subset), 'mean_near_abs_gradient_share': statistics.mean(b['share_of_global_background_abs_gradient'] for b in subset),
            'median_near_abs_gradient_share': statistics.median(b['share_of_global_background_abs_gradient'] for b in subset)}
    # Read primary historical metrics rather than relying only on narrative summaries.
    history_paths = [ROOT / 'artifacts/evaluations/segformer_boundary_guard_20261025/confirmation.json',
        ROOT / 'artifacts/evaluations/segformer_boundary_guard_20261025/training_diagnostic.json',
        ROOT / 'artifacts/evaluations/segformer_render_boundary_comparison_20261025/analysis.json',
        ROOT / 'artifacts/evaluations/segformer_paired_outside_pilot_20261025/decision.json']
    guard, fit, distance, paired = map(read, history_paths)
    historical = {
        'boundary_guard': {'control_recall': guard['arms']['continued']['real']['metrics']['core_source_macro_recall'],
            'candidate_recall': guard['arms']['structure']['real']['metrics']['core_source_macro_recall'],
            'control_training_false_selection': fit['arms']['continued']['fixed']['new_guard_selected'],
            'candidate_training_false_selection': fit['arms']['structure']['fixed']['new_guard_selected']},
        'local_distance': distance['comparisons']['local_distance']['mean_differences'],
        'paired_outside': {'primary_repair_improvement_percent': paired['primary_improvement_percent'],
            'failed_guards': [g for g in paired['guardrails'] if not g['passed']]}}
    assert historical['boundary_guard']['candidate_recall'] < historical['boundary_guard']['control_recall']
    assert not distance['comparisons']['local_distance']['passes'] and not paired['guardrails_pass']
    reviewed = {'status': 'verified_and_interpretation_reviewed', 'cases': 32, 'training_sources': 32,
        'near_background_pixel_share_median': summary['near_pixel_share_median'],
        'near_background_abs_logit_gradient_share_median': summary['near_gradient_share_median'],
        'extra_unit_local_gradient_multiplier_median': summary['unit_local_term_extra_gradient_multiplier_median'],
        'selected_near_teacher_target_below_threshold_fraction': summary['near_selected_target_below_threshold_fraction'],
        'density': density, 'historical_metrics': historical,
        'automatic_screen': {'did_not_trigger_reject_condition': summary['near_dominates_existing_background_gradient_cases'] < 24,
            'teacher_compatibility_passed': summary['near_selected_target_below_threshold_fraction'] >= .95,
            'sufficient_to_train': False},
        'interpretation': 'Near supervision is present and substantial, especially dense conditions driving oracle gains. Correctly directed reference targets do not establish that extra regional amplification preserves recall. Existing failures and tradeoffs reduce the value of another simple weighting trial. Do not start it on current evidence.',
        'limits': ['The32examples were previously used for training; this is not a heldout performance measure.',
            'Absolute output-logit gradient mass is not parameter gradient, optimizer update, proof of optimal weighting, or proof that local weighting cannot work.',
            'Teacher target compatibility is favorable but the teacher is not semantic ground truth.',
            'Two pooled medians need not refer to the same example; do not divide them as an exact per-example concentration multiplier.']}
    write(OUT / 'reviewed_summary.json', reviewed)
    write(OUT / 'interpretation_correction.json', {
        'raw_summary_preserved': 'summary.json', 'authoritative_interpretation': 'reviewed_summary.json',
        'numerical_changes': False,
        'reason': 'Raw fields global_averaging_ignores_near_claim_supported/proposed_local_amplification_ready overstate a permissive screen. Not meeting a rejection threshold does not establish neglect or training necessity. The preregistered rule explicitly allowed consideration only and no automatic training; the final necessity decision is do not train.'})
    write(OUT / 'verification.json', {'status': 'passed', 'training_case_geometry_replays': 32,
        'independent_geometry': 'OpenCV precise Euclidean distance versus original SciPy',
        'bce_derivative_autograd_checked': True, 'region_normalization_checked': True, 'saved_aggregation_recomputed': True,
        'model_inference_independently_replayed': False, 'historical_primary_metric_files_checked': 4,
        'additional_model_forwards': 0, 'training_updates': 0,
        'primary_history_hashes': {rel(q): sha(q) for q in history_paths},
        'data_hashes': {n: sha(OUT / n) for n in ('protocol.json', 'records.json', 'summary.json', 'reviewed_summary.json', 'interpretation_correction.json')}})
    before, policy_before = read(OUT / 'iteration_before.json'), read(OUT / 'policy_before.json')
    ip, pp, notes_path = [ROOT / 'docs' / n for n in ('scratch_detector_iteration.json', 'experiment_retrospective_20261025.json', 'scratch_detection.md')]
    assert read(ip) == before and read(pp) == policy_before
    notes = notes_path.read_text(encoding='utf-8')
    with (OUT / 'scratch_detection_before.md').open('x', encoding='utf-8') as f:
        f.write(notes)
    decision = {'id': OUT.name, 'status': 'completed_review_no_training', 'completed_date': '2026-10-27',
        'report': rel(OUT / 'index.html'), 'decision_record': rel(OUT / 'decision.json'),
        'verification': rel(OUT / 'verification.json'), 'reviewed_summary': rel(OUT / 'reviewed_summary.json'),
        'proposed_training_target': 'binary_scratch_and_damage_detector_not_repair_model',
        'training_decision': 'do_not_launch_proposed_extra_local_soft_BCE_continuation',
        'reason': 'Near support is already supervised and carries substantial output-gradient mass; oracle removal isolates costly errors but does not establish a deficit of local loss weight. Past related trials showed near-zero gains or recall tradeoffs. Current evidence does not justify another simple amplification trial.',
        'scope_of_stop': 'Only the proposed simple extra local-background loss continuation; not all detector improvements or data work.',
        'prior_recommendation_withdrawn': rel(review.diag.OUT / 'decision.json'),
        'retained_checkpoints': before['last_completed_experiment']['checkpoints'],
        'training_updates': 0, 'model_inference_calls': 64, 'downloads': 0, 'new_real_annotations': 0,
        'new_development_or54_image_evaluation': False, 'product_default_changed': False,
        'automatic_followup_training': False,
        'reopen_condition': 'New concrete evidence for a distinct trainable failure mechanism or changed data conditions, and why its controlled test adds information beyond these studies. A smaller local coefficient or the existing oracle gain alone is insufficient.'}
    write(OUT / 'decision.json', decision)
    h = historical
    html = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>局部约束训练必要性复核</title><style>body{{margin:0;background:#f2f5f8;color:#21394c;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:1050px;margin:auto;padding:28px 24px 60px}}h1{{font-size:30px}}table{{width:100%;border-collapse:collapse;background:white}}td,th{{border-bottom:1px solid #d7e0e8;padding:12px;text-align:left}}.notice{{background:white;padding:18px;border-left:5px solid #b67c30}}a{{color:#1c6597}}.scroll{{overflow:auto}}small{{color:#597080}}</style></head><body><main>
<p>2026-10-27 · 对上轮训练建议做必要性复核</p><h1>训练目标是检测器；本次决定先不启动局部损失加权</h1>
<p class="notice">保留570来源模型及已确认的检测收益。撤回“直接增加局部背景约束并继续训练”的建议。固定检测→预测掩码→Telea流程不变。本轮没有更新权重；不把这个决定解释为局部约束永远无效。</p>
<h2>以前做过什么</h2><div class="scroll"><table><tr><th>相似实验</th><th>实际结果</th><th>对这次的启示</th></tr>
<tr><td>暗线旁860像素局部背景BCE</td><td>训练误选{h['boundary_guard']['control_training_false_selection']}→{h['boundary_guard']['candidate_training_false_selection']}；其他来源核心检出{h['boundary_guard']['control_recall']*100:.2f}%→{h['boundary_guard']['candidate_recall']*100:.2f}%</td><td>拟合负样本可以成功，召回仍可能下降；选区缩小不代表升级。</td></tr>
<tr><td>局部距离损失，3次训练</td><td>新绘制召回差{h['local_distance']['withheld_recall']*100:+.3f}个百分点，附近误选像素相对变化{h['local_distance']['near_band_fraction']*100:+.3f}%</td><td>收益接近零，不能把局部几何加权说成没有试过。</td></tr>
<tr><td>支持区外配对响应约束</td><td>主要修复误差下降{h['paired_outside']['primary_repair_improvement_percent']:.2f}%，但R2召回26.59%→25.66%，保护条件失败。</td><td>它有应保留的收益；也证明背景约束会通过共享参数影响破损检出。</td></tr>
</table></div><p>方法并不完全相同：当前拟议的是固定底图教师的局部软BCE，旧研究包括稀疏人工背景标签、距离损失和单向同模型配对约束。570来源点状／混合数据是新条件，值得重新检查，但不是自动重复训练的理由。</p>
<h2>32个训练样本给出的直接证据</h2><div class="scroll"><table><tr><th>统计</th><th>值</th></tr>
<tr><td>附近区域占背景像素，中位数</td><td>{summary['near_pixel_share_median']*100:.2f}%</td></tr>
<tr><td>附近区域占原背景项绝对logit梯度，中位数</td><td>{summary['near_gradient_share_median']*100:.2f}%</td></tr>
<tr><td>密集条件的附近梯度占比，16例平均</td><td>{density['dense']['mean_near_abs_gradient_share']*100:.2f}%</td></tr>
<tr><td>稀疏条件的附近梯度占比，16例平均</td><td>{density['sparse']['mean_near_abs_gradient_share']*100:.2f}%</td></tr>
<tr><td>若新增权重1的局部均值项，其梯度相对原附近项的额外倍率，中位数</td><td>{summary['unit_local_term_extra_gradient_multiplier_median']:.2f}倍</td></tr>
<tr><td>附近已误选像素中，教师目标低于0.39阈值</td><td>{summary['near_selected_target_below_threshold_fraction']*100:.1f}%</td></tr></table></div>
<p>教师目标的方向在这些样本上是有利的；但附近像素已经受到监督，尤其在密集条件下占据原背景项的大部分直接梯度。原假设“附近误选被全图平均忽略”没有得到充分支持。再增加同类损失属于加强已有约束，未解决历史上的检出与误检取舍，不能保证保住召回。</p>
<p>计算使用BCE对输出logit的导数p−t，p为当前候选概率、t为冻结初始模型对底图的概率。统计的是绝对导数之和，不是参数梯度或实际优化器更新。32例来自之前训练，按形态／密度／布局／点或混合分层，未按分数筛选；没有评估新的开发或54来源图像。</p>
<h2>为什么上轮55.9%的潜力仍不足以开训</h2><p>上轮通过合成真值移除附近误选，证明这些像素确实带来很大修复代价；没有证明它们是因局部损失权重不足而产生，也没有证明训练能同时保留真阳性。它支持“问题值得解决”，不能直接支持某一种重复尝试的解法。</p>
<h2>决定与后续规则</h2><p>本次不启动两组局部损失训练，不扫描系数，不更改默认，不删除现有权重。今后重开训练需要指出具体、可训练的新机制或数据条件变化，并说明对照能提供什么旧实验没有的信息；仅换小一点的系数或再次引用真值裁剪收益不够。停止范围只限本次简单局部加权建议，检测器改进任务继续保留。</p>
<p>初始自动筛查没有触发24/32例的拒绝条件，但那只是允许进一步考虑，并非训练必要性的充分证明。原summary.json的两个布尔字段命名过强，数值未改，最终解释以reviewed_summary.json和decision.json为准，修正已记录。</p>
<p><a href="reviewed_summary.json">核验后的统计与历史数值</a> · <a href="decision.json">最终决定</a> · <a href="verification.json">核验范围</a> · <a href="interpretation_correction.json">解释修正</a> · <a href="protocol.json">事前协议</a> · <a href="../native_point_false_edit_attribution_20261027/index.html">上轮误选归因</a></p>
<small>64次既有模型前向，0训练、0下载、0浮点图缓存。输入与分区重放、导数公式与汇总复核；未独立重跑64次模型前向。页面做静态检查，未声称浏览器渲染验证。</small></main></body></html>'''
    with (OUT / 'index.html').open('x', encoding='utf-8') as f:
        f.write(html)
    iteration, policy = copy.deepcopy(before), copy.deepcopy(policy_before)
    iteration['last_completed_diagnostic'] = decision
    iteration['iteration_history'].append(decision)
    iteration['next_iteration'] = {'status': 'simple_local_background_amplification_not_started_after_history_review',
        'evidence': rel(OUT / 'decision.json'), 'no_automatic_training': True,
        'reason': decision['reason'], 'reopen_condition': decision['reopen_condition'],
        'retain570_data_and_weights': True, 'main_candidate_preserved': True, 'product_default_changed': False,
        'stopped_weak_longline_direction_remains_stopped': True,
        'rejected_pending_plan': before['next_iteration']}
    policy['last_applied_diagnostic'] = rel(OUT / 'decision.json')
    policy['rules'].append({'id': 'review_failed_analogues_before_local_reweighting',
        'rule': '重复局部背景或边界约束前核查boundary_guard、local_distance、paired_outside及teacher-target审计，明确数据与机制差异。附近像素少不代表监督被忽略，要检查现有直接梯度及分组归一化倍率；输出导数不能替代参数更新或可学习性证明。真值裁剪收益只说明错误代价，自动筛查未拒绝也不等于值得训练。没有具体新增机制信息时可以撤回上轮建议，保留既有检测收益，不靠更换系数重复试验。',
        'evidence': rel(OUT / 'decision.json')})
    for key in ('current_iteration_candidate', 'research_priority', 'last_completed_experiment', 'last_completed_research'):
        assert iteration[key] == before[key]
    assert policy['latest_user_direction_decision'] == policy_before['latest_user_direction_decision']
    for q in decision['retained_checkpoints'].values():
        assert sha(ROOT / q['path']) == q['sha256']
    text = '已复核历史局部背景、局部距离和配对约束实验。本轮32训练样本显示附近背景像素占比中位数9.17%，已有背景项绝对logit梯度占比中位数46.00%，密集条件平均65.65%；同权重局部项会额外放大原附近直接梯度约10.91倍（中位数）。教师目标方向相容不等于再加权能保住召回。故撤回直接启动局部背景软约束两组训练的建议，保留570来源候选；不调系数续试，不修改默认。此结论不证明局部加权永远无效，停止范围仅本次简单加权提案。'
    assert notes.startswith('# 自动划痕检测\n\n')
    notes = notes.replace('# 自动划痕检测\n\n', '# 自动划痕检测\n\n> 2026-10-27 局部约束训练必要性复核：' + text + ' 入口：`' + rel(OUT / 'index.html') + '`。\n\n', 1)
    notes += '\n\n## 2026-10-27：相似失败核查后撤回简单局部加权训练\n\n' + text + '\n\n历史局部背景训练小块误选411→9，但其它来源核心检出73.19%→67.06%；局部距离三次训练召回差约−0.01pp，收益接近零；配对约束修复误差下降10.49%，但R2召回26.59%→25.66%，不能说完全无收益。当前点状数据不同，但仅有真值移除误选的55.9%收益尚不足以证明缺少局部监督。32例、64次既有模型前向，0更新；只存标量。核验输入、标签距离、BCE导数、分组归一化与汇总。自动筛查未拒绝不是正面训练证据，原自动字段解释已单列更正，数值不变。重开需具体新机制或数据证据，而非再换系数。\n'
    for path, content in ((ip, iteration), (pp, policy)):
        path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    notes_path.write_text(notes, encoding='utf-8')
    class Links(HTMLParser):
        links = []
        def handle_starttag(self, tag, attrs):
            self.links.extend(v for k, v in attrs if k in ('href', 'src') and v)
    parser = Links()
    parser.feed(html)
    assert all((OUT / link).is_file() for link in parser.links)
    scripts = [Path(review.__file__), Path(__file__)]
    for q in scripts:
        ast.parse(q.read_text(encoding='utf-8'))
    write(OUT / 'delivery_verification.json', {'status': 'passed', 'local_links_verified': len(parser.links),
        'browser_render_tested': False, 'retained_checkpoints_and_main_candidate_unchanged': True,
        'document_hashes': {rel(q): sha(q) for q in (ip, pp, notes_path)}})
    total = sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())
    assert total < p['resources']['max_new_bytes'] and shutil.disk_usage(ROOT).free > p['resources']['minimum_free_bytes']
    write(OUT / 'completion.json', {'status': 'completed_review_no_training', 'training_updates': 0,
        'model_inference_calls': 64, 'downloads': 0, 'product_default_changed': False,
        'bytes_before_completion': total, 'artifact_hashes': {rel(q): sha(q) for q in OUT.rglob('*') if q.is_file()},
        'script_hashes': {rel(q): sha(q) for q in scripts}})
    print(json.dumps({'status': 'completed_review_no_training', 'new_bytes': sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())}), flush=True)


if __name__ == '__main__':
    finish()
