"""Record the bounded diagnostic without promoting or extending its training."""
from copy import deepcopy
from html.parser import HTMLParser
from pathlib import Path
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.training import pilot_spot_detection_smallfit as exp

OUT = exp.OUT
read, write, sha, rel = exp.read, exp.write, exp.sha, exp.rel


def finalize():
    import cv2
    import numpy as np
    from PIL import Image
    from photo_revival.native_zoo_detection import NativeZooScratchDetector

    p = exp.frozen()
    a, d = read(OUT/'analysis.json'), read(OUT/'decision.json')
    v, interpretation = read(OUT/'verification.json'), read(OUT/'interpretation.json')
    assert v['status'] == 'passed'
    for filename, key in [('analysis.json', 'analysis_sha256'), ('decision.json', 'decision_sha256'),
                          ('evaluation_records.json', 'evaluation_sha256')]:
        assert sha(OUT/filename) == v[key]
    assert not (OUT/'completion.json').exists()
    exp.configure()
    records = read(OUT/'evaluation_records.json')
    row = p['heldout'][0]
    x = exp.image(ROOT/row['degraded_path'])
    config_checks = []
    for arm in ('control', 'spot'):
        detector = NativeZooScratchDetector(OUT/(arm+'_research_detector.json'))
        predicted = detector.detect(x)
        saved = next(r for r in records if r['arm'] == arm and r['kind'] == 'point' and r['id'] == row['id'])
        assert np.array_equal(predicted, exp.image(ROOT/saved['mask']['path'], True))
        config_checks.append({'arm': arm, 'case': row['id'], 'entrypoint_mask_exact': True})

    class Links(HTMLParser):
        def __init__(self):
            super().__init__(); self.paths = []
        def handle_starttag(self, tag, attrs):
            for name, value in attrs:
                if name in ('src', 'href'):
                    self.paths.append(value)
    links = Links()
    links.feed((OUT/'index.html').read_text(encoding='utf-8'))
    for value in links.paths:
        assert (OUT/value).is_file(), value
    boards = read(OUT/'boards.json')
    for r in boards:
        assert sha(ROOT/r['path']) == r['sha256']
        assert Image.open(ROOT/r['path']).size == (2088, 1168)
    # Verify native image pixels in all six preselected panels, not just file availability.
    rows = {r['id']: r for r in p['train']+p['heldout']}
    for b in boards[:6]:
        row = rows[b['related']]
        x, clean, *_ = exp.data.arrays(row)
        board = np.asarray(Image.open(ROOT/b['path']).convert('RGB'))
        assert np.array_equal(board[78:590, 12:524], x)
        assert np.array_equal(board[636:1148, 12:524], clean)
        rr = next(r for r in records if r['id'] == row['id'] and r['arm'] == 'spot' and r['kind'] == 'point')
        restored = cv2.inpaint(x, exp.image(ROOT/rr['mask']['path'], True), 3, cv2.INPAINT_TELEA)
        assert np.array_equal(board[636:1148, 1572:2084], restored)
    notes = [
        '训练photo-0743：大量暗色点状损伤被选中，Telea后明显减少；仍有少量残点，不能等同完全无损。',
        '训练photo-0649：密集暗点明显减少；部分屋顶与植被附近也被选中，需同时看误改指标。',
        '训练photo-0110：人像与地面暗点明显减少，底部较大损伤残留；目标外区域也有选中。',
        '训练photo-0704：浅棕色损伤有明显残留，部分预测呈块状扩大；未完整拟合此来源。',
        '留出image-007 medium：多数亮色损伤仍残留，屋顶、树枝与草地出现额外候选。此图不代表该来源三个强度的宏观汇总。',
        '留出image-272 medium：亮色损伤有漏检，树叶、屋瓦、地砖纹理被选中；修复带来细节改动。',
        'image-272无新增损伤底图：候选覆盖树叶、手写数字、台阶与地砖；Telea将部分细节抹平。按最高底图候选率选取，非随机代表样本。',
        '线状固定第一条：原模型较完整选中并修复亮线；点状分支产生结构候选并漏掉部分亮线，修复后线条残留。',
    ]
    visual = {'status': 'reviewed', 'method': 'Eight generated boards inspected using local view_image; no browser QA performed.',
              'observations_are_not_labels': True,
              'boards': [dict(id=b['id'], sha256=b['sha256'], observation=note) for b, note in zip(boards, notes)],
              'layout': 'Chinese titles and all eight panels legible; no clipping seen. Native512 panel pixels verified independently.'}
    if (OUT/'visual_review.json').exists():
        assert read(OUT/'visual_review.json') == visual
    else:
        write(OUT/'visual_review.json', visual)

    iteration_path = ROOT/'docs/scratch_detector_iteration.json'
    policy_path = ROOT/'docs/experiment_retrospective_20261025.json'
    iteration, policy = read(iteration_path), read(policy_path)
    assert iteration == read(OUT/'iteration_before.json'), 'Iteration file changed: inspect before update'
    assert policy == read(OUT/'policy_before.json'), 'Policy file changed: inspect before update'
    preserved_main = deepcopy(iteration['current_iteration_candidate'])
    preserved_stop = deepcopy(policy['latest_user_direction_decision'])
    h, f, c = a['spot']['heldout'], a['frozen']['heldout'], a['control']['heldout']
    entry = {'id': OUT.name, 'status': 'completed_verified_point_gain_not_promoted', 'completed_date': '2026-10-27',
             'report': rel(OUT/'index.html'), 'analysis': rel(OUT/'analysis.json'), 'decision_record': rel(OUT/'decision.json'),
             'verification': rel(OUT/'verification.json'), 'interpretation': rel(OUT/'interpretation.json'),
             'training_updates': 1280, 'updates_per_arm': 640, 'training_sources': 4, 'training_point_images': 12,
             'heldout_sources': 12, 'heldout_point_images': 36, 'evaluation_conditions': 660,
             'parameters_per_model': 3449569, 'parameter_increase': 0, 'new_real_annotations': 0, 'downloads': 0,
             'frozen_point_recall': f['source_macro_recall'], 'continued_line_point_recall': c['source_macro_recall'],
             'spot_point_recall': h['source_macro_recall'], 'spot_point_evaluable_precision': h['pixel_precision'],
             'point_repair_mse_reduction_vs_frozen': interpretation['point_mse_reduction_vs_frozen'],
             'point_repair_mse_reduction_vs_control': interpretation['point_mse_reduction_vs_control'],
             'improving_sources': d['improving_heldout_sources'], 'passes_all_frozen_gates': False,
             'failed_guards': ['per_case_fit', 'heldout_point_precision', 'heldout_uninjected_repair_cost',
                               'heldout_control_fpr', 'line_recall_retention', 'line_precision_retention'],
             'historical54_evaluated': False, 'product_default_changed': False, 'automatic_followup': False,
             'scope': 'Geometric point-like subset of existing512 synthetic repair images; same source-heldout set reused historically. Not real-photo or unseen-texture performance.'}
    assert not any(item['id'] == entry['id'] for item in iteration['iteration_history'])
    iteration['updated'] = '2026-10-27'
    iteration['iteration_history'].append(entry)
    iteration['last_completed_experiment'] = entry
    iteration['retained_research_experiments'].append(entry)
    iteration['last_completed_diagnostic'] = {
        'id': exp.data.OUT.name, 'status': 'completed_independently_verified',
        'protocol': rel(exp.data.OUT/'protocol.json'), 'summary': rel(exp.data.OUT/'summary.json'),
        'verification': rel(exp.data.OUT/'verification.json'), 'new_data_images': 0,
        'training_sources': 4, 'heldout_sources': 12, 'note': 'Geometry subset only; nonpoint damage ignored, not negative.'}
    iteration['retained_additional_candidates'].append({
        'id': OUT.name+'_spot', 'status': 'retained_partial_point_detection_and_repair_gain',
        'checkpoint': rel(OUT/'spot/endpoint.pt'), 'checkpoint_sha256': sha(OUT/'spot/endpoint.pt'),
        'detector_config': rel(OUT/'spot_research_detector.json'),
        'detector_config_sha256': sha(OUT/'spot_research_detector.json'),
        'matched_control_checkpoint': rel(OUT/'control/endpoint.pt'),
        'reported_threshold': .39, 'report': rel(OUT/'index.html'), 'results': rel(OUT/'analysis.json'),
        'verification': rel(OUT/'verification.json'), 'use_as_next_main_training_start': False,
        'reason': '留出点状召回+43.75pp、Telea点状MSE下降46.87%；误改、完整拟合及线状保留失败。保留收益，不替换原模型、不自动扩训。'})
    iteration['next_iteration'] = {
        'status': 'bounded_point_diagnostic_complete_no_automatic_followup',
        'reason': '任务对应训练显著改善点状检测修复，但泛化差距、结构误检与线状退化需要下一步独立方案；不能只凭召回收益扩训。',
        'training_ready': False, 'training_started': False, 'no_automatic_training': True, 'no_automatic_analysis': True,
        'candidate_direction': '先定位训练侧误检的正常结构/边界外扩来源，评估增加训练背景覆盖并保留原线状能力；保持留出标签不进入训练。尚未启动。',
        'stopped_weak_longline_direction_remains_stopped': True, 'product_default_changed': False,
        'main_candidate_preserved': True}
    iteration['research_priority']['latest_point_task_evidence'] = rel(OUT/'interpretation.json')
    policy['rules'].append({
        'id': 'point_task_fit_transfer_retention_separate',
        'rule': '点状小样本须分别报告训练拟合、按来源留出迁移和原线状能力保留。相同架构可获得明显点状收益，但不能把组件数量当成独立来源数，或用综合修复改善掩盖未注入区域误改。几何点状子集中的其它损伤必须忽略，不能误标正常。密集点簇占优时需单独限定孤立点结论。',
        'evidence': rel(OUT/'interpretation.json')})
    policy['last_applied_experiment'] = rel(OUT/'decision.json')
    policy['last_applied_diagnostic'] = rel(exp.data.OUT/'verification.json')
    assert iteration['current_iteration_candidate'] == preserved_main
    assert policy['latest_user_direction_decision'] == preserved_stop
    # Existing policy files were compared with their pre-run snapshots above.
    iteration_path.write_text(json.dumps(iteration, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    policy_path.write_text(json.dumps(policy, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

    doc = ROOT/'docs/scratch_detection.md'
    original = doc.read_text(encoding='utf-8')
    assert '## 2026-10-27 点状破损小样本诊断' not in original
    banner = ('> 2026-10-27 点状小样本诊断完成：同一SegFormer，两组各640步。4个训练来源、12个留出来源；点状召回原模型0.28% / 线状续训2.02% / 点状分支44.03%，Telea点状MSE下降46.87%。但点状可评区域精确率51.36%，底图候选率0.7655%，线状精确率94.87%→28.84%。保留研究权重，默认模型不变，不自动扩训。报告：`artifacts/evaluations/spot_detection_smallfit_20261027/index.html`。此处为几何点状合成子集，非真实照片准确率。\n\n')
    addition = '''
## 2026-10-27 点状破损小样本诊断

先检验原架构是否能学会现有点状素材，避免在任务数据不匹配时直接增大模型。复用旧512合成图，按可见连通组件面积、跨度、长宽比和填充率筛选点状；其它合成损伤忽略。已核查旧不确定区记录，本次选中48图没有匹配的旧忽略标记，不能视为人审确认无真实损伤。未新增真实标注、未下载模型、未复制完整数据集。

原模型与两组同预算640步训练比较：四个训练来源12图，十二个留出来源36图，另评16底图与156条线状/底图回归条件。阈值固定0.39，无新阈值搜索或端点择优；自动预测掩码接Telea半径3。参数均3,449,569。

| 留出指标 | 原模型 | 同预算线状续训 | 点状分支 |
|---|---:|---:|---:|
| 点状像素来源宏平均召回 | 0.28% | 2.02% | 44.03% |
| 点状可评区域汇总精确率 | 38.40% | 37.79% | 51.36% |
| Telea点状区域MSE | 951.0320 | 929.3925 | 505.2864 |
| Telea全图MSE | 97.5329 | 96.8695 | 83.5323 |
| 未注入区域MSE | 0.0960 | 0.6646 | 19.9775 |
| 无新增损伤底图候选率 | 0.0091% | 0.0864% | 0.7655% |

点状训练来源召回87.16%，留出44.03%；12/12留出来源召回改善。但完整逐图拟合未通过，线状召回88.45%→67.33%、精确率94.87%→28.84%，不能替换线状参考。保留两组研究权重与部分收益；本轮关闭，无追加训练或阈值调优。后续若继续，先基于训练侧定位结构误检与边界外扩，并评估训练背景覆盖和线状能力保留，不能直接合并掩码或长训。

结论范围：这些是几何点状组件，包含短碎线；其它损伤被忽略，点状精确率不是全图语义准确率。十二个来源曾反复用作开发，可能共享纹理资源，不称全新盲测；现有512图可能有上游缩放，不是原照片原生像素泛化。稀疏点215个，密集簇占主导。底图可能有真实旧损伤，候选率是合成协议下的误检代理。此前弱长线增强方向保持停止。

训练输入1280条、掩码及Telea条件660组独立复核通过，9组CPU/GPU掩码相等，全部8组对照图已目视检查。报告与完整结果位于 `artifacts/evaluations/spot_detection_smallfit_20261027/`，子集协议位于 `artifacts/evaluations/spot_detection_subset_20261027/`。
'''
    title = '# 自动划痕检测\n\n'
    assert original.startswith(title)
    doc.write_text(title+banner+original[len(title):]+addition, encoding='utf-8')

    verification = {'status': 'passed', 'research_config_checks': config_checks,
                    'html_local_links_checked': len(links.paths), 'board_files_verified': len(boards),
                    'native_panels_verified': 18, 'visual_review': rel(OUT/'visual_review.json'),
                    'html_browser_render_tested': False, 'main_candidate_preserved': True,
                    'weak_longline_stop_preserved': True, 'default_changed': False,
                    'documents': {rel(q): sha(q) for q in (iteration_path, policy_path, doc)}}
    write(OUT/'delivery_verification.json', verification)
    completion = {'status': 'complete_verified_retained_not_promoted', 'report': rel(OUT/'index.html'),
                  'training_updates': 1280, 'additional_training_after_endpoint': 0,
                  'new_downloads': 0, 'default_changed': False, 'automatic_followup': False,
                  'subset_bytes': sum(q.stat().st_size for q in exp.data.OUT.rglob('*') if q.is_file()),
                  'pilot_bytes_before_completion': sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file()),
                  'disk_free_bytes': shutil.disk_usage(ROOT).free,
                  'files': {name: sha(OUT/name) for name in ('protocol.json', 'analysis.json', 'decision.json',
                      'verification.json', 'interpretation.json', 'index.html', 'boards.json', 'visual_review.json',
                      'delivery_verification.json', 'spot_research_detector.json', 'control_research_detector.json')},
                  'scripts': {rel(q): sha(q) for q in (Path(__file__), ROOT/'scripts/evaluation/report_spot_detection_smallfit.py',
                      ROOT/'scripts/evaluation/verify_spot_detection_smallfit.py', ROOT/'scripts/evaluation/evaluate_spot_detection_smallfit.py')}}
    write(OUT/'completion.json', completion)
    exp.frozen()
    print(json.dumps({'status': completion['status'], 'total_new_MB':
          (completion['subset_bytes']+sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file()))/1e6,
          'disk_free_GB': completion['disk_free_bytes']/1e9, 'config_checks': config_checks}, ensure_ascii=False))


if __name__ == '__main__':
    finalize()
