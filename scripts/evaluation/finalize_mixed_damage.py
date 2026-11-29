"""Register verified mixed-damage evaluation without starting another run."""
from pathlib import Path
from html.parser import HTMLParser
import ast
import copy
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.evaluation import evaluate_mixed_damage as exp

OUT = exp.OUT
read, write, sha, rel = exp.read, exp.write, exp.sha, exp.rel


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(v for k, v in attrs if k in ('src', 'href') and v)


def main():
    import numpy as np
    from PIL import Image

    p = exp.frozen()
    v = read(OUT / 'verification.json')
    assert v['status'] == 'passed' and not (OUT / 'completion.json').exists()
    for name, h in v['hashes'].items():
        assert sha(OUT / name) == h
    records = {r['id']: r for r in read(ROOT / p['manifest'])}
    results = {(r['id'], r['arm']): r for r in read(OUT / 'evaluation_records.json')}
    previews = read(OUT / 'previews.json')
    assert [r['input_id'] for r in previews] == p['preview_input_ids']
    panels = 0
    for b in previews:
        assert sha(ROOT / b['path']) == b['sha256']
        with Image.open(ROOT / b['path']) as im:
            assert im.size == (3132, 1192)
            board = np.asarray(im.convert('RGB'))
        x, clean, _ = exp.data.load_case(records[b['input_id']])
        assert np.array_equal(board[92:604, 10:522], x)
        assert np.array_equal(board[660:1172, 10:522], clean)
        panels += 2
        for j, arm in enumerate(exp.ARMS, 2):
            left = 10 + 520 * j
            assert exp.digest(board[660:1172, left:left + 512]) == results[b['input_id'], arm]['repair_pixel_sha256']
            panels += 1
    parser = Links()
    parser.feed((OUT / 'index.html').read_text(encoding='utf-8'))
    for link in parser.links:
        assert (OUT / link).is_file(), link
    scripts = {}
    for name in ('evaluate', 'verify', 'report', 'finalize'):
        path = ROOT / 'scripts/evaluation' / (name + '_mixed_damage.py')
        source = path.read_text(encoding='utf-8')
        ast.parse(source, filename=str(path))
        assert all(s == s.rstrip() for s in source.splitlines())
        scripts[rel(path)] = sha(path)
    write(OUT / 'visual_review.json', {
        'status': 'passed', 'reviewed_ids': [r['id'] for r in previews],
        'method': 'Assistant inspected all eight saved PNG boards via view_image; numerical check of48native input/reference/repair panels.',
        'observations': [
            '面板对齐，中文标题与图例可读；每格512像素，预览工具会缩放整张拼图。',
            '固定开发图image-007/image-272中，点状模型及两种合并输出在屋瓦、枝叶和栏杆等参考纹理上出现额外选区。',
            '线状模型能去掉大部分程序线条但遗留点簇；合并补修部分点状，额外纹理选区带来误改。',
            '点状单模型遗留部分线条；旧形状规则在密集点簇中丢失部分检出，与量化代价一致。'
        ],
        'browser_render_tested': False, 'new_annotations': 0,
        'native_input_reference_repair_panels_checked': panels,
    })
    a = read(OUT / 'analysis.json')['development']
    interpretation = read(OUT / 'interpretation.json')
    decision = read(OUT / 'decision.json')
    entry = {
        'id': OUT.name, 'status': 'completed_verified_partial_mixed_gain_not_promoted', 'completed_date': '2026-10-27',
        'report': rel(OUT / 'index.html'), 'analysis': rel(OUT / 'analysis.json'),
        'paired_analysis': rel(OUT / 'paired_analysis.json'), 'verification': rel(OUT / 'verification.json'),
        'decision_record': rel(OUT / 'decision.json'), 'interpretation': rel(OUT / 'interpretation.json'),
        'dataset': rel(exp.data.OUT / 'manifest.json'), 'training_pool_sources': 8, 'development_sources': 12,
        'logical_conditions': 400, 'unique_inputs': 240, 'comparison_records': 1600,
        'training_updates': 0, 'new_neural_inference_calls': 500, 'verification_forward_calls_included': 20,
        'downloads': 0, 'new_real_annotations': 0, 'historical54_evaluated': False,
        'product_default_changed': False, 'automatic_followup': False,
        'mixed_source_macro': {arm: {key: a[arm]['mixed']['macro'][key] for key in
            ('line_selection', 'spot_selection', 'precision', 'spot_mse', 'outside_support_mse', 'full_mse')} for arm in exp.ARMS},
        'effects': interpretation['effects_vs_line'], 'gates': decision['arms'],
        'scope': 'Repeated-source synthetic diagnostic; no real-photo or new-blind-test claim. Strong procedural lines differ from old weak-line task.',
    }
    write(OUT / 'retention.json', entry)
    iteration_path = ROOT / 'docs/scratch_detector_iteration.json'
    policy_path = ROOT / 'docs/experiment_retrospective_20261025.json'
    notes_path = ROOT / 'docs/scratch_detection.md'
    old_iteration = read(OUT / 'iteration_before.json')
    old_policy = read(OUT / 'policy_before.json')
    assert read(iteration_path) == old_iteration, 'Concurrent iteration update; merge first'
    assert read(policy_path) == old_policy, 'Concurrent policy update; merge first'
    iteration = copy.deepcopy(old_iteration)
    policy = copy.deepcopy(old_policy)
    iteration['iteration_history'].append(entry)
    iteration['retained_research_experiments'].append(entry)
    iteration['last_completed_experiment'] = entry
    iteration['last_completed_diagnostic'] = entry
    iteration['research_priority']['latest_mixed_evidence'] = rel(OUT / 'interpretation.json')
    iteration['next_iteration'] = {
        'status': 'mixed_evaluation_complete_training_proposal_not_started',
        'reason': '合并补检有效，但点状分支对参考纹理的额外选区使稀疏场景及部分来源修复退步；旧形状过滤不足。',
        'candidate_direction': interpretation['next_candidate'],
        'necessity_review_required': True, 'training_ready': False, 'training_started': False,
        'no_automatic_training': True, 'no_automatic_analysis': True,
        'main_candidate_preserved': True, 'product_default_changed': False,
        'stopped_weak_longline_direction_remains_stopped': True,
    }
    policy['rules'].append({
        'id': 'mixed_density_context_and_false_edit_tradeoffs',
        'rule': '混合检测需分别看同位置未变像素的上下文效应、类别召回、总体精确率和修复误改。合法的另一类不应算成误检。损伤区改善不能掩盖未注入区代价，密集收益不能直接推广稀疏场景；报告全部来源以显示少数大退步。旧点状纹理成绩与新原生程序图不可直接比较。',
        'evidence': rel(OUT / 'interpretation.json'),
    })
    policy['last_applied_experiment'] = rel(OUT / 'decision.json')
    policy['last_applied_diagnostic'] = rel(OUT / 'verification.json')
    notes = notes_path.read_text(encoding='utf-8')
    with (OUT / 'scratch_detection_before.md').open('x', encoding='utf-8') as handle:
        handle.write(notes)
    banner = '> 2026-10-27 混合破损固定权重对照已核验：两模型0.39阈值，4组×400条件。12旧开发来源混合点召回仅线30.26%→直接合并56.45%，点状修复MSE下降41.28%；未注入区MSE0.053→16.341、整图MSE上升6.38%。全部12来源点召回改善，8来源整图改善，少数大退步不可忽略。旧规则合并点召回49.99%、整图MSE上升9.69%。结果保留，默认不变；无训练或新下载。报告：`artifacts/evaluations/mixed_damage_fixed_experts_20261027/index.html`。\n\n'
    assert notes.startswith('# 自动划痕检测\n\n')
    updated_notes = notes.replace('# 自动划痕检测\n\n', '# 自动划痕检测\n\n' + banner, 1)
    updated_notes += '''

## 2026-10-27：混合破损固定权重评估

新混合诊断集按原生512重建输入，旧点状实验的裁块/绘制分布不同，不能移植旧预测。冻结原线状与点状两份SegFormer（各3,449,569参数）、0.39阈值、原a256_r3规则及半径3 Telea；比较线、点、并集、旧规则过滤并集。240不同输入做480次主推理，另外20次模型重放；共400逻辑条件×4组。8训练池来源与12历史开发来源分开计分，无54/真实照片评价、训练、下载、阈值搜索或新规则网格。

12开发来源混合结果按来源等权：线状召回98.77/71.54/99.35/98.99%，点状召回30.26/49.87/56.45/49.99%，总体精确率99.00/61.16/65.49/70.98%；未注入区修复MSE为0.053/17.673/16.341/13.845，整图MSE为35.263/99.429/37.512/38.680。类别真值只用于计分；推理仍是二值检测，没有真值选权重。

直接合并点状修复误差下降41.28%、所有12来源点召回改善，8来源整图改善；但整图宏平均误差仍上升6.38%。image-373/image-272明显退步。密集场景两组整图修复改善，稀疏两组退步。旧规则减少部分误改却降低点召回，使整图误差比仅线状高9.69%；不继续扩形状网格。相同可见且RGB未变像素上，线状模型线召回变化-0.43pp，点状模型点召回变化-3.22pp；混合上下文有影响，但底图上的额外候选表明不能只归因于交叠。

独立SciPy路由、1600条修复/整数计分、2560条同位置配对、来源汇总和门槛均核验通过，8预先选定拼图已查看。保留局部收益与失败案例，默认/主候选不变。下一候选是点状分支同底图无注入/仅线/仅点/混合配对监督，与同预算点状续训对照并冻结线状权重；须先定义必要性、损失与预算，本轮未启动。当前强程序线条的高召回不代表旧弱划痕任务改善，历史开发来源不是新盲测。

入口：`artifacts/evaluations/mixed_damage_fixed_experts_20261027/index.html`。最终状态以`verification.json`和`completion.json`为准；计分时的decision状态保留原样。
'''
    for path, obj in [(iteration_path, iteration), (policy_path, policy)]:
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    notes_path.write_text(updated_notes, encoding='utf-8')
    assert iteration['current_iteration_candidate'] == old_iteration['current_iteration_candidate']
    assert iteration['last_completed_iteration'] == old_iteration['last_completed_iteration']
    assert iteration['retained_datasets'] == old_iteration['retained_datasets']
    assert policy['latest_user_direction_decision'] == old_policy['latest_user_direction_decision']
    write(OUT / 'delivery_verification.json', {
        'status': 'passed', 'local_report_links': len(parser.links), 'native_reference_input_repair_panels_checked': panels,
        'script_ast_and_whitespace_checked': scripts, 'browser_render_tested': False,
        'documents_after_sha256': {rel(path): sha(path) for path in (iteration_path, policy_path, notes_path)},
        'main_model_last_training_datasets_and_stopped_direction_preserved': True,
    })
    exp.frozen()
    total = sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
    write(OUT / 'completion.json', {
        'status': 'completed_verified_partial_mixed_gain_not_promoted', 'training_updates': 0,
        'new_neural_inference_calls': 500, 'downloads': 0, 'product_default_changed': False,
        'bytes_before_completion': total, 'free_bytes': shutil.disk_usage(ROOT).free,
        'script_hashes': scripts,
        'artifact_hashes': {rel(path): sha(path) for path in sorted(OUT.rglob('*')) if path.is_file()},
    })
    print(json.dumps({'status': 'completed_verified', 'new_bytes': sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()),
                      'native_panels_verified': panels, 'training_updates': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
