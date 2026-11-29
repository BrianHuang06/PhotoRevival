"""Verify delivery artifacts and register data preparation without promoting a model."""
from pathlib import Path
from html.parser import HTMLParser
import ast
import copy
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.data import build_native_point_mixed_v2 as data

OUT = data.OUT
read, write, sha, rel = data.read, data.write, data.sha, data.rel


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(value for key, value in attrs if key in ('src', 'href') and value)


def main():
    import numpy as np
    from PIL import Image
    assert not (OUT / 'completion.json').exists()
    p = data.frozen()
    v = read(OUT / 'verification.json')
    assert v['status'] == 'passed'
    for name, expected in v['hashes'].items():
        assert sha(OUT / name) == expected, name
    assert sha(ROOT / 'scripts/data/verify_native_point_mixed_v2.py') == v['verifier_sha256']
    report = read(OUT / 'report_provenance.json')
    assert sha(OUT / 'index.html') == report['report_sha256']
    assert sha(OUT / 'DATASET_CARD.md') == report['dataset_card_sha256']
    groups = {g['id']: g for g in read(OUT / 'groups.json')}
    panels = 0
    for preview in read(OUT / 'generator_previews.json'):
        assert sha(ROOT / preview['path']) == preview['sha256']
        g = groups[preview['group']['id']]
        assert g['input_hashes'] == preview['input_hashes'] and g['label_hashes'] == preview['label_hashes']
        with Image.open(ROOT / preview['path']) as im:
            assert im.size == (2612, 1168)
            board = np.asarray(im)
        rgb, labels, _, _, _ = data.render_group(g)
        for j, kind in enumerate(data.KINDS):
            left = 10 + j * 520
            assert np.array_equal(board[78:590, left:left + 512], rgb[kind])
            masks = data.old.unpack(labels[kind])
            overlay = rgb[kind].astype(float).copy()
            for key, color in [('ignore_any', [255, 160, 0]), ('line_visible', [0, 220, 120]),
                               ('spot_visible', [255, 40, 70]), ('visible_overlap', [220, 55, 245]),
                               ('ambiguous_visible', [255, 220, 0])]:
                overlay[masks[key]] = .35 * overlay[masks[key]] + .65 * np.array(color)
            assert np.array_equal(board[636:1148, left:left + 512], overlay.astype('uint8'))
            panels += 2
    for sheet in read(OUT / 'source_sheets.json'):
        assert sha(ROOT / sheet['path']) == sheet['sha256']
    parser = Links()
    parser.feed((OUT / 'index.html').read_text(encoding='utf-8'))
    for value in parser.links:
        assert (OUT / value).is_file(), value
    script_paths = [ROOT / 'scripts/data' / (prefix + '_native_point_mixed_v2.py') for prefix in ('build', 'verify', 'report', 'finalize')]
    script_paths.append(Path(data.audit.__file__))
    script_hashes = {}
    for path in script_paths:
        source = path.read_text(encoding='utf-8')
        ast.parse(source, filename=str(path))
        assert all(line.rstrip() == line for line in source.splitlines())
        script_hashes[rel(path)] = sha(path)
    summary = read(OUT / 'generation_summary.json')
    iteration_path = ROOT / 'docs/scratch_detector_iteration.json'
    policy_path = ROOT / 'docs/experiment_retrospective_20261025.json'
    notes_path = ROOT / 'docs/scratch_detection.md'
    before = read(OUT / 'iteration_before.json')
    policy_before = read(OUT / 'policy_before.json')
    assert read(iteration_path) == before, 'Concurrent iteration update; merge required'
    assert read(policy_path) == policy_before, 'Concurrent policy update; merge required'
    notes_before = notes_path.read_text(encoding='utf-8')
    with (OUT / 'scratch_detection_before.md').open('x', encoding='utf-8') as f:
        f.write(notes_before)
    decision = {'id': OUT.name, 'status': 'completed_verified_dataset_only', 'completed_date': '2026-10-27',
        'report': rel(OUT / 'index.html'), 'dataset_card': rel(OUT / 'DATASET_CARD.md'),
        'groups': rel(OUT / 'groups.json'), 'groups_sha256': sha(OUT / 'groups.json'),
        'train_manifest': rel(OUT / 'train_manifest.json'), 'development_manifest': rel(OUT / 'development_manifest.json'),
        'protocol': rel(OUT / 'protocol.json'), 'verification': rel(OUT / 'verification.json'),
        'decision_record': rel(OUT / 'decision.json'), 'training_sources': 570, 'development_sources': 12,
        'native_crops': 582, 'logical_conditions': 23520, 'train_conditions': 22800, 'development_conditions': 720,
        'unique_rgb_inputs_by_role': summary['unique_rgb_inputs_by_role'],
        'training_families': list(data.TRAIN_FAMILIES), 'heldout_family': data.HELDOUT_FAMILY,
        'quarantined_sources': read(OUT / 'source_visual_review.json')['quarantined_source_ids'],
        'alternate_candidates_not_released': 571, 'all_backgrounds_weak_reference': True,
        'new_real_pixel_annotations': 0, 'training_updates': 0, 'model_inference_calls': 0, 'downloads': 0,
        'historical54_pixels_read': False, 'product_default_changed': False, 'new_blind_test': False,
        'full_rgb_cache_saved': False, 'automatic_followup': False,
        'decision': '保留扩大来源与点状外观的可复现数据版本；全部像素标签核验通过。真实外观代表性、检测和修复收益尚未验证，不提升模型。',
        'future_plan_requirements': [
            '同初始化与同更新预算比较原小样本配方和扩充配方，另明确弱参考区监督，不把normal_proxy直接作为硬正常标签。',
            '按来源汇总匹配/留出外观、稀疏/密集、单类/混合；控制未注入区误改与原线状能力退步。',
            '保持先检测再固定修复，真值不进入测试权重选择；历史12是开发，54是回归。',
            '不以逻辑条件量、重复轮次或标签正确性代替独立照片数、真实代表性或模型提升。'
        ]}
    write(OUT / 'decision.json', decision)
    iteration = copy.deepcopy(before)
    assert not any(row['id'] == OUT.name for row in iteration['retained_datasets'])
    iteration['retained_datasets'].append(decision)
    iteration['iteration_history'].append(decision)
    iteration['last_completed_dataset'] = decision
    iteration['last_completed_diagnostic'] = decision
    iteration['next_iteration'] = {
        'status': 'expanded_native_point_mixed_data_verified_before_matched_training',
        'reason': '点状专项4来源的覆盖限制已通过570来源数据准备缓解；收益仍须同预算对照证明，不能直接扩时长。',
        'dataset': rel(OUT / 'train_manifest.json'), 'dataset_ready': True,
        'expanded_dataset_built': True, 'data_audit_completed': True,
        'training_ready': False, 'training_started': False, 'no_automatic_training': True,
        'main_candidate_preserved': True, 'product_default_changed': False,
        'stopped_weak_longline_direction_remains_stopped': True,
        'required_next_plan': decision['future_plan_requirements']}
    policy = copy.deepcopy(policy_before)
    policy['rules'].append({'id': 'native_pool_context_and_weak_reference_release',
        'rule': '来源扩充须先核验原生像素和角色隔离；缩略图筛查不等于逐像素无损认证。疑似破损须结合整图上下文，爆炸泥土等正常场景不可误删；未标原生瑕疵使未注入区域只具弱参考置信度。保留来源级隔离和标记，不伪造真实像素标签。外观留出须说明共享生成代码及历史暴露。',
        'evidence': rel(OUT / 'source_visual_review.json')})
    policy['last_applied_diagnostic'] = rel(OUT / 'verification.json')
    for key in ('current_iteration_candidate', 'last_completed_experiment', 'research_priority'):
        assert iteration[key] == before[key]
    assert policy['latest_user_direction_decision'] == policy_before['latest_user_direction_decision']
    size = sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())
    banner = f'> 2026-10-27 原生点状／混合数据v2已完成：570训练来源＋12旧开发来源，23,520逻辑条件；{sum(summary["unique_rgb_inputs_by_role"].values()):,}个不同RGB输入，582底图。两种点状形态用于训练，一种外观留出；全量像素／标签核验通过。无训练或模型提升结论，默认权重不变。入口：`artifacts/datasets/native_point_mixed_v2_20261027/index.html`。\n\n'
    assert notes_before.startswith('# 自动划痕检测\n\n')
    notes_after = notes_before.replace('# 自动划痕检测\n\n', '# 自动划痕检测\n\n' + banner, 1)
    notes_after += f'''

## 2026-10-27：571来源核查与原生点状／混合v2发布

本轮数据准备完成，未训练或推理。审计571训练来源及12旧开发来源的文件、尺寸、原生512中心裁块和角色哈希隔离；571训练裁块做缩略图检查，3张细节和2张整图复查。原571号人像广泛斑驳，整来源暂隔离且保留原文件；244号裁块黑点经整图核查为爆炸飞散泥土，保留困难背景并修正整图内容标签。其余质量尾部指标仅标记，不将模糊或复杂纹理直接当损坏。未发现完全重复或pHash≤6的候选近重复，不表示排除所有近重复。另571候选裁块只记录坐标、未发布。继承内容标签和clean_near不等于人工金标准。

发布570训练来源×2种点状形态×2密度×2布局×5条件=22,800条件；12开发×3形态×2密度×2布局×5=720条件。不同RGB输入为训练{summary['unique_rgb_inputs_by_role']['train']}、开发{summary['unique_rgb_inputs_by_role']['development']}，不能作为同数独立照片。训练使用不规则缺口和颗粒剥落，软斑外观仅在开发；共享合成/标签代码且12来源历史反复使用，不称真实盲测。原六曲线图层只作固定对照，不恢复停止的弱长线方向。点状亮暗、强度、稀疏/密集及交叠顺序均分层。

所有23,520输入、376,320标签位平面独立重算通过；582原生裁块和既有ignore映射一致，80预览面板核验。全量图片及分数不落盘，只保留种子、清单、哈希和少量预览（交付前约{size / 1e6:.1f} MB，最终以completion.json记录为准）。底图原生损伤未知，新增合成阳性可追溯，normal_proxy只能弱参考，不能无条件用作硬负样本。数据正确不等于真实代表性或模型提升。

下一训练方案须同初始化、同更新预算，明确弱参考区监督，分别看匹配/留出外观、单类/混合、稀疏/密集的召回、精度和固定Telea误改；不能按测试真值选专家，不能因点状均值上升忽略正常区域和原线状退步。当前主候选、产品默认、停止方向决定和上一次已完成模型实验保持原值。

入口：`artifacts/datasets/native_point_mixed_v2_20261027/index.html`；读取器：`scripts.data.build_native_point_mixed_v2.load_case`。生成时pending状态保留，最终状态以`verification.json`、`completion.json`为准。
'''
    for path, value in ((iteration_path, iteration), (policy_path, policy)):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    notes_path.write_text(notes_after, encoding='utf-8')
    data.frozen()
    write(OUT / 'delivery_verification.json', {'status': 'passed', 'native_preview_panels_verified': panels,
        'local_report_links_checked': len(parser.links), 'source_contact_sheets_hash_verified': 12,
        'visual_review': rel(OUT / 'generator_visual_review.json'), 'browser_render_tested': False,
        'script_hashes': script_hashes, 'historical_model_state_and_stopped_direction_preserved': True,
        'documents_after_sha256': {rel(q): sha(q) for q in (iteration_path, policy_path, notes_path)}})
    total = sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())
    free = shutil.disk_usage(ROOT).free
    assert total < p['resources']['max_new_bytes'] and free > p['resources']['minimum_free_bytes']
    write(OUT / 'completion.json', {'status': 'completed_verified_dataset_only',
        'training_updates': 0, 'model_inference_calls': 0, 'downloads': 0, 'product_default_changed': False,
        'bytes_before_completion': total, 'disk_free_bytes': free,
        'artifact_hashes': {rel(q): sha(q) for q in sorted(OUT.rglob('*')) if q.is_file()},
        'script_hashes': script_hashes})
    print(json.dumps({'status': 'completed_verified_dataset_only',
        'bytes': sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file()),
        'disk_free_GB': free / 1e9, 'preview_panels_verified': panels}), flush=True)


if __name__ == '__main__':
    main()
