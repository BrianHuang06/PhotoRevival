"""Record the user's data-quality concern and revise only the next-step plan."""
from pathlib import Path
import copy
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.diagnostics.prepare_spot_detection_smallfit import read, write, sha, rel

OUT = ROOT / 'artifacts/reviews/mixed_data_scope_review_20261027'


def main():
    assert not OUT.exists()
    paths = {
        'point_training': ROOT / 'artifacts/evaluations/spot_detection_smallfit_20261027/protocol.json',
        'mixed_data': ROOT / 'artifacts/datasets/mixed_damage_diagnostic_20261027/protocol.json',
        'mixed_summary': ROOT / 'artifacts/datasets/mixed_damage_diagnostic_20261027/summary.json',
        'source_inventory': ROOT / 'artifacts/evaluations/segformer_original_pixel_crops_20261024/sources.json',
        'source_roles': ROOT / 'artifacts/evaluations/segformer_geometry_matched_rendering_20261025/protocol.json',
        'combined_audit': ROOT / 'data/work/combined_damage_v1/audit.json',
        'latest_findings': ROOT / 'artifacts/evaluations/mixed_damage_fixed_experts_20261027/interpretation.json',
    }
    point, summary, inventory, roles, audit = [read(paths[k]) for k in
        ('point_training', 'mixed_summary', 'source_inventory', 'source_roles', 'combined_audit')]
    training_ids = {r['source_id'] for r in roles['train']}
    assert len(training_ids) == 571
    rows = inventory['rows']
    missing = [r[k + '_path'] for r in rows for k in ('clean', 'original', 'ignore') if not (ROOT / r[k + '_path']).is_file()]
    assert not missing and all(r['resize'] is False for r in rows)
    record = {
        'status': 'completed_read_only_evidence_review_and_plan_revision', 'date': '2026-10-27',
        'user_feedback': '我感觉样本还是不够大，质量也不够好',
        'findings': {
            'point_specialization_sources': len({r['source_id'] for r in point['train']}),
            'point_specialization_damaged_images': len(point['train']),
            'point_training_cycles': point['training']['cycles'],
            'point_control_images_per_cycle': point['training']['control_cases'],
            'point_data_augmentation': point['training']['augmentation'],
            'mixed_background_sources': summary['sources'], 'mixed_training_role_sources': summary['training_sources'],
            'mixed_logical_conditions': summary['logical_conditions'], 'mixed_unique_inputs': summary['unique_rgb_inputs'],
            'native_training_pool_sources_available': len(training_ids), 'native_total_sources': len(rows),
            'native_missing_file_references': len(missing),
            'legacy_paired_sources': audit['paired_sources'], 'legacy_training_sources': 625,
            'legacy_validation_texture_overlap_with_train': audit['train_validation_texture_overlap'],
            'legacy_test_texture_overlap_with_train': audit['train_test_texture_overlap'],
        },
        'interpretation': [
            '点状专项微调只有4来源，不表示初始化模型此前只见过4来源；需区分共同预训练与专项训练覆盖。',
            '已有无新增损伤负样本，不能把新增负样本本身当作尚未试过的充分机制。覆盖面、采样及监督质量仍需改善。',
            '20底图生成400条件不增加独立背景来源；数值标签准确与样本代表性是两项要求。',
            '当前混合集使用单一程序家族，曲线/椭圆点不足以代表不规则缺损、断裂、毛边、弱损伤与不同扫描外观。',
            '现有底图可能有原生损伤，未知区域不能自动升级为可靠正常标注；文件存在不等于质量已通过。',
            '旧总纹理掩码缺少可信类别来源，且纹理跨划分复用；不能直接转换成高质量分类标签或宣称新盲测。',
        ],
        'revised_sequence': [
            '先审计571个既有训练来源的尺寸、重复、模糊、原生损伤不确定性和内容覆盖；保留困难纹理，区分文件无效与任务困难。',
            '根据覆盖缺口选择更多独立来源和原生裁块；目标为经过质检的数百来源，实际数量依审核结果，不以重复增强凑数。',
            '改进可追溯损伤图层：不规则点状、尺寸/密度/对比度分层、破损边缘与局部纹理变化、单类及混合；先检查预览和标签后扩大。不得自动重启用户已停止的弱长线专项。',
            '训练与评估保持照片来源隔离，同时记录纹理/生成方式暴露，设置与新训练分开的外观检查；历史12/54仍按开发/回归角色使用。',
            '数据覆盖与质量检查通过后，再冻结同预算训练对照；在线合成，保存种子和清单，限制图片及分数缓存。',
        ],
        'scope': 'This turn reviews existing metadata and revises the plan only; no expanded dataset built or new quality annotations made.',
        'training_updates': 0, 'model_inference_calls': 0, 'downloads': 0,
        'references': {rel(path): sha(path) for path in paths.values()},
    }
    write(OUT / 'review.json', record)
    iteration_path = ROOT / 'docs/scratch_detector_iteration.json'
    policy_path = ROOT / 'docs/experiment_retrospective_20261025.json'
    before = read(iteration_path)
    policy_before = read(policy_path)
    write(OUT / 'iteration_before.json', before)
    write(OUT / 'policy_before.json', policy_before)
    iteration = copy.deepcopy(before)
    iteration['next_iteration'] = {
        'status': 'data_coverage_and_quality_first_before_training',
        'user_feedback': record['user_feedback'], 'evidence_review': rel(OUT / 'review.json'),
        'reason': '4来源点状专项训练与20底图程序诊断不足以支撑广泛结论；已有负样本，先改善数据代表性与监督质量。',
        'candidate_direction': record['revised_sequence'],
        'supersedes_prior_small_mixed_training_proposal': True,
        'data_audit_started': False, 'expanded_dataset_built': False,
        'training_ready': False, 'training_started': False, 'no_automatic_training': True,
        'main_candidate_preserved': True, 'product_default_changed': False,
        'stopped_weak_longline_direction_remains_stopped': True,
    }
    iteration['latest_data_scope_review'] = rel(OUT / 'review.json')
    policy = copy.deepcopy(policy_before)
    policy['rules'].append({
        'id': 'independent_source_and_generator_coverage_before_scaling',
        'rule': '区别独立照片来源、原生裁块、增强变体及训练重复次数。小样本只支持拟合/机制诊断；数值标签核验不证明外观代表性。增加负样本前先查旧训练是否已有负样本。扩充须改善来源和损伤外观覆盖，记录照片与纹理暴露，不靠重复条件放大样本量。',
        'evidence': rel(OUT / 'review.json'),
    })
    assert read(iteration_path) == before and read(policy_path) == policy_before
    iteration_path.write_text(json.dumps(iteration, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    policy_path.write_text(json.dumps(policy, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    assert [k for k in before if before[k] != iteration[k]] == ['next_iteration']
    assert iteration['last_completed_experiment'] == before['last_completed_experiment']
    write(OUT / 'completion.json', {'status': 'completed', 'historical_experiments_unchanged': True,
        'review_sha256': sha(OUT / 'review.json'), 'updated_documents': {rel(p): sha(p) for p in (iteration_path, policy_path)},
        'training_updates': 0, 'model_inference_calls': 0, 'downloads': 0})
    print(json.dumps({'status': 'completed', 'native_training_sources_available': 571, 'point_specialization_sources': 4,
                      'next_step': 'data_quality_and_coverage_before_training'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
