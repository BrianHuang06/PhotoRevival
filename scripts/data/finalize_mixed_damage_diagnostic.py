"""Verify delivered previews, register the dataset, and close preparation only."""
from pathlib import Path
from html.parser import HTMLParser
import ast
import copy
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.data import build_mixed_damage_diagnostic as data

OUT = data.OUT
read, write, sha, rel = data.read, data.write, data.sha, data.rel


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(v for k, v in attrs if k in ('src', 'href') and v)


def main():
    import numpy as np
    from PIL import Image

    assert not (OUT / 'completion.json').exists()
    protocol = data.frozen()
    verification = read(OUT / 'verification.json')
    assert verification['status'] == 'passed'
    for name, expected in verification['hashes'].items():
        assert sha(OUT / name) == expected, name
    previews = read(OUT / 'previews.json')
    records = {r['id']: r for r in read(OUT / 'manifest.json')}
    assert len(previews) == 8
    panels_checked = 0
    for preview in previews:
        assert sha(ROOT / preview['path']) == preview['sha256']
        with Image.open(ROOT / preview['path']) as im:
            assert im.size == (2612, 1168)
            board = np.asarray(im.convert('RGB'))
        for col, condition in enumerate(data.KINDS):
            record = records[preview['group_id'] + '__' + condition]
            image, _, masks = data.load_case(record)
            left = 10 + col * 520
            assert np.array_equal(board[78:590, left:left + 512], image)
            overlay = image.astype(float).copy()
            for key, color in [('ignore_any', [255, 170, 0]),
                               ('line_visible', [20, 220, 110]),
                               ('spot_visible', [255, 45, 55]),
                               ('visible_overlap', [220, 55, 240]),
                               ('ambiguous_visible', [255, 220, 0])]:
                region = masks[key]
                overlay[region] = .35 * overlay[region] + .65 * np.array(color)
            assert np.array_equal(board[636:1148, left:left + 512], overlay.clip(0, 255).astype('uint8'))
            panels_checked += 2
    parser = Links()
    parser.feed((OUT / 'index.html').read_text(encoding='utf-8'))
    for link in parser.links:
        assert (OUT / link).is_file(), link
    script_hashes = {}
    for name in ['build', 'verify', 'report', 'finalize']:
        path = ROOT / 'scripts/data' / (name + '_mixed_damage_diagnostic.py')
        source = path.read_text(encoding='utf-8')
        ast.parse(source, filename=str(path))
        assert all(line == line.rstrip() for line in source.splitlines())
        script_hashes[rel(path)] = sha(path)

    iteration_path = ROOT / 'docs/scratch_detector_iteration.json'
    policy_path = ROOT / 'docs/experiment_retrospective_20261025.json'
    notes_path = ROOT / 'docs/scratch_detection.md'
    old_iteration = read(OUT / 'iteration_before.json')
    old_policy = read(OUT / 'policy_before.json')
    assert read(iteration_path) == old_iteration, 'Concurrent iteration update; merge first'
    assert read(policy_path) == old_policy, 'Concurrent policy update; merge first'
    notes_before = notes_path.read_text(encoding='utf-8')
    with (OUT / 'scratch_detection_before.md').open('x', encoding='utf-8') as handle:
        handle.write(notes_before)

    visual = {
        'status': 'passed', 'reviewed_preview_ids': [p['id'] for p in previews],
        'method': 'Assistant inspected all eight saved boards via view_image; file panels checked at native512 numerically.',
        'observations': [
            '五列输入和对应标签对齐；标题与标签数量可读，未见面板裁切。',
            '分离布局的两种混合顺序一致；相交布局可见线点共存、遮挡及共同贡献标签。',
            '覆盖树木、建筑纹理与暗背景；亮暗注入在不同背景上对比度不同，部分原生斑点仍未标注。',
            '线条与椭圆点呈程序合成外观，只支持受控诊断，不证明真实损伤代表性。'
        ],
        'browser_render_tested': False,
        'new_human_annotations': 0,
        'preview_native_panels_verified': panels_checked,
    }
    write(OUT / 'visual_review.json', visual)
    decision = {
        'id': OUT.name, 'status': 'completed_verified_dataset_only', 'completed_date': '2026-10-27',
        'report': rel(OUT / 'index.html'), 'dataset_card': rel(OUT / 'DATASET_CARD.md'),
        'manifest': rel(OUT / 'manifest.json'), 'manifest_sha256': sha(OUT / 'manifest.json'),
        'verification': rel(OUT / 'verification.json'), 'decision_record': rel(OUT / 'decision.json'),
        'training_sources': 8, 'development_sources': 12, 'paired_groups': 80,
        'logical_conditions': 400, 'unique_rgb_inputs': 240, 'distinct_background_photos': 20,
        'train_conditions': 160, 'development_conditions': 240, 'native_size': [512, 512],
        'new_real_annotations': 0, 'training_updates': 0, 'model_inference_calls': 0,
        'downloads': 0, 'historical54_evaluated': False, 'product_default_changed': False,
        'synthetic_ground_truth_only': True, 'new_blind_test': False,
        'class_labels': 'Nonexclusive counterfactual visible contributions; per-class hidden/ambiguous regions ignored.',
        'loader': 'scripts.data.build_mixed_damage_diagnostic.load_case',
        'automatic_followup': False,
        'decision': '保留可复现混合诊断数据。数据正确性已通过，尚无检测或修复性能结论；本轮到数据准备结束。',
        'future_plan_requirements': [
            '先说明混合评估如何改变决策，再冻结对照、阈值、来源与预算；不由数据准备自动启动训练。',
            '分别报告无新增损伤、线状、点状、混合，以及分离/交叠、稀疏/密集；以来源汇总，重复条件不作独立样本。',
            '输入只给检测器；真值仅作训练或计分，不允许据真值为测试图片选择权重。最终仍由预测掩码进入固定修复。',
            '混合收益需同时查看两类召回、精确率和未注入区误改，不能用综合均值掩盖某一类退步。'
        ],
    }
    write(OUT / 'decision.json', decision)
    iteration = copy.deepcopy(old_iteration)
    assert not any(r['id'] == OUT.name for r in iteration['retained_datasets'])
    iteration['retained_datasets'].append(decision)
    iteration['iteration_history'].append(decision)
    iteration['last_completed_dataset'] = decision
    iteration['last_completed_diagnostic'] = decision
    iteration['next_iteration'] = {
        'status': 'mixed_dataset_verified_no_model_experiment_started',
        'reason': '已补齐同图线点共存与交叠标签，下一次须单独冻结模型评估或训练方案。',
        'dataset': rel(OUT / 'manifest.json'), 'training_ready': False, 'dataset_ready': True,
        'training_started': False, 'no_automatic_training': True, 'no_automatic_analysis': True,
        'main_candidate_preserved': True, 'product_default_changed': False,
        'stopped_weak_longline_direction_remains_stopped': True,
    }
    policy = copy.deepcopy(old_policy)
    policy['rules'].append({
        'id': 'mixed_damage_requires_traceable_layers_and_visible_overlap',
        'rule': '训练行混合或总纹理掩码不等于同图多类监督。同底图固定图层比较无注入、线、点和混合；明确叠加顺序及类别可见贡献，允许交叠，隐藏/抵消/贡献不明处忽略。统计按来源汇总，重复条件不增加独立样本数；底图未注入区仅是正常代理。',
        'evidence': rel(OUT / 'verification.json'),
    })
    policy['last_applied_diagnostic'] = rel(OUT / 'verification.json')
    banner = '> 2026-10-27 混合破损诊断数据已完成并核验：8训练来源＋12旧开发来源，原生512，同底图无新增损伤/仅线/仅点/两种顺序混合，共400条件、240不同输入、20底图。分开保存类别、交叠及忽略标签；约14 MB，无下载、无训练或推理。入口：`artifacts/datasets/mixed_damage_diagnostic_20261027/index.html`。合成标签正确不等于检测有效，旧开发集不是新盲测。\n\n'
    assert notes_before.startswith('# 自动划痕检测\n\n')
    notes_after = notes_before.replace('# 自动划痕检测\n\n', '# 自动划痕检测\n\n' + banner, 1)
    notes_after += '''

## 2026-10-27：同图线状与点状混合诊断数据

本轮仅完成数据准备。旧纹理总掩码不能可靠拆成线/点语义，故从现有原图直接裁取的512底图上记录独立合成图层。按冻结哈希选8训练来源，保留12历史开发来源；来源、内容及底图哈希不交叉，54回归来源未参与。20底图各有稀疏/密集×分离/相交四组；每组保留无新增损伤、仅线、仅点、先线后点、先点后线，共400逻辑条件（训练160、开发240），去重后240输入，不能称为400独立照片。

总可见损伤按最终图与底图最大RGB差≥3定义；分别移除某类图层后的差值也≥3才标该类可见贡献。两类允许重叠，隐藏、抵消和贡献不足的区域进入对应忽略标签；有总变化但两类贡献均不足的区域仅保留总损伤标签。底图可能有既有损伤，normal_proxy不是人工确认正常。图层及uint16位标签压缩保存，加载时重建RGB，未生成全量图片或分数缓存。

20原图裁块、80组图层、400条件及6400标签位平面独立重放通过；另核验遮挡/抵消/弱叠加/同色冗余边界，8预览的80个图像和标签面板一致。程序合成仅用于诊断，不覆盖污渍、撕裂、大面积缺失等类别。未训练、未运行模型或修复、未更改默认。后续须先冻结必要的对照与预算，按来源报告混合收益、原线状保留及未注入区误改，不能依据测试真值选择权重。

报告和数据卡：`artifacts/datasets/mixed_damage_diagnostic_20261027/index.html`、`DATASET_CARD.md`；读取入口：`scripts.data.build_mixed_damage_diagnostic.load_case`。状态以`verification.json`及`completion.json`为准，保留生成时的summary状态不追溯覆盖。
'''
    for path, value in [(iteration_path, iteration), (policy_path, policy)]:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    notes_path.write_text(notes_after, encoding='utf-8')
    assert iteration['current_iteration_candidate'] == old_iteration['current_iteration_candidate']
    assert iteration['last_completed_experiment'] == old_iteration['last_completed_experiment']
    assert policy['latest_user_direction_decision'] == old_policy['latest_user_direction_decision']
    data.frozen()
    write(OUT / 'delivery_verification.json', {
        'status': 'passed', 'native_preview_panels': panels_checked, 'local_report_links': len(parser.links),
        'script_ast_and_whitespace_checked': script_hashes,
        'documents_after_sha256': {rel(p): sha(p) for p in [iteration_path, policy_path, notes_path]},
        'historical_model_candidate_and_completed_experiment_preserved': True,
        'stopped_direction_decision_preserved': True, 'browser_render_tested': False,
    })
    total = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free
    assert total < protocol['resources']['max_new_bytes']
    assert free > protocol['resources']['minimum_free_bytes']
    write(OUT / 'completion.json', {
        'status': 'completed_verified_dataset_only', 'training_updates': 0, 'model_inference_calls': 0,
        'downloads': 0, 'product_default_changed': False, 'bytes_before_completion': total,
        'disk_free_bytes': free,
        'artifact_hashes': {rel(p): sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()},
        'script_hashes': script_hashes,
    })
    print(json.dumps({'status': 'completed_verified_dataset_only', 'bytes': sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),
                      'preview_panels_verified': panels_checked, 'free_GB': free / 1e9}, ensure_ascii=False))


if __name__ == '__main__':
    main()
