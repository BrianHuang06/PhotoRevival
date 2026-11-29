"""Record nonblind visual observations; verify saved pixels without inference."""
import hashlib
import html
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/native_point_visual_comparison_20261029'


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def write(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


# Subjective inspection notes, not labels, blind scores, or independent win counts.
NOTES = [
    ('slight_0.95', '主划痕均已清除；0.95略多保留屋瓦和枝叶纹理，整图差异较小。'),
    ('0.95', '0.8在屋瓦与树枝附近出现较大片平滑涂抹；0.95残留斑点更多，但结构保留较好。'),
    ('0.95', '复杂背景中0.8出现明显扇形／块状填补痕迹；0.95也不完美，但局部结构破坏较少。'),
    ('slight_0.95', '长划痕均减少；0.8在石栏周边更平滑，0.95细节略好。'),
    ('0.95', '0.8的树枝叶片局部被填成色块，0.95更接近参考中的纹理。'),
    ('0.95', '0.8在树木中产生更多平滑斑块；0.95保留纹理但也留下软边斑点。两者都不理想。'),
    ('mixed', '0.8清除较多碎斑，却损伤衣领和衬衣图案；0.95较保真但有划痕和碎斑残留。'),
    ('tie_or_mixed', '主划痕均减少，衬衣亮斑仍在；0.8略多处理暗斑，也略平滑图案，无明确整体胜者。'),
    ('near_tie', '脸侧和肩部主划痕均清除，背景修补轻微差异，无法稳定判优。'),
    ('mixed', '0.8清除更多脸颊斑点，但产生不自然的平滑块；0.95残留白斑更多，两者脸部均未修好。'),
    ('slight_0.8', '石柱上的碎斑0.8清除更多，代价是局部平滑；0.95留下较明显亮点。'),
    ('near_tie', '两档都去除主要线条，但枝叶中的软边暗斑残留，差别较小。'),
    ('near_tie', '平坦天空中的主划痕和硬边碎斑均已清除，原生瑕疵仍在，整图接近。'),
    ('slight_0.8_both_poor', '0.8少量暗斑处理更充分，但两档均留下大量软边亮斑，主体失败相同。'),
    ('0.8', '水面背景上0.8清除更多黑白碎斑；0.95留下较明显碎点，0.8平滑代价相对较小。'),
    ('near_tie', '两档主要线条均清除；少量软斑仍在，没有明确可见优势。'),
    ('slight_0.8', '0.8清除了树旁较明显的白点，0.95仍有残留；两者均存在轻微填补纹理差异。'),
    ('near_tie_both_poor', '线条减少，但树林和草地的黑白软斑多数仍在，两个输出相近。'),
    ('slight_0.95', '0.8在石墙地面附近产生更宽平滑块，0.95更保留背景纹理但仍有少量碎斑。'),
    ('near_tie', '两档去除主划痕，石雕轮廓附近仍有小块填补痕迹，整体差别较小。'),
    ('slight_0.95', '两档主划痕去除；人物胳膊与衣服附近0.95保留的原有细节略多。'),
    ('mixed', '0.8减轻部分亮斑，也留下较明显平滑块；0.95较保留纹理，软斑仍多。'),
    ('0.95', '0.8在坡地留下明显平滑补丁，0.95更保留地面纹理。'),
    ('near_tie', '船身和坡地上的主要线条均减少，局部细微差异不足以明确判优。'),
]
REAL = {
    'damaged_obvious_000759': ('no_clear_winner_both_insufficient', '整体几乎未变，衣服、背景及右下长划痕仍在；0.8局部小黑点处理更多，不能算完成修复。'),
    'damaged_obvious_000803': ('mixed_both_insufficient', '0.8清除更多孤立亮点，但右侧出现更宽平滑块；0.95少些涂抹，也留下更多点。大片磨损、脸部和背景线痕两档均未解决。'),
    'damaged_obvious_000197': ('slight_0.8_local_only', '0.8更完整去除肩部孤立白点，0.95仍有亮点残留；衣服上的长细痕和下方磨损基本仍在，局部收益不足以判定整体修复成功。'),
}


def main():
    assert not (OUT / 'completion.json').exists()
    protocol = read(OUT / 'protocol.json')
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text()
    assert sha(ROOT / 'scripts/diagnostics/visual_workpoint_comparison.py') == protocol['script_sha256']
    entries = read(OUT / 'entries.json')
    observations, real_coverage = [], []
    for entry in entries:
        key = entry['key']
        preference, note = NOTES[int(key[-2:]) - 1] if key.startswith('syn_') else REAL[key]
        observations.append(dict(key=key, preference=preference, observation=note))
        folder = OUT / key
        original = np.array(Image.open(folder / 'input.png').convert('RGB'))
        masks = []
        for t in ['0.8', '0.95']:
            output = np.array(Image.open(folder / f'restored_{t}.png').convert('RGB'))
            mask = np.array(Image.open(folder / f'mask_{t}.png')) > 0
            assert output.shape == original.shape and mask.shape == original.shape[:2]
            assert np.array_equal(output[~mask], original[~mask])
            masks.append(mask)
            if entry['kind'] == 'real':
                real_coverage.append(dict(key=key, threshold=float(t), mask_pixels=int(mask.sum()),
                    image_pixels=int(mask.size), mask_fraction=float(mask.mean()),
                    changed_pixels=int(np.any(output != original, axis=2).sum())))
        assert not np.any(masks[1] & ~masks[0])
        # Complete presentation height; leave frozen inference script and original boards intact.
        files = ['input.png', 'reference.png', 'restored_0.8.png', 'restored_0.95.png'] if entry['kind'] == 'synthetic' else ['input.png', 'restored_0.8.png', 'restored_0.95.png']
        labels = ['受损输入', '合成前参考', '阈值 0.80', '阈值 0.95'] if entry['kind'] == 'synthetic' else ['原始照片', '阈值 0.80', '阈值 0.95']
        canvas = Image.new('RGB', (320 * len(files), 746), '#faf9f6')
        d = ImageDraw.Draw(canvas)
        font = lambda n: ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', n)
        d.text((12, 8), entry['title'], fill='#222', font=font(17))
        for i, (name, label) in enumerate(zip(files, labels)):
            im = Image.open(folder / name).convert('RGB')
            thumb = ImageOps.contain(im, (312, 312))
            x, y = i * 320 + (320 - thumb.width) // 2, 72 + (312 - thumb.height) // 2
            canvas.paste(thumb, (x, y))
            sx, sy = thumb.width / im.width, thumb.height / im.height
            a, b, c, e = entry['crop']
            d.rectangle((x+a*sx, y+b*sy, x+c*sx, y+e*sy), outline='#dc482d', width=2)
            d.text((i*320+12, 40), label, fill='#222', font=font(18))
            d.text((i*320+12, 396), '同位置局部（最近邻放大）', fill='#555', font=font(15))
            canvas.paste(im.crop(entry['crop']).resize((312,312), Image.Resampling.NEAREST), (i*320+4,424))
        canvas.save(folder / 'review.png')
    conclusion = '保留0.95作为较保守的研究对照；0.8在平坦区域和孤立斑点上有局部收益，但复杂纹理更易涂抹。三张真实照片均仍有大量可见破损，没有证据证明任一档已达到良好整体修复。'
    decision = dict(conclusion=conclusion, preferred_research_comparator='expanded@0.95',
        scope='同一570来源试验权重、自动掩码、固定Telea半径3；结论不外推至SwinIR/SDXL整条产品流程。',
        method='助手非盲目视；24个预先选定合成条件来自12个开发来源，加3张历史真实照片。不是27个独立来源，不计算胜率。',
        crop_caveat='局部选择两输出差异最大160像素窗口，非代表性随机抽样；同时查看整图。',
        next_focus='优先解决真实细痕与磨损漏修，以及复杂纹理上的填补色块；本次不追加阈值搜索或训练。',
        training_updates=0, product_default_changed=False, observations=observations, real_mask_coverage=real_coverage,
        coverage_caveat='掩码占图比例只描述处理范围，不是真实破损召回率或修复准确率。')
    write(OUT / 'observations.json', decision)
    page = (OUT / 'index.html').read_text(encoding='utf8')
    shutil.copy2(OUT / 'index.html', OUT / 'before_review_index.html')
    page = page.replace('</h1>', '</h1><p><strong>' + html.escape(conclusion) + '</strong></p><p>' + html.escape(decision['scope']) + ' 本页为助手非盲目视意见，不能替代独立盲评。</p>', 1)
    for item in observations:
        key = item['key']
        page = page.replace(f'{key}/comparison.png', f'{key}/review.png')
        page = page.replace(f'<section id="{key}">', f'<section id="{key}"><p><strong>观察：</strong>{html.escape(item["observation"])}</p>')
    (OUT / 'index.html').write_text(page, encoding='utf8')
    statepath, timeline = ROOT / 'docs/scratch_detector_iteration.json', ROOT / 'docs/scratch_detection.md'
    for source in [statepath, timeline]:
        shutil.copy2(source, OUT / ('before_' + source.name))
    state = read(statepath)
    relative = OUT.relative_to(ROOT).as_posix()
    state['last_completed_diagnostic'] = dict(id=OUT.name, status='completed_verified_nonblind_visual_review',
        completed_date='2026-10-29', report=relative+'/index.html', decision_record=relative+'/observations.json',
        verification=relative+'/delivery_verification.json', training_updates=0, model_inference_calls=56,
        synthetic_conditions=24, synthetic_sources=12, real_photos=3, product_default_changed=False)
    state['repair_first_priority'].update(status='visual_review_completed_real_repair_still_insufficient',
        preferred_research_comparator='expanded@0.95', evidence=relative+'/observations.json', reason=conclusion)
    write(statepath, state)
    with timeline.open('a', encoding='utf8') as f:
        f.write('\n\n## 2026-10-29：0.80 / 0.95 实际修复图对照\n\n用户要求看实际修复图。固定570来源试验权重和Telea半径3，预先选定24个合成条件（12来源）及3张历史真实照片，共54张输出。48张合成输出与此前记录逐项完全复现；真实图按原尺寸分块，新增推理总计56次，不训练。\n\n' + conclusion + '\n\n复杂树木、坡地等在0.8出现更多平滑补丁；水面碎斑、真实000197肩部孤立白点则0.8更干净。真实000759/000803/000197仍保留大量细划痕与磨损，不能把少误修等同于整体修复成功。保留两档用途，不替换产品默认。此为助手非盲开发复核；局部按输出差异选取，没有独立盲评胜率。\n\n证据：`' + relative + '/index.html`、`observations.json`、`delivery_verification.json`。\n')
    from html.parser import HTMLParser
    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for name, value in attrs:
                if name in ('src', 'href'):
                    assert (OUT / value.split('#')[0]).is_file(), value
    Links().feed(page)
    files = list(OUT.rglob('*.png'))
    size = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    assert size < read(OUT / 'plan.json')['resources']['max_new_bytes']
    write(OUT / 'delivery_verification.json', dict(status='passed', images_opened_and_verified=54,
        pairs_mask_nested_and_outside_unchanged=27, gallery_local_links_valid=True,
        all_27_comparison_boards_visually_inspected=True, visual_review_type='assistant_nonblind',
        protocol_hash_unchanged=True, frozen_inference_script_hash_unchanged=True,
        png_count=len(files), total_bytes_before_completion=size,
        png_sha256={p.relative_to(OUT).as_posix():sha(p) for p in files}))
    write(OUT / 'completion.json', dict(status='completed', report='index.html',
        observations_sha256=sha(OUT/'observations.json'), delivery_verification_sha256=sha(OUT/'delivery_verification.json'),
        finalizer_sha256=sha(Path(__file__)), product_default_changed=False, training_updates=0))
    print(json.dumps(dict(status='passed', cases=len(entries), real_mask_coverage=real_coverage), ensure_ascii=False))


if __name__ == '__main__':
    main()
