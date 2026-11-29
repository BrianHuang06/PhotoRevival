"""Review training-only normal structures, then mine frozen-model false responses."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.training import compare_real_segformer_original_loss as previous

read, write, sha, rgb, gray = previous.read, previous.write, previous.sha, previous.rgb, previous.gray
OUT = ROOT / 'artifacts/evaluations/segformer_structure_negatives_20261024'
DATA = ROOT / 'data/work/segformer_structure_negatives_20261024'
# Only explicit training-source structures; no evaluation pixels enter mining.
DEFINITIONS = {
    'R04': {'old_boxes': [[140, 255, 279, 405]], 'polygons': [], 'lines': [],
            'note': '沿用旧正常标签中明确的眼鼻额部和面部区域；严重刻划背景和头发亮痕未知。'},
    'R09': {'old_boxes': [[0, 0, 512, 512]],
            'polygons': [[[192, 157], [231, 179], [246, 193], [226, 186], [194, 173]]],
            'lines': [[[151, 237], [185, 258], [191, 258], [216, 244], [248, 233]]],
            'note': '保留旧已核查五官和纽扣正常点，新增白衣领内侧与可追踪的左翻领缝线窄带；密集颗粒和其余衣料仍未知。'},
    'R11': {'old_boxes': [[0, 0, 512, 390]],
            'polygons': [[[202, 60], [211, 81], [235, 104], [248, 112], [229, 100], [207, 74]],
                         [[303, 109], [324, 91], [333, 87], [336, 102], [313, 113]]],
            'lines': [],
            'note': '旧正常标签限于脸下部、白衬衣、领结和衣领附近，新增两侧窄白领结构；下部明显线痕和链条不监督。'},
    'R21': {'old_boxes': [[0, 0, 512, 512]], 'polygons': [], 'lines': [],
            'note': '头发、五官和白领可明确识别；只沿用已复核正常标签，不把整张背景视为无损。'},
    'R19': {'old_boxes': [], 'polygons': [], 'lines': [],
            'note': '完全复用前轮儿童头发、脸、衣领和纽扣的明确正常监督，不扩大范围。'}
}


def prepare():
    assert not (OUT / 'mined_training_normals.json').exists(), 'Preserve reviewed labels once mining starts'
    p = previous.check()
    original = {r['sample_id']: r for r in read(ROOT / 'data/work/real_scratch_assistant_v1_20261022/dataset.json')['items']}
    old = {r['id']: r for r in read(previous.pilot.OLD)['items']}
    pilot = {r['id']: r for r in p['real_train']}
    forbidden = p['evaluation']['calibration'] + p['evaluation']['confirmation'] + p['real7'] + p['train'] + p['synthetic_confirmation']
    forbidden_sources = {r['source_id'] for r in forbidden}
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 18)
    items = []
    for sid, definition in DEFINITIONS.items():
        row, full = old[sid], original[sid]
        assert row['partition'] == 'train' and row['source_id'] not in forbidden_sources
        assert sha(ROOT / row['image']) == row['image_sha256']
        assert sha(ROOT / row['label']) == row['label_sha256']
        old_image, old_label = rgb(ROOT / row['image']), gray(ROOT / row['label'])
        source = ROOT / full['image_path']
        assert sha(source) == full['export_sha256']
        x, y, w, h = row['roi']
        native = rgb(source)
        assert np.array_equal(native[y:y+h, x:x+w], old_image)
        assert w <= 512 and h <= 512
        # R21 was a 384 crop: extend the native field of view, never resize it.
        left, top = x - (512-w)//2, y - (512-h)//2
        assert left >= 0 and top >= 0 and left+512 <= native.shape[1] and top+512 <= native.shape[0]
        image = native[top:top+512, left:left+512].copy()
        mapped = np.full((512, 512), 255, np.uint8)
        mapped[y-top:y-top+h, x-left:x-left+w] = old_label
        old_label = mapped
        normal = ((old_label == 0) & previous.pilot.box_mask(definition['old_boxes'])) if sid != 'R19' else gray(pilot[sid]['label']) == 0
        extra = Image.new('L', (512, 512)); d = ImageDraw.Draw(extra)
        for polygon in definition['polygons']:
            d.polygon([tuple(v) for v in polygon], fill=1)
        for points in definition['lines']:
            d.line([tuple(v) for v in points], fill=1, width=3)
        extra = np.asarray(extra) > 0
        assert not (extra & (old_label == 1)).any(), sid
        normal |= extra
        assert normal.any() and not (normal & (old_label == 1)).any()
        folder = DATA / sid; folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(folder / 'input.png')
        label = np.full((512, 512), 255, np.uint8); label[normal] = 0
        Image.fromarray(label).save(folder / 'normal_labels.png')
        display = image.copy()
        display[normal] = np.rint(.45 * display[normal] + .55 * np.array([0, 215, 225])).astype(np.uint8)
        board = Image.new('RGB', (1024, 548), (22, 29, 38)); draw = ImageDraw.Draw(board)
        draw.text((5, 5), sid + ' 原始像素', font=font, fill='white')
        draw.text((517, 5), '青色：明确正常；其余忽略', font=font, fill='white')
        board.paste(Image.fromarray(image), (0, 36)); board.paste(Image.fromarray(display), (512, 36))
        board.save(OUT / 'review' / f'{sid}.png')
        items.append({'id': sid, 'source_id': row['source_id'], 'content_group': full['content_group'], 'partition': 'train',
                      'source_path': str(source), 'source_sha256': full['export_sha256'], 'roi': [left, top, 512, 512], 'old_roi': row['roi'],
                      'image': str(folder / 'input.png'), 'image_sha256': sha(folder / 'input.png'),
                      'old_image': str(ROOT / row['image']), 'old_image_sha256': row['image_sha256'],
                      'label': str(folder / 'normal_labels.png'), 'label_sha256': sha(folder / 'normal_labels.png'),
                      'old_label': str(ROOT / row['label']), 'old_label_sha256': row['label_sha256'],
                      'normal_pixels': int(normal.sum()), 'new_normal_pixels': int((extra & (old_label != 0)).sum()), 'definition': definition})
    dataset = {'schema': 'segformer_reviewed_structure_negatives_v1', 'items': items, 'script_sha256': sha(__file__),
               'origin': 'assistant training-source-only re-review; not independent human gold', 'labels': {'0': 'reviewed normal', '255': 'unknown'},
               'old_data_unchanged': True, 'forbidden_source_overlap': False, 'visual_check_required_before_mining': True}
    write(OUT / 'dataset.json', dataset)
    print('Reviewed normal candidates', [(r['id'], r['normal_pixels'], r['new_normal_pixels']) for r in items], flush=True)


def mine():
    import torch
    previous.configure()
    dataset = read(OUT / 'dataset.json')
    assert dataset['script_sha256'] == sha(__file__)
    assert read(OUT / 'review/visual_check.json')['all_five_normal_overlays_reviewed']
    retained = read(ROOT / 'docs/scratch_detector_iteration.json')['current_iteration_candidate']
    checkpoint = ROOT / retained['checkpoint']
    assert sha(checkpoint) == retained['checkpoint_sha256']
    model = previous.base.previous.load_model(checkpoint).requires_grad_(False)
    rows = []
    for row in dataset['items']:
        with torch.inference_mode():
            score = model(previous.models.tensor(rgb(row['image']), 'cuda')).sigmoid()[0, 0].cpu().numpy()
        normal = gray(row['label']) == 0
        hard = normal & (score >= .02)
        folder = DATA / row['id']
        Image.fromarray(hard.astype(np.uint8) * 255).save(folder / 'hard_normal.png')
        np.savez_compressed(folder / 'initial_score.npz', score=score)
        rows.append(row | {'hard_mask': str(folder / 'hard_normal.png'), 'hard_mask_sha256': sha(folder / 'hard_normal.png'),
                           'score': str(folder / 'initial_score.npz'), 'score_sha256': sha(folder / 'initial_score.npz'),
                           'hard_pixels': int(hard.sum()), 'initial_normal_fpr': float(hard.sum() / normal.sum())})
    write(OUT / 'mined_training_normals.json', {'items': rows, 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
                                            'threshold': .02, 'frozen_hard_masks': True, 'evaluation_sources_used': False,
                                            'dataset_sha256': sha(OUT / 'dataset.json')})
    print('Frozen training-only hard pixels', [(r['id'], r['hard_pixels']) for r in rows], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=('prepare', 'mine')); args = ap.parse_args()
    {'prepare': prepare, 'mine': mine}[args.stage]()
