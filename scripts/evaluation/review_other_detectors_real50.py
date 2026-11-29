"""Verify frozen outputs and create display-only crops/contact sheets."""
from pathlib import Path
from html.parser import HTMLParser
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scripts.evaluation.repair_auto_real50 import read, write, sha, rgb, board
from scripts.evaluation.compare_other_detectors_real50 import OUT, MS, ARMS, LABELS, FOCUS

p = read(OUT / 'protocol.json')
for path, digest in p['dependencies'].items():
    assert sha(ROOT / path) == digest
detections = read(OUT / 'detection_results.json')
repairs = read(OUT / 'repair_results.json')
assert len(detections) == 150 and len(repairs) == 54
for row in detections:
    folder = OUT / row['id'] / row['arm']
    for name, digest in row['hashes'].items():
        assert sha(folder / name) == digest
    with np.load(folder / 'score.npz') as z:
        score = z['score']
    assert score.dtype == np.float32 and np.isfinite(score).all()
    for name, threshold in row['thresholds'].items():
        mask = np.array(Image.open(folder / (name + '_mask.png')))
        assert np.array_equal(mask, (score >= threshold).astype(np.uint8) * 255)
        assert float((mask > 0).mean()) == row['selected_fraction'][name]
    coverage = np.zeros(score.shape, bool)
    for l, t, r, b in row['metadata']['tiles']:
        coverage[t:b, l:r] = True
    assert coverage.all()

items = {r['review_id']: r for r in p['items']}
for item in items.values():
    assert sha(ROOT / 'MarkedImages' / item['export_path']) == item['export_sha256']
for row in repairs:
    folder = OUT / row['id'] / row['arm']
    name = row['operating_point']
    mp = folder / (name + '_mask.png')
    assert sha(mp) == row['mask_sha256']
    mask = np.array(Image.open(mp))
    original = rgb(ROOT / 'MarkedImages' / items[row['id']]['export_path'])
    for f, digest in row['hashes'].items():
        assert sha(folder / f) == digest
    for method in ['telea', 'lama']:
        output = rgb(folder / (name + '_' + method + '.png'))
        assert output.shape == original.shape and np.array_equal(original[mask == 0], output[mask == 0])

details = OUT / 'details'
details.mkdir(exist_ok=True)
hand_audit = read(ROOT / 'artifacts/evaluations/hand_regression_audit_20261102/audit.json')
hand_boxes = {r['roi']: r['box'] for r in hand_audit['rows']}
boxes = {'R02': {**hand_boxes, 'right_crack': [1000, 400, 2048, 950], 'faces': [250, 0, 1900, 700]},
         'R14': {'white_wear': [0, 400, 350, 950]}}
for rid in ['R19', 'R21', 'R33', 'R38', 'R48']:
    a = rgb(ROOT / 'MarkedImages' / items[rid]['export_path'])
    h, w = a.shape[:2]
    if rid == 'R19':
        box = [0, 0, w, h // 2]
    elif rid == 'R21':
        box = [w // 10, h // 5, w // 2, h // 2]
    else:
        box = [w // 5, h // 3, 4 * w // 5, 4 * h // 5]
    boxes[rid] = {'damage_detail': box}
stats = []
for rid, regions in boxes.items():
    a = rgb(ROOT / 'MarkedImages' / items[rid]['export_path'])
    for name in ['selected', 'low']:
        for kind, suffix in [('detect', '_overlay.png'), ('repair', '_lama.png')]:
            images = [a, rgb(MS / rid / ('overlay.png' if kind == 'detect' else 'lama.png'))]
            images += [rgb(OUT / rid / arm / (name + suffix)) for arm in ARMS]
            labels = ['原图', '微软原版 0.4'] + [LABELS[arm] + ' ' + str(p['configurations'][arm]['threshold'] if name == 'selected' else .1) for arm in ARMS]
            for region, (l, t, r, b) in regions.items():
                board([v[t:b, l:r] for v in images], labels, details / f'{rid}_{region}_{name}_{kind}.jpg', width=400)
        if rid == 'R02':
            for region, (l, t, r, b) in hand_boxes.items():
                for arm in ARMS:
                    m = np.array(Image.open(OUT / rid / arm / (name + '_mask.png')))[t:b, l:r]
                    result = rgb(OUT / rid / arm / (name + '_lama.png'))[t:b, l:r]
                    stats.append(dict(arm=arm, operating_point=name, region=region, box=[l, t, r, b],
                                      selected_fraction_of_rectangle=float((m > 0).mean()),
                                      changed_fraction_of_rectangle=float(np.any(result != a[t:b, l:r], axis=2).mean())))
write(details / 'hand_rectangle_stats.json', dict(rows=stats, caveat='Display-only rectangles, not hand segmentation or false-positive ground truth; never used by detector/repair.'))

font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 16)
for start in range(0, 50, 5):
    canvas = Image.new('RGB', (1500, 5 * 330), '#faf9f6')
    draw = ImageDraw.Draw(canvas)
    for j, item in enumerate(p['items'][start:start + 5]):
        rid = item['review_id']
        images = [rgb(ROOT / 'MarkedImages' / item['export_path']), rgb(MS / rid / 'overlay.png')]
        images += [rgb(OUT / rid / arm / 'low_overlay.png') for arm in ARMS]
        for k, (a, label) in enumerate(zip(images, ['原图', '微软0.4', 'U-Net++0.1', 'DeepLab0.1', 'HRNet0.1'])):
            im = ImageOps.contain(Image.fromarray(a), (290, 295))
            canvas.paste(im, (k * 300, j * 330 + 30))
            draw.text((k * 300 + 3, j * 330 + 3), rid + ' ' + label, font=font, fill='#223c35')
    canvas.save(OUT / f'overview_{start + 1:02d}_{start + 5:02d}.jpg', quality=94)

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files = []
    def handle_starttag(self, tag, attrs):
        self.files += [v for k, v in attrs if k in ('href', 'src') and not v.startswith('#')]
parser = Links()
parser.feed((OUT / 'index.html').read_text(encoding='utf-8'))
assert all((OUT / f).is_file() for f in parser.files)
medians = {arm: {name: float(np.median([r['selected_fraction'][name] for r in detections if r['arm'] == arm]))
                 for name in ['selected', 'low']} for arm in ARMS}
write(OUT / 'verification.json', dict(detector_images=150, masks=300, repairs=108,
      sources_and_dependencies_verified=True, threshold_masks_exact=True, tiles_cover_full_native_images=True,
      all108_repairs_outside_mask_unchanged=True, hashes_verified=True, html_file_links_verified=len(parser.files),
      browser_interaction_tested=False, median_selected_fractions=medians,
      caveat='Area fractions are not recall or FPR; different score scales.', manual_masks=False, default_changed=False))
print('Verified150 detections,300 masks,108 repairs,', len(parser.files), 'links. Medians:', medians)
