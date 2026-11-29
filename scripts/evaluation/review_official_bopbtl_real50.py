"""Pixel invariants and viewing-only detail boards; never changes detector masks."""
from pathlib import Path
import sys
from html.parser import HTMLParser
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scripts.evaluation.repair_auto_real50 import read, write, sha, rgb, board

OUT = ROOT / 'artifacts/evaluations/official_bopbtl_real50_20261102'
P = read(OUT / 'protocol.json')
rows = read(OUT / 'results.json')
DETAIL = OUT / 'details'
DETAIL.mkdir(exist_ok=True)

for rel, digest in P['dependencies'].items():
    assert sha(ROOT / rel) == digest
for item, row in zip(P['items'], rows):
    rid = item['review_id']
    assert rid == row['id']
    a = rgb(ROOT / 'MarkedImages' / item['export_path'])
    assert sha(ROOT / 'MarkedImages' / item['export_path']) == item['export_sha256']
    folder = OUT / rid
    for name, digest in row['hashes'].items():
        assert sha(folder / name) == digest
    with np.load(folder / 'official_score.npz') as z:
        small = (z['score'] >= .4).astype(np.uint8) * 255
    assert not row['upstream_uniform_positive_save_edge_case']
    assert np.array_equal(small, np.array(Image.open(folder / 'official_mask.png').convert('L')))
    expected = np.array(Image.fromarray(small).resize((a.shape[1], a.shape[0]), Image.Resampling.NEAREST))
    m = np.array(Image.open(folder / 'mask.png'))
    assert np.array_equal(expected, m)
    for name in ['telea', 'lama']:
        b = rgb(folder / (name + '.png'))
        assert b.shape == a.shape and np.array_equal(a[m == 0], b[m == 0])

item = next(r for r in P['items'] if r['review_id'] == 'R02')
a = rgb(ROOT / 'MarkedImages' / item['export_path'])
retained = ROOT / 'artifacts/evaluations/R02_candidate_repair_20261102/hard_lama.png'
failed = ROOT / 'artifacts/evaluations/R02_normal_constraint_repair_20261102/hard_lama.png'
versions = [a, rgb(retained), rgb(failed), rgb(OUT / 'R02/lama.png')]
labels = ['原图', '此前保留裂痕版本', '上轮正常区域约束版本', '微软官方检测 + LaMa']
audit = read(ROOT / 'artifacts/evaluations/hand_regression_audit_20261102/audit.json')
boxes = {r['roi']: r['box'] for r in audit['rows']}
boxes.update(right_crack=[1000, 400, 2048, 950], faces=[250, 0, 1900, 700])
stats = []
mask = np.array(Image.open(OUT / 'R02/mask.png'))
for name, (l, t, r, b) in boxes.items():
    board([v[t:b, l:r] for v in versions], labels, DETAIL / (name + '.jpg'), width=420)
    if 'hand' in name:
        stats.append(dict(name=name, box=[l, t, r, b], selected_fraction_of_rectangle=float((mask[t:b, l:r] > 0).mean()),
                          changed_fraction_of_rectangle=float(np.any(versions[-1][t:b, l:r] != a[t:b, l:r], axis=2).mean())))
write(DETAIL / 'hand_rectangle_stats.json', dict(rows=stats, caveat='Viewing rectangles only, not hand segmentation GT or FPR. No training or mask input.'))

for rid in ['R14', 'R19', 'R21', 'R08', 'R49']:
    item = next(r for r in P['items'] if r['review_id'] == rid)
    a = rgb(ROOT / 'MarkedImages' / item['export_path'])
    images = [a, rgb(OUT / rid / 'overlay.png'), rgb(OUT / rid / 'lama.png')]
    h, w = a.shape[:2]
    box = (0, 0, w // 2, h) if rid in ['R14', 'R21'] else (0, 0, w, h // 2)
    l, t, r, b = box
    board([v[t:b, l:r] for v in images], ['原图', '微软官方自动选区', 'LaMa修复'], DETAIL / (rid + '.jpg'), width=600)

# Overview contact sheets for all 50, ordered identically to original manifest.
font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 19)
for start in range(0, 50, 5):
    canvas = Image.new('RGB', (1080, 5 * 370), '#faf9f6')
    draw = ImageDraw.Draw(canvas)
    for j, item in enumerate(P['items'][start:start + 5]):
        rid = item['review_id']
        arrays = [rgb(ROOT / 'MarkedImages' / item['export_path']), rgb(OUT / rid / 'overlay.png'), rgb(OUT / rid / 'lama.png')]
        for k, (v, label) in enumerate(zip(arrays, ['原图', '微软选区', 'LaMa'])):
            im = ImageOps.contain(Image.fromarray(v), (350, 330))
            canvas.paste(im, (k * 360, j * 370 + 32))
            draw.text((k * 360, j * 370 + 4), rid + ' ' + label, font=font, fill='#223c35')
    canvas.save(OUT / f'overview_{start + 1:02d}_{start + 5:02d}.jpg', quality=93)

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []
    def handle_starttag(self, tag, attrs):
        self.paths += [v for k, v in attrs if k in ('href', 'src')]
links = Links()
links.feed((OUT / 'index.html').read_text(encoding='utf-8'))
assert all((OUT / x).is_file() for x in links.paths)
verification = read(OUT / 'verification.json')
verification.update(all50_score_mask_mapping_verified=True, all100_output_pixel_invariants_verified=True,
                    dependencies_and_output_hashes_verified=True, html_file_links_verified=len(links.paths),
                    html_browser_interaction_tested=False)
write(OUT / 'verification.json', verification)
print('Verified 50 masks, 100 outputs,', len(links.paths), 'HTML references; details and overview sheets ready.')
