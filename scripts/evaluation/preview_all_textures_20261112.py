"""Build review panels from saved outputs, without changing training or metrics."""
from pathlib import Path
import json
from PIL import Image, ImageOps, ImageDraw
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/all_textures1024_20261112'


def main():
    rows = json.loads((OUT / 'evaluation_cases.json').read_text(encoding='utf-8'))
    scores = json.loads((OUT / 'material_scorecard.json').read_text(encoding='utf-8')) if (OUT / 'material_scorecard.json').exists() else []
    chosen = {s['id'] for s in sorted(scores, key=lambda s: s['change_vs_current_pct'])[:5]}
    chosen.update(s['id'] for s in sorted(scores, key=lambda s: s['change_vs_current_pct'])[-5:])
    chosen.update(s['id'] for s in sorted(scores, key=lambda s: s['change_vs_input_pct'])[-5:])
    chosen.update(s['id'] for s in scores if Path(s['texture']).stem in {'163', '173', '203'})
    chosen.update(r['id'] for r in rows if r['group'] == 'real')
    chosen.update(r['id'] for r in rows if r['group'] == 'regression' and
                  any(source in r['id'] for source in ['000022', '000365', '000668', '000848', '000158'])
                  and r.get('kind') != 'identity')
    dest = OUT / 'review_panels'
    dest.mkdir(exist_ok=True)
    manifest = []
    for r in rows:
        if r['id'] not in chosen:
            continue
        if not (OUT/'evaluation'/r['id']/'new.png').exists():
            continue
        paths = [('Input', r['input']), ('Current', OUT/'evaluation'/r['id']/'current.png'),
                 ('New', OUT/'evaluation'/r['id']/'new.png')]
        if r['group'] != 'real':
            paths.insert(0, ('Reference', r['target']))
        paths = [(label, path) for label, path in paths if Path(path).exists()]
        images = [(label, Image.open(path).convert('RGB')) for label, path in paths]
        panel = Image.new('RGB', (512 * len(images), 548), 'white')
        draw = ImageDraw.Draw(panel)
        for i, (label, im) in enumerate(images):
            thumb = ImageOps.contain(im, (508, 512))
            panel.paste(thumb, (512*i+(512-thumb.width)//2, (512-thumb.height)//2))
            draw.text((512*i+8, 522), label, fill='black')
        panel.save(dest/(r['id']+'.jpg'), quality=97)
        # Show the 256px window with most actual selected pixels, at native scale.
        selected = np.asarray(Image.open(r['mask']).convert('L')) > 0
        h, w = selected.shape
        size = min(256, h, w)
        xs = sorted(set(range(0, w-size+1, max(1, size//2))) | {w-size})
        ys = sorted(set(range(0, h-size+1, max(1, size//2))) | {h-size})
        _, x, y = max((int(selected[y:y+size, x:x+size].sum()), x, y) for y in ys for x in xs)
        crop = Image.new('RGB', (size * (len(images)+1), size+36), 'white')
        draw = ImageDraw.Draw(crop)
        for i, (label, im) in enumerate(images):
            crop.paste(im.crop((x, y, x+size, y+size)), (size*i, 0))
            draw.text((size*i+4, size+8), label, fill='black')
        crop.paste(Image.fromarray(selected[y:y+size, x:x+size].astype('uint8')*255).convert('RGB'), (size*len(images), 0))
        draw.text((size*len(images)+4, size+8), 'Actual mask', fill='black')
        crop.save(dest/(r['id']+'_detail.png'))
        manifest.append(dict(id=r['id'], group=r['group'], box=[x,y,x+size,y+size],
                             detail_selection='highest selected-pixel count on half-window grid, independent of output'))
    (dest/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'panels':len(manifest), 'directory':str(dest)}))


if __name__ == '__main__':
    main()
