"""Reproduce upstream default scratch inference, then fixed Telea/LaMa repair.

No training, manual masks, detector postprocessing, or production changes.
Run from project root. Existing upstream source is imported unchanged.
"""
from pathlib import Path
from types import SimpleNamespace
import os
import sys
import time
import subprocess

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / 'third_party/Bringing-Old-Photos-Back-to-Life'
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(UP / 'Global')]
import numpy as np
import torch
import torch.nn.functional as F
import torchvision as tv
import cv2
from PIL import Image
import detection as upstream
from detection_models.networks import UNet
from scripts.evaluation.repair_auto_real50 import read, write, sha, rgb, compose, board, OUT as OLD, MODEL

OUT = ROOT / 'artifacts/evaluations/official_bopbtl_real50_20261102'
PREVIOUS = ROOT / 'artifacts/evaluations/auto_real50_threshold01_20261102'
RETAINED = ROOT / 'artifacts/evaluations/normal_texture_pilot_20261102'
WEIGHTS = UP / 'Global/checkpoints/detection/FT_Epoch_latest.pt'


def overlay(a, m):
    b = a.copy()
    b[m > 0] = np.rint(a[m > 0] * .4 + np.array([255, 35, 20]) * .6).astype(np.uint8)
    return b


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p = read(OLD / 'protocol.json')
    old_records = {r['review_id']: r for r in read(OLD / 'results.json')}
    prior_records = {r['id']: r for r in read(PREVIOUS / 'results.json') if r['threshold'] == .1}
    assert sha(MODEL) == p['lama']['sha256']
    assert len(p['items']) == 50
    dependencies = [Path(__file__), WEIGHTS, MODEL, UP / 'Global/detection.py',
                    UP / 'Global/detection_models/networks.py', UP / 'Global/detection_models/antialiasing.py']
    dependencies += sorted((UP / 'Global/detection_models/sync_batchnorm').glob('*.py'))
    protocol = dict(
        source_protocol_sha256=sha(OLD / 'protocol.json'), items=p['items'],
        upstream_commit=subprocess.check_output(['git', '-C', str(UP), 'rev-parse', 'HEAD'], text=True).strip(),
        dependencies={str(f.relative_to(ROOT)): sha(f) for f in dependencies},
        weights_source='Existing local Microsoft release v1.0 FT_Epoch_latest.pt; no finetune; local SHA recorded, no publisher digest available.',
        release_url='https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/global_checkpoints.zip',
        inference='Unchanged upstream data_transforms(scale_256), grayscale ToTensor Normalize(0.5,0.5), scale_tensor, original sync_bn=True UNet, sigmoid, nearest resize, threshold >=0.4.',
        mask_mapping='Official saved mask to native with PIL NEAREST, no dilation or corrections. Scores stored at official resolution.',
        comparator='Expanded SegFormer automatic 0.1 on all50; retained crack candidate shown on six existing cases. Different model operating points, not threshold calibration.',
        repair_geometry=p['repair_geometry'], training_updates=0, manual_masks=False,
        default_changed=False, evaluation='Known development images, no full real GT; selected area is not recall/FPR; no generalization claim.',
        limits=dict(photos=50, new_lama_calls=50),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        assert read(OUT / 'protocol.json') == protocol, 'Frozen dependencies changed'
    else:
        write(OUT / 'protocol.json', protocol)

    model = UNet(in_channels=1, out_channels=1, depth=4, conv_num=2, wf=6,
                 padding=True, batch_norm=True, up_mode='upsample', with_tanh=False,
                 sync_bn=True, antialiasing=True)
    checkpoint = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state'], strict=True)
    del checkpoint
    model = model.cuda().eval().requires_grad_(False)
    lama = torch.jit.load(MODEL, map_location='cuda').eval()
    rows = []
    cards = []
    for item in p['items']:
        rid = item['review_id']
        folder = OUT / rid
        folder.mkdir(exist_ok=True)
        source = ROOT / 'MarkedImages' / item['export_path']
        assert sha(source) == item['export_sha256']
        native = rgb(source)
        if (folder / 'record.json').exists():
            record = read(folder / 'record.json')
            for name, digest in record['hashes'].items():
                assert sha(folder / name) == digest
        else:
            start = time.monotonic()
            transformed = upstream.data_transforms(Image.fromarray(native), 'scale_256')
            gray = tv.transforms.ToTensor()(transformed.convert('L'))
            x = tv.transforms.Normalize([.5], [.5])(gray)[None]
            with torch.inference_mode():
                score_tensor = torch.sigmoid(model(upstream.scale_tensor(x).cuda())).cpu()
            score_tensor = F.interpolate(score_tensor, x.shape[-2:], mode='nearest')
            assert torch.isfinite(score_tensor).all()
            np.savez_compressed(folder / 'official_score.npz', score=score_tensor[0, 0].numpy())
            tv.utils.save_image((score_tensor >= .4).float(), folder / 'official_mask.png', nrow=1, padding=0, normalize=True)
            transformed.save(folder / 'official_input.png')
            raw = np.array(Image.open(folder / 'official_mask.png').convert('L'))
            expected = (score_tensor[0, 0].numpy() >= .4).astype(np.uint8) * 255
            # Upstream normalize=True turns a uniformly positive mask into zero.
            # Preserve official output, but record this edge case explicitly.
            all_positive = bool(np.all(expected == 255))
            assert np.array_equal(raw, np.zeros_like(expected) if all_positive else expected)
            mask = np.array(Image.fromarray(raw).resize((native.shape[1], native.shape[0]), Image.Resampling.NEAREST))
            Image.fromarray(mask).save(folder / 'mask.png')
            Image.fromarray(overlay(native, mask)).save(folder / 'overlay.png')
            old = OLD / 'images' / rid
            assert sha(old / 'input_work.png') == old_records[rid]['hashes']['input_work.png']
            work = rgb(old / 'input_work.png')
            h, w = work.shape[:2]
            mw = np.array(Image.fromarray(mask).resize((w, h), Image.Resampling.NEAREST))
            Image.fromarray(mw).save(folder / 'mask_work.png')
            tw = cv2.inpaint(work, mw, 3, cv2.INPAINT_TELEA)
            x = np.pad(work.astype(np.float32) / 255, ((0, (-h) % 8), (0, (-w) % 8), (0, 0)), mode='reflect')
            mm = np.pad((mw > 0).astype(np.float32), ((0, (-h) % 8), (0, (-w) % 8)))
            with torch.inference_mode():
                y = lama(torch.from_numpy(x.transpose(2, 0, 1).copy())[None].cuda(), torch.from_numpy(mm)[None, None].cuda())
            assert torch.isfinite(y).all()
            lw = np.clip(np.rint(y[0, :, :h, :w].permute(1, 2, 0).cpu().numpy() * 255), 0, 255).astype(np.uint8)
            repaired = [compose(native, z, mask) for z in [tw, lw]]
            for name, result in zip(['telea', 'lama'], repaired):
                assert np.array_equal(result[mask == 0], native[mask == 0])
                Image.fromarray(result).save(folder / (name + '.png'))
            assert sha(old / 'response.npz') == old_records[rid]['hashes']['response.npz']
            with np.load(old / 'response.npz') as z:
                oldmask = (z['score'] >= .1).astype(np.uint8) * 255
            images = [native, overlay(native, oldmask), overlay(native, mask)]
            labels = ['原图', '原有检测器 0.1', '微软官方默认 0.4']
            if (RETAINED / rid / 'hard_mask.png').exists():
                images.insert(2, rgb(RETAINED / rid / 'hard.png'))
                labels.insert(2, '保留的裂痕版本 0.1')
            board(images, labels, folder / 'detection.jpg', width=420)
            board([native, overlay(native, mask), *repaired], ['原图', '微软自动选区', '同一 Telea 修复', '同一 LaMa 修复'], folder / 'repair.jpg', width=420)
            old_lama = PREVIOUS / rid / '0.1/lama.png'
            assert sha(old_lama) == prior_records[rid]['hashes']['lama']
            board([native, rgb(old_lama), repaired[1]], ['原图', '原有检测器 + LaMa', '微软默认检测 + LaMa'], folder / 'lama_comparison.jpg', width=500)
            record = dict(id=rid, source_sha256=sha(source), official_size=list(transformed.size),
                          native_size=[native.shape[1], native.shape[0]], upstream_uniform_positive_save_edge_case=all_positive,
                          coverage=float((mask > 0).mean()), original_detector_coverage=float((oldmask > 0).mean()),
                          outside_mask_unchanged=True, seconds=time.monotonic() - start,
                          hashes={f.name: sha(f) for f in folder.iterdir() if f.is_file()})
            write(folder / 'record.json', record)
        rows.append(record)
        cards.append(f'<article id="{rid}"><h2>{rid}</h2><p>选中面积：原有 {record["original_detector_coverage"]:.2%}；微软 {record["coverage"]:.2%}（不是召回率）</p>'
                     + ''.join(f'<a href="{rid}/{n}.jpg"><img loading="lazy" src="{rid}/{n}.jpg"></a>' for n in ['detection', 'lama_comparison', 'repair'])
                     + f'<p><a href="{rid}/lama.png">微软检测 + LaMa 原尺寸</a> · <a href="{rid}/mask.png">自动掩膜</a></p></article>')
        print(rid, 'complete', f'{record["coverage"]:.3%}', flush=True)

    # Exercise the unmodified official main entry point on R14 and compare PNG bytes/pixels.
    parity = OUT / 'upstream_parity'
    (parity / 'source').mkdir(parents=True, exist_ok=True)
    item = next(r for r in p['items'] if r['review_id'] == 'R14')
    Image.fromarray(rgb(ROOT / 'MarkedImages' / item['export_path'])).save(parity / 'source/R14.png')
    upstream.main(SimpleNamespace(GPU=0, test_path=str(parity / 'source'), output_dir=str(parity / 'output'), input_size='scale_256'))
    assert np.array_equal(rgb(parity / 'output/mask/R14.png'), rgb(OUT / 'R14/official_mask.png'))
    assert np.array_equal(rgb(parity / 'output/input/R14.png'), rgb(OUT / 'R14/official_input.png'))
    write(OUT / 'results.json', rows)
    write(OUT / 'verification.json', dict(photos=len(rows), repair_outputs=2 * len(rows),
          manual_masks=False, outside_mask_unchanged=True, source_hashes_verified=True,
          upstream_main_R14_exact_mask_and_input_match=True, default_changed=False,
          median_selected_fraction=float(np.median([r['coverage'] for r in rows])),
          visual_review='pending; see separate visual_review.json'))
    page = '<!doctype html><meta charset="utf-8"><title>微软官方检测 · 固定50张对照</title><style>body{max-width:1700px;margin:25px auto;padding:20px;font:16px/1.7 system-ui;background:#f5f4ee}article{background:white;padding:18px;margin:25px 0}img{width:100%}a{color:#236351}</style><h1>微软官方划痕检测：同一50张照片</h1><p>官方短边256、阈值0.4；原有检测器为0.1。全部自动选区，修复使用相同 Telea/LaMa。没有手工补画、微调或更换产品默认。选区面积不是准确率；输入图片已多次查看，不是盲测。</p>'
    (OUT / 'index.html').write_text(page + ''.join(cards), encoding='utf-8')
    print('COMPLETE: 50 photos, 100 repairs, upstream parity passed', flush=True)


if __name__ == '__main__':
    main()
