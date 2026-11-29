"""Frozen three-architecture comparison on the existing real50 cohort.

Two predetermined operating points per detector, automatic masks only.
All50 detection; nine preselected regression photos receive Telea/LaMa.
These are project-trained scratch heads, not authors' official scratch models.
"""
from pathlib import Path
import os
import sys
import gc
import time
import shutil
from html import escape
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
import torch
import cv2
from PIL import Image
from photo_revival import native_zoo_detection as zoo
from scripts.evaluation.repair_auto_real50 import read, write, sha, rgb, compose, board, OUT as OLD, MODEL

OUT = ROOT / 'artifacts/evaluations/other_detectors_real50_20261102'
ZOO = ROOT / 'artifacts/evaluations/detector_zoo_20261023'
MS = ROOT / 'artifacts/evaluations/official_bopbtl_real50_20261102'
ARMS = ['unetpp_r18', 'deeplabv3p_mobile', 'hrnet_w18']
LABELS = dict(unetpp_r18='U-Net++', deeplabv3p_mobile='DeepLabv3+', hrnet_w18='HRNet')
FOCUS = ['R02', 'R08', 'R14', 'R19', 'R21', 'R33', 'R38', 'R48', 'R49']


def overlay(a, mask):
    out = a.copy()
    out[mask > 0] = np.rint(a[mask > 0] * .4 + np.array([255, 35, 20]) * .6).astype(np.uint8)
    return out


def freeze():
    p = read(OLD / 'protocol.json')
    assert len(p['items']) == 50
    assert shutil.disk_usage(ROOT).free > 3_000_000_000
    assert sha(MODEL) == p['lama']['sha256']
    configs = {arm: read(ZOO / (arm + '_research_detector.json')) for arm in ARMS}
    deps = [Path(__file__), Path(zoo.__file__), Path(zoo.models.__file__), Path(zoo.models.lines.__file__),
            ROOT / 'scripts/evaluation/repair_auto_real50.py', MODEL]
    for arm, c in configs.items():
        assert sha(c['checkpoint']) == c['checkpoint_sha256']
        assert sha(c['protocol']) == c['protocol_sha256']
        deps += [ZOO / (arm + '_research_detector.json'), Path(c['checkpoint']), Path(c['protocol'])]
    for item in p['items']:
        assert sha(ROOT / 'MarkedImages' / item['export_path']) == item['export_sha256']
    protocol = dict(items=p['items'], focus=FOCUS, arms=ARMS, configurations=configs,
                    dependencies={str(f.resolve().relative_to(ROOT)): sha(f) for f in deps},
                    source_protocol_sha256=sha(OLD / 'protocol.json'),
                    microsoft_protocol_sha256=sha(MS / 'protocol.json'),
                    operating_points={'selected': 'Previous frozen synthetic-development selection per model; not chosen on these50.',
                                      'low': 'score>=0.1 sensitivity probe for all models; scores are not calibrated across architectures.'},
                    model_provenance='Existing locally adapted architectures and project-trained scratch heads; same historical 571 training sources/20 epoch budget, no new training. Not official pretrained damage models.',
                    geometry='Full native RGB;512 tiles stride384,Hann window floor0.05; no dilation/cleanup/ROI overrides.',
                    repair_geometry=p['repair_geometry'],
                    comparison_limits='Known viewed development photos, no pixelwise real GT. Architecture results also depend on trained weights and calibration; no universal superiority or recall claims.',
                    resources=dict(detector_images=150, threshold_cases=300, repair_photos=9, repair_outputs=108, lama_calls=54),
                    manual_masks=False, training_updates=0, default_changed=False)
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        assert read(OUT / 'protocol.json') == protocol, 'Frozen run dependencies changed'
    else:
        write(OUT / 'protocol.json', protocol)
    return protocol


def detect(p):
    rows = []
    for arm in ARMS:
        detector = zoo.NativeZooScratchDetector(ZOO / (arm + '_research_detector.json'), device='cuda')
        thresholds = {'selected': p['configurations'][arm]['threshold'], 'low': .1}
        for item in p['items']:
            rid = item['review_id']
            folder = OUT / rid / arm
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / 'record.json').exists():
                rec = read(folder / 'record.json')
                for name, digest in rec['hashes'].items():
                    assert sha(folder / name) == digest
                rows.append(rec)
                continue
            start = time.monotonic()
            source = ROOT / 'MarkedImages' / item['export_path']
            assert sha(source) == item['export_sha256']
            native = rgb(source)
            result = detector.detect_with_details(native)
            assert not result.metadata['uses_annotations']
            np.savez_compressed(folder / 'score.npz', score=result.score)
            coverage = {}
            for name, threshold in thresholds.items():
                m = (result.score >= threshold).astype(np.uint8) * 255
                if name == 'selected':
                    assert np.array_equal(m, result.mask)
                Image.fromarray(m).save(folder / (name + '_mask.png'))
                Image.fromarray(overlay(native, m)).save(folder / (name + '_overlay.png'))
                coverage[name] = float((m > 0).mean())
            rec = dict(id=rid, arm=arm, thresholds=thresholds, selected_fraction=coverage,
                       metadata=result.metadata, seconds=time.monotonic() - start,
                       hashes={f.name: sha(f) for f in folder.iterdir() if f.is_file()})
            write(folder / 'record.json', rec)
            rows.append(rec)
            print('DETECT', arm, rid, {k: round(v, 4) for k, v in coverage.items()}, flush=True)
        del detector
        zoo._load.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
    write(OUT / 'detection_results.json', rows)


def repair(p):
    lama = torch.jit.load(MODEL, map_location='cuda').eval()
    old_records = {r['review_id']: r for r in read(OLD / 'results.json')}
    rows = []
    for item in p['items']:
        rid = item['review_id']
        if rid not in FOCUS:
            continue
        native = rgb(ROOT / 'MarkedImages' / item['export_path'])
        wp = OLD / 'images' / rid / 'input_work.png'
        assert sha(wp) == old_records[rid]['hashes']['input_work.png']
        work = rgb(wp)
        h, w = work.shape[:2]
        for arm in ARMS:
            for name in ['selected', 'low']:
                folder = OUT / rid / arm
                record_path = folder / (name + '_repair_record.json')
                if record_path.exists():
                    rec = read(record_path)
                    for f, digest in rec['hashes'].items():
                        assert sha(folder / f) == digest
                    rows.append(rec)
                    continue
                m = np.array(Image.open(folder / (name + '_mask.png')))
                mw = np.array(Image.fromarray(m).resize((w, h), Image.Resampling.NEAREST))
                tw = cv2.inpaint(work, mw, 3, cv2.INPAINT_TELEA)
                x = np.pad(work.astype(np.float32) / 255, ((0, (-h) % 8), (0, (-w) % 8), (0, 0)), mode='reflect')
                mm = np.pad((mw > 0).astype(np.float32), ((0, (-h) % 8), (0, (-w) % 8)))
                with torch.inference_mode():
                    y = lama(torch.from_numpy(x.transpose(2, 0, 1).copy())[None].cuda(), torch.from_numpy(mm)[None, None].cuda())
                assert torch.isfinite(y).all()
                lw = np.clip(np.rint(y[0, :, :h, :w].permute(1, 2, 0).cpu().numpy() * 255), 0, 255).astype(np.uint8)
                files = []
                for method, work_result in [('telea', tw), ('lama', lw)]:
                    result = compose(native, work_result, m)
                    assert np.array_equal(result[m == 0], native[m == 0])
                    file = folder / (name + '_' + method + '.png')
                    Image.fromarray(result).save(file)
                    files.append(file)
                board([native, rgb(folder / (name + '_overlay.png')), *[rgb(f) for f in files]],
                      ['原图', LABELS[arm] + ' ' + str(p['configurations'][arm]['threshold'] if name == 'selected' else .1), 'Telea', 'LaMa'],
                      folder / (name + '_repair.jpg'), width=400)
                files.append(folder / (name + '_repair.jpg'))
                rec = dict(id=rid, arm=arm, operating_point=name, outside_mask_unchanged=True,
                           mask_sha256=sha(folder / (name + '_mask.png')), hashes={f.name: sha(f) for f in files})
                write(record_path, rec)
                rows.append(rec)
                print('REPAIR', rid, arm, name, flush=True)
    write(OUT / 'repair_results.json', rows)


def gallery(p):
    cards = []
    for item in p['items']:
        rid = item['review_id']
        folder = OUT / rid
        native = rgb(ROOT / 'MarkedImages' / item['export_path'])
        msrec = read(MS / rid / 'record.json')
        for file in ['overlay.png', 'lama.png']:
            assert sha(MS / rid / file) == msrec['hashes'][file]
        sections = []
        for name in ['selected', 'low']:
            labels = ['原图', '微软原版 0.4'] + [LABELS[arm] + ' ' + str(p['configurations'][arm]['threshold'] if name == 'selected' else .1) for arm in ARMS]
            board([native, rgb(MS / rid / 'overlay.png'), *[rgb(folder / arm / (name + '_overlay.png')) for arm in ARMS]],
                  labels, folder / (name + '_detection.jpg'), width=350)
            sections.append(f'<h3>{"原有选定阈值" if name == "selected" else "低阈值 0.1"}</h3><a href="{rid}/{name}_detection.jpg"><img loading="lazy" src="{rid}/{name}_detection.jpg"></a>')
            if rid in FOCUS:
                board([native, rgb(MS / rid / 'lama.png'), *[rgb(folder / arm / (name + '_lama.png')) for arm in ARMS]],
                      labels, folder / (name + '_lama.jpg'), width=350)
                sections.append(f'<p>相同 LaMa 修复</p><a href="{rid}/{name}_lama.jpg"><img loading="lazy" src="{rid}/{name}_lama.jpg"></a>')
                sections.append('<p>' + ' · '.join(f'<a href="{rid}/{arm}/{name}_repair.jpg">{LABELS[arm]} Telea/LaMa 对比</a>' for arm in ARMS) + '</p>')
        cards.append(f'<article id="{rid}"><h2>{rid}</h2>' + ''.join(sections) + '</article>')
    html = '<!doctype html><meta charset="utf-8"><title>其他检测器 · 真实50张</title><style>body{font:16px/1.65 system-ui;max-width:1750px;margin:25px auto;padding:20px;background:#f4f3ed}article{background:white;padding:15px;margin:25px 0}img{width:100%}a{color:#17664c}</style><h1>U-Net++ / DeepLabv3+ / HRNet · 真实50张自动检测</h1><p>三套是项目既有训练权重，不是作者发布的老照片检测预训练模型。各自原有阈值与0.1均预先固定；不同模型分数不可直接视为相同置信度。50张全部检测，9张既定重点图做两档Telea/LaMa修复。无人工选区、无训练、未改默认。微软官方0.4结果作为独立对照。选中面积不是召回率。</p><nav>'
    html += ' · '.join(f'<a href="#{rid}">{rid}</a>' for rid in FOCUS) + '</nav>'
    (OUT / 'index.html').write_text(html + ''.join(cards), encoding='utf-8')


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p = freeze()
    detect(p)
    repair(p)
    gallery(p)
    print('COMPLETE:150 detections,300 masks,108 repairs. Review/verification pending.', flush=True)


if __name__ == '__main__':
    main()
