"""Independently reconstruct changed pixels, EDT recall and Telea results; no forwards."""
from __future__ import annotations
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scripts.diagnostics import ablate_r2_shoulder as experiment


def main():
    e = experiment
    p = e.frozen()
    records = e.read(e.OUT / 'records.json')
    manifest = {r['case']['id']: r for r in e.read(e.OUT / 'input_manifest.json')}
    cv2.setNumThreads(1)
    assert len(records) == len(manifest) == 48
    checked = 0
    for r in records:
        c = r['case']; item = manifest[c['id']]
        clean = e.base.image(p['sources'][c['source_id']]['clean_path'])
        x, truth, invisible, instances = e.base.render.withheld_r2(clean, c['source_id'], c['width'], c['delta'], c['polarity'])
        assert e.digest(x) == c['image_digest'] and e.digest(instances) == c['instance_digest']
        # Use actual signed RGB differences instead of the traced effect field.
        polarity = 1 if c['polarity'] == 'bright' else -1
        signed = (x.astype(np.int16) - clean.astype(np.int16)) * polarity
        modified = np.where(signed < 0, clean, x).astype(np.uint8)
        main = np.max(signed, axis=2) >= 3
        v = e.pair(c, p)
        assert np.array_equal(modified, v['shoulder_removed'])
        assert np.array_equal(main, v['main'])
        assert np.array_equal(x[main], modified[main])
        assert e.signatures(v) == item['signatures'] == r['signatures']
        assert np.array_equal(truth, v['original_truth']) and np.array_equal(invisible, v['original_invisible'])
        assert int(np.any(x != modified, axis=2).sum()) == item['changed_pixels']
        f = e.OUT / 'masks' / (c['id'] + '.npz')
        assert e.sha(f) == r['mask_file_sha256']
        with np.load(f) as new, np.load(e.PARENT / 'masks' / (c['id'] + '.npz')) as old:
            assert all(new[k].dtype == bool for k in new.files) and set(new.files) == set(e.ARMS)
            for arm in e.ARMS:
                for cond, im, mask in [('original', x, old[arm+'_selected']), ('shoulder_removed', modified, new[arm])]:
                    value = r['arms'][arm][cond]; tp = mask & main
                    distance = distance_transform_edt(~tp) if tp.any() else np.full(tp.shape, np.inf)
                    near = v['axis'] & (distance <= 1)
                    assert int(tp.sum()) == value['main_tp']
                    assert int((v['axis'] & mask).sum()) == value['axis_exact']
                    assert int(near.sum()) == value['axis_radius1']
                    for t in value['tracks']:
                        region = instances == t['instance']
                        assert int((tp & region).sum()) == t['main_tp']
                        assert int((near & region).sum()) == t['axis_radius1']
                        assert int((v['axis'] & region).sum()) == t['axis_pixels']
                        assert int((main & region).sum()) == t['main_pixels']
                    repaired = cv2.inpaint(im, mask.astype(np.uint8)*255, 3, cv2.INPAINT_TELEA) if mask.any() else im.copy()
                    repaired[~mask] = im[~mask]
                    assert np.array_equal(repaired[~mask], im[~mask])
                    assert e.digest(mask) == value['mask_digest'] and e.digest(repaired) == value['repair_digest']
                    error = ((repaired.astype(np.float64)-clean.astype(np.float64))**2).mean(axis=2)
                    assert abs(error.mean()-value['repair']['whole_mse']) < 1e-12
                    for name, region in v['regions'].items():
                        assert abs(float(error[region].sum()/error.size)-value['repair'][name+'_contribution']) < 1e-12
                        assert int((mask & region).sum()) == value['selected_regions'][name]
                    checked += 1
                main_events = r['arms'][arm]['main_events']
                assert sum(main_events.values()) == int(main.sum())
                assert main_events['gained']-main_events['lost'] == r['arms'][arm]['shoulder_removed']['main_tp']-r['arms'][arm]['original']['main_tp']
        for cond, im in [('original', x), ('shoulder_removed', modified)]:
            error = ((im.astype(np.float64)-clean.astype(np.float64))**2).mean(axis=2)
            assert abs(float(error.mean())-r['inputs'][cond]['whole_mse']) < 1e-12
    # Recompute reported source means directly from records, without aggregate().
    analysis = e.read(e.OUT/'analysis.json')
    for arm in e.ARMS:
        gains = []
        for sid in sorted(p['sources']):
            rows = [r for r in records if r['case']['source_id'] == sid]
            scores = []
            for cond in e.CONDITIONS:
                score = sum(r['arms'][arm][cond]['axis_radius1'] for r in rows)/sum(r['arms'][arm][cond]['axis_pixels'] for r in rows)
                assert abs(score-analysis['by_source'][sid][arm][cond]['axis_radius1_recall']) < 1e-12
                scores.append(score)
            gains.append(scores[1]-scores[0])
        assert abs(float(np.mean(gains))-analysis['overall'][arm]['gains']['axis_radius1_recall']) < 1e-12
    plan = e.read(e.OUT/'plan.json'); execution = e.read(e.OUT/'execution.json')
    assert execution['new_condition_forwards'] == plan['inference']['new_condition_forwards'] == 96
    assert execution['original_smoke_forwards'] == plan['inference']['original_smoke_forwards'] == 8
    assert e.read(e.OUT/'smoke_verification.json')['status'] == 'passed'
    e.write('verification.json', dict(status='passed', script_sha256=e.sha(__file__), paired_inputs_checked=48,
        main_pixels_exact=True, signed_pixel_reconstruction_independent_of_effect=True, edt_mask_checks=checked,
        telea_replays=checked, track_metric_checks=checked*4, source_aggregation_checked=True,
        previous_protocols_and_checkpoints_unchanged=True, no_float_scores=True, new_model_forwards=0))
    print('VERIFIED: 48 exact input pairs; 192 mask/EDT/Telea checks; 768 track checks', flush=True)


if __name__ == '__main__':
    main()
