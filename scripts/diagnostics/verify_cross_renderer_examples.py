"""Independent replay of the four retained full-score examples."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/segformer_cross_renderer_development_20261025'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def run():
    assert not (OUT / 'example_replay_verification.json').exists()
    p = read(OUT / 'protocol.json')
    rows = {r['id']: r for r in read(OUT / 'records.json')}
    cases = {r['id']: r for r in read(OUT / 'input_manifest.json')}
    checks = []; errors = []
    cv2.setNumThreads(1)
    for ident in p['examples']:
        row = rows[ident]; case = cases[ident]
        with np.load(OUT / 'examples' / (ident + '.npz'), allow_pickle=False) as z:
            x, clean, truth, invisible = (z[k] for k in ('image', 'clean', 'truth', 'invisible'))
            assert digest(x) == case['image_digest'] and digest(truth) == case['truth_digest'] and digest(invisible) == case['invisible_digest']
            with Image.open(p['sources'][row['source_id']]['ignore_path']) as im: native = np.array(im.convert('L')) > 0
            ignore = invisible | (native & ~truth)
            support = truth | invisible
            outside = ~support & ~native
            assert np.array_equal(x[outside], clean[outside])
            masks = {}
            for arm, info in p['checkpoints'].items():
                score = z[arm + '_score']
                assert digest(score) == row['arms'][arm]['score_digest']
                for threshold, key in [(info['threshold'], 'counts'), (.39, 'fixed039_counts')]:
                    pred = score >= threshold
                    counts = {'tp': int(np.count_nonzero(pred & truth)), 'fp': int(np.count_nonzero(pred & ~truth & ~ignore)),
                        'fn': int(np.count_nonzero(~pred & truth)), 'tn': int(np.count_nonzero(~pred & ~truth & ~ignore))}
                    assert counts == row['arms'][arm][key]
                masks[arm] = score >= info['threshold']
            masks['remove_new_outside'] = masks['matched'] & ~(outside & ~masks['control'])
            masks['remove_all_outside'] = masks['matched'] & ~outside
            for arm, mask in masks.items():
                cell = row['arms'][arm] if arm in p['checkpoints'] else row[arm]
                repaired = cv2.inpaint(x, np.uint8(mask) * 255, 3, cv2.INPAINT_TELEA) if mask.any() else x.copy()
                repaired[~mask] = x[~mask]
                diff = repaired.astype(np.float64) - clean.astype(np.float64)
                whole = float(np.sum(diff * diff) / diff.size)
                error = abs(whole - cell['repair']['whole_mse']); errors.append(error)
                assert error < 1e-10 and digest(mask) == cell['mask_digest']
                if arm in p['checkpoints']: assert digest(repaired) == cell['repair_digest']
            with Image.open(OUT / 'examples' / (ident + '.png')) as im:
                assert im.size == (2048, 1088); im.verify()
            checks.append({'id': ident, 'input_hash': True, 'score_hashes': 3, 'threshold_counts': 6, 'telea_repairs': 5, 'image_decodes': True})
    record = {'status': 'passed', 'examples': checks, 'max_whole_mse_abs_error': max(errors),
              'training_updates': 0, 'extra_detector_inference_calls': 0, 'additional_telea_replays': 20,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / 'example_replay_verification.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(record))


if __name__ == '__main__':
    run()
