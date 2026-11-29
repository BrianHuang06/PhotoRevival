"""Verify the retained pipeline against frozen full-image results, offline."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['HF_HUB_OFFLINE'] = '1'
from pathlib import Path
import sys, json, argparse
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import torch, cv2, numpy as np
from PIL import Image
from photo_revival.current_restoration import CurrentRestorationPipeline, mild, CONFIG, HEAD, sha256

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipeline = CurrentRestorationPipeline()
    base = ROOT/'artifacts/evaluations/scratch_examples3_own_A_20261103'
    items = json.loads((base/'selection.json').read_text(encoding='utf-8'))['items']
    records = []
    for item in items:
        image = Image.open(item['export_path']).convert('RGB')
        result = pipeline.run(image, mild_enhancement=False)
        mask = np.array(result['scratch_mask'])
        expected_mask = np.array(Image.open(base/item['review_id']/'mask.png'))
        expected = np.array(Image.open(base/item['review_id']/'own_A.png'))
        actual = np.array(result['final'])
        difference = np.abs(actual.astype(np.int16)-expected.astype(np.int16))
        assert np.array_equal(mask, expected_mask), 'Mask changed'
        assert np.array_equal(actual, expected), f'Repair changed: {difference.max()}'
        assert np.array_equal(actual[mask == 0], np.array(image)[mask == 0])
        assert np.array_equal(np.array(pipeline.detect_preview(image)), mask)
        records.append(dict(id=item['review_id'], mask_equal=True, repair_equal=True, max_difference=int(difference.max())))
        print(records[-1], flush=True)
    from scripts.evaluation.pilot_global_enhancement import mild as reference_mild
    array = np.array(image)
    assert np.array_equal(mild(array), reference_mild(array)[0])
    assert np.array_equal(np.array(pipeline.run(image, blend_factor=0)['final']), array)
    assert not np.array(pipeline.run(image, mode='enhance_only')['scratch_mask']).any()
    destination = ROOT/'artifacts/maintenance/current_scheme_cleanup_20261103'
    destination.mkdir(parents=True, exist_ok=True)
    # Real Flask upload/preview/restore path, isolated from the user's history.
    if args.phase == 'after':
        from photo_revival.api import server
        from unittest.mock import patch
        import io
        api_root = destination/'api_smoke'
        api_root.mkdir(exist_ok=True)
        class ImmediateThread:
            def __init__(self, target, args, daemon):
                self.target, self.args = target, args
            def start(self): self.target(*self.args)
        with patch.multiple(server, UPLOAD_DIR=str(api_root), RESULT_DIR=str(api_root),
                            HISTORY_FILE=str(api_root/'history.json'), task_status={}, pipeline=pipeline):
            client = server.app.test_client()
            stream = io.BytesIO(); image.save(stream, 'PNG'); stream.seek(0)
            response = client.post('/api/upload', data={'file': (stream, 'verification.png')})
            assert response.status_code == 200
            task_id = response.get_json()['id']
            preview = client.post('/api/detect', json={'task_id': task_id})
            assert preview.status_code == 200 and preview.get_json()['threshold'] == .1
            with patch.object(server.threading, 'Thread', ImmediateThread):
                response = client.post('/api/restore', json={'task_id': task_id, 'mildEnhancement': False, 'blendFactor': 1})
            assert response.status_code == 200
            completed = client.get('/api/task/'+task_id).get_json()
            assert completed['status'] == 'completed', completed
            served = client.get(completed['restored_url'])
            assert np.array_equal(np.array(Image.open(io.BytesIO(served.data))), expected)
            preview_bytes = client.get(preview.get_json()['mask_url']).data
            restore_bytes = client.get(completed['mask_url']).data
            assert np.array_equal(np.array(Image.open(io.BytesIO(preview_bytes))), np.array(Image.open(io.BytesIO(restore_bytes))))
            served.close()
    (destination/f'verification_{args.phase}.json').write_text(json.dumps(dict(records=records, enhancement_equal=True,
        zero_blend_identity=True, api_end_to_end=(args.phase == 'after'), offline=True, device=pipeline.device, config_sha256=sha256(CONFIG), head_sha256=sha256(HEAD)), indent=2), encoding='utf-8')

if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    main()
