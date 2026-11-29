"""Parity of the reusable native512 entry against frozen experiment outputs."""
from pathlib import Path
import sys
import json
import hashlib

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
OUT=ROOT/'artifacts/evaluations/scratch_detector_development_20261019'


def main():
    import numpy as np
    import torch
    from PIL import Image
    from photo_revival.native_scratch_detection import Native512ScratchDetector
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    p=read(OUT/'protocol.json');selected=read(OUT/'selection.json');v=read(OUT/'confirmation/verification.json')
    assert v['status']=='passed' and v['selection_sha256']==digest(OUT/'selection.json')
    assert selected['selected_config']['preset']=='base512' and selected['selected_config']['threshold']==.6
    predictions={r['id']:r for r in read(OUT/'confirmation/prediction_records.json')}
    detector=Native512ScratchDetector();checked=[]
    for row in p['confirmation']:
        if row['source_id'] not in p['visual_sources']:continue
        with Image.open(ROOT/row['degraded_path']) as im:rgb=np.array(im.convert('RGB'))
        result=detector.detect_with_details(rgb);old=predictions[row['id']]
        response=np.load(ROOT/old['response_path'],allow_pickle=False)
        with Image.open(ROOT/old['outputs']['selected_mask']) as im:mask=np.array(im.convert('L'))
        assert np.array_equal(result.score,response) and np.array_equal(result.mask,mask)
        assert result.metadata['weights_sha256']==p['detector_base']['sha256']
        assert result.metadata['network_size']==[512,512] and not result.metadata['uses_annotations']
        checked.append(row['id'])
    # Check the declared size boundary, avoiding accidental use on unvalidated geometry.
    try:detector.detect(np.zeros((256,256,3),np.uint8))
    except ValueError:pass
    else:raise AssertionError('Unsupported geometry accepted')
    result=dict(status='passed',checked_pairs=checked,score_maps_bitwise_equal=True,masks_bitwise_equal=True,
        unsupported_size_rejected=True,selected_threshold=.6,selection_sha256=digest(OUT/'selection.json'),
        implementation_sha256=digest(ROOT/'src/photo_revival/native_scratch_detection.py'),
        verification_script_sha256=digest(Path(__file__)),production_default_changed=False)
    (OUT/'implementation_parity.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
