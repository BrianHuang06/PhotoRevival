"""Export a confirmed detector configuration and verify the reusable entry."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import finetune_native512_detector as exp


def main():
    import numpy as np
    import torch
    from photo_revival.finetuned_native_scratch_detection import FineTunedNative512ScratchDetector
    from photo_revival.learned_scratch_detection import CHECKPOINT
    p=exp.check(inputs=True);selection=exp.read(exp.OUT/'selection.json');summary=exp.read(exp.OUT/'summary.json')
    verified=exp.read(exp.OUT/'confirmation/verification.json')
    exp.require(verified['status']=='passed' and verified['summary_sha256']==exp.sha(exp.OUT/'summary.json'),'Confirmation not verified')
    exp.require(summary['gate']['eligible'],'Do not export a candidate that failed the confirmation gate')
    runtime=exp.read(exp.OUT/'paired_structure/runtime.json')
    implementation=ROOT/'src/photo_revival/finetuned_native_scratch_detection.py'
    bindings=[implementation,exp.OUT/'protocol.json',exp.OUT/'selection.json',exp.OUT/'summary.json',
        exp.OUT/'confirmation/verification.json',exp.OUT/'paired_structure/runtime.json',Path(__file__)]
    config=dict(status='confirmed_research_candidate',native_size=512,arm='paired_structure',
        threshold=selection['arms']['paired_structure']['threshold'],
        checkpoint_path=exp.relative(exp.OUT/'paired_structure/final.pt'),checkpoint_sha256=runtime['checkpoint_sha256'],
        base_sha256=exp.sha(CHECKPOINT),protocol_sha256=exp.sha(exp.OUT/'protocol.json'),
        trainable_names=runtime['trainable_names'],confirmation_gate_passed=True,production_default_changed=False,
        bindings={exp.relative(path):exp.sha(path) for path in bindings},
        limitations=p['limitations']+['Only native512 input is supported; arbitrary-size inference has not been validated.'])
    config_path=exp.OUT/'selected_detector.json';exp.write(config_path,config)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    detector=FineTunedNative512ScratchDetector(config_path)
    sources=set(p['visual_sources']);rows=[r for r in p['confirmation'] if r['source_id'] in sources]
    exp.require(len(rows)==18,'Expected fixed six-source replay')
    predictions={r['id']:r for r in exp.read(exp.OUT/'confirmation/prediction_records.json') if r['method']=='paired_structure' and not r['control']}
    checked=[]
    for i,row in enumerate(rows,1):
        result=detector.detect_with_details(exp.native(ROOT/row['degraded_path'],rgb=True))
        previous=predictions[row['id']]
        exp.require(np.array_equal(result.score,np.load(ROOT/previous['response_path'],allow_pickle=False)),'Reusable response differs')
        exp.require(np.array_equal(result.mask,exp.native(ROOT/previous['mask_path'])),'Reusable binary mask differs')
        checked.append(row['id'])
        if i%3==0: print(json.dumps(dict(replayed=i,total=len(rows))),flush=True)
    rejected=False
    try:
        detector.detect(np.zeros((256,256,3),np.uint8))
    except ValueError:
        rejected=True
    exp.require(rejected,'Unsupported geometry must be rejected')
    exp.write(exp.OUT/'implementation_parity.json',dict(status='passed',checked_pairs=checked,
        score_maps_bitwise_equal=True,masks_bitwise_equal=True,unsupported_size_rejected=True,
        configuration_sha256=exp.sha(config_path),implementation_sha256=exp.sha(implementation),
        selection_sha256=exp.sha(exp.OUT/'selection.json'),production_default_changed=False))
    print(json.dumps(dict(status='passed',checked_pairs=len(checked),threshold=config['threshold'])),flush=True)


if __name__=='__main__':main()
