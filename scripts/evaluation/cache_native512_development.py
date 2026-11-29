"""Cache image-only development responses for a completed, immutable arm.

May run on CPU while the other frozen arm is training on GPU. Does not read
scoring masks/reference targets for damaged inputs or change any settings.
"""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import finetune_native512_detector as exp


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('arm',choices=exp.ARMS)
    arm=parser.parse_args().arm
    p=exp.check();exp.setup();model,_=exp.load(arm)
    rows=exp.input_rows(p,'development');assets={}
    for i,(row,control) in enumerate(rows,1):
        _,path=exp.response(row,control,arm,'development',model)
        assets[exp.relative(path)]=exp.sha(path)
        if i%6==0: print(f'{arm} image-only cache {i}/{len(rows)}',flush=True)
    exp.write(exp.OUT/'development'/f'precache_{arm}.json',dict(
        protocol_sha256=exp.sha(exp.OUT/'protocol.json'),checkpoint_sha256=exp.sha(exp.OUT/arm/'final.pt'),
        helper_sha256=exp.sha(Path(__file__)),assets=assets,scoring_truth_read=False))
