"""Exploratory score recalibration; original acceptance gates stay unchanged."""
from pathlib import Path
import sys,shutil
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch,cv2
from scripts.evaluation import evaluate_structure_preserve_20261104 as e
from scripts.training.train_structure_anchor_20261104 import OUT as SOURCE
from photo_revival.current_restoration import CONFIG,HEAD
OUT=ROOT/'artifacts/evaluations/structure_calibrated_20261104'

def main():
    OUT.mkdir(exist_ok=True)
    calibration=e.read(SOURCE/'calibration/results.json')
    safe=[r for r in calibration['results']['step0400'] if all(v for k,v in r['gates'].items() if k not in ['normal_fpr','real_fpr'])]
    assert safe
    chosen=min(safe,key=lambda r:r['patch']['normal_fpr']);threshold=chosen['threshold']
    name='step0400_calibrated';folder=OUT/name;folder.mkdir(exist_ok=True)
    cfg=e.read(SOURCE/'step0400/detector.json');cfg['threshold']=threshold;cfg['real_validation']='exploratory_recalibration_pending'
    e.write(folder/'detector.json',cfg)
    p=e.read(SOURCE/'protocol.json');assert e.sha(CONFIG)==p['initial_config_sha256'];assert e.sha(HEAD)==p['A_sha256']
    e.write(OUT/'protocol.json',dict(training_protocol=str(SOURCE/'protocol.json'),training_protocol_sha256=e.sha(SOURCE/'protocol.json'),threshold=threshold,
        rule='Lowest partial normal FPR among recall-safe grid points on selection set; no relaxation of original promotion gates.',
        chosen=chosen,limitations='Adaptive diagnostic; 20% protection gate failed. Do not promote based on this selection.',runner_sha256=e.sha(__file__)))
    shutil.copyfile(SOURCE/'data_manifest.json',OUT/'data_manifest.json')
    shutil.copytree(SOURCE/'confirmation/baseline',OUT/'confirmation/baseline',dirs_exist_ok=True)
    s=dict(selected=name,status='exploratory_recalibration_protection_gate_failed',eligible=[],default_changed=False)
    e.write(OUT/'selection.json',s)
    e.OUT=OUT
    e.confirmation(p,s);e.paired_repairs(s);e.historical(s)
    # Generic report labels assume .1. A dedicated final report gives correct thresholds.
    print('CALIBRATED_COMPLETE',threshold,flush=True)

if __name__=='__main__':
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    main()
