"""Identical frozen selection and full-A evaluation for corrective objective."""
from pathlib import Path
import sys,shutil,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch,cv2
from scripts.evaluation import evaluate_structure_preserve_20261104 as engine
from scripts.training.train_structure_anchor_20261104 import OUT,read,write,sha
from photo_revival.current_restoration import CONFIG,HEAD

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['selection','all'],default='all',nargs='?');args=ap.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=read(OUT/'protocol.json');assert sha(CONFIG)==p['initial_config_sha256'];assert sha(HEAD)==p['A_sha256']
    old=engine.OUT
    for stage in ['selection','confirmation']:
        source=old/stage/'baseline';dest=OUT/stage/'baseline'
        if source.exists() and not dest.exists():shutil.copytree(source,dest)
    engine.OUT=OUT
    write(OUT/'evaluation_protocol.json',dict(runner_sha256=sha(__file__),engine_sha256=sha(engine.__file__),training_protocol_sha256=sha(OUT/'protocol.json'),baseline_cache_source=str(old),manual_masks=False,repair_sha256=sha(HEAD),default_changed=False))
    s=engine.select(p)
    if args.stage=='all':engine.confirmation(p,s);engine.paired_repairs(s);engine.historical(s);engine.report(s)
