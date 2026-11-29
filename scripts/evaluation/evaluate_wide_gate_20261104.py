"""Reuse unchanged first-phase evaluation logic; distinct frozen follow-up artifacts."""
from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch,cv2
from photo_revival.wide_gate_research import OUT,load,read,write,sha
import scripts.evaluation.evaluate_wide_repair_20261104 as E
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['development','real']);args=ap.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=read(OUT/'protocol.json');frozen=dict(script_sha256=sha(__file__),shared_runner_sha256=sha(E.__file__),protocol_sha256=sha(OUT/'protocol.json'),model_sha256=sha(ROOT/'src/photo_revival/wide_gate_research.py'),checkpoints={'gate':sha(OUT/'gate/endpoint.pt')})
    if (OUT/'evaluation_protocol.json').exists():assert read(OUT/'evaluation_protocol.json')==frozen
    else:write(OUT/'evaluation_protocol.json',frozen)
    E.OUT=OUT;E.load=load
    E.development(p) if args.stage=='development' else E.real(p)
