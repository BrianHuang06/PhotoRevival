"""Fixed-budget training with balanced, partially supervised targeted replay."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import sys,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
from PIL import Image
from scripts.training import train_single_multiscale_20261103 as base
from scripts.training import train_expanded_normals_20261103 as expanded
read,write,sha=base.read,base.write,base.sha
OLD=expanded.OUT;OUT=ROOT/'artifacts/evaluations/targeted_pairs_20261103'
DATA=ROOT/'artifacts/datasets/targeted_normal_pairs_20261103'

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():return read(OUT/'protocol.json')
    p=read(OLD/'protocol.json');data=read(DATA/'protocol.json');samples=read(DATA/'manifest.json')['samples']
    held={s['id'] for s in data['sources'] if s['split']=='development'}
    mining=read(OLD/'mining.json');removed=[r for r in mining['records'] if r['kind']=='clean' and r['source_id'] in {f'lrp_img{n}.jpg' for n in held}]
    mining['records']=[r for r in mining['records'] if r not in removed]
    mining['clean_sources']=len({r['source_id'] for r in mining['records'] if r['kind']=='clean'})
    mining['clean_crops']=sum(r['kind']=='clean' for r in mining['records'])
    write(OUT/'mining.json',mining)
    p.update(experiment='targeted_normal_synthetic_pairs',previous_experiment=str(OLD),previous_protocol_sha256=sha(OLD/'protocol.json'),
       runner_sha256=sha(__file__),training_engine_sha256=sha(base.__file__),expanded_engine_sha256=sha(expanded.__file__),
       targeted_manifest_sha256=sha(DATA/'manifest.json'),targeted_protocol_sha256=sha(DATA/'protocol.json'),
       targeted_train_samples=[r for r in samples if r['split']=='train'],targeted_development=[r for r in samples if r['split']=='development'],
       replay_weighting='Normal replay: 15 copies of each targeted normal control plus expanded normals; synthetic replay: 4 copies of each targeted line sample plus 640 general line samples. Array references only, not new independent photos.',
       development_sources_removed_from_general_training=[r['source_id'] for r in removed],
       selection='Final fixed 1800 steps from original hard010; thresholds 0.1 and 0.5 preset; no per-image tuning.',
       limitations=['Targeted normal boxes are assistant-screened, not independent dense gold; outside boxes ignored.',
         'Targeted development sources excluded from this run replay; may have prior historical exposure in pretrained checkpoints.',
         'Previously reviewed 33 labelled and 36 historical cases, not blind.',
         'Compare dataset changes under same budget; general replay source63 removed to respect new development split.',
         'Synthetic line labels are exact for injected changes, not proof of realism or restoration quality.'])
    write(OUT/'protocol.json',p);return p

def patches(p,rng):
    expanded.OUT=OUT
    real,normal,lines=expanded.expanded_patches(p,rng)
    for r in p['targeted_train_samples']:
        assert sha(DATA/r['image'])==r['image_sha256'];assert sha(DATA/r['labels'])==r['labels_sha256']
        x=np.array(Image.open(DATA/r['image']).convert('RGB'));y=np.array(Image.open(DATA/r['labels']))
        assert set(np.unique(y))<={0,1,255}
        (normal if r['kind']=='normal_control' else lines).extend([(x,y)]*(15 if r['kind']=='normal_control' else 4))
    write(OUT/'sampling.json',dict(real_pool=len(real),normal_pool=len(normal),line_pool=len(lines),targeted_control_weight=270/len(normal),targeted_line_weight=576/len(lines)))
    return real,normal,lines

if __name__=='__main__':
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=prepare();assert p['runner_sha256']==sha(__file__);assert p['training_engine_sha256']==sha(base.__file__)
    assert p['targeted_manifest_sha256']==sha(DATA/'manifest.json')
    base.OUT=OUT;base.patches=patches;base.train(p)
