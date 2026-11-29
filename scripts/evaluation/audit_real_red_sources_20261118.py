"""Supplement source IDs/hashes with perceptual similarity screening; not a proof of independence."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image,ImageDraw
from scipy.fft import dctn
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
OUT=ROOT/'artifacts/evaluations/real_red_fusion_20261118';p=read(OUT/'protocol_v2.json');data=read(p['dataset'])['items']
def ph(path):
    im=Image.open(path).convert('L').resize((32,32),Image.Resampling.LANCZOS);z=dctn(np.asarray(im,dtype=float),norm='ortho')[:8,:8].flatten()[1:];return z>np.median(z)
evals=read(p['eval_parent_protocol'])['cases']+read(p['expansion_protocol'])['cases']
refs={r['id']:r['source_path'] for r in data if r['role']!='train'}
refs.update({c['source']:c.get('target',c['input']) for c in evals if c['source']})
hashes={k:ph(v) for k,v in refs.items()};pairs=[]
for r in data:
    if r['role']!='train' or not r['positive_pixels']:continue
    h=ph(r['source_path']);near=sorted([(int(np.count_nonzero(h!=v)),k) for k,v in hashes.items()])[:3]
    pairs.extend(dict(train=r['id'],other=k,hamming=d,train_path=r['source_path'],other_path=refs[k]) for d,k in near)
suspect=[r for r in pairs if r['hamming']<=12]
out=dict(method='63-bit DCT perceptual hash, training real originals versus nontraining real originals and all evaluation reference photos. <=12 flagged for visual review. Not invariant to arbitrary crops; does not prove no historical exposure.',pairs=pairs,flagged=suspect)
(OUT/'source_similarity_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
if suspect:
    canvas=Image.new('RGB',(512,280*len(suspect)),'white');draw=ImageDraw.Draw(canvas)
    for i,r in enumerate(suspect):
        for j,k in enumerate(('train_path','other_path')):
            im=Image.open(r[k]).convert('RGB');im.thumbnail((256,256));canvas.paste(im,(j*256,i*280))
        draw.text((3,i*280+256),r['train']+' / '+r['other']+' H='+str(r['hamming']),fill='black')
    canvas.save(OUT/'source_similarity_flags.jpg',quality=95)
print(json.dumps(dict(train_sources=15,comparison_sources=len(refs),flagged=len(suspect),nearest=min(r['hamming'] for r in pairs))))
