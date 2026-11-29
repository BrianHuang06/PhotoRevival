"""Freeze selection on paired sources before inspecting historical whole photos."""
from pathlib import Path
import sys,os,argparse,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch,cv2
from PIL import Image
from photo_revival.repair_balance_research import OUT,PREV,read,write,sha,tiled,load
from photo_revival.lama_preserve_research import PreserveLaMa,tiled as lama_tiled,OLD
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from scripts.evaluation.evaluate_lama_preserve_20261104 import metrics,rgb,overlay
from scripts.evaluation.evaluate_artefact_current import board

def aggregate(records,sources,di=1,kind=None):
    sums=collections.defaultdict(collections.Counter)
    for r in records:
        if r['source'] not in sources or r['detector']!=di or (kind and r['kind']!=kind):continue
        for name,v in r['arms'].items():sums[name].update(v)
    return {name:dict(damage_mse=v['damage_squared_error']/max(v['damage_pixels'],1),normal_mae=v['normal_absolute_error']/max(v['normal_pixels'],1),selected_damage_mse=v['selected_damage_squared_error']/max(v['selected_damage_pixels'],1),counts=dict(v)) for name,v in sums.items()}

def development(p):
    path=OUT/'development.json';records=read(path) if path.exists() else [];done={(r['id'],r['detector']) for r in records}
    oldmetrics={(r['id'],r['detector']):r for r in read(PREV/'development_results.json')}
    prev=PreserveLaMa().load_adapted(PREV/'trained/endpoint.pt').eval();heads={name:load(name) for name in p['arms']}
    rows=[r for r in read(OUT/'manifest.json') if r['split']=='development']
    for i,r in enumerate(rows):
        with np.load(r['path']) as z:a,y,v,d=[z[k] for k in ['x','y','valid','damage']];scores=[z['score0'],z['score1']]
        with np.load(r['cache']) as z:teleas=[z['telea0'],z['telea1']]
        for di,(s,telea) in enumerate(zip(scores,teleas)):
            if (r['id'],di) in done:continue
            mask=(s>=.1).astype(np.uint8)*255;preserve=lama_tiled(prev,a,mask,s)
            m=metrics(preserve,y,v,d,mask);old=oldmetrics[(r['id'],di)]['arms']
            assert abs(m['damage_squared_error']-old['adapted']['damage_squared_error'])<max(1.,old['adapted']['damage_squared_error']*1e-5)
            arms=dict(A=old['A'],previous=m,telea=old['telea'])
            for name,head in heads.items():arms[name]=metrics(tiled(head,a,preserve,telea,mask,s),y,v,d,mask)
            records.append(dict(id=r['id'],source=r['source'],kind=r['kind'],detector=di,arms=arms))
        write(path,records)
        if (i+1)%16==0:print('PAIR CHECK',i+1,'/',len(rows),flush=True)
    select=aggregate(records,p['selection_sources']);decisions={}
    for name in p['arms']:
        nlimit=select['previous']['normal_mae']+.35*(select['A']['normal_mae']-select['previous']['normal_mae'])
        dlimit=1.10*select['A']['damage_mse'];kinds={}
        for kind in ['scratch','target_scratch','loss']:
            m=aggregate(records,p['selection_sources'],kind=kind);kinds[kind]=m[name]['damage_mse']<=1.15*m['A']['damage_mse']
        guard=select[name]['normal_mae']<=nlimit
        decisions[name]=dict(normal_limit=nlimit,damage_limit=dlimit,normal_guard=guard,damage_guard=select[name]['damage_mse']<=dlimit,kind_guards=kinds,
            passed=guard and select[name]['damage_mse']<=dlimit and all(kinds.values()),
            score=.6*select[name]['normal_mae']/max(select['A']['normal_mae'],1e-9)+.4*select[name]['damage_mse']/max(select['A']['damage_mse'],1e-9))
    candidates=[a for a,v in decisions.items() if v['passed']] or [a for a,v in decisions.items() if v['normal_guard']] or list(decisions)
    selected=min(candidates,key=lambda a:decisions[a]['score'])
    result=dict(selected=selected,passed_selection=decisions[selected]['passed'],selection=select,selection_decisions=decisions,
        confirmation=aggregate(records,p['confirmation_sources']),all_sources=aggregate(records,p['selection_sources']+p['confirmation_sources']),
        selected_checkpoint_sha256=sha(OUT/selected/'endpoint.pt'),rule=p['selection'],chosen_before_historical_review=True)
    write(OUT/'selection.json',result);print('SELECTED',selected,decisions,flush=True)

def real(p):
    choice=read(OUT/'selection.json');selected=choice['selected'];head=load(selected);basep=read(PREV/'protocol.json');detectors=[NativeZooScratchDetector(d['config'],'cuda') for d in basep['detectors']]
    tasks=[('images',r['id']) for r in basep['comparison']]+[('validation',r['review_id']) for r in basep['validation']]
    priority=['D021','D070','D038','D072','D071','D005'];tasks.sort(key=lambda t:priority.index(t[1]) if t[1] in priority else 6)
    for i,(split,rid) in enumerate(tasks):
        for label,di in ([('recent',1),('retained',0)] if split=='images' else [('recent',1)]):
            old=PREV/split/rid/label;folder=OUT/split/rid/label;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'record.json').exists():continue
            previous=read(old/'record.json');a=rgb(previous['source']);assert sha(previous['source'])==previous['source_sha256']
            preserve=rgb(old/'adapted.png');telea=rgb(old/'telea.png');aa=rgb(old/'A.png');mask=np.array(Image.open(old/'mask.png'))
            assert sha(old/'mask.png')==previous['mask_sha256']
            for name in ['adapted','telea','A']:assert sha(old/(name+'.png'))==previous['outputs'][name]['sha256']
            score=detectors[di].detect_with_details(a).score
            z=tiled(head,a,preserve,telea,mask,score);Image.fromarray(z).save(folder/'balanced.png')
            board([a,preserve,z],['原图','上一轮 · 少涂抹','本轮 · 保真与去损平衡'],folder/'comparison.jpg')
            board([a,aa,preserve,z],['原图','现有 A','上一轮保真模型','本轮平衡模型'],folder/'all.jpg')
            rec=dict(id=rid,source=previous['source'],source_sha256=previous['source_sha256'],previous_record_sha256=sha(old/'record.json'),
                automatic_mask_sha256=sha(old/'mask.png'),selected=selected,output_sha256=sha(folder/'balanced.png'),outside_mask_changes=int(np.any(z!=a,2)[mask==0].sum()))
            assert rec['outside_mask_changes']==0
            if split=='validation':
                row=next(r for r in basep['validation'] if r['review_id']==rid);g=np.array(Image.open(ROOT/row['annotation']));v=(g==0).astype(np.uint8)
                rec['normal_metrics']=metrics(z,a,v,np.zeros_like(v),mask)
            write(folder/'record.json',rec)
        print('WHOLE PHOTO',i+1,'/',len(tasks),rid,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['development','real']);args=ap.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=read(OUT/'protocol.json');frozen=dict(runner_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),model_sha256=sha(ROOT/'src/photo_revival/repair_balance_research.py'),checkpoints={name:sha(OUT/name/'endpoint.pt') for name in p['arms']})
    if (OUT/'evaluation_protocol.json').exists():assert read(OUT/'evaluation_protocol.json')==frozen
    else:write(OUT/'evaluation_protocol.json',frozen)
    development(p) if args.stage=='development' else real(p)
