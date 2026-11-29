"""Deterministic train-only material/negative mining at fixed retention budget."""
from pathlib import Path
from collections import Counter
import hashlib,gc,time
import numpy as np
import cv2,torch
from PIL import Image,ImageDraw
from photo_revival.training.supervision_lora_trainer import read,write,sha
from photo_revival.native_zoo_detection import NativeZooScratchDetector,_load

ROOT=Path(__file__).resolve().parents[2]
DATA=Path('D:/PhotoRevivalData/datasets/all_textures1024_detail_20261112/train.json')
PRIOR=ROOT/'artifacts/evaluations/material_detector_retention_20261113'
def arr(p,mode='RGB'):return np.asarray(Image.open(p).convert(mode))
def stable(s):return hashlib.sha256(s.encode()).hexdigest()

def prepare(out,weights,runner):
    assert not (out/'protocol.json').exists()
    out.mkdir(parents=True,exist_ok=True);weights.mkdir(parents=True,exist_ok=True)
    oldp=read(PRIOR/'protocol.json');prior_schedule=read(PRIOR/'schedule.json')
    assert sha(PRIOR/'schedule.json')==oldp['schedule_sha256']
    data=read(DATA);evaluation_sources=set(oldp['calibration_sources']+oldp['assessment_sources'])
    assert not ({r['source'] for r in data}&evaluation_sources)
    miner_cfg=PRIOR/'detector_calibrated.json';threshold=read(miner_cfg)['threshold']
    plan=dict(runner_sha256=sha(runner),preparation_sha256=sha(__file__),data_sha256=sha(DATA),prior_protocol_sha256=sha(PRIOR/'protocol.json'),prior_schedule_sha256=sha(PRIOR/'schedule.json'),miner_config_sha256=sha(miner_cfg),
        scope='Training sources only; fixed2500 updates, same initial checkpoint, LR, seed, replay, loss and kind order as retention control.1000 distinct material jobs and500 clean jobs replace prior slots; no evaluation-driven selection.',
        crop_grid=[0,256,512],material_pools='full light/dark in epoch0; native-detail light/dark in epoch1; choose full-view donor row by stable SHA256(id), before score mining',
        crop_modes=['thin','sparse','missed','dense'],min_positive='max(8,ceil(.02*maximum candidate positive count))',hardness='mean(1-score) on known visible pixels after mode filter; ties by missed count, then coordinates',
        clean_selection='500 unique training-source near-clean references by stable hash, trusted region only; window with highest mean top1024 trusted pixel score',labels='visible>=24 positive; trusted unmodified negative; injected faint/uncertain ignored',replay='Exact prior cached tensors and positions unchanged',no_new_training_until_protocol_frozen=True)
    write(out/'mining_plan.json',plan)
    torch.set_num_threads(4);detector=NativeZooScratchDetector(miner_cfg,'cuda');stats=[];material={};start=time.time()
    donor_names=sorted({r['texture'] for r in data if r['kind']=='degraded'})
    assert len(donor_names)==250
    for di,donor in enumerate(donor_names):
        for epoch in [0,1]:
            for ti,tone in enumerate(['light','dark']):
                pool=[r for r in data if r.get('texture')==donor and r['kind']=='degraded' and r['tone']==tone and r['id'].startswith('detail_')==bool(epoch) and r['visible_pixels']>0]
                r=min(pool,key=lambda q:stable(q['id']))
                for key in ['input','target','trusted_reference','alpha_support','full_coverage_condition']:assert sha(r[key])==r['hashes'][key]
                inp=arr(r['input']);target=arr(r['target']);trust=arr(r['trusted_reference'],'L')>0;support=arr(r['alpha_support'],'L')>0
                vis=(np.abs(inp.astype('int16')-target.astype('int16')).max(2)>=24)&support&trust
                assert np.array_equal(vis,arr(r['full_coverage_condition'],'L')>0)
                score=detector.detect_with_details(inp).score
                thin=vis&(cv2.distanceTransform(vis.astype('uint8'),cv2.DIST_L2,3)<=2.)
                candidates=[]
                for y in [0,256,512]:
                    for x in [0,256,512]:
                        sl=np.s_[y:y+512,x:x+512];v=vis[sl];n=int(v.sum())
                        if n:candidates.append(dict(x=x,y=y,positive=n,thin_fraction=float(thin[sl][v].mean()),hardness=float((1-score[sl][v]).mean()),missed=int((score[sl][v]<threshold).sum())))
                minimum=max(8,int(np.ceil(.02*max(c['positive'] for c in candidates))))
                eligible=[c for c in candidates if c['positive']>=minimum]
                assert eligible,donor
                mode=plan['crop_modes'][(di+epoch*2+ti)%4]
                if mode=='thin':
                    cutoff=float(np.median([c['thin_fraction'] for c in eligible]));eligible=[c for c in eligible if c['thin_fraction']>=cutoff]
                elif mode in ['sparse','dense']:
                    cutoff=float(np.median([c['positive'] for c in eligible]));eligible=[c for c in eligible if (c['positive']<=cutoff if mode=='sparse' else c['positive']>=cutoff)]
                chosen=max(eligible,key=lambda c:(c['hardness'],c['missed'],c['y'],c['x']))
                item=dict(row=r,x=chosen['x'],y=chosen['y'],kind='material',epoch=epoch,mining_mode=mode)
                material[(donor,epoch,ti)]=item;stats.append(dict(id=r['id'],donor=donor,epoch=epoch,tone=tone,mode=mode,chosen=chosen,candidates=candidates))
        if (di+1)%25==0:
            write(out/'preparation_progress.json',dict(stage='material_mining',donors=di+1,total=250,seconds=time.time()-start));print('Mining materials',di+1,'/250',flush=True)
    # Background trust masks are pre-existing reviewed-reference labels, not miner pseudo-labels.
    sources={}
    for r in data:sources.setdefault(r['source'],r)
    clean_sources=sorted(sources,key=stable)[:500];assert len(clean_sources)==500
    clean_jobs=[];negative_stats=[]
    for i,source in enumerate(clean_sources):
        r=sources[source]
        for key in ['target','trusted_reference']:assert sha(r[key])==r['hashes'][key]
        a=arr(r['target']);trust=arr(r['trusted_reference'],'L')>0;score=detector.detect_with_details(a).score;candidates=[]
        for y in [0,256,512]:
            for x in [0,256,512]:
                sl=np.s_[y:y+512,x:x+512];v=score[sl][trust[sl]]
                if len(v)<1024:continue
                top=np.partition(v,len(v)-1024)[-1024:]
                candidates.append(dict(x=x,y=y,trusted=len(v),hardness=float(top.mean()),false_selected=int((v>=threshold).sum())))
        assert candidates,source
        chosen=max(candidates,key=lambda c:(c['hardness'],c['false_selected'],c['y'],c['x']))
        clean_jobs.append(dict(row=r,x=chosen['x'],y=chosen['y'],kind='clean'))
        negative_stats.append(dict(source=source,row_id=r['id'],chosen=chosen,candidates=candidates))
        if (i+1)%50==0:print('Mining clean',i+1,'/500',flush=True)
    schedule=[];visits=Counter();ci=0
    for original in prior_schedule:
        kind=original['kind'];epoch=original['epoch']
        if kind=='replay':
            assert sha(original['cache'])==original['cache_sha256'];item=original
        elif kind=='material':
            donor=original['row']['texture'];ti=visits[(donor,epoch)];visits[(donor,epoch)]+=1;item=material[(donor,epoch,ti)]
        else:item=dict(clean_jobs[ci],epoch=epoch);ci+=1
        schedule.append(item)
    assert ci==500 and len(schedule)==2500 and all(v==2 for v in visits.values())
    assert [r['kind'] for r in schedule]==[r['kind'] for r in prior_schedule]
    assert Counter(r['mining_mode'] for r in schedule if r['kind']=='material')==dict(thin=250,sparse=250,missed=250,dense=250)
    write(out/'material_mining.json',stats);write(out/'negative_mining.json',negative_stats);write(out/'schedule.json',schedule)
    # Reviewable highest-scoring clean examples; labels remain existing trust masks.
    ranked=sorted(range(500),key=lambda i:negative_stats[i]['chosen']['hardness'],reverse=True)[:12]
    board=Image.new('RGB',(4*256,3*282),'white');draw=ImageDraw.Draw(board)
    for j,i in enumerate(ranked):
        item=clean_jobs[i];x=item['x'];y=item['y'];im=Image.open(item['row']['target']).crop((x,y,x+512,y+512)).resize((256,256));xx=j%4*256;yy=j//4*282
        board.paste(im,(xx,yy));draw.text((xx+3,yy+260),f'{i}: '+item['row']['dataset_id'],fill='black')
    board.save(out/'hard_negative_review.jpg',quality=95);write(out/'hard_negative_review_indices.json',ranked)
    protocol={**oldp,'script_sha256':sha(runner),'schedule_sha256':sha(out/'schedule.json'),'preparation_script_sha256':sha(__file__),'mining_plan_sha256':sha(out/'mining_plan.json'),'mining_source_config':str(miner_cfg),'mining_source_config_sha256':sha(miner_cfg),'prior_candidate_config':str(PRIOR/'detector.json'),'prior_candidate_config_sha256':sha(PRIOR/'detector.json'),'prior_candidate_report':'docs/detector_retention_20261113.md','authorization':'User requests improved sampling and mined training hard examples while retaining thin-scratch capability; retrain then compare.','sampling_change':plan['scope'],'acceptance':'Material assessment recall exceeds prior retention; normal FPR <= original*1.10; calibrated six-line recall >= original minus2pp. Report same0.1 controls and prior retention too. No automatic extension or promotion.'}
    write(out/'protocol.json',protocol)
    write(out/'preparation_verification.json',dict(passed=True,material_jobs=1000,material_rows=len({j['row']['id'] for j in schedule if j['kind']=='material'}),donors=250,clean_sources=500,replay_byte_identical=True,kind_order_identical=True,source_disjoint=True,mode_counts=dict(Counter(r['mining_mode'] for r in schedule if r['kind']=='material')),positive_nonempty=True,clean_trust_nonempty=True))
    del detector;_load.cache_clear();gc.collect();torch.cuda.empty_cache()
    print('Prepared fixed2500-update schedule; review negatives then train.',flush=True)
