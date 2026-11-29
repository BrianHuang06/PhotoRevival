"""Frozen detector/SDXL experts with newly executed native-resolution combined inference."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from PIL import Image, ImageDraw
from observation_trial_20261118 import ROOT,BASE,im,read,write,sha,process,cases
from local_selector_20261118 import Selector,torch
from selector_transition_20261118 import blend,transitions,OLD,OUT as PREVIOUS
from evaluate_local_selector_20261118 import eval_cases,seam_errors
from contour_pair_trial_20261118 import bridge,OUT as EDGES
from check_contour_replay_20261118 import render
from try_degray_20261118 import enhance

OUT=BASE/'integrated_repair_20261118'
REAL=BASE/'annotated_real_repairs_20261118'
RED=BASE/'real_red_fusion_20261118'
GROUPS={'material_fusion':250,'material_candidate':250,'material_given':250,'thin_fusion':120,
        'thin_candidate':120,'stress_given':6,'real_candidate':38,'real_given':38,'real_fusion':38}
HISTORY={'material_fusion':'original_auto','material_given':'original','thin_fusion':'expanded',
         'stress_given':'stress','real_candidate':'real','real_given':'real'}
ARMS=('Input','SDXL','Inverse','Observation','Hard','Smooth','Combined','CombinedContour')


def inventory(group):
    if group.startswith('real'):
        arm={'real_candidate':'new_auto','real_given':'red_only','real_fusion':'old_auto'}[group]
        for c in read(REAL/'protocol.json')['cases']:
            d=REAL/'outputs'/c['id']
            manual=arm=='red_only'
            native=OUT/'gpu'/c['id']
            yield dict(id=c['id'],old_id=c['id']+'_'+arm,input=c['input'],source=c['id'],tone='real',
                       role=c['role'],mask=d/(arm+'_mask.png') if manual else native/(arm+'_mask.png'),
                       base=native/'old_auto.png' if arm=='old_auto' else d/(arm+'.png'),
                       record=d/(arm+'.json'),human_mask=d/'red_only_mask.png',canonical_mask=d/(arm+'_mask.png'))
        return
    kind='original' if group.startswith('material') else ('stress' if group.startswith('stress') else 'expanded')
    for c in eval_cases('original_auto' if group=='material_fusion' else kind):
        if group.endswith('candidate'):
            key=('material_' if kind=='original' else '')+c['id']
            c=dict(c,mask=RED/'detection'/key/'candidate_mask.png',base=RED/'repair'/key/'candidate.png',record=RED/'repair'/key/'candidate.json')
        yield dict(c,old_id=c['id'])


def infer(y,mask,base,selector,links):
    hard,route,inverse,_,_=selector.apply(y,mask,base)
    obs,check,_,_=process(y,mask,base)
    assert np.array_equal(inverse,check)
    w,_=transitions(mask,route,base)
    smooth=blend(inverse,base,mask,w)
    # Keep the learned gates fixed. The generative branch receives the frozen observation correction.
    combined=blend(inverse,obs,mask,w)
    if links is None:
        contour,_,_,found=bridge(y,mask,combined)
        links=found[1]
    else:
        contour=combined.copy()
        render(y,mask,links,[(combined,contour)])
    arms=dict(zip(ARMS,(y,base,inverse,obs,hard,smooth,combined,contour)))
    return arms,route,w,len(links)


def draw(dest,arms,mask,real):
    k=min(192,*mask.shape)
    interest=(np.abs(arms['Observation'].astype(np.int16)-arms['Combined']).mean(2)+1)*mask
    yy,xx=np.unravel_index(cv2.boxFilter(interest.astype(np.float32),-1,(k,k)).argmax(),mask.shape)
    x=int(np.clip(xx-k//2,0,mask.shape[1]-k));y=int(np.clip(yy-k//2,0,mask.shape[0]-k))
    names=['Input','Observation','Smooth','Combined','CombinedContour']+([] if real else ['Reference'])
    board=Image.new('RGB',(len(names)*k,(2 if real else 1)*k+20),'white');draw=ImageDraw.Draw(board)
    for j,key in enumerate(names):
        pic=Image.fromarray(arms[key])
        if real:
            thumb=pic.copy();thumb.thumbnail((k,k));board.paste(thumb,(j*k,0))
        top=k if real else 0
        board.paste(pic.crop((x,y,x+k,y+k)),(j*k,top));draw.text((j*k+2,top+k+2),key,fill='black')
    board.save(dest,quality=93)


def score(c,arms,mask,route,thin_path):
    target=im(c['target']);visible=im(c['visible'],'L')>0
    alpha=im(c['alpha'],'L');normal=alpha==0
    if 'trusted_reference' in c:
        normal&=im(c['trusted_reference'],'L')>0
    thin=(im(thin_path,'L')>0)&visible if thin_path else None
    metrics={}
    for k,rgb in arms.items():
        diff=rgb.astype(np.int16)-target
        metrics[k]=dict(visible=float((diff[visible].astype(float)**2).mean()) if visible.any() else None,
                        normal=float(np.abs(diff[normal]).mean()) if normal.any() else None)
        if thin is not None and thin.any():
            metrics[k]['thin']=float((diff[thin].astype(float)**2).mean())
    rem=np.abs(arms['Combined'].astype(np.int16)-target).max(2)>=24
    count,errors=seam_errors(mask&(visible|normal),route,target,arms)
    return dict(metrics=metrics,seam_n=count,seams=errors,visible=int(visible.sum()),hit=int((mask&visible).sum()),
                normal=int(normal.sum()),fp=int((mask&normal).sum()),miss=int((visible&~mask).sum()),
                residual_inside=int((visible&mask&rem).sum()),below_inside=int((visible&mask&~rem).sum()),
                normal_harm=int((normal&rem).sum())),target


def run_group(group):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    selector=Selector();hist=HISTORY.get(group)
    edges={r['id']:r for r in read(EDGES/(hist+'.json'))} if hist in ('original','expanded','stress','real') else {}
    prev={r['id']:r for r in read(PREVIOUS/(hist+'.json'))} if hist else {}
    thin={r['id']:r['thin'] for r in read(BASE/'thin_expansion_20261116/v2/morphology_inventory.json')}
    folder=OUT/group;folder.mkdir(exist_ok=True)
    rows=[];real=group.startswith('real')
    for c in inventory(group):
        cid=c['id'];oid=c['old_id'];meta=read(c['record']) if 'record' in c else c
        y=im(c['input']);mask=im(c['mask'],'L')>0;base=im(c['base'])
        assert sha(c['base'])==meta['output_sha256']
        if 'input_sha256' in meta:
            assert sha(c['input'])==meta['input_sha256']
        if 'mask_sha256' in meta:
            assert sha(c.get('canonical_mask',c['mask']))==meta['mask_sha256']
        if real:
            assert np.array_equal(mask,im(c['canonical_mask'],'L')>0)
        assert np.array_equal(y[~mask],base[~mask])
        arms,route,w,n_links=infer(y,mask,base,selector,edges[oid]['pairs'] if oid in edges else None)
        assert all(np.array_equal(rgb[~mask],y[~mask]) for rgb in arms.values())
        row=dict(id=cid,source=c['source'],tone=c['tone'],selected=int(mask.sum()),links=n_links,
                 base_sha256=meta['output_sha256'],input_sha256=sha(c['input']),mask_sha256=sha(c['mask']))
        if hist:
            with np.load(PREVIOUS/hist/(oid+'.npz')) as z:
                assert np.array_equal(w,z['plain'])
            assert np.array_equal(route,im(OLD/hist/(oid+'_sdxl.png'),'L')>0)
        if real:
            row['role']=c['role']
            label=im(c['human_mask'],'L')>0
            row.update(labeled=int(label.sum()),labeled_hit=int((mask&label).sum()))
            light,_=enhance(arms['Combined'],mask,.35)
            for name,rgb in [('combined',arms['Combined']),('contour',arms['CombinedContour']),('light',light)]:
                path=folder/(cid+'_'+name+'.png')
                Image.fromarray(rgb).save(path)
                assert np.array_equal(im(path),rgb)
            if hist:
                assert np.array_equal(arms['Smooth'],im(PREVIOUS/'real'/(oid+'_smooth.png')))
        else:
            stats,gt=score(c,arms,mask,route,thin.get('material_'+cid) if group.startswith('material') else None)
            row.update(stats);arms['Reference']=gt
            if hist:
                for key in ('Hard','Smooth','SDXL','Inverse','Observation'):
                    for metric in ('normal','visible'):
                        assert row['metrics'][key][metric]==prev[oid]['metrics'][key][metric]
            dest=folder/(cid+'.npz')
            np.savez_compressed(dest,index=np.flatnonzero(mask).astype(np.int32),combined=arms['Combined'][mask],contour=arms['CombinedContour'][mask])
            with np.load(dest) as z:
                assert np.array_equal(z['index'],np.flatnonzero(mask)) and np.array_equal(z['combined'],arms['Combined'][mask]) and np.array_equal(z['contour'],arms['CombinedContour'][mask])
        draw(folder/(cid+'.jpg'),arms,mask,real)
        rows.append(row)
    assert len(rows)==GROUPS[group]
    write(OUT/(group+'.json'),rows);print(group,len(rows),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    lock=OUT/'protocol.json'
    protocol=dict(groups=GROUPS,primary_group='material_fusion',primary='Combined=(1-w)*inverse+w*observation-corrected SDXL; original selector weights, ordinary 8-connected 48-step smoothing; contours separate ablation',
                  controls=ARMS,light='optional .35 full-photo L enhancement excluding current support, real only',cfg=1,resolution=1024,
                  seed=42,steps_if_nonempty=28,strength=.95,precision='frozen SDXL BF16, VAE FP32, selector CPU FP32, no training',
                  implementation={str(p):sha(p) for p in [Path(__file__),Path(__file__).with_name('integrated_real_gpu_20261118.py'),
                  Path(__file__).with_name('selector_transition_20261118.py'),Path(__file__).with_name('contour_pair_trial_20261118.py'),
                  Path(__file__).with_name('local_selector_20261118.py'),Path(__file__).with_name('observation_trial_20261118.py')]})
    if lock.exists():
        assert read(lock)==dict(protocol,controls=list(ARMS))
    else:
        write(lock,protocol)
    groups=sys.argv[1:] or list(GROUPS)
    with ProcessPoolExecutor(max_workers=min(3,len(groups))) as pool:
        list(pool.map(run_group,groups))
