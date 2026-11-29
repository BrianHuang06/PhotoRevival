"""Independent saved-pixel and selected-forward audit for A confirmation.

Does not import the new evaluator, project model, data loader or score helpers.
Selected head forwards use the independently written previous audit's equations.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
OUT = ROOT/'artifacts/evaluations/telea_residual_a_confirmation_20261019'
PRIOR = ROOT/'artifacts/evaluations/telea_residual_pilot_20261018'
DATA = ROOT/'data/work/markedimages_v1/releases/texture_v3_512'
METHODS = ('input','telea','A')
LEVELS = ('light','medium','heavy')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):
            h.update(block)
    return h.hexdigest()


def require(value,message):
    if not value:
        raise AssertionError(message)


def close(a,b,label):
    if a is None or b is None:
        require(a is None and b is None,label)
    else:
        require(math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-8),f'{label}: {a} != {b}')


def local(path):
    result=(ROOT/path).resolve()
    result.relative_to(ROOT.resolve())
    return result


def picture(path,mask=False):
    from PIL import Image
    import numpy as np
    with Image.open(path) as im:
        require(im.size==(512,512),'Image geometry changed')
        return np.array(im.convert('L' if mask else 'RGB'))


def independent_metrics(clean,result,degraded,mask):
    import numpy as np
    from skimage.metrics import structural_similarity
    selected=mask!=0
    padded=np.pad(selected,1,mode='constant')
    eroded=np.ones(selected.shape,dtype=bool)
    for y in range(3):
        for x in range(3):
            eroded &= padded[y:y+512,x:x+512]
    boundary=selected & ~eroded
    difference=result.astype(np.int64)-clean.astype(np.int64)
    squared=difference*difference
    full=int(squared.sum())/squared.size
    masked=int(squared[selected].sum())/(int(selected.sum())*3)
    return dict(full_mse=full,masked_mse=masked,
        masked_mae=int(np.abs(difference[selected]).sum())/(int(selected.sum())*3),
        inner_boundary_mae=int(np.abs(difference[boundary]).sum())/(int(boundary.sum())*3),
        full_psnr_db=None if full==0 else 20*math.log10(255)-10*math.log10(full),
        masked_psnr_db=None if masked==0 else 20*math.log10(255)-10*math.log10(masked),
        full_ssim=float(structural_similarity(clean.astype(np.float64),result.astype(np.float64),data_range=255,channel_axis=2)),
        outside_change_mae=float(np.abs(result.astype(np.int64)-degraded.astype(np.int64))[~selected].mean()) if (~selected).any() else None,
        outside_changed_pixels=int(np.count_nonzero(np.any(result!=degraded,axis=2)&~selected)),
        perfect_full=full==0,perfect_masked=masked==0,damaged_pixels=int(selected.sum()),boundary_pixels=int(boundary.sum()))


def main():
    import cv2
    import numpy as np
    import torch
    from scripts.evaluation.verify_telea_residual_pilot import independent_head_forward
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    p=read(OUT/'protocol.json')
    require(sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip(),'Protocol hash changed')
    for path,digest in {**p['files_sha256'],**p['input_files_sha256']}.items():
        require(sha(local(path))==digest,f'Frozen file changed: {path}')
    for name,version in p['runtime']['versions'].items():
        require(importlib.metadata.version(name)==version,f'Runtime changed: {name}')
    with (DATA/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        release=list(csv.DictReader(f))
    prior=read(PRIOR/'protocol.json')
    excluded={r['source_id'] for r in prior['samples'] if r['group']=='dev'}
    expected={r['sample_id'] for r in release if r['split']=='validation' and r['source_id'] not in excluded}
    require(expected=={r['id'] for r in p['samples']} and len(expected)==162,'Not exactly remaining validation pairs')
    require(len({r['source_id'] for r in p['samples']})==54,'Wrong independent-source count')
    for field in ('source_id','content_group'):
        require(not({r[field] for r in p['samples']}&{r[field] for r in release if r['split']=='train'}),'Training overlap')
        require(not({r[field] for r in p['samples']}&{r[field] for r in prior['samples'] if r['group']=='dev'}),'Previous dev overlap')
    records=read(OUT/'evaluation_records.json')
    require(len(records)==486 and len({(r['id'],r['method']) for r in records})==486,'Incomplete/duplicate records')
    require({(r['id'],r['method']) for r in records}=={(i,m) for i in expected for m in METHODS},'Wrong evaluation matrix')
    lookup={(r['id'],r['method']):r for r in records}
    summary=read(OUT/'evaluation_summary.json')
    require(summary['status']=='complete' and summary['protocol_sha256']==sha(OUT/'protocol.json'),'Wrong summary identity')
    state=torch.load(local(p['checkpoint']['path']),map_location='cpu',weights_only=True)
    require(state['arm']=='A','Wrong checkpoint arm')
    model_state=state['model_state']
    forward_sources=set(p['visual_review']['sources'])
    recomputed,raw_metrics,forward_checks=[],[],[]
    for n,row in enumerate(p['samples'],1):
        clean=picture(local(row['clean_path']))
        degraded=picture(local(row['degraded_path']))
        mask=picture(local(row['mask_path']),True)
        support=mask>0
        require(np.isin(mask,[0,255]).all() and support.any(),'Wrong binary mask')
        require(np.array_equal(clean[~support],degraded[~support]),'Original pairs differ outside support')
        telea=cv2.inpaint(degraded,mask,3,cv2.INPAINT_TELEA)
        for method in METHODS:
            record=lookup[(row['id'],method)]
            require(record['seed'] is None and record['source_id']==row['source_id'] and record['level']==row['level'],'Wrong record identity')
            require(record['protocol_sha256']==sha(OUT/'protocol.json'),'Stale record protocol')
            require(record['data_hashes']=={role:row[role+'_sha256'] for role in ('clean','degraded','mask')},'Wrong input provenance')
            for item in record['outputs'].values():
                require(sha(local(item['path']))==item['sha256'],'Output checksum changed')
            result=picture(local(record['outputs']['writeback']['path']))
            require(np.array_equal(result[~support],degraded[~support]),'Outside support changed')
            if method in ('input','telea'):
                require(np.array_equal(result,degraded if method=='input' else telea),'Reference output differs')
            else:
                raw=picture(local(record['outputs']['raw_native']['path']))
                reconstructed=np.where(support[...,None],raw,degraded)
                require(np.array_equal(reconstructed,result),'Final writeback differs from raw/support')
                raw_score=independent_metrics(clean,raw,degraded,mask)
                for k,v in raw_score.items():
                    close(v,record['raw_metrics'][k],'Raw '+k)
                raw_metrics.append(raw_score)
                if row['source_id'] in forward_sources:
                    x=torch.cat((torch.from_numpy(degraded.astype(np.float32)/127.5-1).permute(2,0,1),
                                 torch.from_numpy(telea.astype(np.float32)/127.5-1).permute(2,0,1),
                                 torch.from_numpy(support.astype(np.float32))[None],torch.zeros((7,512,512))),0)
                    with torch.inference_mode():
                        independent=independent_head_forward(x[None],model_state)
                    quantized=np.clip(np.rint(independent[0].permute(1,2,0).numpy()*255),0,255).astype(np.uint8)
                    require(np.array_equal(quantized,raw),'Independent head forward differs')
                    require(hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()==record['stats']['input_tensor_sha256'],'Input tensor differs')
                    forward_checks.append(row['id'])
            calculated=independent_metrics(clean,result,degraded,mask)
            for key,value in calculated.items():
                close(value,record['primary_metrics'][key],row['id']+':'+method+':'+key)
            recomputed.append(dict(id=row['id'],source_id=row['source_id'],method=method,level=row['level'],metrics=calculated))
        if n%27==0:
            print(json.dumps(dict(verified_pairs=n,total=162)),flush=True)
    require(len(forward_checks)==18,'Expected 6 sources x3 independent forwards')
    keys=list(summary['means']['A'])
    grouped=defaultdict(list)
    for r in recomputed:
        grouped[(r['source_id'],r['method'])].append(r['metrics'])
    means={}
    source_lookup={}
    for (source,method),values in grouped.items():
        require(len(values)==3,'Wrong source aggregation')
        source_lookup[(source,method)]={k:float(np.mean([r[k] for r in values])) if all(r[k] is not None for r in values) else None for k in keys}
    for r in summary['source_metrics']:
        for k in keys:
            close(r[k],source_lookup[(r['source_id'],r['method'])][k],'Source mean '+k)
    for method in METHODS:
        items=[v for (s,m),v in source_lookup.items() if m==method]
        means[method]={k:float(np.mean([v[k] for v in items])) if all(v[k] is not None for v in items) else None for k in keys}
        for k in keys:
            close(means[method][k],summary['means'][method][k],'Overall '+method+':'+k)
    for level in LEVELS:
        for method in METHODS:
            items=[r['metrics'] for r in recomputed if r['level']==level and r['method']==method]
            for k in keys:
                value=float(np.mean([r[k] for r in items])) if all(r[k] is not None for r in items) else None
                close(value,summary['by_level'][level][method][k],'Severity '+level+':'+k)
    for k in keys:
        value=float(np.mean([r[k] for r in raw_metrics])) if all(r[k] is not None for r in raw_metrics) else None
        close(value,summary['raw_A_means'][k],'Raw mean '+k)
    sources=sorted({r['source_id'] for r in p['samples']})
    draws=np.random.default_rng(20261019).integers(0,54,size=(10000,54))
    for name,item in summary['contrasts'].items():
        a=np.array([source_lookup[(s,item['candidate'])]['masked_mse'] for s in sources])
        b=np.array([source_lookup[(s,item['baseline'])]['masked_mse'] for s in sources])
        require(item['source_wins']==int((a<b).sum()),'Wrong source wins')
        close(item['masked_mse_delta'],float((a-b).mean()),'Wrong contrast delta')
        close(item['reduction_percent'],float(100*(1-a.mean()/b.mean())),'Wrong reduction')
        close(item['median_source_reduction_percent'],float(np.median(100*(1-a/b))),'Wrong source median')
        for actual,wanted in zip(item['delta_bootstrap95'],np.quantile((a-b)[draws].mean(1),[.025,.975])):
            close(actual,wanted,'Bootstrap difference')
        for actual,wanted in zip(item['reduction_bootstrap95'],np.quantile(100*(1-a[draws].mean(1)/b[draws].mean(1)),[.025,.975])):
            close(actual,wanted,'Bootstrap reduction')
    a,b=means['A'],means['telea']
    wins=sum(source_lookup[(s,'A')]['masked_mse']<source_lookup[(s,'telea')]['masked_mse'] for s in sources)
    clauses=dict(A_vs_telea_at_least5pct=100*(1-a['masked_mse']/b['masked_mse'])>=5,
        A_wins_at_least36_of54=wins>=36,full_mse_no_worse_than_telea=a['full_mse']<=b['full_mse'],
        full_mse_no_worse_than_input=a['full_mse']<=means['input']['full_mse'],
        inner_boundary_mae_no_worse=a['inner_boundary_mae']<=b['inner_boundary_mae'],outside_pixels_unchanged=True)
    require(clauses==summary['gate']['clauses'],'Confirmation gate clauses differ')
    require(summary['gate']['status']==('passed' if all(clauses.values()) else 'not_passed'),'Confirmation gate status differs')
    for path,digest in {**p['files_sha256'],**p['input_files_sha256']}.items():
        require(sha(local(path))==digest,f'Frozen file changed after audit: {path}')
    return dict(status='passed',at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        protocol_sha256=sha(OUT/'protocol.json'),verification_script_sha256=sha(Path(__file__)),
        summary_sha256=sha(OUT/'evaluation_summary.json'),records_sha256=sha(OUT/'evaluation_records.json'),
        checked_records=486,verified_Telea_regenerations=162,independent_head_forwards=forward_checks,
        all_raw_writebacks_reconstructed=True,all_metrics_independently_recomputed=True,
        all_source_and_severity_means_checked=True,bootstrap_and_gate_checked=True,
        input_and_checkpoint_hashes_unchanged=True,sealed_test_images_read=0,
        limits='All486 saved outputs scored; independent A forwards cover the18 preselected examples, not every head output. Same scikit-image SSIM library is used.')


if __name__=='__main__':
    try:
        report=main()
    except Exception as error:
        report=dict(status='failed',error=str(error),traceback=traceback.format_exc())
        (OUT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        raise
    (OUT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report),flush=True)
