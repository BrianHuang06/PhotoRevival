"""Independent saved-pixel audit; frozen labels, no model/threshold selection."""
import sys,argparse,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p,thin_regions
from collections import Counter
np=p.np;OUT=p.OUT;ARMS=p.ARMS
def width_map(binary):
    labels,_=p.ndi.label(binary,np.ones((3,3),bool));out=np.zeros(binary.shape,np.float32)
    for i,sl in enumerate(p.ndi.find_objects(labels),1):
        if sl is None:continue
        m=labels[sl]==i;out[sl][m]=float(m.sum()/max(1,p.skeletonize(m).sum()))
    return out
def region_counts(reg,inp,target,outputs,masks):
    n=int(reg.sum())
    if not n:return None
    r=dict(pixels=n,input_sse=float(((inp[reg].astype('float64')-target[reg])**2).sum()))
    for a in ARMS:
        delta=outputs[a][reg].astype('float64')-target[reg];bad=np.abs(delta).max(1)>=24;selected=masks[a][reg]
        r[a]=dict(tp=int(selected.sum()),sse=float((delta**2).sum()),missed=int((~selected).sum()),missed_residual=int((~selected&bad).sum()),selected_residual=int((selected&bad).sum()),below24=int((~bad).sum()))
    return r
def compute(c,outputs,masks,thin,normal,visible,support):
    inp=p.arr(c['input']);target=p.arr(c['target']);diff=np.abs(inp.astype('int16')-target.astype('int16')).max(2)
    signed=(inp.astype('float64')-target)@np.array([.2126,.7152,.0722]);width=width_map(thin)
    regions=dict(visible=visible,thin=thin,other_visible=visible&~thin,thin_light=thin&(signed>0),thin_dark=thin&(signed<0),thin_lowcontrast=thin&(diff<48),thin_highcontrast=thin&(diff>=48),thin_width_le3=thin&(width<=3),thin_width_3to6=thin&(width>3))
    for tone in ('light','dark'):
        for w in ('le3','3to6'):regions['thin_'+tone+'_width_'+w]=regions['thin_'+tone]&regions['thin_width_'+w]
    normalrow={};n=int(normal.sum())
    for a in ARMS:
        out=outputs[a];assert np.array_equal(out[~masks[a]],inp[~masks[a]])
        err=np.abs(out.astype('int16')-target.astype('int16'));normalrow[a]=dict(fp=int((masks[a]&normal).sum()),absolute_error_sum=float(err[normal].sum()),harm24=int((normal&(err.max(2)>=24)).sum()),selected=int(masks[a].sum()),ignored_selected=int((masks[a]&~visible&~normal).sum()))
    return dict(id=c['id'],source=c['source'],tone=c.get('tone'),strength=c.get('strength'),content_type=c.get('content_type'),normal_pixels=n,normal=normalrow,regions={k:v for k,m in regions.items() if (v:=region_counts(m,inp,target,outputs,masks)) is not None})
def bootstrap(rows,region,metric,comparator):
    rr=[r for r in rows if region in r['regions']] if region else rows
    sources=sorted({r['source'] for r in rr})
    if len(sources)<2:return None
    def val(r,a):
        if region:
            z=r['regions'][region];return z[a]['sse']/(3*z['pixels']) if metric=='mse' else z[a]['tp']/z['pixels']
        z=r['normal'][a];return z['absolute_error_sum']/(3*r['normal_pixels']) if metric=='normal_mae' else z['fp']/r['normal_pixels']
    v=np.array([[sum(val(r,comparator) for r in rr if r['source']==s),sum(val(r,'fusion') for r in rr if r['source']==s),sum(r['source']==s for r in rr)] for s in sources])
    sampled=v[np.random.default_rng(20261116).integers(0,len(sources),(10000,len(sources)))].sum(1)
    lohi=np.quantile((sampled[:,1]-sampled[:,0])/sampled[:,2],[.025,.975]).tolist();base=sampled[:,0]
    return dict(sources=len(sources),mean_difference_95=lohi,relative_change_pct_95=np.quantile(100*(sampled[:,1]/base-1),[.025,.975]).tolist() if np.all(base>0) else None)
def aggregate(rows):
    result=dict(cases=len(rows),sources=len({r['source'] for r in rows}),regions={},normal={})
    n=sum(r['normal_pixels'] for r in rows)
    for a in ARMS:
        z={k:sum(r['normal'][a][k] for r in rows) for k in ('fp','absolute_error_sum','harm24','selected','ignored_selected')}
        result['normal'][a]=dict(**z,pixels=n,fpr=z['fp']/n,mae=z['absolute_error_sum']/(3*n),case_mean_mae=float(np.mean([r['normal'][a]['absolute_error_sum']/(3*r['normal_pixels']) for r in rows])),case_mean_fpr=float(np.mean([r['normal'][a]['fp']/r['normal_pixels'] for r in rows])))
    for region in sorted({k for r in rows for k in r['regions']}):
        rr=[r for r in rows if region in r['regions']];pixels=sum(r['regions'][region]['pixels'] for r in rr);s={}
        for a in ARMS:
            z={k:sum(r['regions'][region][a][k] for r in rr) for k in ('tp','sse','missed','missed_residual','selected_residual','below24')}
            s[a]=dict(**z,recall=z['tp']/pixels,mse=z['sse']/(3*pixels),case_mean_recall=float(np.mean([r['regions'][region][a]['tp']/r['regions'][region]['pixels'] for r in rr])),case_mean_mse=float(np.mean([r['regions'][region][a]['sse']/(3*r['regions'][region]['pixels']) for r in rr])))
        comp={}
        for a in ('current','eomt'):
            cnt=Counter()
            for r in rr:
                z=r['regions'][region];dm=z['fusion']['sse']-z[a]['sse'];nm=r['normal']['fusion']['absolute_error_sum']-r['normal'][a]['absolute_error_sum']
                cnt['damage_better' if dm<0 else 'damage_worse' if dm>0 else 'damage_equal']+=1;cnt['both_no_worse']+=int(dm<=0 and nm<=0)
            comp[a]=dict(case_mean_mse_change_pct=100*(s['fusion']['case_mean_mse']/s[a]['case_mean_mse']-1) if s[a]['case_mean_mse'] else None,counts=dict(cnt),bootstrap_mse=bootstrap(rr,region,'mse',a),bootstrap_recall=bootstrap(rr,region,'recall',a))
        result['regions'][region]=dict(cases=len(rr),sources=len({r['source'] for r in rr}),pixels=pixels,input_mse=sum(r['regions'][region]['input_sse'] for r in rr)/(3*pixels),**s,comparisons=comp)
    result['normal_comparisons']={a:dict(case_mean_mae_change_pct=100*(result['normal']['fusion']['case_mean_mae']/result['normal'][a]['case_mean_mae']-1) if result['normal'][a]['case_mean_mae'] else None,bootstrap_mae=bootstrap(rows,None,'normal_mae',a),bootstrap_fpr=bootstrap(rows,None,'normal_fpr',a)) for a in ('current','eomt')}
    return result
def existing():
    parent=p.read(p.REP/'protocol.json');ph=p.sha(p.REP/'protocol.json');inventory={r['id']:r for r in p.read(OUT/'morphology_inventory.json')};rows=[]
    for c in parent['cases']:
        if c['group']!='materials':continue
        d=p.REP/c['id'];outputs={};masks={}
        for a in ARMS:
            rec=p.read(d/(a+'.json'));assert rec['protocol_sha256']==ph and rec['input_sha256']==p.sha(c['input']) and rec['output_sha256']==p.sha(d/(a+'.png')) and rec['mask_sha256']==p.sha(d/(a+'_mask.png'))
            outputs[a]=p.arr(d/(a+'.png'));masks[a]=p.mask(d/(a+'_mask.png'))
        for k in ('target','mask','trusted_reference','alpha_support'):assert p.sha(c[k])==parent['assets'][c[k]]
        visible=p.mask(c['mask']);iv=inventory[c['id']];thin,stats=thin_regions(visible);assert np.array_equal(thin,p.mask(iv['thin'])) and p.sha(iv['thin'])==iv['thin_sha256'];assert not (thin&~visible).any()
        normal=~p.mask(c['alpha_support'])&p.mask(c['trusted_reference']);r=compute(c,outputs,masks,thin,normal,visible,p.mask(c['alpha_support']));r['split']='assessment' if c['source'] in parent['assessment_sources'] else 'calibration';rows.append(r)
    assert len(rows)==250
    groups={'all':aggregate(rows),'assessment':aggregate([r for r in rows if r['split']=='assessment'])}
    p.write(OUT/'existing_analysis.json',dict(groups=groups,cases=rows,verified_outputs=750,thin_label_definition='Conservative operational shape labels, not complete human fine-scratch segmentation; points, branching/curved networks may be excluded.'))
    print(p.json.dumps(dict(existing250=True,thin=groups['all']['regions']['thin']),ensure_ascii=False),flush=True)
def new():
    protocol=p.read(OUT/'protocol.json');ph=p.sha(OUT/'protocol.json');rows=[];fresh=0;passthrough=0
    for path,h in protocol['assets'].items():assert p.sha(path)==h
    for c in protocol['cases']:
        d=OUT/'new'/c['id'];det=p.read(d/'detection.json');assert det['protocol_sha256']==ph and det['scores_sha256']==p.sha(d/'scores.npz')
        outputs={};masks={}
        with np.load(d/'scores.npz') as pack:
            for a in ARMS:
                mp=d/(a+'_mask.png');rec=p.read(d/(a+'.json'));masks[a]=p.mask(mp);outputs[a]=p.arr(d/(a+'.png'))
                assert np.array_equal(masks[a],pack[a]>=protocol['thresholds'][a]);assert rec['protocol_sha256']==ph and rec['input_sha256']==p.sha(c['input']) and rec['mask_sha256']==p.sha(mp)==det['masks'][a] and rec['output_sha256']==p.sha(d/(a+'.png'))
                assert rec['actual_steps'] in (0,28) and max(rec['working_size'])==1024;fresh+=int(rec['actual_steps']==28);passthrough+=int(rec['actual_steps']==0)
        v=p.mask(c['visible']);normal=~p.mask(c['support'])&p.mask(c['trusted_reference']);rows.append(compute(c,outputs,masks,v,normal,v,p.mask(c['support'])))
    damage=[r for r in rows if r['tone']!='identity'];controls=[r for r in rows if r['tone']=='identity'];assert len(damage)==96 and len(controls)==24
    defs={'all_damage':damage,'identity':controls}
    for tone in ('light','dark'):
        defs[tone]=[r for r in damage if r['tone']==tone]
        for strength in ('low','high'):defs[tone+'_'+strength]=[r for r in damage if r['tone']==tone and r['strength']==strength]
    for strength in ('low','high'):defs[strength]=[r for r in damage if r['strength']==strength]
    groups={k:aggregate(rr) for k,rr in defs.items()};p.write(OUT/'new_analysis.json',dict(groups=groups,cases=rows))
    p.write(OUT/'independent_verification.json',dict(passed=True,existing_outputs=750,new_outputs=360,fresh_repairs=fresh,identity_passthroughs=passthrough,all_hashes=True,all_masks_rethresholded=True,outside_masks_unchanged=True,independent_metrics=True,training=False,production_changed=False))
    print(p.json.dumps(dict(new120=True,damaged=groups['all_damage']['regions']['thin'],normal_control=groups['identity']['normal']),ensure_ascii=False),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['existing','new']);args=parser.parse_args();{'existing':existing,'new':new}[args.stage]()
