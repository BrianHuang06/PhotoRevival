"""Three-way matched repair audit, source-cluster uncertainty, native review boards."""
import sys,argparse,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.repair_detector_fusion_20261116 import *
from scripts.evaluation.try_eomt_all250_20261115 import IDS
from collections import Counter
from PIL import ImageDraw,ImageOps
import hashlib
KEYS=('visible_damage_mse','all_damage_mse','normal_mae')

def bootstrap(rows,key,comparator):
    sources=sorted({r['source'] for r in rows});n=len(sources)
    vals=np.array([[sum(r['metrics'][comparator][key] for r in rows if r['source']==s),sum(r['metrics']['fusion'][key] for r in rows if r['source']==s),sum(r['source']==s for r in rows)] for s in sources])
    v=vals[np.random.default_rng(20261116).integers(0,n,(10000,n))].sum(1)
    return dict(sources=n,resamples=10000,relative_change_pct_95pct=np.quantile(100*(v[:,1]/v[:,0]-1),[.025,.975]).tolist(),mean_difference_95pct=np.quantile((v[:,1]-v[:,0])/v[:,2],[.025,.975]).tolist())

def analyze():
    p=read(OUT/'protocol.json');ph=sha(OUT/'protocol.json')
    assert sha(__file__)==p['analysis_script_sha256'] and sha(ROOT/'scripts/evaluation/repair_detector_fusion_20261116.py')==p['script_sha256']
    for path,h in {**p['assets'],**p['shared_code_hashes']}.items():assert sha(path)==h
    assert sha(p['adapter_path'])==p['adapter_sha256'] and sha(DET/'protocol_v2.json')==p['detector_protocol_sha256'] and sha(DET/'calibration.json')==p['calibration_sha256']
    for cid in p['reproduction_probes']:
        d=OUT/'reproduction'/cid;rec=read(d/'record.json');assert rec['passed'] and rec['max_abs_error']==0 and rec['output_sha256']==sha(d/'output.png') and rec['protocol_sha256']==ph
    rows=[];cards=[];verified=0;passthrough=0;attribution={};regions={}
    for c in p['cases']:
        d=OUT/c['id'];inp=rgb(c['input']);metrics=dict(input=measure(inp,c));outputs={};masks={};lin=p['lineage'][c['id']]
        assert sha(lin['detector_record'])==lin['detector_record_sha256'] and sha(d/'fusion_mask.png')==lin['fusion_mask_sha256']
        for arm in ARMS:
            rec=read(d/(arm+'.json'));a=rgb(d/(arm+'.png'));m=mask(d/(arm+'_mask.png'))
            assert rec['protocol_sha256']==ph and sha(d/(arm+'.png'))==rec['output_sha256'] and sha(d/(arm+'_mask.png'))==rec['mask_sha256'] and sha(c['input'])==rec['input_sha256']
            assert a.shape==inp.shape and np.array_equal(a[~m],inp[~m]) and rec['actual_steps'] in (0,28) and max(rec['working_size'])==1024
            if arm!='fusion':
                assert rec['output_sha256']==lin[arm]['output_sha256'] and rec['mask_sha256']==lin[arm]['mask_sha256'] and sha(lin[arm]['record'])==lin[arm]['record_sha256']
            else:passthrough+=int(rec['actual_steps']==0)
            metrics[arm]=measure(a,c);assert metrics[arm]==rec['metrics'];outputs[arm]=a;masks[arm]=m;verified+=1
        if c['group']=='materials':
            target=rgb(c['target']).astype('float64');v=mask(c['mask']);n=~mask(c['alpha_support'])&mask(c['trusted_reference'])
            row=dict(id=c['id'],source=c['source'],tone=c['tone'],split='calibration' if c['source'] in p['calibration_sources'] else 'assessment',metrics=metrics,attribution={})
            for arm in ARMS:
                delta=outputs[arm].astype('float64')-target;err=np.abs(delta).max(2);m=masks[arm]
                assert abs(float((delta[v]**2).mean())-metrics[arm]['visible_damage_mse'])<1e-9
                assert abs(float(np.abs(delta[n]).mean())-metrics[arm]['normal_mae'])<1e-9
                values=dict(visible_pixels=int(v.sum()),missed_visible=int((v&~m).sum()),selected_visible_residual=int((v&m&(err>=24)).sum()),selected_visible_below24=int((v&m&(err<24)).sum()),normal_pixels=int(n.sum()),normal_error_atleast24=int((n&(err>=24)).sum()))
                row['attribution'][arm]=values
                for group in ('all',c['tone']):attribution.setdefault(group,{}).setdefault(arm,Counter()).update(values)
            for comparator in ('current','eomt'):
                mm=dict(added=masks['fusion']&~masks[comparator],removed=masks[comparator]&~masks['fusion'],shared=masks['fusion']&masks[comparator],missed_both=~(masks['fusion']|masks[comparator]))
                for name,m in mm.items():
                    reg=v&m;values=dict(visible_pixels=int(reg.sum()))
                    for arm,a in [('input',inp),('fusion',outputs['fusion']),(comparator,outputs[comparator])]:values[arm+'_sse']=float(((a.astype('float64')-target)[reg]**2).sum())
                    for group in ('all',c['tone']):regions.setdefault(group,{}).setdefault(comparator,{}).setdefault(name,Counter()).update(values)
            rows.append(row)
        panels=[('Input',c['input'])]+[(a,d/(a+'.png')) for a in ARMS]
        board=Image.new('RGB',(1536,420),'white');draw=ImageDraw.Draw(board)
        for j,(label,path) in enumerate(panels):
            im=ImageOps.contain(Image.open(path).convert('RGB'),(380,384));board.paste(im,(j*384+(384-im.width)//2,0));draw.text((j*384+5,395),label,fill='black')
        board.save(d/'comparison.jpg',quality=97);cards.append(f'<h2>{c["id"]}</h2><img loading="lazy" style="max-width:100%" src="{c["id"]}/comparison.jpg"><p>'+ ' / '.join(f'<a href="{c["id"]}/{a}.png">{a} full size</a>' for a in ARMS)+'</p>')
    assert len(rows)==250 and verified==774
    definitions=[('all',rows),('assessment',[r for r in rows if r['split']=='assessment']),('calibration',[r for r in rows if r['split']=='calibration'])]
    definitions += [(tone,[r for r in rows if r['tone']==tone]) for tone in ('light','dark')]
    definitions += [('assessment_'+tone,[r for r in rows if r['tone']==tone and r['split']=='assessment']) for tone in ('light','dark')]
    groups={};prior=read(OLD/'analysis.json')
    for name,rr in definitions:
        means={a:{k:float(np.mean([r['metrics'][a][k] for r in rr])) for k in KEYS} for a in ('input',*ARMS)};comp={}
        for comparator in ('current','eomt'):
            cnt=Counter()
            for r in rr:
                dm=r['metrics']['fusion']['visible_damage_mse']-r['metrics'][comparator]['visible_damage_mse'];nm=r['metrics']['fusion']['normal_mae']-r['metrics'][comparator]['normal_mae']
                cnt['damage_better' if dm<0 else 'damage_worse' if dm>0 else 'damage_equal']+=1;cnt['normal_better' if nm<0 else 'normal_worse' if nm>0 else 'normal_equal']+=1
                cnt['both_no_worse']+=int(dm<=0 and nm<=0)
            comp[comparator]=dict(changes_pct={k:100*(means['fusion'][k]/means[comparator][k]-1) for k in KEYS},counts=dict(cnt),bootstrap={k:bootstrap(rr,k,comparator) for k in ('visible_damage_mse','normal_mae')})
            for k in KEYS:assert abs(means[comparator][k]-prior['groups'][name]['means']['old' if comparator=='current' else 'new'][k])<1e-9
        groups[name]=dict(cases=len(rr),sources=len({r['source'] for r in rr}),means=means,comparisons=comp)
    per_source=[dict(source=s,cases=sum(r['source']==s for r in rows),means={a:{k:float(np.mean([r['metrics'][a][k] for r in rows if r['source']==s])) for k in KEYS} for a in ARMS}) for s in sorted({r['source'] for r in rows})]
    write(OUT/'analysis.json',dict(groups=groups,cases=rows,per_source=per_source));write(OUT/'residual_attribution.json',attribution);write(OUT/'region_benefit.json',regions)
    selection=dict(fixed=IDS,real=[c['id'] for c in p['cases'] if c['group']=='real'],tone_representatives=[r['id'] for tone in ('light','dark') for r in sorted([r for r in rows if r['tone']==tone],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:4]])
    for comparator in ('current','eomt'):
        selection[comparator+'_damage_regression']=[r['id'] for r in sorted(rows,key=lambda r:r['metrics']['fusion']['visible_damage_mse']/r['metrics'][comparator]['visible_damage_mse']-1,reverse=True)[:5]]
        selection[comparator+'_normal_harm']=[r['id'] for r in sorted(rows,key=lambda r:r['metrics']['fusion']['normal_mae']-r['metrics'][comparator]['normal_mae'],reverse=True)[:5]]
        selection[comparator+'_damage_gains']=[r['id'] for r in sorted(rows,key=lambda r:r['metrics'][comparator]['visible_damage_mse']-r['metrics']['fusion']['visible_damage_mse'],reverse=True)[:5]]
    selection['remaining_error']=[r['id'] for r in sorted(rows,key=lambda r:r['metrics']['fusion']['visible_damage_mse'],reverse=True)[:5]]
    selected=list(dict.fromkeys(x for ids in selection.values() for x in ids));write(OUT/'review_selection.json',dict(rules=selection,unique=selected));byid={c['id']:c for c in p['cases']};reviewcards=[]
    for cid in selected:
        c=byid[cid];d=OUT/cid;union=mask(d/'current_mask.png')|mask(d/'eomt_mask.png')|mask(d/'fusion_mask.png');h,w=union.shape;side=min(256,h,w)
        xs=list(range(0,w-side+1,max(1,side//2)))+[w-side];ys=list(range(0,h-side+1,max(1,side//2)))+[h-side];_,x,y=max((int(union[y:y+side,x:x+side].sum()),x,y) for x in xs for y in ys)
        panels=([('Reference',c['target'])] if c['group']=='materials' else [])+[('Input',c['input'])]+[(a,d/(a+'.png')) for a in ARMS]
        board=Image.new('RGB',(side*len(panels),side+35),'white');draw=ImageDraw.Draw(board)
        for j,(label,path) in enumerate(panels):board.paste(Image.open(path).convert('RGB').crop((x,y,x+side,y+side)),(j*side,0));draw.text((j*side+4,side+6),label,fill='black')
        board.save(d/'review_reference.png');write(d/'review_crop.json',dict(x=x,y=y,side=side,rule='max three automatic-mask union density, output independent'))
        reviewcards.append(f'<h2>{cid}</h2><img loading="lazy" style="max-width:100%" src="{cid}/comparison.jpg"><br><img loading="lazy" src="{cid}/review_reference.png">')
    (OUT/'index.html').write_text('<meta charset="utf-8"><h1>当前检测器 / 全量EoMT / 冻结双模型融合：SDXL CFG1 1024</h1><p>250已知素材＋8真实；同一修复模型和参数，自动检测掩膜。</p>'+''.join(cards),encoding='utf-8')
    (OUT/'review.html').write_text('<meta charset="utf-8"><h1>预定规则原像素核查</h1>'+''.join(reviewcards),encoding='utf-8')
    write(OUT/'verification.json',dict(passed=True,outputs=774,baseline_reused=516,new_inferences=258-passthrough,passthrough=passthrough,reproduction_probes=2,all_hashes_verified=True,all_outside_mask_unchanged=True,metrics_independently_recomputed=750,baseline_group_means_reproduced=True,review_count=len(selected)))
    print(core.json.dumps(dict(groups=groups,review_count=len(selected))),flush=True)

if __name__=='__main__':analyze()
