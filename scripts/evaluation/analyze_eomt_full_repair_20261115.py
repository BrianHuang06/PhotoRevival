"""Verify all outputs, paired source-aware analysis and prescribed visual review."""
import sys,json,hashlib,re,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from collections import Counter
from scripts.evaluation.repair_eomt_full_cfg1_20261115 import OUT,BASE,DET,PARENT,read,write,sha,rgb,mask,measure
from scripts.diagnostics.diagnose_detector_materials_20261112_v2 import IDS
KEYS=['visible_damage_mse','all_damage_mse','normal_mae']
def bootstrap(rows,key):
    sources=sorted({r['source'] for r in rows});n=len(sources)
    vals=np.array([[sum(r['metrics']['old'][key] for r in rows if r['source']==s),sum(r['metrics']['new'][key] for r in rows if r['source']==s),sum(r['source']==s for r in rows)] for s in sources])
    draws=np.random.default_rng(20261115).integers(0,n,(10000,n));v=vals[draws].sum(1)
    return dict(sources=n,resamples=10000,mean_difference_95pct=np.quantile((v[:,1]-v[:,0])/v[:,2],[.025,.975]).tolist(),relative_change_pct_95pct=np.quantile(100*(v[:,1]/v[:,0]-1),[.025,.975]).tolist())
def analyze():
    p=read(OUT/'protocol.json');ph=sha(OUT/'protocol.json')
    assert sha(__file__)==p['analysis_script_sha256'] and sha(ROOT/'scripts/evaluation/repair_eomt_full_cfg1_20261115.py')==p['script_sha256']
    assert sha(p['adapter_path'])==p['adapter_sha256'] and sha(PARENT/'evaluation_protocol.json')==p['parent_protocol_sha256']
    assert sha(DET/'protocol.json')==p['detector_protocol_sha256'] and sha(DET/'calibration.json')==p['calibration_sha256']
    for path,h in p['assets'].items():assert sha(path)==h
    for path,h in p['shared_code_hashes'].items():assert sha(path)==h
    for cid in p['reproduction_probes']:
        d=OUT/'reproduction'/cid;rec=read(d/'record.json');assert rec['passed'] and rec['protocol_sha256']==ph and sha(d/'output.png')==rec['output_sha256'] and rec['max_abs_error']==0
    rows=[];cards=[];verified=0;passthrough=0;attribution={};region_totals={}
    for c in p['cases']:
        d=OUT/c['id'];inp=rgb(c['input']);lin=p['lineage'][c['id']];metrics=dict(input=measure(inp,c));outputs={};masks={}
        assert sha(lin['detector_mask'])==lin['detector_mask_sha256']==sha(d/'new_mask.png')
        assert sha(lin['detector_record'])==lin['detector_record_sha256']
        assert sha(lin['baseline_output'])==lin['baseline_output_sha256']==sha(d/'old.png') and sha(lin['baseline_record'])==lin['baseline_record_sha256'] and sha(lin['baseline_protocol'])==lin['baseline_protocol_sha256']
        for arm in ('old','new'):
            rec=read(d/(arm+'.json'));out=rgb(d/(arm+'.png'));m=mask(d/(arm+'_mask.png'))
            assert rec['protocol_sha256']==ph and rec['output_sha256']==sha(d/(arm+'.png')) and rec['input_sha256']==sha(c['input']) and rec['mask_sha256']==sha(d/(arm+'_mask.png'))
            assert out.shape==inp.shape and np.array_equal(out[~m],inp[~m]) and max(rec['working_size'])==1024 and rec['actual_steps'] in (0,28)
            metrics[arm]=measure(out,c);assert metrics[arm]==rec['metrics'];verified+=1;outputs[arm]=out;masks[arm]=m
            if arm=='new':passthrough+=int(rec['actual_steps']==0)
        if c['group']=='materials':
            target=rgb(c['target']).astype('float64');visible=mask(c['mask']);normal=~mask(c['alpha_support'])&mask(c['trusted_reference'])
            for arm in ('old','new'):
                delta=outputs[arm].astype('float64')-target
                assert abs(float((delta[visible]**2).mean())-metrics[arm]['visible_damage_mse'])<1e-9
                assert abs(float(np.abs(delta[normal]).mean())-metrics[arm]['normal_mae'])<1e-9
            row=dict(id=c['id'],source=c['source'],tone=c['tone'],split='calibration' if c['source'] in p['calibration_sources'] else 'assessment',metrics=metrics)
            row['regions']={}
            regions=dict(added=masks['new']&~masks['old'],removed=masks['old']&~masks['new'],shared=masks['old']&masks['new'],missed_both=~(masks['old']|masks['new']))
            for name,reg in regions.items():
                v=reg&visible;values=dict(visible_pixels=int(v.sum()))
                for arm,a in [('input',inp),*outputs.items()]:values[arm+'_sse']=float(((a.astype('float64')-target)[v]**2).sum())
                row['regions'][name]=values
                for group in ('all',c['tone']):
                    acc=region_totals.setdefault(group,{}).setdefault(name,Counter());acc.update(values)
            row['residual_attribution']={}
            for arm in ('old','new'):
                err=np.abs(outputs[arm].astype('float64')-target).max(2);res=err>=24;m=masks[arm]
                values=dict(visible_pixels=int(visible.sum()),missed_visible=int((visible&~m).sum()),selected_visible_residual=int((visible&m&res).sum()),selected_visible_below24=int((visible&m&~res).sum()),residual_visible_outside=int((visible&~m&res).sum()),normal_pixels=int(normal.sum()),normal_error_atleast24=int((normal&res).sum()))
                row['residual_attribution'][arm]=values
                for group in ('all',c['tone']):attribution.setdefault(group,{}).setdefault(arm,Counter()).update(values)
            rows.append(row)
        panels=[('Input',c['input']),('Current detector',d/'old.png'),('EoMT full calibrated',d/'new.png')]
        canvas=Image.new('RGB',(1536,556),'white');draw=ImageDraw.Draw(canvas)
        for j,(label,path) in enumerate(panels):
            im=ImageOps.contain(Image.open(path).convert('RGB'),(504,512));canvas.paste(im,(j*512+(512-im.width)//2,0));draw.text((j*512+6,526),label,fill='black')
        canvas.save(d/'comparison.jpg',quality=97)
        cards.append(f'<h2>{c["id"]}</h2><img loading="lazy" style="max-width:100%" src="{c["id"]}/comparison.jpg"><p><a href="{c["id"]}/old.png">Current full size</a> / <a href="{c["id"]}/new.png">EoMT full size</a> / <a href="{c["id"]}/new_mask.png">EoMT automatic mask</a></p>')
    assert len(rows)==250 and verified==516
    groups={}
    for name,rr in [('all',rows),('assessment',[r for r in rows if r['split']=='assessment']),('calibration',[r for r in rows if r['split']=='calibration']),('light',[r for r in rows if r['tone']=='light']),('dark',[r for r in rows if r['tone']=='dark']),('assessment_light',[r for r in rows if r['split']=='assessment' and r['tone']=='light']),('assessment_dark',[r for r in rows if r['split']=='assessment' and r['tone']=='dark'])]:
        means={arm:{k:float(np.mean([r['metrics'][arm][k] for r in rr])) for k in KEYS} for arm in ('input','old','new')};cnt=Counter()
        for r in rr:
            dm=r['metrics']['new']['visible_damage_mse']-r['metrics']['old']['visible_damage_mse'];nm=r['metrics']['new']['normal_mae']-r['metrics']['old']['normal_mae']
            cnt['damage_better' if dm<0 else 'damage_worse' if dm>0 else 'damage_equal']+=1;cnt['normal_better' if nm<0 else 'normal_worse' if nm>0 else 'normal_equal']+=1
            cnt['both_no_worse']+=int(dm<=0 and nm<=0);cnt['damage_gain_normal_harm']+=int(dm<0 and nm>0);cnt['better_than_input']+=int(r['metrics']['new']['visible_damage_mse']<r['metrics']['input']['visible_damage_mse'])
        groups[name]=dict(cases=len(rr),sources=len({r['source'] for r in rr}),means=means,changes_pct={k:100*(means['new'][k]/means['old'][k]-1) for k in KEYS},counts=dict(cnt),bootstrap={k:bootstrap(rr,k) for k in ('visible_damage_mse','normal_mae')})
    prior=read(BASE/'all250_detector_repair_cfg1_20261114/analysis.json')
    for name,g in groups.items():
        for k in KEYS:assert abs(g['means']['old'][k]-prior['groups'][name]['means']['new'][k])<1e-9
    per_source=[]
    for source in sorted({r['source'] for r in rows}):
        rr=[r for r in rows if r['source']==source];per_source.append(dict(source=source,cases=len(rr),means={a:{k:float(np.mean([r['metrics'][a][k] for r in rr])) for k in KEYS} for a in ('old','new')}))
    write(OUT/'analysis.json',dict(groups=groups,per_source=per_source,cases=rows));write(OUT/'region_benefit.json',region_totals);write(OUT/'residual_attribution.json',attribution)
    selections=dict(fixed=list(IDS),real=[r['id'] for r in p['cases'] if r['group']=='real'])
    selections['tone_representatives']=[r['id'] for tone in ('light','dark') for r in sorted([r for r in rows if r['tone']==tone],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:4]]
    selections['damage_regressions']=[r['id'] for r in sorted(rows,key=lambda r:r['metrics']['new']['visible_damage_mse']/r['metrics']['old']['visible_damage_mse']-1,reverse=True)[:5]]
    selections['normal_harm']=[r['id'] for r in sorted(rows,key=lambda r:r['metrics']['new']['normal_mae']-r['metrics']['old']['normal_mae'],reverse=True)[:5]]
    selections['damage_gains']=[r['id'] for r in sorted(rows,key=lambda r:r['metrics']['old']['visible_damage_mse']-r['metrics']['new']['visible_damage_mse'],reverse=True)[:5]]
    selections['largest_remaining_error']=[r['id'] for r in sorted(rows,key=lambda r:r['metrics']['new']['visible_damage_mse'],reverse=True)[:5]]
    selected=list(dict.fromkeys(x for ids in selections.values() for x in ids));write(OUT/'review_selection.json',dict(rules=selections,unique=selected))
    reviewcards=[];byid={r['id']:r for r in p['cases']}
    for cid in selected:
        c=byid[cid];d=OUT/cid;union=mask(d/'old_mask.png')|mask(d/'new_mask.png');h,w=union.shape;side=min(256,h,w)
        xs=list(range(0,w-side+1,max(1,side//2)))+[w-side];ys=list(range(0,h-side+1,max(1,side//2)))+[h-side]
        _,x,y=max((int(union[y:y+side,x:x+side].sum()),x,y) for x in xs for y in ys)
        panels=([('Reference',c['target'])] if c['group']=='materials' else [])+[('Input',c['input']),('Current',d/'old.png'),('EoMT full',d/'new.png')]
        board=Image.new('RGB',(side*len(panels),side+36),'white');draw=ImageDraw.Draw(board)
        for j,(label,path) in enumerate(panels):board.paste(Image.open(path).convert('RGB').crop((x,y,x+side,y+side)),(j*side,0));draw.text((j*side+4,side+6),label,fill='black')
        board.save(d/'review_reference.png');write(d/'review_crop.json',dict(x=x,y=y,side=side,rule='max automatic mask union on overlapping256 grid, output-independent'))
        reviewcards.append(f'<h2>{cid}</h2><img loading="lazy" style="max-width:100%" src="{cid}/comparison.jpg"><br><img loading="lazy" src="{cid}/review_reference.png">')
    (OUT/'index.html').write_text('<meta charset="utf-8"><h1>全量EoMT接入SDXL LoRA修复：CFG1 / 1024</h1><p>250已知素材＋8真实图；当前混合窗口检测器与校准全量EoMT，完全相同修复模型及参数。自动掩膜，非真值输入。当前输出核验复用。</p>'+''.join(cards),encoding='utf-8')
    (OUT/'review.html').write_text('<meta charset="utf-8"><h1>预定规则视觉核查</h1>'+''.join(reviewcards),encoding='utf-8')
    write(OUT/'verification.json',dict(passed=True,outputs=516,new_inferences=258-passthrough,passthrough=passthrough,reused_baseline=258,reproduction_probes=2,all_output_input_mask_hashes=True,all_outside_mask_pixels_unchanged=True,all_metrics_recomputed=True,independent_primary_metric_checks=500,current_baseline_groups_reproduced=True,review_count=len(selected)))
    print(json.dumps(dict(groups=groups,review_count=len(selected)),ensure_ascii=False),flush=True)
def report():
    p=read(OUT/'protocol.json');a=read(OUT/'analysis.json');v=read(OUT/'verification.json');review=read(OUT/'visual_review.json');assert v['passed'] and set(review['notes'])==set(read(OUT/'review_selection.json')['unique'])
    text=['# 全量EoMT接入SDXL修复评测（2026-11-15）','','## 结论','',review['conclusion'],'','## 范围与复现','','全部250素材及8真实照片，校准全量EoMT对比当前混合窗口SegFormer。使用同一原始SDXL Inpainting＋全素材LoRA，CFG1、长边1024、strength0.95、计划30步/实际28步、seed42；BF16 UNet、FP32 VAE及原尺寸掩膜内写回，无膨胀。仅更换检测掩膜，未训练或调阈值。EoMT阈值固定为'+str(p['threshold'])+'。','','复用并核验上一轮258份自动EoMT掩膜（分数与阈值逐像素一致），不是人工或真值掩膜。当前检测器258份修复通过模型、输入、掩膜、参数及输出哈希核验后复用；另重跑亮暗各一例当前掩膜修复，与缓存逐像素完全相同。候选'+str(v['new_inferences'])+'份新推理、'+str(v['passthrough'])+'份空掩膜直通。全部516份配对输出核验掩膜外原图不变，250素材两臂指标独立重算。','','250例来自反复使用的29照片来源、已知素材；10来源校准、19来源167例分列，不是250独立照片或真实破损盲测。8真实图无GT，只作视觉检查。本轮未新增6线条控制的修复评测，其检测结果见全量EoMT报告。','','## 相对当前检测器的修复误差变化','','| 范围 | 例数 | 明显破损MSE | 全破损MSE | 正常MAE | 破损改善例数 |','|---|---:|---:|---:|---:|---:|']
    for name,g in a['groups'].items():text.append(f"| {name} | {g['cases']} | {g['changes_pct']['visible_damage_mse']:+.2f}% | {g['changes_pct']['all_damage_mse']:+.2f}% | {g['changes_pct']['normal_mae']:+.2f}% | {g['counts'].get('damage_better',0)}/{g['cases']} |")
    text+=['','负值为误差降低。按图等权平均，在两臂共同的明显破损/有效破损/可信正常区域计分；不用各自预测选区作分母。正常MAE为0–255像素尺度，大量未改像素可能稀释局部误修，须结合局部检查。误差降低不等同于语义修复成功。','','## 来源不确定性','','| 范围 | 明显破损变化95%区间 | 正常MAE变化95%区间 |','|---|---:|---:|']
    for name in ('all','assessment','light','dark'):
        g=a['groups'][name];x=g['bootstrap']['visible_damage_mse']['relative_change_pct_95pct'];y=g['bootstrap']['normal_mae']['relative_change_pct_95pct'];text.append(f'| {name} | [{x[0]:+.2f}%, {x[1]:+.2f}%] | [{y[0]:+.2f}%, {y[1]:+.2f}%] |')
    text+=['','来源聚类重采样10000次，探索性重复开发区间，不消除选择偏差。逐来源均值、全部逐例数据见analysis.json；新增/共享/移除掩膜内明显破损SSE见region_benefit.json；残留像素归因见residual_attribution.json，阈值24不是人工语义成功标准。','','## 逐例取舍','']
    for name in ('all','assessment'):
        g=a['groups'][name];c=g['counts'];text.append(f"- {name}：破损改善{c.get('damage_better',0)}、变差{c.get('damage_worse',0)}；正常改善{c.get('normal_better',0)}、变差{c.get('normal_worse',0)}；两项均不变差{c.get('both_no_worse',0)}；破损改善但正常变差{c.get('damage_gain_normal_harm',0)}。")
    text+=['','## 视觉检查','',f"按预定规则核查{len(review['notes'])}例原像素裁片，真实图同时查看整图。参考仅用于比较，不参与推理。裁片按自动掩膜并集密度选取，不能代表整图每处变化；这是非盲定性检查。",'']
    text.extend(f'- {cid}：{note}' for cid,note in review['notes'].items())
    text+=['','[全部258例对照](../artifacts/evaluations/eomt_full_repair_cfg1_20261115/index.html) · [代表与失败案例](../artifacts/evaluations/eomt_full_repair_cfg1_20261115/review.html) · [全量统计](../artifacts/evaluations/eomt_full_repair_cfg1_20261115/analysis.json)','']
    path=ROOT/'docs/eomt_full_repair_cfg1_20261115.md';path.write_text('\n'.join(text),encoding='utf-8')
    checked=0
    for name in ('index.html','review.html'):
        for link in re.findall(r'(?:src|href)="([^"]+)"',(OUT/name).read_text(encoding='utf-8')):assert (OUT/link).exists();checked+=1
    completion=dict(completed=True,report_sha256=sha(path),outputs=516,new_inferences=v['new_inferences'],passthrough=v['passthrough'],baseline_reused=258,reproduction_probes=2,reviewed=len(review['notes']),gallery_links_verified=checked,quality_accepted=review['quality_accepted'],production_changed=False)
    write(OUT/'completion.json',completion);write(OUT/'execution.json',dict(status='completed_research_only',completed=258,total=258))
    main=read(ROOT/'docs/research_mainline.json');main['eomt_full_repair']=dict(completion,report='docs/eomt_full_repair_cfg1_20261115.md',all=a['groups']['all'],assessment=a['groups']['assessment']);write(ROOT/'docs/research_mainline.json',main)
    agents=ROOT/'AGENTS.md';txt=agents.read_text(encoding='utf-8');g=a['groups']['all'];entry=f"- Full EoMT automatic repair complete (2026-11-15): `docs/eomt_full_repair_cfg1_20261115.md`;frozen calibrated EoMT full2500 vs current mixed-window detector, same latest SDXL LoRA/CFG1/1024/.95/28steps/seed42.250material+8real,{v['new_inferences']}fresh+{v['passthrough']}passthrough,258 verified baseline reuse,2 exact reproduction probes;516 outputs/metrics/writeback verified,{len(review['notes'])}visual cases reviewed. All250 visibleMSE{g['changes_pct']['visible_damage_mse']:+.2f}%,normalMAE{g['changes_pct']['normal_mae']:+.2f}%;see report for light/dark,19source uncertainty and visual decision. Known-material repeated29source development;no real GT,training,threshold tuning,promotion or automatic extension.\n\n"
    if entry not in txt:agents.write_text(txt.replace('# Project training conventions\n\n','# Project training conventions\n\n'+entry,1),encoding='utf-8')
    print(json.dumps(completion),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['analyze','report']);args=parser.parse_args();analyze() if args.stage=='analyze' else report()
