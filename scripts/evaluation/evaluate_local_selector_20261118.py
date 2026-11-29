"""Evaluate frozen block choices at native resolution and audit saved routes."""
import sys
from html import escape
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from local_selector_20261118 import OUT,SIDE,Selector,im,read,write,sha,torch
from observation_trial_20261118 import OUT as PRIOR, BASE, cases, process
from report_contour_trial_20261118 import interval


def seam_errors(mask,route,gt,arms):
    sums={k:0. for k in arms};n=0
    for axis in (0,1):
        right=tuple(slice(1,None) if a==axis else slice(None) for a in range(2))
        left=tuple(slice(None,-1) if a==axis else slice(None) for a in range(2))
        pair=(route[right]!=route[left])&mask[right]&mask[left]
        if not pair.any():
            continue
        true=gt[right][pair].astype('int16')-gt[left][pair]
        n+=int(pair.sum())
        for k,img in arms.items():
            pred=img[right][pair].astype('int16')-img[left][pair]
            sums[k]+=float(np.abs(pred-true).sum())/3
    return n,sums


def board(folder,c,images,mask,route,whole=False):
    size=176
    overview=images.copy()
    overlay=images['Input'].copy()
    for support,color in ((mask&~route,[12,220,218]),(route,[255,104,33])):
        overlay[support]=np.rint(.35*overlay[support]+.65*np.array(color)).astype('uint8')
    overview['Route']=overlay
    density=mask.astype('float32')
    # Fixed crop selection emphasises candidate disagreement inside the mask.
    density*=1+np.abs(images['Inverse'].astype('int16')-images['SDXL']).mean(2)
    k=min(size,*mask.shape)
    cy,cx=np.unravel_index(cv2.boxFilter(density,-1,(k,k)).argmax(),mask.shape)
    x=int(np.clip(cx-k//2,0,mask.shape[1]-k));y=int(np.clip(cy-k//2,0,mask.shape[0]-k))
    height=2*size+22 if whole else size+22
    canvas=Image.new('RGB',(size*len(overview),height),'white');draw=ImageDraw.Draw(canvas)
    for j,(name,pix) in enumerate(overview.items()):
        a=Image.fromarray(pix)
        if whole:
            thumb=a.copy();thumb.thumbnail((size,size))
            canvas.paste(thumb,(j*size,0))
        top=size if whole else 0
        canvas.paste(a.crop((x,y,x+k,y+k)),(j*size,top))
        draw.text((j*size+4,top+size+2),name,fill='black')
    canvas.save(folder/(c['id']+'_board.jpg'),quality=92)


def eval_cases(group):
    if group!='original_auto':
        yield from cases(group)
        return
    for c in cases('original'):
        d=BASE/'fusion_repair_cfg1_20261116'/('material_'+c['id'])
        yield dict(c,mask=d/'fusion_mask.png',base=d/'fusion.png',record=d/'fusion.json')


def run(group,selector):
    folder=OUT/group;folder.mkdir(exist_ok=True)
    hist={r['id']:r for r in read(PRIOR/(group+'_metrics.json'))} if group!='original_auto' else {}
    rows=[]
    for c in eval_cases(group):
        old=hist.get(c['id'])
        y=im(c['input']);mask=im(c['mask'],'L')>0;base=im(c['base'])
        meta=read(c['record']) if 'record' in c else c
        assert sha(c['base'])==meta['output_sha256']
        if 'mask_sha256' in meta:
            assert sha(c['mask'])==meta['mask_sha256']
        if group=='original_auto':
            assert sha(c['input'])==meta['input_sha256']
        if old:
            assert meta['output_sha256']==old['base_sha256']
        assert np.array_equal(y[~mask],base[~mask])
        out,route,inverse,layout,picks=selector.apply(y,mask,base)
        assert not route[~mask].any() and np.array_equal(out[~mask],y[~mask])
        route_path=folder/(c['id']+'_sdxl.png')
        Image.fromarray(route.astype('uint8')*255).save(route_path)
        if old:
            with np.load(PRIOR/group/(c['id']+'.npz')) as cache:
                assert np.array_equal(np.flatnonzero(mask),cache['index'])
                assert np.array_equal(inverse[mask],cache['inverse'])
                corrected=y.copy();corrected[mask]=cache['corrected']
        else:
            corrected,verify_inverse,_,_=process(y,mask,base)
            assert np.array_equal(inverse,verify_inverse)
        restored=inverse.copy()
        disk=im(route_path,'L')>0
        restored[disk]=base[disk]
        assert np.array_equal(restored,out)
        row=dict(id=c['id'],source=c['source'],tone=c['tone'],selected=int(mask.sum()),sdxl_pixels=int(route.sum()),
                 blocks=len(picks),sdxl_blocks=int(picks.sum()),route_sha256=sha(route_path))
        images=dict(Input=y,Inverse=inverse,SDXL=base,Selector=out)
        if group=='real':
            dest=folder/(c['id']+'.png')
            Image.fromarray(out).save(dest)
            assert np.array_equal(im(dest),restored)
            row['output_sha256']=sha(dest)
        else:
            gt=im(c['target']);images['Reference']=gt
            visible=im(c['visible'],'L')>0
            normal=im(c['alpha'],'L')==0
            if 'trusted_reference' in c:
                normal&=im(c['trusted_reference'],'L')>0
            arms=dict(inverse=inverse,sdxl=base,opacity=corrected,selector=out)
            row['metrics']={}
            for k,img in arms.items():
                diff=img.astype('int16')-gt
                row['metrics'][k]=dict(visible=float((diff[visible].astype(float)**2).mean()) if visible.any() else None,
                                       normal=float(np.abs(diff[normal]).mean()) if normal.any() else None)
            for arm,old_arm in ([('inverse','inverse'),('sdxl','base'),('opacity','corrected')] if old else []):
                for name,old_name in [('normal','normal_mae'),('visible','visible')]:
                    v=row['metrics'][arm][name]
                    if v is not None:
                        assert np.isclose(v,old['metrics'][old_arm][old_name],rtol=2e-6,atol=1e-7)
            if group=='original_auto':
                assert np.isclose(row['metrics']['sdxl']['visible'],meta['metrics']['visible_damage_mse'],rtol=2e-5)
            row['oracle']=row['metrics']['inverse']['visible']
            row['beneficial_switches']=row['harmful_switches']=0
            if visible.any() and layout is not None:
                keep=visible[mask]
                d=gt[mask][keep].astype(float)
                gains=((inverse[mask][keep]-d)**2-(base[mask][keep]-d)**2).mean(1)
                delta=np.bincount(layout[0][keep],weights=gains,minlength=len(picks))
                row['oracle']-=float(delta.clip(0).sum()/visible.sum())
                row['beneficial_switches']=int(((delta>0)&picks).sum())
                row['harmful_switches']=int(((delta<0)&picks).sum())
            row['seam_pairs'],row['seam_sums']=seam_errors(mask&(visible|normal),route,gt,arms)
        board(folder,c,images,mask,route,group=='real')
        rows.append(row)
    write(OUT/(group+'.json'),rows)
    print(group,len(rows),flush=True)


def stats(rows):
    totals={k:sum(r[k] for r in rows) for k in ('blocks','sdxl_blocks','selected','sdxl_pixels')}
    totals['n']=len(rows)
    if 'metrics' not in rows[0]:
        return totals
    for key in ('visible','normal'):
        valid=[r for r in rows if r['metrics']['inverse'][key] is not None]
        if not valid:
            continue
        scores={arm:np.array([r['metrics'][arm][key] for r in valid]) for arm in valid[0]['metrics']}
        diff=scores['selector']-scores['inverse']
        item=dict(means={arm:float(v.mean()) for arm,v in scores.items()},n=len(valid),
                  ci=interval(valid,diff),wins_ties_losses=[int((diff<0).sum()),int((diff==0).sum()),int((diff>0).sum())])
        if key=='visible':
            item['oracle']=float(np.mean([r['oracle'] for r in valid]))
        totals[key]=item
    totals['beneficial_switches']=sum(r['beneficial_switches'] for r in rows)
    totals['harmful_switches']=sum(r['harmful_switches'] for r in rows)
    n=sum(r['seam_pairs'] for r in rows)
    totals['seam_pairs']=n
    if n:
        totals['seam_gradient_mae']={k:sum(r['seam_sums'][k] for r in rows)/n for k in rows[0]['seam_sums']}
    return totals


def report(groups):
    summary={}
    html=['<!doctype html><html lang="zh-CN"><meta charset=utf-8><title>局部选择器对照</title>',
          '<style>body{max-width:1200px;margin:36px auto;font:17px system-ui;color:#283730}details{margin:10px}summary{cursor:pointer}img{max-width:100%}a{color:#136653}</style>',
          '<h1>反演与 SDXL 的局部选择</h1><p>每例依次展示受损原图、单独反演、单独 SDXL 和学习选择的输出。合成样本另附参考图。末列中，橙色表示使用 SDXL，青色表示使用反演。真实照片同时展示全图缩略图和原尺寸局部。</p>']
    for group,label in [('real','真实照片，自动／红标'),('original','原素材 250 例，给定掩膜'),('original_auto','原素材 250 例，自动掩膜'),('expanded','细痕扩展与正常对照'),('stress','新形状和颜色')]:
        rows=groups[group]
        summary[group]=dict(all=stats(rows))
        strata=sorted({r['tone'] for r in rows}) if group!='real' else ['new_auto','red_only']
        for key in strata:
            summary[group][key]=stats([r for r in rows if r['tone']==key or r['id'].endswith(key)])
        html.append(f'<details><summary><b>{label}</b></summary>')
        for r in rows:
            cid=escape(r['id']);extra=f' · <a href="{group}/{cid}.png">选择器修复整图</a>' if group=='real' else ''
            html.append(f'<details><summary>{cid} · {r["sdxl_blocks"]}/{r["blocks"]} 块选择 SDXL</summary><img loading="lazy" src="{group}/{cid}_board.jpg">{extra}</details>')
        html.append('</details>')
    html.append('</html>')
    page='\n'.join(html)
    import re
    assert all((OUT/url).is_file() for url in re.findall('(?:src|href)="([^"]+)"',page))
    (OUT/'index.html').write_text(page,encoding='utf8')
    write(OUT/'summary.json',summary)


if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(2)
    selector=Selector()
    for group in (sys.argv[1:] or ('real','original','expanded','stress','original_auto')):
        run(group,selector)
    groups=('original','expanded','stress','real','original_auto')
    if all((OUT/(k+'.json')).exists() for k in groups):
        report({k:read(OUT/(k+'.json')) for k in groups})
