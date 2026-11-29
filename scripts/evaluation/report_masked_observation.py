"""Read native outputs and summarize source-paired changes in damage and contours."""
from collections import defaultdict
from pathlib import Path
from html import escape
import sys

from evaluate_masked_observation import OUT,BASE,PREVIOUS,ARMS,core,metrics,sha,read,write,np,Image,cv2
from PIL import ImageDraw


def paired(rows,key,base):
    by_source=defaultdict(list)
    for c in rows:
        if c['hint'][key] is not None:
            by_source[c['source']].append(c['hint'][key]-c[base][key])
    if not by_source:return None
    clusters=[by_source[s] for s in sorted(by_source)]
    sums=np.array([sum(x) for x in clusters]);sizes=np.array([len(x) for x in clusters])
    draw=np.random.default_rng(27).integers(0,len(sizes),(10000,len(sizes)))
    sample=sums[draw].sum(1)/sizes[draw].sum(1)
    return dict(mean=float(sums.sum()/sizes.sum()),ci=np.quantile(sample,[.025,.975]).tolist(),
                better=sum(d<0 for x in clusters for d in x),worse=sum(d>0 for x in clusters for d in x))


def summarize(cases):
    rows=[]
    for c in cases:
        if 'target' not in c:continue
        d=OUT/'outputs'/c['id'];r={k:c[k] for k in ('id','source','tone','group')}
        inp=core.rgb(c['input']);r['input']=metrics(c,inp,inp,core.mask(c['mask']))
        for arm in ARMS:
            path=d/(arm+'.png');record=read(path.with_suffix('.json'))
            assert record['hash']==sha(path)
            r[arm]=record['metrics']
        rows.append(r)
    write(OUT/'scored.json',rows)
    grouped={'原250':[r for r in rows if r['group']=='materials'],'扩展96':[r for r in rows if r['group']=='expanded']}
    grouped.update({k:[r for r in grouped['原250'] if r['tone']==tone] for k,tone in [('原亮125','light'),('原暗125','dark')]})
    grouped['原含细线']=[r for r in grouped['原250'] if r['old']['thin_n']]
    z={}
    for name,subset in grouped.items():
        s=dict(n=len(subset),sources=len(set(r['source'] for r in subset)))
        for key in ('mse','residual','thin','contour','visible_contour'):
            s[key]={}
            for a in ('input',*ARMS):
                vals=[r[a][key] for r in subset if r[a][key] is not None]
                s[key][a]=float(np.mean(vals)) if vals else None
            for a in ('old','zero'):s[key]['vs_'+a]=paired(subset,key,a)
        for a in ('old','zero'):
            valid=[r for r in subset if r[a]['visible_contour'] is not None]
            s['joint_vs_'+a]=dict(n=len(valid),better_damage_preserve_contour=sum(r['hint']['mse']<r[a]['mse'] and r['hint']['visible_contour']<=r[a]['visible_contour'] for r in valid))
        z[name]=s
    write(OUT/'summary.json',z)
    return z


def review(cases):
    focus=read(PREVIOUS/'visual_focus.json');focus.update(read(PREVIOUS/'plate_lock.json')['focus'])
    sites=read(BASE/'real_blind_contours_20261125/sites.json')
    predictions=read(BASE/'real_blind_contours_20261125/predictions.json')
    by_id=defaultdict(list)
    project_ids={c['source']:c['id'] for c in cases if c['group']=='real'}
    for site,p in zip(sites,predictions):
        assert site['i']==p['i']
        if p['state']!='ungradable':by_id[project_ids[site['id']]].append((site['box'],p['structure']))
    panels=[];keys=[];manifest=[];real_comparisons=[]
    for c in cases:
        if 'target' in c:continue
        cid=c['id'];d=OUT/'outputs'/cid;inp=core.rgb(c['input'])
        images=[inp]+[core.rgb(d/(arm+'.png')) for arm in ARMS]
        m=core.mask(c['mask'])
        for arm,im in zip(ARMS,images[1:]):
            assert sha(d/(arm+'.png'))==read(d/(arm+'.json'))['hash'] and np.array_equal(inp[~m],im[~m])
        # Find inter-model change independently of labels and inspect alongside fixed sites.
        diff=np.abs(images[3].astype('int16')-images[1]).mean(-1).astype('float32')
        def changed_pixels(a,b):
            error=np.abs(a.astype('int16')-b)
            return dict(any=int(np.any(error>0,axis=2).sum()),strong=int((error.max(2)>=24).sum()))
        real_comparisons.append(dict(id=cid,group=c['group'],selected=int(m.sum()),
            old_hint=changed_pixels(images[1],images[3]),zero_hint=changed_pixels(images[2],images[3])))
        h,w=m.shape;s=min(144,h,w)
        smooth=cv2.boxFilter(diff,-1,(s,s));y,x=np.unravel_index(smooth.argmax(),smooth.shape)
        xx,yy=int(np.clip(x-s//2,0,w-s)),int(np.clip(y-s//2,0,h-s))
        boxes=list(by_id[cid])
        if cid in focus:boxes.append((focus[cid]['box'],focus[cid]['feature']))
        boxes.append(([xx,yy,s,s],'两版差异最大局部' if diff.any() else '整图与旧版相同'))
        for j,(b,desc) in enumerate(boxes):
            xx,yy,s=b[:3];tag=f'{cid}_{j}'
            order=np.random.default_rng(int.from_bytes(tag.encode(),'little')).permutation(3).tolist()
            parts=[images[0]]+[images[1+k] for k in order]
            panel=Image.new('RGB',(640,181),'white');pen=ImageDraw.Draw(panel)
            for k,img in enumerate(parts):
                thumb=Image.fromarray(img).crop((xx,yy,xx+s,yy+s)).resize((160,160))
                panel.paste(thumb,(k*160,21));pen.text((k*160+2,2),tag+' '+['src','A','B','C'][k],fill='black')
            panels.append(panel);keys.append(dict(tag=tag,order=[ARMS[k] for k in order]))
            region=np.s_[yy:yy+s,xx:xx+s]
            manifest.append(dict(tag=tag,desc=desc,box=b,selected=int(m[region].sum()),
                old_hint=changed_pixels(images[1][region],images[3][region]),
                zero_hint=changed_pixels(images[2][region],images[3][region]),
                old_hint_same=bool(np.array_equal(images[1],images[3]))))
    for i in range(0,len(panels),6):
        run=panels[i:i+6];board=Image.new('RGB',(640,len(run)*181),'white')
        for j,panel in enumerate(run):board.paste(panel,(0,j*181))
        board.save(OUT/f'review_{i:03}.jpg',quality=95)
    write(OUT/'review_locations.json',manifest);write(OUT/'review_key.json',keys)
    write(OUT/'real_comparisons.json',real_comparisons)


def synthetic_examples(cases):
    cases_by_id={r['id']:r for r in cases}
    scores=read(OUT/'scored.json')
    panels=[]
    for group,tone in [('materials','light'),('materials','dark'),('expanded','light'),('expanded','dark')]:
        subset=sorted((r for r in scores if r['group']==group and r['tone']==tone and r['old']['mse'] is not None),
                      key=lambda r:r['hint']['mse']-r['zero']['mse'])
        for i in (0,len(subset)//2,-1):
            r=subset[i];cid=r['id'];c=cases_by_id[cid];d=OUT/'outputs'/cid
            source=core.rgb(c['input']);target=core.rgb(c['target'])
            ims=[source]+[core.rgb(d/(a+'.png')) for a in ARMS]+[target]
            m=core.mask(c['mask']);h,w=m.shape;s=min(160,h,w)
            diff=np.abs(ims[2].astype('int16')-ims[3]).mean(2)
            score=cv2.blur(diff.astype('float32'),(s,s))
            yy,xx=np.unravel_index(score.argmax(),score.shape)
            x=int(np.clip(xx-s//2,0,w-s));y=int(np.clip(yy-s//2,0,h-s))
            row=Image.new('RGB',(s*5,s+22),'white');pen=ImageDraw.Draw(row)
            for j,(label,pic) in enumerate(zip(('input','old','zero','hint','reference'),ims)):
                row.paste(Image.fromarray(pic[y:y+s,x:x+s]),(s*j,22))
                pen.text((s*j,3),label if j else cid,fill='black')
            panels.append(row)
    for i in range(0,len(panels),3):
        w,h=panels[i].size;board=Image.new('RGB',(w,h*3),'white')
        for j,panel in enumerate(panels[i:i+3]):board.paste(panel,(0,h*j))
        board.save(OUT/f'synthetic_{i:02}.jpg',quality=96)


def gallery(cases):
    page=['<!doctype html><meta charset="utf-8"><title>划痕内部线索实验</title><h1>原图、掩膜和三版修复</h1><p>合成照片为精确掩膜的 SDXL 输出；真实照片为旧检测器、反演、SDXL 与平滑选择器的完整输出。</p>']
    for g in ('materials','expanded','real','fresh','fresh_crack'):
        page+=['<details><summary>'+dict(materials='原素材 250',expanded='扩展细痕 96',real='项目真实照片 38',fresh='历史馆藏照片 39',fresh_crack='裂片扫描 4')[g]+'</summary><ol>']
        for c in cases:
            if c['group']!=g:continue
            cid=c['id'];links=[(Path(c['input']).as_uri(),'受损输入'),(Path(c['mask']).as_uri(),'掩膜')]
            if 'target' in c:links.append((Path(c['target']).as_uri(),'合成前参考'))
            links.extend((f'outputs/{cid}/{a}.png',v) for a,v in zip(ARMS,['旧 LoRA','线索置零','真实线索']))
            page.append('<li>'+escape(cid)+'　'+' · '.join('<a href="'+escape(url)+'">'+label+'</a>' for url,label in links)+'</li>')
        page.append('</ol></details>')
    (OUT/'index.html').write_text('\n'.join(page),encoding='utf8')


if __name__=='__main__':
    cases=read(OUT/'protocol.json')['cases']
    summarize(cases)
    synthetic_examples(cases)
    if 'exact' not in sys.argv:review(cases);gallery(cases)
