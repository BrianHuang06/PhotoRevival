"""Paired end-to-end scoring, damage attribution, source-clustered uncertainty."""
from collections import Counter, defaultdict
from pathlib import Path
import time
from paired_lines_protocol import DATA,OUT,BASE,RED,INTEGRATED,ROOT,ARMS,sha,read,write,np,Image,cv2


def im(p,mode='RGB'):return np.asarray(Image.open(p).convert(mode))
def mask(p):return im(p,'L')>0


def inputs(c,thin,real):
    g=c['group'];v=n=tm=target=None
    if g in ('materials','expanded','identity'):
        v=mask(c['mask'] if g=='materials' else c['visible'])
        n=(im(c['alpha'],'L')==0)&mask(c['trusted_reference'])
        target=im(c['target'])
        tm=v&mask(thin[c['id']]) if g=='materials' else v
    elif g=='line':
        v=mask(c['mask']);n=mask(c['normal']);tm=v
        target=im(Path(c['input']).with_name('clean.png'))
    elif g=='real':v=mask(real[c['source']]['paths']['positive_mask'])
    elif g=='artefact_scratch':
        assert sha(c['label'])==c['label_sha256']
        lab=im(c['label'],'L');v=lab==4;n=lab==0
    return target,v,n,tm


def mae(x,m,power=1):
    if not m.any():return None
    a=x[m].astype('float64')
    return float((np.square(a) if power==2 else np.abs(a)).mean())


def score(c,thin,real,old):
    cid=c['id'];g=c['group']
    y=im(c['input']);md=OUT/'masks'/cid;d=OUT/'outputs'/cid
    target,v,n,tm=inputs(c,thin,real)
    masks=read(md/'record.json')
    assert masks['input']==c['sha256']==sha(c['input'])
    row={k:c[k] for k in ['id','source','group','role','tone'] if k in c}
    panels=[y]
    for arm in (*ARMS,'candidate_fixed'):
        mp=md/(arm+'.png');assert sha(mp)==masks['hashes'][arm]
        m=mask(mp);s=dict(selected=int(m.sum()))
        if v is not None:s.update(visible_n=int(v.sum()),miss=int((v&~m).sum()))
        if n is not None:s.update(normal_n=int(n.sum()),fp=int((n&m).sum()))
        if tm is not None:s.update(thin_n=int(tm.sum()),thin_hit=int((tm&m).sum()))
        row[arm]=s
        if arm=='candidate_fixed':continue
        rr=read(d/(arm+'.json'));out=d/(arm+'.png')
        assert rr['hash']==sha(out) and rr['input']==c['sha256'] and rr['mask']==sha(mp)
        a=im(out);s['mode']=rr['mode']
        assert np.array_equal(y[~m],a[~m])
        dx=a.astype('int16')-y
        s['changed']=int(np.any(dx!=0,2).sum());s['strong_changes']=int((np.abs(dx).max(2)>=24).sum())
        if g=='artefact_scratch':s['normal_change']=mae(dx,n);s['normal_strong']=int(((np.abs(dx).max(2)>=24)&n).sum())
        if target is not None:
            delta=a.astype('int16')-target;rem=np.abs(delta).max(2)>=24
            s.update(visible=mae(delta,v,2),normal=mae(delta,n),thin=mae(delta,tm,2),selected_residual=int((m&v&rem).sum()),missed_residual=int((~m&v&rem).sum()),harm=int((n&rem).sum()))
            if arm=='fusion':
                hist=old[cid]['metrics']['Smooth']
                for k in ['visible','normal']:assert s[k]==hist[k],(cid,k,s[k],hist[k])
            if arm in ('fusion','candidate'):panels.append(a)
    if target is not None:
        panels.append(target);w=min(160,min(y.shape[:2]))
        gap=np.abs(y.astype('int16')-target).mean(2)
        mass=gap*(v if v.any() else 1)
        if not v.any():mass=np.max(np.abs(panels[2].astype('int16')-y),2)
        field=cv2.boxFilter(mass.astype('float32'),-1,(w,w));yy,xx=np.unravel_index(field.argmax(),field.shape)
        x=int(np.clip(xx-w//2,0,y.shape[1]-w));yy=int(np.clip(yy-w//2,0,y.shape[0]-w))
        parts=[z[yy:yy+w,x:x+w] for z in panels]
        Image.fromarray(np.hstack(parts)).save(d/'paired.jpg',quality=94)
    return row


def stats(rows):
    pr=read(OUT/'eval_protocol.json')
    groups={'原素材250':[r for r in rows if r['group']=='materials'],
            '未校准19来源':[r for r in rows if r['group']=='materials' and r['source'] in pr['assessment']],
            '亮色':[r for r in rows if r['group']=='materials' and r.get('tone')=='light'],
            '暗色':[r for r in rows if r['group']=='materials' and r.get('tone')=='dark'],
            '原素材含细线':[r for r in rows if r['group']=='materials' and r['fusion']['thin_n']>0],
            '扩展96':[r for r in rows if r['group']=='expanded'],
            '原样24':[r for r in rows if r['group']=='identity'],
            '历史细线6':[r for r in rows if r['group']=='line'],
            '公开划痕局部':[r for r in rows if r['group']=='artefact_scratch']}
    for role in sorted({r['role'] for r in rows if r['group']=='real'}):
        groups[role]=[r for r in rows if r.get('role')==role]
    result={}
    for name,grp in groups.items():
        if not grp:continue
        out=dict(n=len(grp),sources=len({r['source'] for r in grp}));result[name]=out
        for arm in (*ARMS,'candidate_fixed'):
            rr=[r[arm] for r in grp];total=lambda k:sum(r.get(k,0) for r in rr)
            def rate(k,d):return total(k)/total(d) if total(d) else None
            out[arm]=dict(miss=rate('miss','visible_n'),fpr=rate('fp','normal_n'),thin_recall=rate('thin_hit','thin_n'),labeled=total('visible_n'))
            if arm=='candidate_fixed':continue
            for k in ('visible','normal','thin','normal_change'):
                z=[r[k] for r in rr if r.get(k) is not None]
                out[arm][k]=float(np.mean(z)) if z else None
            if 'harm' in rr[0]:
                out[arm].update(harm=rate('harm','normal_n'),selected_residual=rate('selected_residual','visible_n'),missed_residual=rate('missed_residual','visible_n'))
        for base in ('fusion','control'):
            comparison={};out['vs_'+base]=comparison
            for label,num,den in [('miss','miss','visible_n'),('normal_fpr','fp','normal_n'),('thin_recall','thin_hit','thin_n'),('normal_harm','harm','normal_n')]:
                pairs=[r for r in grp if num in r[base] and r[base].get(den,0)>0]
                if not pairs:continue
                sources=sorted({r['source'] for r in pairs})
                totals=np.array([[sum(r['candidate'][num]-r[base][num] for r in pairs if r['source']==s),sum(r[base][den] for r in pairs if r['source']==s)] for s in sources],dtype='float64')
                ix=np.random.default_rng(20261125).integers(0,len(totals),(10000,len(totals)))
                draws=totals[ix].sum(1)
                comparison[label]=dict(delta=float(totals[:,0].sum()/totals[:,1].sum()),ci=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist())
            for k in ('visible','normal','thin'):
                paired=[(r['source'],r['candidate'][k]-r[base][k]) for r in grp if r[base].get(k) is not None]
                if not paired:continue
                clusters=defaultdict(list)
                for src,delta in paired:clusters[src].append(delta)
                sizes=np.array([len(z) for z in clusters.values()]);sums=np.array([sum(z) for z in clusters.values()])
                draw=np.random.default_rng(20261125).integers(0,len(sizes),(10000,len(sizes)))
                ci=np.quantile(sums[draw].sum(1)/sizes[draw].sum(1),[.025,.975]).tolist()
                comparison[k]=dict(delta=float(sums.sum()/sizes.sum()),ci=ci,better=sum(d<0 for s,d in paired),worse=sum(d>0 for s,d in paired))
            jointly=Counter()
            for r in grp:
                if r[base].get('visible') is None:continue
                v=r['candidate']['visible']-r[base]['visible'];n=r['candidate']['normal']-r[base]['normal']
                jointly['both_no_worse' if v<=0 and n<=0 else 'damage_better_normal_worse' if v<0 else 'damage_worse_normal_better' if n<0 else 'other_regression']+=1
            comparison['joint']=dict(jointly)
    return result


def main():
    pr=read(OUT/'eval_protocol.json');cases=pr['cases']+read(OUT/'plate_lock.json')['cases']
    thin={r['id']:r['thin'] for r in read(BASE/'thin_expansion_20261116/v2/morphology_inventory.json')}
    real={r['id']:r for r in read(ROOT/'data/work/real_whole_red_20261118/v2/dataset.json')['items']}
    old={}
    for g in ('material_fusion','thin_fusion','line_fusion'):
        for r in read(INTEGRATED/(g+'.json')):
            old[('material_' if g.startswith('material') else '')+r['id']]=r
    pending=list(cases);scores={}
    while pending:
        before=len(pending)
        for c in pending.copy():
            d=OUT/'outputs'/c['id']
            if not (d/'candidate.json').exists():continue
            dest=d/'score.json'
            if not dest.exists():write(dest,score(c,thin,real,old))
            scores[c['id']]=read(dest);pending.remove(c)
        if before==len(pending):time.sleep(10)
        else:write(OUT/'score_progress.json',dict(completed=len(scores),total=len(cases)))
    rows=[scores[c['id']] for c in cases]
    write(OUT/'per_case.json',rows);write(OUT/'summary.json',stats(rows))


if __name__=='__main__':main()
