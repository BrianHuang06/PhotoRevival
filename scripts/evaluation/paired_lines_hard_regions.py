"""Read prior native hard-region labels on the 38 project originals, preserving their roles."""
from collections import defaultdict
from paired_lines_protocol import ROOT,OUT,ARMS,read,write,sha,np
from score_paired_lines import im,mask


def run(full):
    data=ROOT/'data/work/wide_damage_hard_cases_20261118'
    lookup={r['source']:r for r in read(OUT/'eval_protocol.json')['cases'] if r['group']=='real'}
    rows=[]
    for r in read(data/'dataset.json')['items']:
        if r['id'] not in lookup:continue
        c=lookup[r['id']];cid=c['id'];assert c['sha256']==r['source_sha256'] and c['role']==r['role']
        p=data/r['paths']['labels'];assert sha(p)==r['hashes']['labels']
        x,y,X,Y=r['bbox_xyxy'];sl=np.s_[y:Y,x:X];normal=r['kind']=='normal_texture'
        lab=im(p,'L');keep=lab==int(not normal);assert keep.sum()==r['labeled_pixels']
        src=im(c['input'])[sl][keep].astype('int16')
        row={k:r[k] for k in ('key','id','role','feature','kind','labeled_pixels')}
        for a in ARMS:
            m=mask(OUT/'masks'/cid/(a+'.png'))[sl][keep]
            result=dict(selected=int(m.sum()))
            if full:
                dest=OUT/'outputs'/cid/(a+'.png');assert read(dest.with_suffix('.json'))['hash']==sha(dest)
                delta=np.abs(im(dest)[sl][keep].astype('int16')-src)
                result.update(change_sum=int(delta.sum()),strong=int((delta.max(1)>=24).sum()))
            row[a]=result
        assert (row['fusion']['selected'] if normal else r['labeled_pixels']-row['fusion']['selected'])==r['old_error']
        rows.append(row)
    groups={}
    for name,seq in [('非训练已知正常纹理',[r for r in rows if r['role']!='train' and r['kind']=='normal_texture']),('非训练已知宽裂',[r for r in rows if r['role']!='train' and r['kind']=='wide_crack']),('非训练已知宽白带',[r for r in rows if r['role']!='train' and r['kind']=='wide_white_band'])]:
        n=sum(r['labeled_pixels'] for r in seq)
        summary=dict(regions=len(seq),sources=len({r['id'] for r in seq}),pixels=n)
        for a in ARMS:
            selected=sum(r[a]['selected'] for r in seq)
            q=dict(selected_rate=selected/n,miss_rate=1-selected/n)
            if full:q.update(strong_change=sum(r[a]['strong'] for r in seq)/n,mean_change=sum(r[a]['change_sum'] for r in seq)/(3*n))
            summary[a]=q
        groups[name]=summary
    write(OUT/('real_hard_repairs.json' if full else 'real_hard_detection.json'),dict(regions=rows,groups=groups))
    return groups


if __name__=='__main__':
    import sys
    run('full' in sys.argv)
