"""Summarize paired outputs and verify on-disk sparse/full reconstructions."""
from pathlib import Path
import html
import numpy as np
from observation_trial_20261118 import BASE, OUT, cases, im, read, write, sha

groups=('original','expanded','stress','real')
arms=('input','base','inverse','corrected','blend','oracle')
def summarize(rows,key):
    valid=[r for r in rows if r['metrics']['base'][key] is not None]
    if not valid:return {}
    values=np.array([[r['metrics'][a][key] for a in arms] for r in valid])
    sources=np.array([r['source'] for r in valid])
    clusters=[values[sources==s] for s in sorted(set(sources))]
    sums=np.array([x.sum(0) for x in clusters])
    sizes=np.array([len(x) for x in clusters])
    draws=np.random.default_rng(20261118).integers(len(clusters),size=(5000,len(clusters)))
    means=sums[draws].sum(1)/sizes[draws].sum(1)[:,None]
    result=dict(n=len(valid),sources=len(clusters),means=dict(zip(arms,values.mean(0))),wins_base=int((values[:,3]<values[:,1]).sum()),wins_inverse=int((values[:,3]<values[:,2]).sum()),ties_base=int((values[:,3]==values[:,1]).sum()))
    if len(clusters)>=10:
        for j,name in [(1,'base'),(2,'inverse')]:
            result['delta_ci_vs_'+name]=np.percentile(means[:,3]-means[:,j],[2.5,97.5]).tolist()
    return result

def main():
    summary={};cards=[];count=0
    for group in groups:
        rows=read(OUT/(group+'_metrics.json'))
        configs=list(cases(group))
        assert len(configs)==len(rows)=={'original':250,'expanded':120,'stress':6,'real':76}[group]
        for r,c in zip(rows,configs):
            assert r['id']==c['id']
            folder=OUT/group
            m=im(c['mask'],'L')>0
            with np.load(folder/(r['id']+'.npz')) as patch:
                assert np.array_equal(np.flatnonzero(m),patch['index'])
                for arm in ['corrected','inverse','blend']:
                    assert patch[arm].shape==(int(m.sum()),3) and patch[arm].dtype==np.uint8
                if group in ('real','stress'):
                    full=im(folder/(r['id']+'_corrected.png'))
                    assert np.array_equal(full[m],patch['corrected']) and np.array_equal(full[~m],im(c['input'])[~m])
            if group!='real':
                y=im(c['input']);base=im(c['base']);clean=im(c['target'])
                visible=im(c.get('visible',c['mask']),'L')>0
                if visible.any():
                    with np.load(folder/(r['id']+'.npz')) as patch:
                        for arm in ['base','corrected','inverse','blend']:
                            val=base.copy()
                            if arm!='base': val[m]=patch[arm]
                            assert abs(float(np.mean((val[visible].astype('float64')-clean[visible])**2))-r['metrics'][arm]['visible'])<.0003
            view=f"{group}/{r['id']}.jpg"
            assert (OUT/view).exists()
            link=f'<a href="{group}/{r["id"]}_corrected.png">原尺寸纠正图</a>' if group in ('real','stress') else ''
            cards.append(f'<article data-group="{group}"><b>{html.escape(r["id"])}</b> {link}<br><img loading="lazy" src="{view}"></article>')
            count+=1
        if group!='real':
            summary[group]={key:summarize(rows,key) for key in rows[0]['metrics']['base']}
            for tone in ('light','dark','identity'):
                subset=[r for r in rows if r['tone']==tone]
                if subset:summary[group][tone]=summarize(subset,'normal_mae' if tone=='identity' else 'visible')
    write(OUT/'summary.json',summary)
    write(OUT/'verification.json',dict(records=count,all_reconstructed_visible_metrics_pass=True,all_sparse_masks_match=True,all_full_resolution_outputs_checked=True))
    table=[]
    for group,desc in [('original','250份原素材 · 指定可见区域'),('expanded','96例扩展 · 自动掩膜'),('stress','6例新形状与颜色 · 指定可见区域')]:
        row=summary[group]['visible']
        table.append('<tr><td>'+desc+'</td>'+''.join(f'<td>{row["means"][a]:.2f}</td>' for a in arms)+'</tr>')
    page='''<!DOCTYPE html><meta charset="utf-8"><title>半透明划痕修复对照</title><style>body{font:16px system-ui;max-width:1280px;margin:auto;padding:22px;color:#20262c}article{margin:28px 0}img{max-width:100%}table{border-collapse:collapse}th,td{padding:6px 12px;border:1px solid #ddd;text-align:right}</style><h1>半透明划痕观测纠正</h1><p>表中为可见破损像素的逐图平均均方误差，越低越好。真值反演一列使用合成参数，仅供诊断。</p><table><tr><th>分组</th><th>输入</th><th>SDXL</th><th>单独反演</th><th>SDXL＋纠正</th><th>简单混合</th><th>真值反演</th></tr>'''+''.join(table)+'''</table><p>局部图从左到右为受损输入、SDXL、单独反演、SDXL＋纠正、参考图。真实照片只有前四列。裁片取掩膜最密集处，空掩膜不修改。</p><select id="group"><option value="real">38张真实照片，两种掩膜</option><option value="stress">6例新颜色与形状</option><option value="original">250例原素材</option><option value="expanded">96例扩展及24个无新增破损对照</option></select>'''+''.join(cards)+'''<script>const s=document.querySelector('select');function run(){document.querySelectorAll('article').forEach(x=>x.hidden=x.dataset.group!==s.value)}s.onchange=run;run()</script>'''
    (OUT/'index.html').write_text(page,encoding='utf8')
    for g in summary:
        for k in ('visible','texture','edge_mae','normal_mae','light','dark','low_alpha','mid_alpha','high_alpha'):
            r=summary[g].get(k)
            if r:print(g,k,r['n'],[round(r['means'][a],3) for a in arms],r['wins_base'],r['wins_inverse'],r.get('delta_ci_vs_base'))
if __name__=='__main__':main()
