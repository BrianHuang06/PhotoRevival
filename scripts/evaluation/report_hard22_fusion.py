"""Source-aware comparisons, case gallery and reproducible summary for the frozen endpoint."""
import json,html
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/hard22_fusion_20261119'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(name,v):(OUT/name).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
CLASS={'wide_white_band':'宽白带','wide_crack':'宽裂缝','normal_texture':'正常纹理'}
ROLE={'train':'训练回看','calibration':'原校准','heldout_current_round':'历史留出','existing_real_diagnostic_only':'实拍诊断','artefact_prior_validation':'额外历史验证'}

def hard_stats(rows):
    total=sum(r['n'] for r in rows)
    return dict(n=total,crops=len(rows),photos=len({r['id'] for r in rows}),
        **{k:sum(r[k] for r in rows)/total for k in ('previous','new','fixed')})

def subsets(rows,assessment):
    groups={k:[r for r in rows if r['group']==k] for k in ('materials','expanded','line','identity')}
    groups['assessment']=[r for r in groups['materials'] if r['source'] in assessment]
    groups['original_thin']=[r for r in groups['materials'] if (r['previous'].get('thin') or 0)>0]
    for g in ('materials','assessment','expanded'):
        for tone in ('light','dark'):groups[g+'_'+tone]=[r for r in groups[g] if r['tone']==tone]
    return groups

def detection():
    hh=read(OUT/'hard.json');dd=read(OUT/'detection.json')
    hard={};general={}
    for role in ROLE:
        hard[role]={k:hard_stats(s) for k in CLASS if (s:=[r for r in hh if r['role']==role and r['kind']==k])}
    for group,rs in subsets(dd,assessment()).items():
        vals={}
        for arm in ('previous','new','fixed'):
            def ratio(top,bot):
                denom=sum(r[arm][bot] for r in rs)
                return sum(r[arm][top] for r in rs)/denom if denom else None
            vals[arm]=dict(recall=ratio('hit','positive'),fpr=ratio('fp','normal'),thin=ratio('thin_hit','thin'))
        general[group]=dict(cases=len(rs),sources=len({r['source'] for r in rs}),**vals)
    result=dict(hard=hard,standard=general)
    write('detection_summary.json',result)
    return result

def assessment():
    return set(read(OUT.parent/'real_red_fusion_20261118/protocol_v2.json')['assessment_sources'])

def metric(rs,key):
    pairs=[(r['source'],r['previous'][key],r['new'][key]) for r in rs if r['previous'][key] is not None]
    if not pairs:return None
    old,new=np.array([(p,n) for _,p,n in pairs]).T
    sources=sorted({s for s,p,n in pairs})
    grouped=np.array([[sum(p for s,p,n in pairs if s==sid),sum(n for s,p,n in pairs if s==sid),sum(1 for s,p,n in pairs if s==sid)] for sid in sources])
    rng=np.random.default_rng(20261119);sample=grouped[rng.integers(len(sources),size=(10000,len(sources)))].sum(axis=1)
    ci=np.quantile((sample[:,1]-sample[:,0])/sample[:,2],[.025,.975]).tolist() if len(sources)>1 else None
    return dict(cases=len(pairs),sources=len(sources),previous=float(old.mean()),new=float(new.mean()),delta=float((new-old).mean()),delta95=ci,better=int((new<old).sum()),worse=int((new>old).sum()))

def main():
    ds=detection()
    if not (OUT/'scores.json').exists():return
    scores=read(OUT/'scores.json');standard=[r for r in scores if 'previous' in r]
    groups=subsets(standard,assessment())
    thin_ids={r['id'] for r in read(OUT/'detection.json') if r['group']=='materials' and r['previous']['thin']>0}
    groups['original_thin']=[r for r in standard if r['id'] in thin_ids]
    repair={k:{key:m for key in ('visible','thin','normal','sdxl','sdxl_normal') if (m:=metric(g,key))} for k,g in groups.items()}
    hard=[dict(r,source=c['source']) for c in scores for r in c['hard']]
    texture={}
    for role in ROLE:
        rr=[r for r in hard if r['role']==role and r['kind']=='normal_texture']
        if not rr:continue
        n=sum(r['n'] for r in rr)
        texture[role]=dict(n=n,sources=len({r['source'] for r in rr}),**{k:dict(change=sum(r[k]['change']*r['n'] for r in rr)/n,strong=sum(r[k]['strong'] for r in rr)/n) for k in ('previous','new')})
    write('repair_summary.json',dict(groups=repair,normal_real=texture,actual_cases=len(scores),modes=dict(Counter(r['mode'] for r in scores))))
    pct=lambda v:f'{v:.2%}'
    page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>22 个难例融合模块对照</title><style>body{max-width:1100px;margin:28px auto;padding:0 16px;font:16px/1.6 system-ui;color:#233633}img{max-width:100%;display:block}table{border-collapse:collapse}td,th{padding:5px 14px;border-bottom:1px solid #ccc}summary{cursor:pointer}article{margin:18px 0}a{color:#006155}</style><h1>加入 22 个难例后的检测与修复</h1><p>上一版为真实红标微调融合检测器。修复使用自动掩膜、相同 SDXL＋LoRA 和冻结的平滑局部选择器，生成分支使用观测纠正。两版使用原十个校准来源和相同正常区误选预算。照片角色沿用原实验。</p><h2>标注区域的检测错误</h2><p>破损行统计漏检，正常行统计误选。只对确认区域计数。额外历史验证区域在推理前根据原图和已有标注圈定。</p><table><tr><th>来源用途</th><th>类型</th><th>照片</th><th>确认像素</th><th>上一版</th><th>本版</th></tr>']
    for role,parts in ds['hard'].items():
        for k,r in parts.items():page.append(f'<tr><td>{ROLE[role]}</td><td>{CLASS[k]}</td><td>{r["photos"]}</td><td>{r["n"]:,}</td><td>{pct(r["previous"])}</td><td>{pct(r["new"])}</td></tr>')
    page.append('</table><h2>配对参考照片上的修复误差</h2><p>可见破损区计算 RGB 均方误差，正常区计算平均绝对误差，两项越低越好。先逐图计算，再按案例等权汇总；同源重复作图在区间估计时按来源成组。</p><table><tr><th>组别</th><th>可见误差 上版 → 本版</th><th>正常区误差 上版 → 本版</th></tr>')
    for k,cn in [('materials','原素材 250'),('assessment','校准以外 19 个来源'),('materials_light','亮色'),('materials_dark','暗色'),('expanded','扩展细痕 96'),('line','历史细线 6'),('identity','正常对照 24')]:
        def pair(key):
            v=repair[k].get(key)
            return (f'{v["previous"]:.4f} → {v["new"]:.4f}' if v else '—')
        page.append(f'<tr><td>{cn}</td><td>{pair("visible")}</td><td>{pair("normal")}</td></tr>')
    page.append('</table><h2>真实照片修复对照</h2><p>每排从左到右依次是破损输入、上一版完整修复、本版完整修复。真实照片缺少干净参考，破损处发生变化仅表示处理过。</p>')
    for r in scores:
        if r['group'] not in ('real','artefact'):continue
        d='results/'+r['id'];page.append(f'<details><summary>{html.escape(r["source"])} · {len(r["hard"])} 个已确认局部</summary><a href="{d}/whole.jpg"><img loading="lazy" src="{d}/whole.jpg"></a><p><a href="{d}/previous.png">上一版原尺寸</a> · <a href="{d}/new.png">本版原尺寸</a></p>')
        for h in r['hard']:
            path=f'{d}/{h["key"]}.jpg';det_path=f'detector_details/{h["key"]}.jpg';page.append(f'<p>{CLASS[h["kind"]]} · {ROLE[h["role"]]} · <a href="{det_path}">原图、标注与两版检测掩膜</a></p><a href="{path}"><img loading="lazy" src="{path}"></a>')
        page.append('</details>')
    page.append('<h2>全部难例的检测对照</h2><p>每排依次是输入、确认标注、上一版和本版。红色标破损，绿色标正常，青色是实际检测输出。</p>')
    for r in read(OUT/'hard.json'):
        path=f'detector_details/{r["key"]}.jpg'
        page.append(f'<details><summary>{r["id"]} · {CLASS[r["kind"]]} · {ROLE[r["role"]]} · {r["key"]}</summary><p>{r["n"]} 个确认像素中的错误数为 {r["previous"]} → {r["new"]}。</p><img loading="lazy" src="{path}"></details>')
    page.append('<h2>配对素材逐例对照</h2><p>局部图依次为输入、上一版、本版、干净参考。</p>')
    for r in standard:
        d='results/'+r['id']
        page.append(f'<details><summary>{r["id"]}</summary><img loading="lazy" src="{d}/compare.jpg"><p><a href="{d}/previous.png">上一版完整修复</a> · <a href="{d}/new.png">本版完整修复</a></p></details>')
    (OUT/'index.html').write_text(''.join(page)+'</html>',encoding='utf8')
if __name__=='__main__':main()
