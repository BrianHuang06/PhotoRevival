"""Source-level readout and navigable native resolution gallery."""
from collections import Counter
from html import escape
from pathlib import Path
from paired_lines_protocol import OUT,ROOT,BASE,DATA,RED,ARMS,read,write,sha,np,Image
from score_paired_lines import inputs,mask,stats

DOC=ROOT/'docs/paired_lines_fusion_20261125.md'
NAMES={'fusion':'旧融合','control':'等步数对照','candidate':'同窗标注'}


def detector():
    rows=read(OUT/'eval_protocol.json')['cases']
    thin={r['id']:r['thin'] for r in read(BASE/'thin_expansion_20261116/v2/morphology_inventory.json')}
    real={r['id']:r for r in read(ROOT/'data/work/real_whole_red_20261118/v2/dataset.json')['items']}
    data=[]
    for c in rows:
        d=OUT/'masks'/c['id']
        if not (d/'record.json').exists():continue
        target,v,n,tm=inputs(c,thin,real)
        row={k:c[k] for k in ('id','group','source','tone','role') if k in c}
        for arm in (*ARMS,'candidate_fixed'):
            m=mask(d/(arm+'.png'));s={}
            if v is not None:s.update(miss=int((~m&v).sum()),visible_n=int(v.sum()))
            if n is not None:s.update(fp=int((m&n).sum()),normal_n=int(n.sum()))
            if tm is not None:s.update(thin_hit=int((m&tm).sum()),thin_n=int(tm.sum()))
            row[arm]=s
        data.append(row)
    write(OUT/'detector_readout.json',dict(count=len(data),groups=stats(data)))
    by_source={r['source']:r for r in rows if r['group']=='real'}
    transfer=[]
    for r in read(DATA/'annotations.json'):
        c=by_source[r['id']];d=OUT/'masks'/c['id']
        if not (d/'record.json').exists():continue
        assert c['sha256']==r['sha256']
        x,y=r['window'];lab=np.asarray(Image.open(DATA/r['key']/'labels.png'))
        result=dict(id=r['key'],positive=r['positive'],normal=r['normal'])
        for a in ARMS:
            m=mask(d/(a+'.png'))[y:y+512,x:x+512]
            result[a]=dict(hit=int((m&(lab==1)).sum()),fp=int((m&(lab==0)).sum()))
        transfer.append(result)
    write(OUT/'train_window_check.json',transfer)


def fmt(v,f=2):return '—' if v is None else f'{v:.{f}f}'
def percent(x):return fmt(x*100,3)+'%' if x is not None else '—'
def signinterval(a):
    return f"{a['delta']:+.2f} [{a['ci'][0]:+.2f}, {a['ci'][1]:+.2f}]"


def main():
    rows=read(OUT/'per_case.json');summary=stats(rows);write(OUT/'summary.json',summary);end=read(OUT/'repair_complete.json')
    cases=read(OUT/'eval_protocol.json')['cases']+read(OUT/'plate_lock.json')['cases']
    assert len(rows)==len(cases)==end['cases'] and len({r['id'] for r in rows})==len(cases)
    prior=read(OUT/'prior28_lock.json');prior_rows=read(OUT/'prior28_results.json')
    assert len(prior_rows)==28 and [r['id'] for r in prior_rows]==[r['id'] for r in prior['cases']]
    rows=rows+prior_rows;cases=cases+prior['cases']
    seal=read(OUT/'first50_visual_lock.json')
    assert all(sha(OUT/f)==h for f,h in seal['score_files'].items())
    vis=dict(seal['scores'])
    for f in sorted(OUT.glob('ratings_prior_*.json')):
        lookup=read(f);assert not set(lookup)&set(vis);vis.update(lookup)
    assert len(vis)==78 and all(r['a'][1] in (0,1,2) and r['b'][1] in (0,1,2) and (r['a'][0] is None)==(r['b'][0] is None) for r in vis.values())
    write(OUT/'blind_ratings.json',vis);key=read(OUT/'blind_key.json')
    focus=read(OUT/'visual_focus.json');focus.update(read(OUT/'plate_lock.json')['focus']);focus.update(prior['focus'])
    assert set(vis)==set(focus)==set(key)
    decoded=[]
    for c in cases:
        cid=c['id']
        if cid not in vis:continue
        score=vis[cid];a,b=key[cid];r=dict(id=cid,group=c['group'],kind=focus[cid]['kind'],feature=focus[cid]['feature'],note=score['note'])
        r[a]=score['a'];r[b]=score['b']
        old,new=r['fusion'],r['candidate']
        damage=new[0]-old[0] if old[0] is not None else 0
        harm=old[1]-new[1]
        r['decision']='改善' if min(damage,harm)>=0 and max(damage,harm)>0 else '退步' if max(damage,harm)<=0 and min(damage,harm)<0 else '持平' if damage==harm==0 else '取舍'
        decoded.append(r)
    write(OUT/'visual_results.json',decoded)
    labels=read(DATA/'annotations.json');trained=read(OUT/'trained.json');thr=read(OUT/'cutoffs.json')
    modes=Counter(r[a]['mode'] for r in rows for a in ARMS)
    md=['# 同一局部的划痕与正常线条监督','',
        '本轮保留旧融合模块。按相同正常误检预算，新监督在扩展细划痕上降低了最终修复误差，但原素材的亮、暗破损表现分化。新真实照片里的题字、边框等正常内容有更多被改动的案例。详见下文同一数值阈值的复核。','',
        f"从 {len(set(r['source'] for r in labels))} 张训练照片的 {len(labels)} 个原尺寸窗口中，复描应修线芯 {sum(r['positive'] for r in labels)} 像素和应保留线条 {sum(r['normal'] for r in labels)} 像素。打开图册可逐窗对照原图和红青标注。每个窗口都同时含两类线，其他像素忽略。15 个窗口的损伤呈亮色，1 个呈暗色。标注由同一位助手复核，未做独立人工一致性评估。",
        '',
        '从原双检测器融合权重继续训练。旧版为此前完整方法采用的融合端点。等步数对照为相同起点、学习率、种子与 2500 步顺序的历史无新增监督端点，校验了其权重。候选只加入同窗损伤和正常线的分类损失，两类等权，额外损失权重 0.25。两个基础检测器完整状态哈希训练前后相同。原素材、细线回放和正常照片沿用原来的次序。单次训练、单个最终端点。',
        '',
        f"按原先 10 个来源匹配正常像素误检预算 {percent(thr['budget'])}。旧版、等步数对照、候选阈值依次为 {thr['fusion']:.6f}、{thr['control']:.6f}、{thr['candidate']:.6f}。另记候选沿用原阈值的检测结果。三组使用各自自动掩膜，接相同的反演、SDXL＋LoRA 及冻结的平滑局部选择器。长边 1024、CFG=1、强度 0.95、非空工作掩膜实际 28 步、种子 42。复现两个旧版扩散输出，逐图核验掩膜外回写及配对集旧版修复误差。",
        '',
        f"共 {len(rows)} 个输入、{len(rows)*3} 个原尺寸结果。扩散候选或完整结果的来源计数为 {dict(modes)}。统计量按来源成组配对重采样 10000 次，250 个素材组合来自 29 张参考照片。公开划痕标签与真实照片均无无损原片。上一轮 28 张馆藏照按当时锁定的位置重新对照，在新照片以外单列。",
        '', '## 配对修复结果','',
        '可见破损 MSE、可信正常区 MAE 逐例等权，越低越好。最后一列是候选减旧版的可见破损 MSE 差和按来源重采样的 95% 区间。','','| 组别 | 旧版 MSE | 对照 MSE | 候选 MSE | 旧版正常 MAE | 对照正常 MAE | 候选正常 MAE | 差及区间 |','|---|---:|---:|---:|---:|---:|---:|---|']
    for name in ('原素材250','未校准19来源','亮色','暗色','扩展96','原样24','历史细线6'):
        z=summary[name];ci=z['vs_fusion'].get('visible')
        vals=[fmt(z[a]['visible']) for a in ARMS]+[fmt(z[a]['normal'],6) for a in ARMS]
        md.append('| '+' | '.join([name,*vals,signinterval(ci) if ci else '—'])+' |')
    md+=['','## 漏修、选中后的残留与误修','','漏检是可见破损中落在自动掩膜外的像素占比。选中后残留是落在掩膜内且修复后任一 RGB 通道与参考相差至少 24 的像素，占所有可见破损的比例。严重误修以同一阈值统计，占可信正常像素的比例。百分比按像素汇总，精确到各组。','','| 组别 | 模型 | 漏检 | 选中后残留 | 正常误检 | 正常严重误修 | 细线召回 | 细线修复 MSE |','|---|---|---:|---:|---:|---:|---:|---:|']
    for name in ('原素材250','未校准19来源','亮色','暗色','原素材含细线','扩展96','原样24','历史细线6'):
        for a in ARMS:
            s=summary[name][a];md.append('| '+' | '.join([name,NAMES[a],*[percent(s.get(k)) for k in ('miss','selected_residual','fpr','harm','thin_recall')],fmt(s['thin'])])+' |')
    material=[r for r in rows if r['group']=='materials']
    fp={a:sum(r[a]['fp'] for r in material) for a in ARMS}
    harm={a:sum(r[a]['harm'] for r in material) for a in ARMS}
    md+=['',f"原 250 例中，误选正常像素从 {fp['fusion']:,} 减至 {fp['candidate']:,}，但最终偏离参考至少 24 级的正常像素从 {harm['fusion']:,} 增至 {harm['candidate']:,}。在被误选的正常像素里，越过该阈值的比例由 {harm['fusion']/fp['fusion']:.2%} 升至 {harm['candidate']/fp['candidate']:.2%}。"]
    md+=['','## 真实照片','',
        '39 张此次新下载的克利夫兰艺术博物馆照片，先排除上一批 72 张及项目馆藏编号，再以感知哈希筛除近似图。另取 4 张美国国会图书馆记录明确写有底片开裂的扫描，逐张原图判断裂痕可见性。采集标准偏向早期摄影及已知裂片。另列 7 个历史 ARTeFACT 验证来源的原尺寸 1024 局部，单独用公开的划痕类与正常类标签核验，边界有粗标；其历史曝光与完整新照片不同。',
        '',
        '逐图对照原图、匿名 A/B 的整图、修前锁定局部及变化最大的局部。同一助手评分。去损 0/1/2 表示无可见改善、部分去除、大部分去除。正常内容误改 0/1/2 表示未见、轻微、明显。无法可靠认定的破损不评去损。得分相同允许持平。','',
        '| 来源 | 照片／局部 | 改善 | 持平 | 退步 | 取舍 |','|---|---:|---:|---:|---:|---:|']
    for g in ('fresh','fresh_crack','artefact_scratch','prior_real'):
        rr=[r for r in decoded if r['group']==g];cn=Counter(r['decision'] for r in rr)
        md.append('| '+' | '.join([g,str(len(rr)),*[str(cn[k]) for k in ('改善','持平','退步','取舍')]])+' |')
    fresh=[r for r in decoded if r['group'] in ('fresh','fresh_crack')]
    damage=[r for r in fresh if r['fusion'][0] is not None]
    gains=sum(r['candidate'][0]>r['fusion'][0] for r in damage)
    better=sum(r['candidate'][1]<r['fusion'][1] for r in fresh)
    worse=sum(r['candidate'][1]>r['fusion'][1] for r in fresh)
    md+=['',f"在 {len(fresh)} 张此次新取得的整图中，{better} 张正常内容误改减轻、{worse} 张加重。{len(damage)} 处可判定划痕或裂痕有 {gains} 处去损优于旧版。其余图主要提供正常细节保留的信息。整图无干净真值，真实划痕成功率仍无法估计。"]
    z=summary['公开划痕局部']
    md+=['',f"7 个公开标注局部的划痕像素漏检率，旧版／对照／候选为 {' / '.join(percent(z[a]['miss']) for a in ARMS)}。标签为正常的像素被选中的比例为 {' / '.join(percent(z[a]['fpr']) for a in ARMS)}。这些数值受公开掩膜宽度影响。",'',
         '| 新照片或公开局部 | 修前观察对象 | 旧版去损／误改 | 候选去损／误改 | 判读 | 观察 |','|---|---|---|---|---|---|']
    for r in decoded:
        fr=lambda s:'/'.join('—' if x is None else str(x) for x in s)
        md.append('| '+' | '.join([r['id'],r['feature'],fr(r['fusion']),fr(r['candidate']),r['decision'],r['note']])+' |')
    from paired_lines_hard_regions import run as score_regions
    hard=score_regions(True)
    md+=['','## 历史真实难例','',
         '复查旧评测已划定的 30 个项目实拍局部，旧版错误像素逐区复现。下表只汇总非训练来源。旧评测特意挑选了困难区域，比例仅描述这些局部。选中率在破损区越高表示漏检越少，在正常纹理区越低表示误选越少。正常标注处修复前后的强改动可以直接检查误修。破损处改动幅度无法单独判定修复质量。','',
         '| 预先标注类型 | 来源数／局部数 | 旧版选中率 | 对照选中率 | 候选选中率 | 旧版／候选强改动 |','|---|---:|---:|---:|---:|---:|']
    for k,h in hard.items():
        md.append('| '+' | '.join([k,f"{h['sources']} / {h['regions']}",*[percent(h[a]['selected_rate']) for a in ARMS],percent(h['fusion']['strong_change'])+' / '+percent(h['candidate']['strong_change'])])+' |')
    check=read(OUT/'train_window_check.json');assert len(check)==len(labels)
    md+=['','## 训练样本针对性与跨组取舍','',
         f"相同训练窗口在全图自动推理中，旧版／等步数对照／候选分别命中 {' / '.join(str(sum(r[a]['hit'] for r in check)) for a in ARMS)} 个已标划痕像素。对应正常线误选为 {' / '.join(str(sum(r[a]['fp'] for r in check)) for a in ARMS)}。这批负例对保护线条的要求很清晰，但在旧端点的阈值下没有实际误选，因此不足以代表测试中被误伤的金框高光、题字和鞋尖。",'',
         '| 组别 | 候选相对等步数对照的破损 MSE 差 [95% 区间] | 相对旧版破损更好／更差 | 相对旧版两项均不差 |','|---|---:|---:|---:|']
    for k in ('原素材250','未校准19来源','扩展96','历史细线6'):
        v=summary[k];pair=v['vs_fusion']
        md.append(f"| {k} | {signinterval(v['vs_control']['visible'])} | {pair['visible']['better']} / {pair['visible']['worse']} | {pair['joint'].get('both_no_worse',0)} / {v['n']} |")
    strict=(OUT/'strict_done.json').exists()
    if strict:
        from paired_lines_strict_report import section
        md+=section()
        fixed=read(OUT/'strict_summary.json')
        z=fixed['原素材250'];thin=fixed['扩展96'];s=z['candidate'];old=z['fusion']
        risk=lambda a:percent(a['missed_residual']+a['selected_residual'])
        md[3:3]=['',f"直接沿用旧版数值阈值，原 250 例的可见破损 MSE 由 {fmt(old['visible'])} 到 {fmt(s['visible'])}，修复后仍偏离参考至少 24 级的可见破损像素由 {risk(old)} 到 {risk(s)}，正常区强误修由 {percent(old['harm'])} 到 {percent(s['harm'])}。扩展 96 例的破损 MSE 由 {fmt(thin['fusion']['visible'])} 到 {fmt(thin['candidate']['visible'])}。"]
    md+=['','[全量原尺寸对照与训练标注图册](../artifacts/evaluations/paired_lines_20261125/index.html)']
    DOC.write_text('\n'.join(md)+'\n',encoding='utf8')
    gallery=['<!doctype html><meta charset="utf-8"><title>同窗监督 · 修复对照</title><style>body{font:17px system-ui;max-width:1000px;margin:32px auto;color:#223}img{max-width:100%}li{margin:6px}</style><h1>同一局部的划痕与正常线条</h1><p>每组训练图左为原图，右为标注。红色为应修划痕，青色为应保留的正常线。</p>']
    gallery+=['<img loading="lazy" src="labels_'+str(i)+'.png">' for i in (0,4,8,12)]
    gallery+=['<h2>修复效果举例</h2><p>采用同一正常区误检预算。完整指标及逐图结果见下方。</p><p><a href="paired_examples.jpg">有参考原片的修复对照</a> · <a href="real_examples.jpg">真实照片中的划痕与题字</a></p>']
    gallery+=['<h2>逐例修复结果</h2><p><a href="summary.json">分组指标</a> · <a href="per_case.json">逐图指标</a> · <a href="visual_results.json">匿名评分解码</a></p>']
    titles=dict(fresh='新馆藏整图',fresh_crack='新裂片整图',artefact_scratch='公开划痕标注局部',prior_real='上一轮馆藏照',materials='原素材',expanded='扩展细线',identity='正常对照',line='历史细线',real='项目真实照片')
    for group in ('fresh','fresh_crack','artefact_scratch','prior_real','materials','expanded','identity','line','real'):
        gallery.append('<details><summary>'+titles[group]+'</summary><ul>')
        for c in cases:
            if c['group']!=group:continue
            k=c['id'];base='outputs/'+k+'/'
            import shutil
            original=base+'input'+Path(c['input']).suffix
            if not (OUT/original).exists():shutil.copyfile(c['input'],OUT/original)
            assert sha(OUT/original)==c['sha256']
            links=[(original,'输入原图')]+[(base+a+'.png',NAMES[a]) for a in ARMS]+[('masks/'+k+'/'+a+'.png',NAMES[a]+'掩膜') for a in ('fusion','candidate')]
            if strict:links.append((base+'candidate_fixed.png','同窗标注·沿用旧阈值'))
            if 'url' in c:links.append((c['url'],'馆藏来源'))
            if (OUT/base/'paired.jpg').exists():links.append((base+'paired.jpg','局部四图'))
            gallery.append('<li>'+escape(k)+'　'+' · '.join('<a href="'+escape(str(href))+'">'+label+'</a>' for href,label in links)+'</li>')
        gallery.append('</ul></details>')
    (OUT/'index.html').write_text('\n'.join(gallery),encoding='utf8')
    write(OUT/'completion.json',dict(inputs=len(cases),outputs=len(rows)*(4 if strict else 3),strict_threshold_complete=strict,summary=sha(OUT/'summary.json'),native_checks='verified native outputs and zero outside edits',visual_cases=len(decoded),report=sha(DOC),modes=dict(modes)))


if __name__=='__main__':
    import sys
    (detector if 'detector' in sys.argv else main)()
