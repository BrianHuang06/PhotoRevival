"""Joint regression accounting and post-lock unblinding."""
from collections import Counter
from html import escape
from fresh_real_20261125 import ROOT,BASE,OUT,read,write,sha,np,im

def regression():
    old=BASE/'system_ablation_20261124';result={}
    for prefix in ['material_fusion','thin_fusion']:
        rows=[]
        for a,b in zip(read(old/(prefix+'_current.json')),read(old/(prefix+'_fusion.json')),strict=True):
            assert a['id']==b['id'] and a['source']==b['source']
            x,y=a['metrics']['SDXL'],b['metrics']['Smooth']
            rows.append(dict(id=a['id'],source=a['source'],damage=None if x['visible'] is None else y['visible']-x['visible'],normal=y['normal']-x['normal']))
        for label,subset in [('material' if prefix=='material_fusion' else 'thin',[r for r in rows if r['damage'] is not None]),('identity',[r for r in rows if r['damage'] is None])]:
            if not subset:continue
            counter=Counter()
            for r in subset:
                counter['normal_worse']+=int(r['normal']>1e-12)
                if r['damage'] is None:continue
                counter['damage_worse']+=int(r['damage']>1e-9)
                counter['damage_better_normal_worse']+=int(r['damage']< -1e-9 and r['normal']>1e-12)
                counter['both_worse']+=int(r['damage']>1e-9 and r['normal']>1e-12)
            result[label]=dict(n=len(subset),counts=dict(counter),worst_normal=max(subset,key=lambda r:r['normal']),
                               worst_damage=max(subset,key=lambda r:r['damage']) if label!='identity' else None)
    write(OUT/'regression.json',result);return result

def finish():
    p=read(OUT/'protocol.json');rows=p['cases'];s=read(OUT/'scores_locked.json')
    assert sha(OUT/'protocol.json')==s['protocol']==(OUT/'protocol.sha256').read_text()
    assert sha(OUT/'key.json')==s['key_digest']
    keys=read(OUT/'key.json');reg=regression()
    totals={};records=[];gallery=['<!doctype html><meta charset="utf-8"><title>馆藏实拍盲评</title><style>body{max-width:1100px;margin:2em auto;font:17px/1.6 system-ui}img{max-width:100%}details{margin:1em 0}</style><h1>馆藏实拍盲评</h1><p>各照片左至右为原图、A、B，顺序逐张独立。局部图左半为看输出前指定的位置，右半为任一方案相对输入改动最大的位置。评分后可打开下方报告揭晓。</p>']
    for off in range(0,len(rows),5):
        gallery.append(f'<details><summary>第 {off+1}–{min(off+5,len(rows))} 张</summary><img src="whole_{off}.png"><img src="blind_{off}.png"></details>')
    gallery.append('<p><a href="../../../docs/fresh_real_20261125.md">逐照片判读与揭晓</a></p>')
    for j,r in enumerate(rows):
        arms=keys[r['id']];v=s['rows'][j]
        assert v['n']==j+1 and sorted(arms)==['current','fusion']
        scores=dict(zip(arms,[v['A'],v['B']]))
        d=OUT/r['id']
        coverage={}
        inp=im(r['input']);h,w=inp.shape[:2];side=min(168,h,w)
        left=int(np.clip(r['focus'][0]*w-side//2,0,w-side));top=int(np.clip(r['focus'][1]*h-side//2,0,h-side))
        sl=np.s_[top:top+side,left:left+side]
        for k in arms:
            rec=read(d/(k+'.json'));assert sha(d/(k+'.png'))==rec['hash'] and sha(d/(k+'_mask.png'))==rec['mask']
            m=im(d/(k+'_mask.png'),'L')>0
            diff=np.any(im(d/(k+'.png'))!=inp,axis=2)
            assert not diff[~m].any() and diff.sum()==rec['changed']
            coverage[k]=dict(selected_focus=int(m[sl].sum()),changed_focus=int(diff[sl].sum()),changed_full=int(diff.sum()))
        ad,ah=scores['current'];bd,bh=scores['fusion']
        assert (ad is None)==(bd is None)==(r['group']=='detail')
        delta=0 if ad is None else bd-ad
        outcome='持平' if delta==0 and ah==bh else ('改善' if delta>=0 and bh<=ah else ('退步' if delta<=0 and bh>=ah else '取舍'))
        t=totals.setdefault(r['group'],Counter());t[outcome]+=1;t['误改加重']+=int(bh>ah);t['误改减轻']+=int(bh<ah)
        if ad is not None:t['去损改善']+=int(bd>ad);t['去损退步']+=int(bd<ad)
        records.append(dict(n=j+1,id=r['id'],group=r['group'],scores=scores,note=v['note'],outcome=outcome,coverage=coverage))
    write(OUT/'results.json',dict(totals=totals,rows=records))
    gallery.append('<details><summary>揭晓与原尺寸修复结果</summary><ul>')
    for j,r in enumerate(rows,1):
        gallery.append(f'<li>{j} · <a href="{escape(r["url"])}">馆藏 {r["id"]}</a> · <a href="{r["id"]}/current.png">基线</a> · <a href="{r["id"]}/fusion.png">完整方法</a></li>')
    gallery.append('</ul></details>')
    md=['# 新馆藏照片上的泛化与回归检查（2026-11-25）','',
        '比较冻结的 SegFormer＋SDXL＋LoRA 基线与原双检测器融合＋反演／SDXL 平滑选择器。两组都自动检测，SDXL 固定长边 1024、CFG=1、种子 42，非空工作掩膜实际 28 步。仅重新推理。','',
        '## 样本与曝光核查','',
        '项目的 126 张明显破损测试照片都可在早期评测记录中找到。另从克利夫兰艺术博物馆公开 API 取创作日期过滤至 1910 年前的 CC0 摄影藏品，排除已知藏品编号，按固定哈希顺序抽取 72 张，优先纳入早期摄影工艺。核查导出图片哈希及馆藏 ID 格式在项目训练与实验文本记录中的命中；用 64 位 DCT 感知哈希与 MarkedImages 及入选样本比对，距离不超过 8 者排除。再根据原图挑出 28 张，锁定位置、类别、方法和评分标准。馆藏集中、受损程度偏轻；只能核对本地项目记录，无法核验基础模型预训练及所有裁剪、翻印版本。','',
        '8 张预选位置含划痕、磨损或折裂，5 张单列缺角、斑点等其他现象，15 张重点检查正常细节。此为人工有目的抽样。所有照片均看整图、预选局部及自动以两方案任一改动强度选出的局部。单一助手先看匿名 A/B，锁定主观评分再解码。无真实干净参考。去损 0/1/2 为无可辨改善或更差／部分／大部去除，误改 0/1/2 为未见／轻微／明显。分数相同可持平，分别汇总两方面的进退；细节组只计误改。','',
        '| 预选组 | 张数 | 综合改善 | 持平 | 退步 | 两项取舍 | 去损改善／退步 | 误改减轻／加重 |','|---|---:|---:|---:|---:|---:|---|---|']
    groups={'damage':'划痕与折裂等','other':'其他或不确定破损','detail':'正常细节'}
    for group,t in totals.items():
        val=lambda k:t.get(k,0)
        dd='—' if group=='detail' else f"{val('去损改善')}／{val('去损退步')}"
        md.append(f"| {groups[group]} | {sum(r['group']==group for r in rows)} | {val('改善')} | {val('持平')} | {val('退步')} | {val('取舍')} | {dd} | {val('误改减轻')}／{val('误改加重')} |")
    md+=['','完整方法综合改善 6 张、持平 19 张、退步 3 张。8 张划痕／磨损／折裂中，只有第 20 张去损优于基线；第 8 张两法都大幅淡化短亮痕，另外 6 张两法均未取得可辨去损。第 4、7 张预选局部中两套掩膜均为零，在当前掩膜回写机制下修复器没有机会改动目标。其他局部虽有掩膜像素，缺少像素真值，无法据此断言遮住了目标。第 13 张完整方法抹平框面纹理，第 27 张反而比基线更好地保住招牌小字。未更换默认模型。','',
         '## 逐图盲评','',
         '点击藏品编号可看原馆藏。两组分数均为去损／误改。','',
         '| 序号／藏品 | 原图预定观察内容 | 基线 | 完整方法 | 判读 | 观察 |','|---|---|---|---|---|---|']
    for r,v in zip(rows,records):
        fmt=lambda k:'／'.join('—' if x is None else str(x) for x in v['scores'][k])
        md.append(f"| {v['n']} · [{r['id']}]({r['url']}) | {r['note']} | {fmt('current')} | {fmt('fusion')} | {v['outcome']} | {v['note']} |")
    md+=['','## 已有配对开发集的回归','',
         '从已核验的系统消融逐例重算，比较同样两条流程。破损区看可见 MSE，正常区看可信正常像素 MAE。小幅数值上升也计为退步，与实拍的可见误改数量意义不同。','',
         '| 图组 | 总数 | 破损误差上升 | 正常误差上升 | 两者都上升 | 去损改善但正常误差上升 |','|---|---:|---:|---:|---:|---:|']
    for k,v in reg.items():
        c=v['counts'];md.append('| '+' | '.join(map(str,[{'material':'原素材','thin':'扩展细痕','identity':'无新增破损'}[k],v['n'],c.get('damage_worse','—'),c['normal_worse'],c.get('both_worse','—'),c.get('damage_better_normal_worse','—')]))+' |')
    md+=['','[盲评整图与局部](../artifacts/evaluations/real_generalization_20261125/index.html) · [锁定的样本与条件](../artifacts/evaluations/real_generalization_20261125/protocol.json) · [逐例回归统计与最差案例](../artifacts/evaluations/real_generalization_20261125/regression.json)']
    (ROOT/'docs/fresh_real_20261125.md').write_text('\n'.join(md)+'\n',encoding='utf8');(OUT/'index.html').write_text(''.join(gallery),encoding='utf8')
    print(totals)

if __name__=='__main__':finish()
