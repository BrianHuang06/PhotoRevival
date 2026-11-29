"""Read-only attribution of frozen automatic repair outputs; CPU only."""
from pathlib import Path
import hashlib,json,html
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
PARENT=ROOT/'artifacts/evaluations/all250_detector_repair_cfg1_20261114'
OUT=ROOT/'artifacts/evaluations/residual_attribution_all250_20261115'
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v): Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rgb(p): return np.asarray(Image.open(p).convert('RGB')).astype(np.int32)
def mask(p): return np.asarray(Image.open(p).convert('L'))>0
def pct(a,b): return 100*a/b if b else None

def ratios(v):
    return dict(missed_of_visible=pct(v['missed'],v['visible']),
        detected_unresolved_of_visible=pct(v['inside_residual'],v['visible']),
        detected_below_threshold_of_visible=pct(v['inside_below'],v['visible']),
        missed_of_damage_residual=pct(v['outside_residual'],v['outside_residual']+v['inside_residual']),
        inside_of_damage_residual=pct(v['inside_residual'],v['outside_residual']+v['inside_residual']),
        missed_of_three_errors=pct(v['outside_residual'],v['three_errors']),
        inside_of_three_errors=pct(v['inside_residual'],v['three_errors']),
        normal_of_three_errors=pct(v['normal_harm'],v['three_errors']),
        normal_harm_of_normal=pct(v['normal_harm'],v['normal']),
        normal_changed_of_normal=pct(v['normal_changed'],v['normal']),
        normal_selected_of_normal=pct(v['normal_selected'],v['normal']),
        missed_sse_share=pct(v['outside_sse'],v['outside_sse']+v['inside_sse']),
        selected_sse_reduction=pct(v['selected_input_sse']-v['inside_sse'],v['selected_input_sse']))

def aggregate(rows):
    result={}
    for arm in ('old','new'):
        aa={}
        for threshold in ('8','16','24','32'):
            rr=[r[arm][threshold] for r in rows]
            sums={k:sum(v[k] for v in rr) for k in rr[0]}
            macros={k:float(np.mean([ratios(v)[k] for v in rr if ratios(v)[k] is not None])) for k in ratios(sums)}
            aa[threshold]=dict(counts_and_sums=sums,pixel_pooled_pct=ratios(sums),case_mean_pct=macros)
        result[arm]=aa
    return dict(cases=len(rows),sources=len({r['source'] for r in rows}),arms=result)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parent=read(PARENT/'protocol.json');ph=sha(PARENT/'protocol.json')
    cases=parent['cases'];assert len(cases)==250
    strata={r['id']:r for r in read(PARENT/'analysis.json')['cases']}
    protocol=dict(parent_protocol_sha256=ph,script_sha256=sha(__file__),cases=250,arms=['old interleave','new mixed windows'],
        thresholds=[8,16,24,32],primary_threshold=24,
        definitions={'visible':'existing known visible mask, verified maxRGB(input-reference)>=24, trusted and alpha support',
          'normal':'trusted & ~alpha_support; verify input equals reference',
          'outside_residual':'visible & ~detected & maxRGB(output-reference)>=threshold',
          'inside_residual':'visible & detected & maxRGB(output-reference)>=threshold; residual or reconstruction error, not semantic failure truth',
          'normal_harm':'normal & maxRGB(output-reference)>=threshold; normal selected/any change also reported',
          'three_errors':'disjoint union of outside_residual, inside_residual, normal_harm; excludes faint/uncertain regions',
          'sse':'RGB sum squared error across all visible pixels, includes below-threshold error'},
        strata='all/light/dark/calibration/assessment/assessment_light/assessment_dark/per_source',
        visual_selection='For each tone, top2 outside residual, top2 inside residual, top2 normal harm counts, deduplicate; crop densest relevant error region, fixed256px',
        scope='Known-material repeated29-source development, not real-photo truth. No inference, training, threshold tuning or production change.')
    if (OUT/'protocol.json').exists(): assert read(OUT/'protocol.json')==protocol
    else: write(OUT/'protocol.json',protocol)
    for path,h in parent['assets'].items(): assert sha(path)==h,path
    records=[]
    for i,c in enumerate(cases):
        inp=rgb(c['input']);target=rgb(c['target']);visible=mask(c['mask']);trust=mask(c['trusted_reference']);alpha=mask(c['alpha_support'])
        normal=trust&~alpha;unknown=~(visible|normal)
        di=inp-target;mi=np.abs(di).max(2);si=np.square(di,dtype=np.int64).sum(2)
        assert np.array_equal(visible,(mi>=24)&trust&alpha)
        assert np.array_equal(inp[normal],target[normal])
        row=dict(id=c['id'],source=c['source'],tone=c['tone'],split=strata[c['id']]['split'])
        for arm in ('old','new'):
            d=PARENT/c['id'];rec=read(d/(arm+'.json'));det=read(d/(arm+'_detection.json'))
            assert sha(d/(arm+'.png'))==rec['output_sha256']
            assert sha(d/(arm+'_mask.png'))==rec['mask_sha256']==det['mask_sha256']
            assert rec['protocol_sha256']==det['protocol_sha256']==ph
            assert sha(c['input'])==rec['input_sha256']==det['input_sha256']
            out=rgb(d/(arm+'.png'));m=mask(d/(arm+'_mask.png'));delta=out-target
            assert np.array_equal(out[~m],inp[~m])
            mx=np.abs(delta).max(2);sse=np.square(delta,dtype=np.int64).sum(2)
            changed=np.abs(out-inp).max(2)>0
            assert abs(float(sse[visible].mean()/3)-rec['metrics']['visible_damage_mse'])<1e-8
            assert abs(float(np.abs(delta[normal]).mean())-rec['metrics']['normal_mae'])<1e-10
            armrows={}
            for t in (8,16,24,32):
                outside=visible&~m&(mx>=t);inside=visible&m&(mx>=t);harm=normal&(mx>=t)
                v=dict(visible=int(visible.sum()),normal=int(normal.sum()),excluded=int(unknown.sum()),
                    missed=int((visible&~m).sum()),selected_visible=int((visible&m).sum()),
                    outside_residual=int(outside.sum()),inside_residual=int(inside.sum()),inside_below=int((visible&m&(mx<t)).sum()),
                    normal_harm=int(harm.sum()),normal_changed=int((normal&changed).sum()),normal_selected=int((normal&m).sum()),
                    excluded_residual=int((unknown&(mx>=t)).sum()),excluded_changed=int((unknown&changed).sum()),
                    outside_sse=int(sse[visible&~m].sum()),inside_sse=int(sse[visible&m].sum()),selected_input_sse=int(si[visible&m].sum()),
                    normal_sse=int(sse[normal].sum()),normal_abs_error=int(np.abs(delta[normal]).sum()))
                v['three_errors']=v['outside_residual']+v['inside_residual']+v['normal_harm']
                assert v['selected_visible']+v['missed']==v['visible']
                assert v['inside_residual']+v['inside_below']==v['selected_visible']
                if t<=24: assert v['outside_residual']==v['missed']
                assert not (harm&~m).any()
                armrows[str(t)]=v
            row[arm]=armrows
        records.append(row)
        if (i+1)%25==0: print(f'Attributed {i+1}/250',flush=True)
    write(OUT/'records.json',records)
    groups={name:aggregate(rr) for name,rr in [
        ('all',records),('light',[r for r in records if r['tone']=='light']),('dark',[r for r in records if r['tone']=='dark']),
        ('calibration',[r for r in records if r['split']=='calibration']),('assessment',[r for r in records if r['split']=='assessment']),
        ('assessment_light',[r for r in records if r['split']=='assessment' and r['tone']=='light']),
        ('assessment_dark',[r for r in records if r['split']=='assessment' and r['tone']=='dark'])]}
    sources={s:aggregate([r for r in records if r['source']==s]) for s in sorted({r['source'] for r in records})}
    write(OUT/'summary.json',groups);write(OUT/'per_source.json',sources)
    picks={}
    for tone in ('light','dark'):
        for metric in ('outside_residual','inside_residual','normal_harm'):
            for r in sorted([r for r in records if r['tone']==tone],key=lambda r:(-r['new']['24'][metric],r['id']))[:2]:picks.setdefault(r['id'],[]).append(metric)
    lookup={c['id']:c for c in cases};cards=[]
    for cid,reasons in picks.items():
        c=lookup[cid];inp=rgb(c['input']);target=rgb(c['target']);out=rgb(PARENT/cid/'new.png');m=mask(PARENT/cid/'new_mask.png')
        v=mask(c['mask']);n=mask(c['trusted_reference'])&~mask(c['alpha_support']);err=np.abs(out-target).max(2)>=24
        regions=dict(outside_residual=v&~m&err,inside_residual=v&m&err,normal_harm=n&err)
        overlay=(inp*.4).astype(np.uint8)
        for key,color in [('outside_residual',(255,60,60)),('inside_residual',(255,175,0)),('normal_harm',(0,200,255))]:overlay[regions[key]]=color
        board=Image.new('RGB',(1280,292),'white');draw=ImageDraw.Draw(board)
        focus=regions[reasons[0]];h,w=focus.shape;side=256
        _,x,y=max((int(focus[y:y+side,x:x+side].sum()),x,y) for y in range(0,h-side+1,64) for x in range(0,w-side+1,64))
        panels=[('Reference',target),('Input',inp),('New repair',out),('Detection',np.repeat(m[:,:,None],3,axis=2)*255),('Error attribution',overlay)]
        for j,(label,a) in enumerate(panels):board.paste(Image.fromarray(a.astype(np.uint8)).crop((x,y,x+side,y+side)),(j*256,0));draw.text((j*256+3,262),label,fill='black')
        board.save(OUT/(cid+'.png'));Image.fromarray(overlay).save(OUT/(cid+'_full.png'))
        cards.append(f'<h2>{html.escape(cid)} ({", ".join(reasons)})</h2><img loading="lazy" style="max-width:100%" src="{cid}.png"><p><a href="{cid}_full.png">全图归因</a></p>')
    write(OUT/'visual_selection.json',picks)
    (OUT/'index.html').write_text('<meta charset="utf-8"><h1>全250例残留归因</h1><p>红=漏检残留；橙=已选中但仍有差异；蓝=正常区域明显误改。阈值maxRGB差≥24。近干净参考非完美真值。</p>'+''.join(cards),encoding='utf-8')
    lines=['# 全250例自动修复残留归因（2026-11-15）','','复用全部250例×新旧两版的500份输出和掩膜。新=普通/难例混合检测器，旧=穿插顺序检测器；修复模型、CFG1/1024等参数相同。本轮无训练或推理。','','## 口径','','明显破损沿用已知注入支持、可信参考内输入与参考maxRGB差≥24的掩膜。修复后maxRGB差≥24记作仍有明显参考差异，可能包括原破损和新重建误差，不是语义修复失败率。正常区域限定为可信且无注入，已验证输入与参考完全一致。误检不一定引起明显误修，因此分别报告选中、任意像素变化和≥24的明显误修。','','三类问题共同分母=漏检残留+已检测残留+正常明显误修像素之和；三类互斥，但不包括淡纹理、注入支持内未达明显破损阈值及不可信区域。excluded字段另报，不能把整图所有误差都归入三类。全部表格按像素汇总；逐图平均及29来源分别汇总另存JSON。','','## 新版三类问题构成（共同分母）','','| 范围 | 漏检残留 | 检出后残留 | 正常明显误修 | 问题像素总数 |','|---|---:|---:|---:|---:|']
    for name in ('all','light','dark','assessment','assessment_light','assessment_dark'):
        g=groups[name]['arms']['new']['24'];p=g['pixel_pooled_pct'];v=g['counts_and_sums']
        lines.append(f"| {name} | {p['missed_of_three_errors']:.2f}% | {p['inside_of_three_errors']:.2f}% | {p['normal_of_three_errors']:.2f}% | {v['three_errors']:,} |")
    lines+=['','## 漏检与修复链路（分母=原有明显破损像素）','','| 范围/版本 | 漏检 | 检出仍有差异 | 检出降至阈值以下 | 破损残留中漏检占比 | 残余破损SSE在掩膜外 |','|---|---:|---:|---:|---:|---:|']
    for name in ('all','light','dark','assessment','assessment_light','assessment_dark'):
        for arm in ('old','new'):
            p=groups[name]['arms'][arm]['24']['pixel_pooled_pct']
            lines.append(f"| {name}/{arm} | {p['missed_of_visible']:.2f}% | {p['detected_unresolved_of_visible']:.2f}% | {p['detected_below_threshold_of_visible']:.2f}% | {p['missed_of_damage_residual']:.2f}% | {p['missed_sse_share']:.2f}% |")
    lines+=['','## 正常区域保护（分母=可信无注入正常像素）','','| 范围/版本 | 被误选 | 任意改动 | 明显误改≥24 | 明显误改像素数 |','|---|---:|---:|---:|---:|']
    for name in ('all','light','dark','assessment'):
        for arm in ('old','new'):
            g=groups[name]['arms'][arm]['24'];p=g['pixel_pooled_pct'];v=g['counts_and_sums']
            lines.append(f"| {name}/{arm} | {p['normal_selected_of_normal']:.4f}% | {p['normal_changed_of_normal']:.4f}% | {p['normal_harm_of_normal']:.4f}% | {v['normal_harm']:,} |")
    lines+=['','## 残留门槛敏感性（新版全量）','','| 门槛 | 破损残留中漏检占比 | 正常明显误改像素 |','|---|---:|---:|']
    for t in ('8','16','24','32'):
        g=groups['all']['arms']['new'][t];lines.append(f"| {t} | {g['pixel_pooled_pct']['missed_of_damage_residual']:.2f}% | {g['counts_and_sums']['normal_harm']:,} |")
    lines+=['','## 范围与核验','','250例来自29个反复使用的照片来源，亮暗各125例；19来源167例未用于阈值校准，但仍是重复开发评估。没有真实照片人工真值，不能外推为真实老照片准确率。像素汇总更受大破损样例影响，逐图均值与逐来源统计保留供核对。掩膜外输出完全等于输入，因此漏检位置确实没有被本轮写回改变；已检出残留不能进一步唯一归因于修复权重，仍含掩膜形状/传递及上下文影响。','','全部数据资产、500份输出/掩膜哈希及上游协议核验通过；500例主指标独立重算与上轮记录相等，正常输入与参考一致，所有区域分区恒等式与掩膜外写回断言通过。未改变历史协议或默认配置。','','[归因对照图](../artifacts/evaluations/residual_attribution_all250_20261115/index.html) · [全量分组](../artifacts/evaluations/residual_attribution_all250_20261115/summary.json) · [逐例记录](../artifacts/evaluations/residual_attribution_all250_20261115/records.json) · [逐来源](../artifacts/evaluations/residual_attribution_all250_20261115/per_source.json)','']
    (ROOT/'docs/residual_attribution_all250_20261115.md').write_text('\n'.join(lines),encoding='utf-8')
    write(OUT/'verification.json',dict(passed=True,outputs=500,cases=250,all_assets_hashed=True,all_output_mask_hashes_verified=True,all_primary_metrics_independently_recomputed=True,all_outside_mask_writeback_verified=True,all_partition_invariants_verified=True,normal_input_equals_target=True,training=False,inference=False))
    print(json.dumps({name:groups[name]['arms']['new']['24'] for name in ('all','light','dark','assessment')},ensure_ascii=False),flush=True)

if __name__=='__main__': main()
