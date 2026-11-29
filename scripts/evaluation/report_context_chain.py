"""Audit context/chain ablation from saved image-only features and masks."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageOps
import context_chain_verifier as exp

OUT=exp.OUT
LABELS={}
for arm,title in [('mixed','混合 A'),('mixed_repeat','混合 B')]:
    for suffix,tail in [('raw','原候选'),('previous_f1','上轮 F1 筛选'),('previous_safe','上轮保细线'),('context_f1','上下文 F1 筛选'),('context_safe','上下文保细线'),('chain_f1','上下文＋连接 F1'),('chain_safe','上下文＋连接保细线')]:
        LABELS[arm+'_'+suffix]=title+' · '+tail


def groups_for(rows):
    groups={k:[r for r in rows if r['kind']==k] for k in ('texture','new_lines','synthetic','texture_control','source_control','real')}
    for width in ('thin','thick'):
        for polarity in ('bright','dark'):groups[f'{width}_{polarity}']=[r for r in groups['new_lines'] if r['width_class']==width and r['polarity']==polarity]
    return groups


def aggregate(rows,mode):
    values=[r['outputs'][mode]['scores'] for r in rows];arm='mixed_repeat' if mode.startswith('mixed_repeat_') else 'mixed'
    raw=[r['outputs'][arm+'_raw']['scores'] for r in rows]
    result=dict(images=len(rows),mean_coverage=float(np.mean([v['coverage'] for v in values])),
                candidate_removed_fraction=sum(v['removed_candidate_pixels'] for v in values)/max(sum(v['baseline_candidate_pixels'] for v in values),1))
    if values and 'tp' in values[0]:
        tp,fp,fn=[sum(v[k] for v in values) for k in ('tp','fp','fn')];result.update(exp.parent.previous.totals(tp,fp,tp+fn))
        result.update(tp_retention=tp/max(sum(v['tp'] for v in raw),1),fp_removed_fraction=1-fp/max(sum(v['fp'] for v in raw),1))
    count=sum(v.get('line_count',0) for v in values)
    if count:
        result.update(line_count=count,lines_90pct=sum(v['lines_90pct'] for v in values),
            line_90pct_fraction=sum(v['lines_90pct'] for v in values)/count,
            connected_lines_90pct=sum(v['connected_lines_90pct'] for v in values),
            connected_line_90pct_fraction=sum(v['connected_lines_90pct'] for v in values)/count,
            mean_connected_line_ratio=sum(v['connected_line_ratio_sum'] for v in values)/count)
    return result


def pairs(rows,mode,reference):
    deltas={}
    for source in sorted({r['source_id'] for r in rows}):
        rr=[r for r in rows if r['source_id']==source];deltas[source]=aggregate(rr,mode)['f1']-aggregate(rr,reference)['f1']
    return dict(reference=reference,sources=len(deltas),improved=sum(v>0 for v in deltas.values()),worsened=sum(v<0 for v in deltas.values()),
                unchanged=sum(v==0 for v in deltas.values()),mean_source_f1_delta=float(np.mean(list(deltas.values()))),deltas=deltas)


def comparison(row,record,arm='mixed'):
    rgb=exp.image(row['files']['input']['path'],'RGB');panels=[Image.fromarray(rgb)]
    suffixes=['raw','previous_f1','context_f1','chain_f1','chain_safe']
    for suffix in suffixes:
        mask=exp.image(OUT/record['outputs'][arm+'_'+suffix]['mask_path'])>0;painted=rgb.copy()
        painted[mask]=np.rint(painted[mask]*.45+np.array([255,35,65])*.55).astype(np.uint8);panels.append(Image.fromarray(painted))
    canvas=Image.new('RGB',(1230,1040),'#f4f3ef');draw=ImageDraw.Draw(canvas)
    names=['Input','Raw candidates','Previous F1 filter','Context F1 filter','Context + chain F1','Context + chain thin-safe']
    for i,panel in enumerate(panels):
        x,y=i%3*410,i//3*510;thumb=ImageOps.contain(panel,(398,466));canvas.paste(thumb,(x+(410-thumb.width)//2,y+34));draw.text((x+8,y+8),names[i],fill='black')
    draw.text((8,1020),row['sample_id']+' | '+arm+' | red: automatic candidate',fill='black')
    (OUT/'comparisons').mkdir(exist_ok=True);canvas.save(OUT/'comparisons'/f'{row["sample_id"]}_{arm}.jpg',quality=94)


def preview():
    rows=exp.read(OUT/'protocol.json')['evaluation'];records={r['sample_id']:r for r in exp.read(OUT/'records.json')};made=[]
    for row in rows:
        if row['kind']=='real' and row['sample_id'] in records:
            r=records[row['sample_id']]
            for arm in exp.ARMS:
                if not (OUT/'comparisons'/f'{row["sample_id"]}_{arm}.jpg').exists():
                    for suffix in ('raw','previous_f1','context_f1','chain_f1','chain_safe'):
                        o=r['outputs'][arm+'_'+suffix];assert exp.sha(OUT/o['mask_path'])==o['mask_sha256']
                    comparison(row,r,arm);made.append(row['sample_id']+'_'+arm)
    print(dict(created=made),flush=True)


def report():
    import joblib
    p=exp.read(OUT/'protocol.json');exp.verify(p);assert exp.read(OUT/'status.json')['status']=='complete';assert exp.self_check()['status']=='passed'
    s=exp.read(OUT/'selection.json');assert exp.sha(OUT/'selection.json')==(OUT/'selection.sha256').read_text().strip()
    for f in (s['model'],s['calibration_scores'],s['feature_records']):assert exp.sha(f['path'])==f['sha256']
    model=joblib.load(s['model']['path']);features=exp.read(OUT/'feature_records.json');assert len(features)==288
    prior_features=exp.read(exp.parent.OUT/'feature_records.json');arrays={};cal=[];region_total=0
    with np.load(s['calibration_scores']['path']) as saved:
        for job,r,old in zip(p['jobs'],features,prior_features):
            assert job['id']==r['id']==old['id'] and exp.sha(r['file']['path'])==r['file']['sha256']
            gray,truth,ignore,layers=exp.parent.load_job(job)
            assert exp.hashlib.sha256(gray.tobytes()).hexdigest()==r['input_decoded_sha256']
            with np.load(r['file']['path']) as z:d={k:z[k].copy() for k in z.files}
            with np.load(old['file']['path']) as z:old_x=z['x'];old_tp=z['tp'];old_fp=z['fp']
            x,edges=exp.context_features(gray,d['labels'],old_x);np.testing.assert_array_equal(x,d['x']);np.testing.assert_array_equal(edges,d['edges'])
            tp,fp=exp.parent.previous.region_counts(d['labels'],truth,ignore);np.testing.assert_array_equal(tp,d['tp']);np.testing.assert_array_equal(fp,d['fp'])
            np.testing.assert_array_equal(tp,old_tp);np.testing.assert_array_equal(fp,old_fp)
            lc,lt=exp.parent.line_counts(d['labels'],layers,truth);np.testing.assert_array_equal(lc,d['line_counts']);np.testing.assert_array_equal(lt,d['line_totals'])
            region_total+=len(x)
            if r['split']=='calibration':
                d['scores']=model.predict_proba(x)[:,1] if len(x) else np.zeros(0);np.testing.assert_array_equal(d['scores'],saved[r['id']]);arrays[r['id']]=d;cal.append(r)
    for family,chain in [('context',False),('chain',True)]:
        c=exp.curves_for(cal,arrays,chain);assert c==s['curves'][family]
        assert s['thresholds'][family+'_f1']==max(exp.GATES,key=lambda t:(c[str(t)]['all']['f1'],-t))
        assert s['thresholds'][family+'_safe']==max(t for t in exp.GATES if exp.parent.feasible(c[str(t)],c['0.0']))
    cache={(r['sample_id'],r['arm']):r for r in exp.read(OUT/'evaluation_features.json')}
    old_records={r['sample_id']:r for r in exp.read(exp.parent.OUT/'records.json')}
    records=exp.read(OUT/'records.json');assert len(records)==205;count=reused=0;payload=[]
    (OUT/'overlays').mkdir(exist_ok=True)
    for row,record in zip(p['evaluation'],records):
        sid=row['sample_id'];assert sid==record['sample_id'] and set(record['outputs'])==set(exp.MODES);outputs={}
        for arm in exp.ARMS:
            cr=cache[sid,arm];assert exp.sha(cr['file']['path'])==cr['file']['sha256'] and exp.sha(cr['source']['path'])==cr['source']['sha256']
            with np.load(cr['file']['path']) as z:cached_x=z['x'];cached_edges=z['edges']
            with np.load(cr['source']['path']) as z:labels=z['labels'];old_x=z['x']
            gray=exp.image(row['files']['input']['path']);x,edges=exp.context_features(gray,labels,old_x)
            np.testing.assert_array_equal(x,cached_x);np.testing.assert_array_equal(edges,cached_edges)
            baseline=exp.image(exp.parent.OUT/old_records[sid]['outputs'][arm+'_raw']['mask_path'])>0;np.testing.assert_array_equal(labels>0,baseline)
            scores=model.predict_proba(x)[:,1] if len(x) else np.zeros(0);f=record['region_scores'][arm];assert exp.sha(f['path'])==f['sha256']
            with np.load(f['path']) as z:np.testing.assert_array_equal(scores,z['scores'])
            for suffix in exp.SUFFIXES:
                mode=arm+'_'+suffix;o=record['outputs'][mode];target=OUT/o['mask_path'];assert exp.sha(target)==o['mask_sha256']
                raw=exp.image(target);assert set(np.unique(raw))<={0,255};mask=raw>0;assert not np.any(mask&~baseline)
                if suffix in ('raw','previous_f1','previous_safe'):
                    parent_suffix={'raw':'raw','previous_f1':'balanced','previous_safe':'thin_safe'}[suffix]
                    np.testing.assert_array_equal(mask,exp.image(exp.parent.OUT/old_records[sid]['outputs'][arm+'_'+parent_suffix]['mask_path'])>0)
                else:
                    keep=exp.kept(scores,edges,s['thresholds'][suffix],suffix.startswith('chain'));np.testing.assert_array_equal(mask,baseline&np.r_[False,keep][labels])
                stats=exp.score(mask,row,baseline);assert stats==o['scores'];count+=1;reused+=int(o['reused'])
                rgba=np.zeros((*mask.shape,4),np.uint8);rgba[mask]=[255,35,65,255];overlay=f'overlays/{sid}_{mode}.png';Image.fromarray(rgba).save(OUT/overlay)
                outputs[mode]=dict(mask=Path(o['mask_path']).as_posix(),overlay=overlay,scores=stats)
        truth=None
        if 'truth' in row['files']:truth=f'inputs/{sid}_truth.png';exp.link(row['files']['truth']['path'],OUT/truth)
        payload.append(dict(id=sid,source=row['source_id'],kind=row['kind'],input=f'inputs/{sid}.png',truth=truth,outputs=outputs))
        if row['kind']=='real':
            for arm in exp.ARMS:comparison(row,record,arm)
    assert count==2870 and reused==1230
    groups=groups_for(records)
    summary=dict(groups={g:{m:aggregate(rr,m) for m in exp.MODES} for g,rr in groups.items()},
        paired={g:{m:pairs(groups[g],m,('mixed_repeat' if m.startswith('mixed_repeat_') else 'mixed')+'_previous_f1') for m in exp.MODES if not m.endswith('_raw')}
                for g in ('texture','new_lines','synthetic')},thresholds=s['thresholds'],
        feature_runtime=exp.read(OUT/'feature_runtime.json'),training_runtime=exp.read(OUT/'training_runtime.json'),evaluation_runtime=exp.read(OUT/'evaluation_runtime.json'))
    exp.write(OUT/'summary.json',summary);render(summary,payload)
    external=set()
    for r in [j['row'] for j in p['jobs']]+p['evaluation']:
        for f in r['files'].values():st=Path(f['path']).stat();external.add((st.st_dev,st.st_ino))
    for f in p['dependencies']:st=Path(f).stat();external.add((st.st_dev,st.st_ino))
    seen=set();size=0
    for f in OUT.rglob('*'):
        if f.is_file():
            st=f.stat();key=(st.st_dev,st.st_ino)
            if key not in seen and key not in external:size+=st.st_size
            seen.add(key)
    exp.write(OUT/'audit.json',dict(status='passed',images=205,masks_verified=count,reused_masks_verified=reused,
        train_calibration_images_reconstructed=288,evaluation_contexts_reconstructed=410,training_calibration_regions=region_total,
        new_features_and_graph_edges_recomputed=True,calibration_curves_and_selection_reconstructed=True,
        all_region_scores_masks_metrics_recomputed=True,all_masks_subset_of_raw_candidates=True,manual_masks_or_roi_used=False,
        source_selection_and_37_base_features_matched=True,protocol_sha256=exp.sha(OUT/'protocol.json'),selection_sha256=exp.sha(OUT/'selection.json'),
        records_sha256=exp.sha(OUT/'records.json'),summary_sha256=exp.sha(OUT/'summary.json'),index_sha256=exp.sha(OUT/'index.html'),
        report_script_sha256=exp.sha(__file__),new_bytes_deduplicated_against_external_hardlinks=size))
    print('Audit passed: 2870 masks, 698 context feature/graph sets, calibration and metrics reconstructed.',flush=True)


def render(summary,payload):
    # The local page is a view of frozen results; controls never run inference.
    panels='<article><h3>输入照片</h3><div class="picture"><img id="input"></div><p id="name"></p></article>'
    for key,title in [('raw','混合原候选'),('previous','上轮筛选'),('context','仅增加上下文'),('chain','上下文＋连接 · F1'),('safe','上下文＋连接 · 保细线')]:
        panels+=f'<article><h3>{title}</h3><div class="picture"><img id="{key}"><img class="overlay" id="{key}_overlay"></div><p id="{key}_metric"></p></article>'
    pct=lambda v:f'{v*100:.2f}%';table=[]
    for group,title in [('texture','纹理 38 图'),('new_lines','新划痕 96 图'),('synthetic','旧划痕 32 图'),('thin_bright','细亮 24 图'),('thin_dark','细暗 24 图')]:
        for mode in exp.MODES:
            s=summary['groups'][group][mode];line=pct(s['line_90pct_fraction']) if 'line_count' in s else '—';connected=pct(s['connected_line_90pct_fraction']) if 'line_count' in s else '—'
            table.append(f'<tr><td>{title}</td><td>{LABELS[mode]}</td><td>{s["f1"]:.4f}</td><td>{pct(s["precision"])}</td><td>{pct(s["recall"])}</td><td>{line}</td><td>{connected}</td></tr>')
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>划痕上下文与连续性实验</title>
<style>body{margin:0;background:#f4f3ef;color:#243b3a;font:16px/1.6 system-ui}main{max-width:1480px;margin:auto;padding:24px}h1{font-size:28px;margin:0}.note{background:#fff1d8;padding:12px;border-left:4px solid #b78021}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center;position:sticky;top:0;background:#f4f3ef;padding:12px 0;z-index:3}select,button{font:inherit;padding:7px;max-width:100%}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}article{background:white;padding:10px;border:1px solid #d5dcd6}h3{font-size:16px;margin:0 0 8px}.picture{position:relative;line-height:0}.picture img{width:100%;height:auto}.overlay{position:absolute;top:0;left:0;opacity:.55}article p{font-size:13px;min-height:48px;margin:8px 0}a{color:#226b6a}table{border-collapse:collapse;background:white;width:100%;font-size:14px}td,th{padding:8px;border-bottom:1px solid #d5dcd6;text-align:left}details{margin:20px 0}#truth{width:100%;max-width:550px}small{color:#526560}@media(max-width:850px){.grid{grid-template-columns:1fr}main{padding:14px}}</style>
<main><h1>周围内容判断，能否帮助保住连续划痕？</h1><p>205 个固定输入 · 14 组结果 · <a href="findings.md">本轮结论和失败案例</a></p>
<p class="note">红色都是算法预测。方向连接只保留前级已有候选，不会填画间隔或补回漏检；也可能保留树枝、衣领等正常结构。“保细线”是校准条件，不是任意照片上的保证。真实照片无像素真值，本轮未运行修复。</p>
<p>与上轮使用相同 64 个训练来源、16 个校准来源和分类器规模；增加双侧灰度、整体形状、分叉与方向邻居信息。先分别校准上下文和连接版本，再在相同照片上比较；同一分类器和阈值用于混合 B。原照片仍为弱负样本，评价背景已参与开发。</p>
<div class="controls"><label>组别 <select id="kind"><option value="real">真实照片 · 7 张</option><option value="new_lines">新划痕验证</option><option value="texture">纹理验证</option><option value="synthetic">旧划痕复验</option><option value="texture_control">纹理来源对照</option><option value="source_control">旧来源对照</option></select></label><button id="prev">上一张</button><select id="sample"></select><button id="next">下一张</button><label>检测器 <select id="arm"><option value="mixed">混合 A</option><option value="mixed_repeat">混合 B · 同一筛选器</option></select></label><label>上轮/上下文对照 <select id="profile"><option value="f1">追求 F1</option><option value="safe">保细线</option></select></label><label>透明度 <input id="opacity" type="range" min="0" max="100" value="55"></label><label><input id="rawMask" type="checkbox">黑白掩码</label></div>
<div class="grid">__PANELS__</div><details id="truthWrap"><summary>程序注入真值</summary><img id="truth"></details>
<details open><summary>固定参数下的完整结果</summary><p>整线 ≥90%：一条注入线的可见真值至少 90% 被覆盖。连通 ≥90%：检出像素的最大连通片段，相对于该线真值最大连通片段的比例至少 90%；用于观察断段，不等于整条划痕无缺口。F1、P、R 按组内像素汇总。</p><div style="overflow:auto"><table><thead><tr><th>组别</th><th>方法</th><th>F1</th><th>精确率</th><th>召回率</th><th>整线 ≥90%</th><th>连通 ≥90%</th></tr></thead><tbody>__TABLE__</tbody></table></div></details>
<p><small>无下载、人工掩码、人工 ROI 或生产默认修改。<a href="summary.json">完整统计</a> · <a href="selection.json">校准曲线</a> · <a href="protocol.json">冻结方案</a> · <a href="audit.json">核验记录</a> · <a href="observations.json">助手定性观察</a></small></p></main>
<script>const data=__DATA__;const $=id=>document.getElementById(id);const pct=v=>(100*v).toFixed(2)+'%';let subset=[];
function fill(){subset=data.filter(r=>r.kind===$('kind').value);$('sample').innerHTML=subset.map((r,i)=>`<option value="${i}">${r.id}</option>`).join('');draw()}
function draw(){const r=subset[Number($('sample').value)||0];if(!r)return;const arm=$('arm').value,profile=$('profile').value;$('input').src=r.input;$('name').textContent=r.source+' · '+r.id;const branches={raw:'raw',previous:'previous_'+profile,context:'context_'+profile,chain:'chain_f1',safe:'chain_safe'};for(const [key,suffix] of Object.entries(branches)){const o=r.outputs[arm+'_'+suffix],s=o.scores;$(key).src=$('rawMask').checked?o.mask:r.input;$(key+'_overlay').src=o.overlay;$(key+'_overlay').style.opacity=$('rawMask').checked?'0':String(Number($('opacity').value)/100);$(key+'_metric').textContent='选中面积 '+pct(s.coverage)+(s.f1===undefined?' · 无像素真值':' · F1 '+s.f1.toFixed(3)+' / 召回 '+pct(s.recall))+(s.line_count?' · 整线 '+s.lines_90pct+'/'+s.line_count+' / 连通 '+s.connected_lines_90pct+'/'+s.line_count:'')}$('truthWrap').hidden=!r.truth;if(r.truth)$('truth').src=r.truth}
$('kind').onchange=fill;for(const id of ['sample','arm','profile','rawMask'])$(id).onchange=draw;$('opacity').oninput=draw;for(const [id,d] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('sample').value=(Number($('sample').value)+d+subset.length)%subset.length;draw()};fill();</script></html>'''
    doc=doc.replace('__PANELS__',panels).replace('__TABLE__',''.join(table)).replace('__DATA__',json.dumps(payload,ensure_ascii=False).replace('</','<\\/'))
    (OUT/'index.html').write_text(doc,encoding='utf-8')


def serve():
    from functools import partial
    from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
    assert (OUT/'audit.json').is_file()
    server=ThreadingHTTPServer(('127.0.0.1',8889),partial(SimpleHTTPRequestHandler,directory=str(OUT)))
    print('Review at http://127.0.0.1:8889/index.html',flush=True);server.serve_forever()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('report','preview','serve'))
    globals()[parser.parse_args().action]()
