"""Verify saved candidate gates and publish an entirely local comparison page."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import scratch_candidate_verifier as exp

OUT = exp.OUT
LABELS = dict(baseline="原模型候选", conservative="二次判断 · 温和筛选", balanced="二次判断 · 较强筛选", confidence_only="仅提高原模型阈值")


def aggregate(rows, mode):
    values = [r["outputs"][mode]["scores"] for r in rows]
    base = [r["outputs"]["baseline"]["scores"] for r in rows]
    result = dict(images=len(rows), mean_coverage=float(np.mean([v["coverage"] for v in values])),
                  removed_candidate_fraction=sum(v["removed_candidate_pixels"] for v in values)/max(sum(v["baseline_candidate_pixels"] for v in values),1))
    if values and "tp" in values[0]:
        result.update(exp.totals(sum(v["tp"] for v in values),sum(v["fp"] for v in values),sum(v["tp"]+v["fn"] for v in values)))
        result.update(tp_retention=result["tp"]/max(sum(v["tp"] for v in base),1),
                      fp_removed_fraction=1-result["fp"]/max(sum(v["fp"] for v in base),1),
                      removed_true_pixels=sum(v["tp"] for v in base)-result["tp"],
                      removed_false_pixels=sum(v["fp"] for v in base)-result["fp"])
    return result


def report():
    protocol, records = exp.read(OUT / "protocol.json"), exp.read(OUT / "records.json")
    selection = exp.read(OUT / "selection.json")
    exp.verify(protocol)
    assert exp.read(OUT / "status.json")["status"] == "complete"
    assert exp.sha(OUT / "selection.json") == (OUT / "selection.sha256").read_text().strip()
    assert exp.sha(selection["model_path"]) == selection["model_sha256"]
    assert len(records) == len(protocol["evaluation"]) == 109
    checked = 0
    for row, record in zip(protocol["evaluation"], records):
        assert row["sample_id"] == record["sample_id"] and set(record["outputs"]) == set(exp.MODES)
        baseline = exp.image(row["baseline"]["path"]) > 0
        with np.load(OUT / "region_scores" / (row["sample_id"]+".npz")) as saved:
            labels, scores = saved["labels"], saved["scores"]
        np.testing.assert_array_equal(labels > 0, baseline)
        truth = exp.image(row["files"]["truth"]["path"]) > 0 if "truth" in row["files"] else None
        ignore = exp.image(row["files"]["ignore"]["path"]) > 0 if "ignore" in row["files"] else np.zeros_like(baseline)
        for mode, output in record["outputs"].items():
            path = OUT / output["mask_path"]
            assert exp.sha(path) == output["mask_sha256"]
            raw = exp.image(path)
            assert set(np.unique(raw)) <= {0,255}
            mask = raw > 0
            assert mask.shape == baseline.shape and not np.any(mask & ~baseline)
            if mode == "baseline": np.testing.assert_array_equal(mask, baseline)
            if mode in ("conservative", "balanced"):
                np.testing.assert_array_equal(mask, baseline & np.r_[False, scores >= selection[mode]][labels])
            stats = dict(coverage=float(mask.mean()), removed_candidate_pixels=int((baseline & ~mask).sum()), baseline_candidate_pixels=int(baseline.sum()))
            if truth is not None:
                counts = exp.pixel_counts(mask, truth, ignore)
                stats.update(exp.totals(counts["tp"], counts["fp"], counts["tp"]+counts["fn"]))
            assert stats == output["scores"]
            checked += 1
    groups = {k:[r for r in records if r["kind"] == k] for k in ("texture", "synthetic", "texture_control", "source_control", "real")}
    groups.update({"legacy_"+p:[r for r in groups["synthetic"] if r["polarity"] == p] for p in ("bright", "dark")})
    stats = dict(groups={k:{m:aggregate(rows,m) for m in exp.MODES} for k,rows in groups.items()},
                 thresholds={k:selection[k] for k in ("conservative", "balanced", "confidence_only")},
                 source_results={}, feature_runtime=exp.read(OUT / "feature_runtime.json"),
                 training_runtime=exp.read(OUT / "training_runtime.json"), evaluation_runtime=exp.read(OUT / "evaluation_runtime.json"))
    for group in ("texture", "synthetic"):
        for mode in ("conservative", "balanced", "confidence_only"):
            changes = {}
            for source in sorted({r['source_id'] for r in groups[group]}):
                rows = [r for r in groups[group] if r['source_id'] == source]
                changes[source] = aggregate(rows,mode)['f1']-aggregate(rows,'baseline')['f1']
            stats["source_results"][group+"_"+mode] = dict(improved=sum(v>0 for v in changes.values()), worsened=sum(v<0 for v in changes.values()), unchanged=sum(v==0 for v in changes.values()), deltas=changes)
    exp.write(OUT / "summary.json", stats)
    fields = ["sample_id","source_id","kind","mode","tp","fp","fn","precision","recall","f1","coverage","removed_candidate_pixels","baseline_candidate_pixels"]
    with (OUT / "metrics.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in records:
            for mode in exp.MODES:
                writer.writerow(dict(sample_id=row['sample_id'],source_id=row['source_id'],kind=row['kind'],mode=mode,**row['outputs'][mode]['scores']))
    for name in ("overlays", "comparisons"):
        (OUT / name).mkdir(exist_ok=True)
    payload=[]
    for row,record in zip(protocol['evaluation'],records):
        sid=row['sample_id'];rgb=exp.image(row['files']['input']['path'],'RGB')
        outputs={};panels=[Image.fromarray(rgb)]
        for mode in exp.MODES:
            mask=exp.image(OUT / record['outputs'][mode]['mask_path']) > 0
            rgba=np.zeros((*mask.shape,4),np.uint8);rgba[mask]=[255,35,65,255]
            path=OUT / 'overlays' / f'{sid}_{mode}.png';Image.fromarray(rgba).save(path)
            outputs[mode]=dict(overlay=path.relative_to(OUT).as_posix(), mask=Path(record['outputs'][mode]['mask_path']).as_posix(), scores=record['outputs'][mode]['scores'])
            if mode != 'confidence_only':
                painted=rgb.copy();painted[mask]=np.rint(painted[mask]*.45+np.array([255,35,65])*.55).astype(np.uint8)
                panels.append(Image.fromarray(painted))
        truth=None
        if 'truth' in row['files']:
            truth=f'inputs/{sid}_truth.png';exp.link(row['files']['truth']['path'],OUT / truth)
        payload.append(dict(id=sid,source=row['source_id'],kind=row['kind'],input=f'inputs/{sid}.png',truth=truth,outputs=outputs))
        if row['kind']=='real':
            canvas=Image.new('RGB',(1536,450),'#f4f3ef');draw=ImageDraw.Draw(canvas)
            for i,panel in enumerate(panels):
                preview=ImageOps.contain(panel,(376,390));canvas.paste(preview,(384*i+(384-preview.width)//2,34))
                draw.text((384*i+8,10),('Input','Original candidates','Conservative gate','F1-selected gate')[i],fill='black')
            draw.text((8,430),sid,fill='black');canvas.save(OUT / 'comparisons' / f'{sid}.jpg',quality=92)
    render(stats,payload)
    total_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file() and p.stat().st_nlink==1)
    exp.write(OUT / 'audit.json',dict(status='passed',masks_verified=checked,baseline_exact=109,all_gates_subset=True,
        learned_gate_reconstructed_from_region_scores=True,metrics_recomputed=True,model_and_protocol_hashes_match=True,
        no_manual_masks=True,no_evaluation_threshold_selection=True,independent_file_bytes_before_audit=total_bytes,
        report_script_sha256=exp.sha(__file__),index_sha256=exp.sha(OUT / 'index.html')))
    print(json.dumps(dict(groups=stats['groups'],thresholds=stats['thresholds'],output_MiB=total_bytes/1024**2),indent=2),flush=True)


def render(stats,payload):
    style=re.search(r'<style>.*?</style>',(exp.PREV / 'index.html').read_text(encoding='utf-8'),re.S).group()
    table=[]
    for group,title in (('texture','38 对纹理验证'),('synthetic','32 张旧划痕复验'),('legacy_bright','旧划痕 · 亮色'),('legacy_dark','旧划痕 · 暗色')):
        for mode in exp.MODES:
            v=stats['groups'][group][mode]
            table.append(f"<tr><td>{title}</td><td>{LABELS[mode]}</td><td>{v['precision']:.2%}</td><td>{v['recall']:.2%}</td><td>{v['f1']:.3f}</td><td>{v['fp_removed_fraction']:.2%}</td><td>{v['tp_retention']:.2%}</td></tr>")
    texture,legacy=stats['groups']['texture'],stats['groups']['synthetic']
    intro=(f"温和筛选：纹理 F1 {texture['baseline']['f1']:.3f} → {texture['conservative']['f1']:.3f}；"
           f"旧划痕 F1 {legacy['baseline']['f1']:.3f} → {legacy['conservative']['f1']:.3f}。"
           "请同时查看真破损保留率和真实照片，候选变少不等于更准确。")
    config=stats['thresholds'];tr=stats['training_runtime']
    resources=(f"64 张训练来源、16 张独立校准来源，3 种输入 / 来源；{tr['feature_count']} 个候选特征；"
               f"分类器文件 {tr['model_bytes']/1024**2:.2f} MiB；全程 CPU，没有下载。"
               f"校准后冻结阈值：温和 {config['conservative']}、较强 {config['balanced']}、原模型置信度 {config['confidence_only']}。")
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>候选区域二次判断实验</title>__STYLE__
<main><h1>划痕候选：二次判断能否减少误检？</h1><p><strong>__INTRO__</strong></p>
<p class="note">保留原 BOPBTL＋正反色合并作为第一阶段。二次判断只能删除候选，无法找回第一阶段漏掉的划痕。温和筛选按校准图上保留至少 95% 已检出真破损设置，不保证新图片也达到 95%。较强筛选按校准 F1 选择；另有仅提高原模型阈值的对照。所有阈值在本页验证推理前冻结，没有按真实照片逐张调参。</p>
<div class="controls"><label>组别 <select id="kind"><option value="real">真实破损照片（7 张）</option><option value="texture">纹理合成验证</option><option value="synthetic">旧划痕复验</option><option value="texture_control">验证源图对照</option><option value="source_control">旧源图对照</option></select></label><button id="prev">上一张</button><select id="sample"></select><button id="next">下一张</button><label>二次判断 <select id="mode"><option value="conservative">温和筛选</option><option value="balanced">较强筛选</option><option value="confidence_only">仅提高原模型阈值</option></select></label><label>红色透明度 <input id="opacity" type="range" min="0" max="100" value="55"></label><label><input id="raw" type="checkbox">黑白掩码</label></div>
<div class="grid"><article><h3>输入照片</h3><div class="picture"><img id="input"></div><p class="meta" id="name"></p></article><article><h3>原模型候选</h3><div class="picture"><img id="base"><img id="baseOverlay" class="overlay"></div><p class="meta" id="baseMetric"></p></article><article><h3 id="selectedTitle">二次判断后</h3><div class="picture"><img id="tuned"><img id="tunedOverlay" class="overlay"></div><p class="meta" id="tunedMetric"></p></article></div>
<details id="truthWrap"><summary>合成注入真值（白色为新增破损）</summary><img id="truth"></details>
<details open><summary>定量结果与误删代价</summary><p>F1 综合精确率与召回率。“误检去除”只在合成注入真值下计算；“真破损保留”以原模型已经检出的真破损为分母，不是所有破损。真实照片没有像素真值，源图对照未证明完全无损，因此不报告它们的准确率。</p><div style="overflow:auto"><table><thead><tr><th>评价组</th><th>方法</th><th>精确率</th><th>召回率</th><th>F1</th><th>误检去除</th><th>真破损保留</th></tr></thead><tbody>__TABLE__</tbody></table></div></details>
<p>__RESOURCES__</p><p><small>沿用助手审核的目标图；训练标签来自自动合成操作，无手画掩码。含正常纹理的负例可能仍有旧损伤。旧验证输入已被多次用于开发，不是新的盲测集。生产模型未修改。<a href="summary.json">完整统计</a> · <a href="selection.json">校准曲线</a> · <a href="protocol.json">冻结方案</a> · <a href="metrics.csv">逐图指标</a> · <a href="audit.json">核验</a></small></p></main>
<script>const data=__DATA__;const $=id=>document.getElementById(id);let subset=[];const pct=v=>(100*v).toFixed(2)+'%';
function fill(){subset=data.filter(r=>r.kind===$('kind').value);$('sample').innerHTML=subset.map((r,i)=>`<option value="${i}">${r.id}</option>`).join('');draw()}
function draw(){const r=subset[Number($('sample').value)||0];if(!r)return;$('input').src=r.input;$('name').textContent=r.source+' · '+r.id;$('selectedTitle').textContent=$('mode').options[$('mode').selectedIndex].text;
for(const [branch,key] of [['base','baseline'],['tuned',$('mode').value]]){const o=r.outputs[key],s=o.scores,b=r.outputs.baseline.scores;$(branch).src=$('raw').checked?o.mask:r.input;$(branch+'Overlay').src=o.overlay;$(branch+'Overlay').style.opacity=$('raw').checked?'0':String(Number($('opacity').value)/100);$(branch+'Metric').textContent='选中面积 '+pct(s.coverage)+(s.f1===undefined?' · 无像素真值':' · P '+pct(s.precision)+' / R '+pct(s.recall)+' / F1 '+pct(s.f1)+(branch==='tuned'?' · 真破损保留 '+pct(s.tp/Math.max(b.tp,1)):''))}
$('truthWrap').hidden=!r.truth;if(r.truth)$('truth').src=r.truth;}
$('kind').onchange=fill;for(const id of ['sample','mode','raw'])$(id).onchange=draw;$('opacity').oninput=draw;for(const [id,d] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('sample').value=(Number($('sample').value)+d+subset.length)%subset.length;draw()};fill();</script></html>'''
    for key,value in [('__STYLE__',style),('__INTRO__',intro),('__TABLE__',''.join(table)),('__RESOURCES__',resources),('__DATA__',json.dumps(payload,ensure_ascii=False).replace('</','<\\/'))]:
        document=document.replace(key,value)
    (OUT / 'index.html').write_text(document,encoding='utf-8')


def serve():
    from functools import partial
    from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
    assert (OUT / 'audit.json').is_file()
    server=ThreadingHTTPServer(('127.0.0.1',8885),partial(SimpleHTTPRequestHandler,directory=str(OUT)))
    print('Review at http://127.0.0.1:8885/index.html',flush=True);server.serve_forever()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('report','serve'))
    args=parser.parse_args()
    {'report':report,'serve':serve}[args.action]()
