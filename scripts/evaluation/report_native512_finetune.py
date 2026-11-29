"""Readable native512 training/negative-ablation report with all source rows."""
from __future__ import annotations
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import sys
from urllib.parse import unquote

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import finetune_native512_detector as exp
from scripts.evaluation import report_scratch_detector_development as visual
OUT=exp.OUT
visual.OUT=OUT
read,write,sha=exp.read,exp.write,exp.sha
NAMES={'input':'原图不修复','baseline':'上轮原生512基线','damage_only':'仅破损图微调','paired_structure':'加入正常结构负样本'}


def fmt(x): return '—' if x is None else f'{x:.3f}'
def pct(x): return '—' if x is None else f'{100*x:.2f}%'
def link(path,label): return f'<a href="{visual.url(path)}">{html.escape(label)}</a>'
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def negative_preview(p):
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',14)
    rows=list({r['source_id']:r for r in p['train']}.values())
    rows=sorted(rows,key=lambda r:p['structure_masks'][r['source_id']]['coverage'],reverse=True)
    chosen=[rows[i] for i in (0,1,2,100,101,102,300,301,302,500,501,502)]
    sheet=Image.new('RGB',(1120,936),'#f2f6fa');draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(chosen):
        image=exp.native(ROOT/r['clean_path'],rgb=True);mask=exp.native(ROOT/p['structure_masks'][r['source_id']]['path'])>0
        image[mask]=np.rint(.55*image[mask]+.45*np.array([235,110,20])).astype(np.uint8)
        x=i%4*280;y=i//4*312
        draw.text((x+8,y+5),r['source_id'],font=font,fill='#163548')
        draw.text((x+8,y+27),'橙色：提高负样本权重的边缘区域',font=font,fill='#52677a')
        sheet.paste(Image.fromarray(image).resize((252,252),Image.Resampling.LANCZOS),(x+14,y+52))
    path=OUT/'training_negative_examples.png';sheet.save(path)
    return path


def main():
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    p=exp.check();selection=read(OUT/'selection.json');audit=read(OUT/'development/verification.json')
    assert audit['status']=='passed' and audit['selection_sha256']==sha(OUT/'selection.json')
    confirmed=(OUT/'summary.json').exists()
    phase='confirmation' if confirmed else 'development'
    if confirmed:
        summary=read(OUT/'summary.json');verification=read(OUT/'confirmation/verification.json')
        assert verification['status']=='passed' and verification['summary_sha256']==sha(OUT/'summary.json')
        if summary['gate']['eligible']:
            parity=read(OUT/'implementation_parity.json')
            assert parity['status']=='passed' and parity['configuration_sha256']==sha(OUT/'selected_detector.json')
        rows=p['confirmation'];records=read(OUT/'confirmation/records.json');groups=summary['groups']
        predictions={(r['id'],r['method']):r for r in read(OUT/'confirmation/prediction_records.json')}
    else:
        summary=None;rows=p['dev'];allrecords=read(OUT/'development/records.json');records=[];predictions={}
        chosen={'input':'input','baseline':'baseline',**{a:selection['arms'][a]['candidate'] for a in exp.ARMS}}
        for arm,name in chosen.items():
            records.extend({**r,'method':arm} for r in allrecords if r['method']==name)
        for row in rows:
            for arm in ('baseline',)+exp.ARMS:
                r=next(r for r in records if r['id']==row['id'] and r['method']==arm)
                prob=np.load(ROOT/r['response_path'],allow_pickle=False);mask=prob>=r['threshold']
                image=exp.native(ROOT/row['degraded_path'],rgb=True);repaired=exp.prior.telea(image,mask)
                folder=OUT/'development/review_predictions'/arm/row['id'];folder.mkdir(parents=True,exist_ok=True)
                Image.fromarray(mask.astype(np.uint8)*255).save(folder/'mask.png');Image.fromarray(repaired).save(folder/'telea.png')
                predictions[(row['id'],arm)]=dict(mask_path=exp.relative(folder/'mask.png'),telea_path=exp.relative(folder/'telea.png'))
        groups=exp.groups(records)
    lookup={(r['id'],r['method']):r for r in records}
    converted={r['id']:dict(outputs={m+'_'+kind:predictions[(r['id'],arm)][kind+'_path']
        for m,arm in (('production','baseline'),('selected','paired_structure')) for kind in ('mask','telea')}) for r in rows}
    sheetlookup={(r['id'],{'baseline':'production','paired_structure':'selected'}.get(r['method'],r['method'])):r for r in records}
    overlays={(r['id'],m):visual.overlay(r,converted[r['id']],m) for r in rows for m in ('production','selected')}
    bysource={s:[r for r in rows if r['source_id']==s] for s in sorted({r['source_id'] for r in rows})}
    sources=[s for s in p['visual_sources'] if s in bysource] or sorted(bysource)[:6]
    if summary:
        old_sources={r['source_id']:r['full_mse'] for r in summary['groups']['baseline']['damaged']['source_metrics']}
        sources+=[r['source_id'] for r in summary['groups']['paired_structure']['damaged']['source_metrics'] if r['full_mse']>old_sources[r['source_id']]]
        sources += [s for s in ('met_288057','image-324','image-063') if s in bysource]
    sheets=[dict(source_id=s,path=visual.sheet(s,bysource[s],converted,overlays,sheetlookup)) for s in dict.fromkeys(sources)]
    # Inspectable examples of the actual automatically derived training negatives.
    negative_sheet=negative_preview(p)
    mode='54来源固定确认' if confirmed else '仅12来源开发结果；未通过门槛，未运行54来源确认'
    accepted=summary['gate']['eligible'] if summary else False
    body=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>原生512检测微调与正常结构负样本</title><style>body{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#173246;background:#f1f5f8;max-width:1500px;margin:auto;padding:28px}h1{font-size:30px}h2{margin-top:36px}.card,details{background:white;border:1px solid #dbe4eb;border-radius:12px;padding:18px;margin:16px 0}table{border-collapse:collapse;width:100%;white-space:nowrap}th,td{padding:10px;border-bottom:1px solid #dbe4eb;text-align:right}th:first-child,td:first-child{text-align:left}.scroll{overflow:auto}.grid{display:grid;grid-template-columns:repeat(4,minmax(180px,1fr));gap:12px}figure{margin:0}img{width:100%;height:auto}figcaption{font-size:13px}a{color:#145e92}summary{cursor:pointer;font-weight:bold}input{padding:10px;width:300px}small{color:#526779}.good{color:#187348}.bad{color:#b6492c}@media(max-width:800px){.grid{grid-template-columns:repeat(2,minmax(120px,1fr))}body{padding:12px}}</style>',
        '<h1>原生512检测微调与正常结构负样本</h1>',f'<p>{mode} · 独立复核通过 · 生产默认未替换</p>',
        '<div class="card"><strong>'+('确认门槛通过' if accepted else '尚未通过预设采用门槛')+'</strong><p>两组从同一原始 U-Net 权重开始，按相同顺序训练900次破损图；负样本组在同一步额外使用对应参考图。直接输入512×512，冻结编码器及归一化参数/统计，只微调解码末端。</p><p>负样本为保留参考内容的弱监督：全图零标签，边缘区域权重提高，另约束结构区域响应最高的1%像素。它不是人工确认的无瑕疵金标准。</p></div>']
    metricrows=[]
    for arm in ('input','baseline')+exp.ARMS:
        g=groups[arm];m=g['damaged']['means']
        metricrows.append([NAMES[arm],pct(m['recall']),pct(g['damaged']['pixel_precision']),pct(m['f1']),fmt(m['full_mse']),fmt(m['masked_mse']),fmt(m['normal_mse']),fmt(g['controls']['means']['full_mse'])])
    body+=['<h2>统一接原生 Telea 的结果</h2>',table(['方法','来源平均召回','像素精确率','来源平均F1','整图MSE↓','破损区MSE↓','正常区MSE↓','参考图误改MSE↓'],metricrows)]
    if summary:
        body.append(f'<p>相对上轮基线，整图误差下降 {summary["full_mse_reduction_vs_baseline_percent"]:.2f}%，{summary["gate"]["source_wins_vs_baseline"]}/54来源改善；来源自助法95%区间 {summary["source_bootstrap95_gain_percent"][0]:.2f}%–{summary["source_bootstrap95_gain_percent"][1]:.2f}%。此区间以选定配置为条件，不包含模型选择的不确定性。</p>')
        body.append(table(['确认条件','结果'],[[html.escape(k),'通过' if v else '未通过'] for k,v in summary['gate']['clauses'].items()]))
    body+=['<h2>开发集选型记录</h2>','<p>只用原12来源选择阈值。召回至少提高25%，同时精确率、正常区误差、参考图误改不劣于上轮基线，整图及破损区误差改善，至少8/12来源胜出。合格者优先召回最高；无合格负样本配置则停止，不放宽条件。</p>']
    body.append(table(['候选','召回','像素精确率','整图MSE','正常区MSE','参考图MSE','筛选'],[[html.escape(k),pct(v['damaged']['means']['recall']),pct(v['damaged']['pixel_precision']),fmt(v['damaged']['means']['full_mse']),fmt(v['damaged']['means']['normal_mse']),fmt(v['controls']['means']['full_mse']),'合格' if v['eligible'] else '<small>'+html.escape(', '.join(k for k,x in v['clauses'].items() if not x))+'</small>'] for k,v in selection['candidates'].items()]))
    body.append('<p>'+html.escape('开发选择：'+json.dumps(selection['arms'],ensure_ascii=False))+'</p>')
    body+=['<h2>训练与负样本</h2>',f'<p>571个训练来源、1713个现成配对；900次破损更新覆盖全部571来源。训练与验证的来源、内容组及完全相同参考图已排除重叠；1713对均核验真实掩码外像素不变。</p>',
        '<div class="grid">'+f'<figure>{link(negative_sheet,"查看训练负样本示例")}<img loading="lazy" src="{visual.url(negative_sheet)}"></figure></div>']
    body.append(table(['训练组','耗时秒','显存峰值GiB','参考负样本更新','权重'],[[NAMES[a],fmt(read(OUT/a/'runtime.json')['seconds']),fmt(read(OUT/a/'runtime.json')['peak_gpu_allocated_GiB']),read(OUT/a/'runtime.json')['negative_updates'],link(OUT/a/'final.pt','实验权重')] for a in exp.ARMS]))
    body+=['<h2>对照图与逐来源检查</h2>','<p>绿色为检出新增损伤，红色为漏检，黄色为真实掩码外响应。真实掩码仅用于叠图和评分。下列所有修复均为自动检测掩码。</p>',
        '<div class="grid">'+''.join(f'<figure><a href="{visual.url(s["path"])}"><img loading="lazy" src="{visual.url(s["path"])}"></a><figcaption>{html.escape(s["source_id"])}</figcaption></figure>' for s in sheets)+'</div>',
        '<p><input id="search" placeholder="搜索来源或编号" oninput="filterRows()"> <button onclick="document.querySelectorAll(\'.source\').forEach(x=>x.open=true)">全部展开</button> <button onclick="document.querySelectorAll(\'.source\').forEach(x=>x.open=false)">全部折叠</button></p>']
    for source,source_rows in bysource.items():
        body.append('<details class="source" data-name="'+html.escape(source,quote=True)+'"><summary>'+html.escape(source)+'</summary>')
        for r in source_rows:
            body.append('<h3>'+html.escape(r['id'])+'</h3><div class="grid">')
            images=[('配对参考',ROOT/r['clean_path']),('原图不修复',ROOT/r['degraded_path']),('上轮基线掩码',overlays[(r['id'],'production')]),('负样本微调掩码',overlays[(r['id'],'selected')])]
            images += [(NAMES[a]+' + Telea',ROOT/predictions[(r['id'],a)]['telea_path']) for a in ('baseline',)+exp.ARMS]
            for label,path in images:
                body.append(f'<figure><a href="{visual.url(path)}"><img loading="lazy" src="{visual.url(path)}"></a><figcaption>{label}</figcaption></figure>')
            body.append('</div>'+table(['方法','召回','精确率','整图MSE','正常区MSE'],[[NAMES[a],pct(lookup[(r['id'],a)]['recall']),pct(lookup[(r['id'],a)]['precision']),fmt(lookup[(r['id'],a)]['full_mse']),fmt(lookup[(r['id'],a)]['normal_mse'])] for a in ('input','baseline')+exp.ARMS]))
        body.append('</details>')
    if summary:
        body+=['<h2>全部退步比较</h2>','<p>同一配对可能相对多个对照退步，以下保留所有整图或破损区误差变差的比较。</p>',table(['配对','对照','整图误差增量','破损区误差增量'],[[html.escape(r['id']),NAMES[r['baseline']],fmt(r['full_mse_delta']),fmt(r['masked_mse_delta'])] for r in summary['failures']])]
    body+=['<h2>证据与适用范围</h2>','<p>'+' · '.join(link(OUT/f,label) for f,label in [('protocol.json','冻结协议'),('selection.json','开发选择'),('development/verification.json','开发独立复核'),(phase+'/records.json','全部评分记录'),(phase+'/verification.json','评分独立复核')])+'</p>',
        '<ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in p['limitations'])+'</ul>',
        '<p>全部输出链接已检查。浏览器渲染未经自动化视觉检查；对照图人工式目视记录另存 visual_review.json。</p>',
        '<script>function filterRows(){let q=document.getElementById("search").value.toLowerCase();document.querySelectorAll(".source").forEach(x=>x.hidden=!x.dataset.name.toLowerCase().includes(q))}</script></html>']
    if accepted:
        body.insert(-1,'<p>'+link(OUT/'selected_detector.json','固定权重与阈值配置')+' · '+link(OUT/'implementation_parity.json','复用入口逐像素核验')+' · '+link(ROOT/'src/photo_revival/finetuned_native_scratch_detection.py','检测调用入口')+'</p><p>复用入口仅接受512×512图像；任意尺寸推理及真实照片效果尚未验证。</p>')
    (OUT/'index.html').write_text('\n'.join(body),encoding='utf-8')
    class Links(HTMLParser):
        def __init__(self): super().__init__();self.links=[]
        def handle_starttag(self,tag,attrs):
            a=dict(attrs);self.links.extend(a[k] for k in ('href','src') if k in a)
    parser=Links();parser.feed((OUT/'index.html').read_text(encoding='utf-8'))
    for u in parser.links: assert (OUT/unquote(u)).is_file(),u
    write(OUT/'report_manifest.json',dict(status='passed',phase=phase,links_checked=len(parser.links),
        index_sha256=sha(OUT/'index.html'),source_galleries=len(bysource),
        sheets=[dict(source_id=s['source_id'],path=exp.relative(s['path']),sha256=sha(s['path'])) for s in sheets],
        training_negative_sheet=exp.relative(negative_sheet),browser_render_checked=False,contact_sheet_visual_review='pending'))
    print(json.dumps(dict(status='passed',phase=phase,links_checked=len(parser.links),sheets=len(sheets),galleries=len(bysource))),flush=True)


if __name__=='__main__':
    if '--training-preview' in sys.argv:
        print(negative_preview(exp.check()))
    else:
        main()
