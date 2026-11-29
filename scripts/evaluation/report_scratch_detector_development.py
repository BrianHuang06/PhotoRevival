"""Inspectable report of development-only detector selection and fixed54 replay."""
from __future__ import annotations
import hashlib
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
from urllib.parse import quote,unquote

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/scratch_detector_development_20261019'
LEVELS=('light','medium','heavy')
LN={'light':'轻度','medium':'中度','heavy':'重度'}
NAMES={'production256':'原权重 · 256 整图','base512':'原权重 · 原生 512',
       'mixed512':'混合训练权重 · 512 正反色','alpha_multiscale':'纹理 alpha 权重 · 256/512 正反色'}

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def local(path):
    p=(ROOT/path).resolve();p.relative_to(ROOT.resolve());return p
def url(path): return quote(Path(os.path.relpath(path,OUT)).as_posix(),safe='/')
def identity(source): return hashlib.sha256(source.encode()).hexdigest()[:12]
def percent(value): return '—' if value is None else f'{value*100:.2f}%'


def overlay(row,pred,method):
    import numpy as np
    from PIL import Image
    with Image.open(local(row['degraded_path'])) as im: rgb=np.array(im.convert('RGB'))
    with Image.open(local(row['mask_path'])) as im: truth=np.array(im.convert('L'))>0
    with Image.open(local(pred['outputs'][method+'_mask'])) as im: mask=np.array(im.convert('L'))>0
    out=rgb.copy()
    for support,color in ((truth&mask,(34,197,94)),(truth&~mask,(239,68,68)),(~truth&mask,(245,174,11))):
        out[support]=np.rint(.35*rgb[support]+.65*np.array(color)).astype(np.uint8)
    dest=OUT/'overlays'/f"{row['id']}_{method}.png"
    dest.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(out).save(dest)
    return dest


def images(row,pred,overlays):
    return [('配对参考',local(row['clean_path'])),('原图不修复',local(row['degraded_path'])),
        ('原检测掩码叠图',overlays[(row['id'],'production')]),('新候选掩码叠图',overlays[(row['id'],'selected')]),
        ('原检测 + Telea',local(pred['outputs']['production_telea'])),('新候选 + Telea',local(pred['outputs']['selected_telea']))]


def sheet(source,rows,predictions,overlays,lookup):
    from PIL import Image,ImageDraw,ImageFont
    width,height=1550,1060;panel=240;gap=14
    result=Image.new('RGB',(width,height),'#f2f6fa');draw=ImageDraw.Draw(result)
    title=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',25)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',14)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',12)
    draw.text((20,15),source+' · 冻结检测器后的对照',font=title,fill='#183649')
    draw.text((20,54),'绿色：检出新损伤　红色：漏检　黄色：误检；真实掩码仅用于评分和叠图，修复统一使用原生 Telea。',font=font,fill='#506d80')
    for col,(name,_) in enumerate(images(rows[0],predictions[rows[0]['id']],overlays)):
        draw.text((20+col*(panel+gap),82),name,font=font,fill='#183649')
    for i,level in enumerate(LEVELS):
        row=next(r for r in rows if r['level']==level);y=110+i*300
        draw.text((20,y),LN[level],font=font,fill='#506d80')
        for j,(name,path) in enumerate(images(row,predictions[row['id']],overlays)):
            x=20+j*(panel+gap)
            with Image.open(path) as im: result.paste(im.convert('RGB').resize((panel,panel),Image.Resampling.LANCZOS),(x,y+23))
            method={1:'input',2:'production',3:'selected',4:'production',5:'selected'}.get(j)
            if method:
                r=lookup[(row['id'],method)]
                label=f"召回 {r['recall']*100:.1f}% · 精度 {r['precision']*100:.1f}%" if j in (2,3) and r['precision'] is not None else f"整图 MSE {r['full_mse']:.2f} · 破损 {r['masked_mse']:.1f}"
            else: label='配对参考未用于检测或修复'
            draw.text((x,y+270),label,font=small,fill='#183649')
    draw.text((20,1030),'历史上已观察的合成验证来源 · 新候选只在另外 12 个开发来源选配置 · 图像缩放仅用于此预览',font=small,fill='#506d80')
    dest=OUT/'comparisons'/f'{identity(source)}.png';dest.parent.mkdir(parents=True,exist_ok=True);result.save(dest)
    return dest


def main():
    p=read(OUT/'protocol.json');selection=read(OUT/'selection.json');s=read(OUT/'summary.json')
    v=read(OUT/'confirmation/verification.json');dv=read(OUT/'development/verification.json')
    assert v['status']==dv['status']=='passed' and v['summary_sha256']==sha(OUT/'summary.json')
    assert v['records_sha256']==sha(OUT/'confirmation/records.json')
    assert v['selection_sha256']==dv['selection_sha256']==sha(OUT/'selection.json')
    parity=read(OUT/'implementation_parity.json')
    assert parity['status']=='passed' and parity['selection_sha256']==sha(OUT/'selection.json')
    assert parity['implementation_sha256']==sha(ROOT/'src/photo_revival/native_scratch_detection.py')
    for path,digest in read(OUT/'confirmation/assets.json').items(): assert sha(local(path))==digest
    predictions={r['id']:r for r in read(OUT/'confirmation/prediction_records.json')}
    lookup={(r['id'],r['method']):r for r in read(OUT/'confirmation/records.json')}
    overlays={(row['id'],m):overlay(row,predictions[row['id']],m) for row in p['confirmation'] for m in ('production','selected')}
    by_source={source:[r for r in p['confirmation'] if r['source_id']==source] for source in sorted({r['source_id'] for r in p['confirmation']})}
    chosen=list(p['visual_sources'])
    # Include worst failures and the prior automatic-mask face/structure failures.
    chosen+=list(dict.fromkeys(r['source_id'] for r in sorted(s['failures'],key=lambda r:r['full_mse_delta'],reverse=True)))[:3]
    chosen += [x for x in ('met_288057','image-324','image-063') if x in by_source]
    sheets=[dict(source_id=source,path=sheet(source,by_source[source],predictions,overlays,lookup),
                 selection='预先固定六来源' if source in p['visual_sources'] else '退步或上轮结构误检案例') for source in dict.fromkeys(chosen)]
    render(p,selection,s,v,lookup,predictions,overlays,by_source,sheets)
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.links=[];self.ids=[]
        def handle_starttag(self,tag,attrs):
            a=dict(attrs);self.links.extend(a[k] for k in ('src','href') if k in a)
            if 'id' in a:self.ids.append(a['id'])
    links=Links();links.feed((OUT/'index.html').read_text(encoding='utf-8'))
    assert len(links.ids)==len(set(links.ids))
    for ref in links.links: assert (ref[1:] in links.ids) if ref.startswith('#') else (OUT/unquote(ref)).is_file(),ref
    manifest=dict(status='passed',index_sha256=sha(OUT/'index.html'),summary_sha256=sha(OUT/'summary.json'),links_checked=len(links.links),
        source_galleries=54,overlays=len(overlays),sheets=[dict(source_id=r['source_id'],path=r['path'].relative_to(ROOT).as_posix(),sha256=sha(r['path']),selection=r['selection']) for r in sheets],
        browser_render_checked=False,contact_sheet_visual_review='pending')
    (OUT/'report_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    candidate=dict(preset=selection['selected_config']['preset'],threshold=selection['selected_config']['threshold'],
        configuration=p['presets'][selection['selected_config']['preset']],base=p['detector_base'],
        checkpoint_sha256=p['files_sha256'].get(p['presets'][selection['selected_config']['preset']]['checkpoint']),
        implementation='src/photo_revival/native_scratch_detection.py',implementation_sha256=parity['implementation_sha256'],
        inference=p['inference'],selection_sha256=sha(OUT/'selection.json'),verification_sha256=sha(OUT/'confirmation/verification.json'),
        confirmation_gate=s['gate']['status'],production_default_changed=False,
        use='Frozen research candidate; historical synthetic validation only, no real-photo deployment claim')
    (OUT/'selected_detector.json').write_text(json.dumps(candidate,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(report=str(OUT/'index.html'),sheets=len(sheets),links=len(links.links))),flush=True)


def render(p,selection,s,v,lookup,predictions,overlays,by_source,sheets):
    config=selection['selected_config']; selected_name=NAMES[config['preset']]
    methods=('input','production','selected');labels={'input':'原图不修复','production':'原检测 + Telea','selected':'新候选 + Telea'}
    a,b,inp=(s['groups'][m]['damaged'] for m in ('selected','production','input'))
    overall=[]
    for m in methods:
        group=s['groups'][m];d=group['damaged'];values=d['means']
        detection='<td>—</td><td>—</td><td>—</td>' if m=='input' else f'<td>{values["recall"]*100:.2f}%</td><td>{d["pixel_precision"]*100:.2f}%</td><td>{values["f1"]*100:.2f}%</td>'
        overall.append(f'<tr><th>{labels[m]}</th>{detection}<td>{values["masked_mse"]:.2f}</td><td>{values["full_mse"]:.3f}</td><td>{values["normal_mse"]:.3f}</td><td>{group["controls"]["means"]["full_mse"]:.3f}</td></tr>')
    development=[]
    for name,c in sorted(selection['candidates'].items(),key=lambda kv:kv[1]['selection_score']):
        m=c['damaged']['means']
        development.append(f'<tr class="{"chosen" if name==selection["selected"] else ""}"><th>{NAMES[c["preset"]]} {"✓ 最终选择" if name==selection["selected"] else ""}</th><td>{c["threshold"]:.2f}</td><td>{m["recall"]*100:.2f}%</td><td>{percent(c["damaged"]["pixel_precision"])}</td><td>{m["full_mse"]:.3f}</td><td>{m["normal_mse"]:.3f}</td><td>{c["controls"]["means"]["full_mse"]:.3f}</td><td>{"满足" if c["eligible"] else "未满足"}</td></tr>')
    levels=[]
    for level in LEVELS:
        old=s['by_level'][level]['production'];new=s['by_level'][level]['selected']
        levels.append(f'<tr><th>{LN[level]}</th><td>{old["means"]["recall"]*100:.2f}% → {new["means"]["recall"]*100:.2f}%</td><td>{old["pixel_precision"]*100:.2f}% → {new["pixel_precision"]*100:.2f}%</td><td>{old["means"]["full_mse"]:.3f} → {new["means"]["full_mse"]:.3f}</td><td>{old["means"]["normal_mse"]:.3f} → {new["means"]["normal_mse"]:.3f}</td></tr>')
    failure_ids={r['id'] for r in s['failures']}
    galleries=[]
    for source,rows in by_source.items():
        blocks=[]
        for row in rows:
            figs=[]
            for j,(name,path) in enumerate(images(row,predictions[row['id']],overlays)):
                m={1:'input',2:'production',3:'selected',4:'production',5:'selected'}.get(j)
                caption='' if m is None else f'整图 MSE {lookup[(row["id"],m)]["full_mse"]:.3f}'
                figs.append(f'<figure><figcaption>{name}</figcaption><a target="_blank" href="{url(path)}"><img loading="lazy" width="512" height="512" src="{url(path)}" alt="{html.escape(source)} {LN[row["level"]]} {name}"></a><small>{caption}</small></figure>')
            blocks.append(f'<h4>{LN[row["level"]]} · <small>{row["id"]}</small></h4><div class="images">'+''.join(figs)+'</div>')
        c=lookup[(source+'_control','selected')];cb=lookup[(source+'_control','production')]
        control=predictions[source+'_control']
        blocks.append(f'<p>配对参考图误改检查：原检测 MSE {cb["full_mse"]:.3f}，新候选 {c["full_mse"]:.3f}。<a href="{url(local(control["outputs"]["production_telea"]))}">原检测结果</a> · <a href="{url(local(control["outputs"]["selected_telea"]))}">新候选结果</a></p>')
        galleries.append(f'<details class="source" id="s-{identity(source)}" data-name="{html.escape(source)}" data-failure="{str(any(r["id"] in failure_ids for r in rows)).lower()}"><summary>{html.escape(source)}</summary>'+''.join(blocks)+'</details>')
    failures=''.join(f'<tr><td><a href="#s-{identity(r["source_id"])}">{html.escape(r["source_id"])}</a></td><td>{LN[r["level"]]}</td><td>{labels[r["baseline"]]}</td><td>{r["full_mse_delta"]:+.3f}</td><td>{r["masked_mse_delta"]:+.3f}</td></tr>' for r in sorted(s['failures'],key=lambda r:r['full_mse_delta'],reverse=True))
    comparisons=''.join(f'<figure class="sheet"><figcaption>{html.escape(r["source_id"])} · {r["selection"]}</figcaption><a target="_blank" href="{url(r["path"])}"><img loading="lazy" src="{url(r["path"])}" alt="{html.escape(r["source_id"])} 对照图"></a></figure>' for r in sheets)
    clause_labels={'full_mse_reduction_vs_production_at_least5pct':'整图 MSE 相对原检测至少下降 5%',
        'full_mse_below_input':'整图 MSE 低于不修复','masked_mse_below_production':'破损区 MSE 低于原检测',
        'normal_mse_no_worse_than_production':'破损图正常区误差不增加','clean_control_mse_no_worse_than_production':'配对参考图误改不增加',
        'recall_higher_than_production':'平均召回提升','source_wins_at_least36':'至少 36/54 个来源整图改善'}
    gates=''.join(f'<li>{"✓" if ok else "✗"} {clause_labels[k]}</li>' for k,ok in s['gate']['clauses'].items())
    ci=s['full_mse_reduction_vs_production_bootstrap95']
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>划痕检测改进 · 开发筛选与 54 来源回测</title><style>
*{box-sizing:border-box}body{margin:0;background:#eff3f6;color:#183548;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1680px;margin:auto;padding:28px}section,header{background:#fff;padding:25px;border:1px solid #d6e2e9;border-radius:12px;margin:18px 0}h1{font-size:32px;line-height:1.3}h2{font-size:23px;margin-top:0}p{max-width:1250px}small,.muted{color:#5f7787}.eyebrow{color:#007f8d;font-size:13px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:15px}.card{background:#eef7f8;padding:17px;border-radius:8px}.card strong{display:block;font-size:28px}.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:14px}td,th{padding:11px;text-align:right;border-bottom:1px solid #dbe5eb}td:first-child,th:first-child{text-align:left}thead{background:#f0f5f8}.chosen{background:#ddf5ee}.source{padding:15px;border:1px solid #cbdce5;border-radius:7px;margin:15px 0}.source>summary{font-size:18px;font-weight:650;cursor:pointer}.images{display:grid;grid-template-columns:repeat(6,minmax(170px,1fr));gap:12px;overflow:auto}.images figure{margin:0}.images img{width:100%;height:auto}.images figcaption{font-size:13px;margin:5px 0}.sheet{margin:25px 0}.sheet img{display:block;max-width:100%}a{color:#007e95}.controls{display:flex;gap:20px;align-items:center;flex-wrap:wrap}input[type=search],button{font:inherit;border:1px solid #b5cbd7;border-radius:6px;padding:10px}button{background:#eaf5f8;cursor:pointer}[hidden]{display:none!important}code{word-break:break-all}@media(max-width:760px){main{padding:12px}section,header{padding:16px}.cards{grid-template-columns:1fr 1fr}.images{grid-template-columns:repeat(6,170px)}h1{font-size:25px}}
</style><main>'''
    page+=f'''<header><span class="eyebrow">PHOTO REVIVAL / 划痕检测改进</span><h1>先在 12 个开发来源选配置，再固定回测 54 个来源</h1><p>选中：<strong>{selected_name}，阈值 {config['threshold']:.2f}</strong>。只复用现有权重，本轮没有新增训练或损伤数据。所有修复统一使用原生 RGB Telea，半径 3，仅写回自动掩码区域。</p><div class="cards"><div class="card">平均召回率<strong>{b['means']['recall']*100:.2f}% → {a['means']['recall']*100:.2f}%</strong><small>54 来源 × 三种强度</small></div><div class="card">像素合并精确率<strong>{b['pixel_precision']*100:.2f}% → {a['pixel_precision']*100:.2f}%</strong><small>全部 TP / (TP + FP)</small></div><div class="card">整图 MSE 下降<strong>{s['full_mse_reduction_vs_production_percent']:.2f}%</strong><small>相对原检测 + Telea</small></div><div class="card">来源整图胜出<strong>{s['source_full_mse_wins_vs_production']}/54</strong><small>相对原检测 + Telea</small></div></div></header>
<section><h2>固定回测结果</h2><p>来源平均：先平均每张照片三个强度，再平均 54 个来源。MSE 使用 0–255 RGB，越低越好。召回及 F1 是来源平均；精确率为像素合并。最后一列是在 54 张未新增损伤的配对参考图上测得的改动代价。</p><div class="scroll"><table><thead><tr><th>方法</th><th>召回</th><th>精确率</th><th>F1</th><th>破损区 MSE</th><th>整图 MSE</th><th>正常区 MSE</th><th>参考图误改 MSE</th></tr></thead><tbody>{''.join(overall)}</tbody></table></div><p>相对不修复，整图 MSE 降幅 {s['full_mse_reduction_vs_input_percent']:.2f}%，{s['source_full_mse_wins_vs_input']}/54 个来源胜出。相对原检测的降幅，来源 bootstrap 95% 区间为 {ci[0]:.2f}% 至 {ci[1]:.2f}%；该区间条件于已经选择的模型和配置，不包含模型选择不确定性。</p><h3>预设确认判据：{'通过' if s['gate']['status']=='passed' else '未全部通过'}</h3><ul>{gates}</ul></section>
<section><h2>不同损伤强度</h2><div class="scroll"><table><thead><tr><th>强度</th><th>召回：原 → 新</th><th>精确率：原 → 新</th><th>整图 MSE：原 → 新</th><th>正常区 MSE：原 → 新</th></tr></thead><tbody>{''.join(levels)}</tbody></table></div></section>
<section><h2>开发选择过程</h2><p>四种预先列出的检测配置 × 八个阈值，只在原来的 12 个开发来源（36 对破损图、12 张配对参考图）选择。候选必须同时满足整图改善、破损区改善、正常区和参考图误改不增加、召回不降低，以及至少 8/12 个来源相对原检测和不修复均获益。在合格者中最小化破损图整图 MSE 与参考图误改 MSE 的等权均值。候选全部列出，54 个回测来源未参与本轮选择。</p><div class="scroll"><table><thead><tr><th>配置</th><th>阈值</th><th>召回</th><th>精确率</th><th>整图 MSE</th><th>正常区 MSE</th><th>参考图误改 MSE</th><th>全部约束</th></tr></thead><tbody>{''.join(development)}</tbody></table></div></section>
<section><h2>重点对照图</h2><p>绿色：正确检出；红色：漏检；黄色：误检。叠图只是分析展示，不参与预测。包含原先预选的六个来源、新候选退步案例，以及上轮面部和建筑误改案例。点击查看大图。</p>{comparisons}</section>
<section><h2>全部 54 个来源</h2><div class="controls"><input id="search" type="search" aria-label="搜索来源" placeholder="输入来源名"><label><input id="fail" type="checkbox"> 仅含退步记录的来源</label><button id="expand">展开当前结果</button><button id="collapse">收起</button><span id="count"></span></div>{''.join(galleries)}</section>
<section><h2>完整退步记录</h2><p>相对所列基线，只要整图或破损区 MSE 任一上升就披露。正数为退步，未据此调整阈值或排除样本。</p><details><summary>展开 {len(s['failures'])} 条比较记录</summary><div class="scroll"><table><thead><tr><th>来源</th><th>强度</th><th>基线</th><th>整图 MSE 差</th><th>破损区 MSE 差</th></tr></thead><tbody>{failures}</tbody></table></div></details></section>
<section><h2>证据边界与复核</h2><p>这些来源和部分候选模型在历史实验中已经被观察或用于设计，因此这次是当前阶段固定配置的回测，不能称为全新盲测。已核查 625 个训练来源与本批验证没有来源、内容分组和完全相同目标图的重叠；原预训练网络训练来源未知，纹理素材仍可能跨划分共用。配对参考图可能自带旧损伤，零误改目标表示保留参考图内容。</p><p>开发阶段独立重算 1,536 条候选记录和选择规则；确认阶段独立重算 648 条记录、重建 432 张修复图，并重放 {len(v['response_replays'])} 个检测响应。重放复用冻结网络定义，另写权重加载与预处理。输入、权重和旧实验哈希保持一致，未读取封存测试图。生产默认检测器未更改；后续还需用可信真实划痕标注检验正常结构保护。</p><p>可复用入口 <code>Native512ScratchDetector</code> 接受原生 512×512 图像，默认阈值 0.6；18 个固定样本的响应图与二值掩码已和本次冻结输出逐像素核对一致。该入口拒绝未验证的其他尺寸。</p><p><a href="protocol.json">冻结协议</a> · <a href="selection.json">开发选择</a> · <a href="development/verification.json">开发独立复核</a> · <a href="summary.json">回测汇总</a> · <a href="confirmation/records.json">逐图指标</a> · <a href="confirmation/verification.json">回测独立复核</a> · <a href="implementation_parity.json">新入口等价性</a> · <a href="../telea_residual_a_auto_masks_20261019/index.html">上一轮默认检测结果</a></p><p class="muted">协议 SHA-256：<code>{s['protocol_sha256']}</code></p></section></main>'''
    page+='''<script>const rows=[...document.querySelectorAll('.source')];function filter(){const q=document.querySelector('#search').value.toLowerCase(),f=document.querySelector('#fail').checked;rows.forEach(r=>r.hidden=!r.dataset.name.toLowerCase().includes(q)||(f&&r.dataset.failure!=='true'));document.querySelector('#count').textContent=rows.filter(r=>!r.hidden).length+' / 54 个来源'}document.querySelector('#search').oninput=filter;document.querySelector('#fail').onchange=filter;document.querySelector('#expand').onclick=()=>rows.filter(r=>!r.hidden).forEach(r=>r.open=true);document.querySelector('#collapse').onclick=()=>rows.forEach(r=>r.open=false);document.querySelectorAll('a[href^="#s-"]').forEach(a=>a.onclick=()=>{const r=document.querySelector(a.getAttribute('href'));r.hidden=false;r.open=true});filter();</script></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')


if __name__=='__main__':main()
