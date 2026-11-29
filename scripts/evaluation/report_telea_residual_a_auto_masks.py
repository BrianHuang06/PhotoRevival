"""Local Chinese report of the independently verified automatic-mask diagnostic."""
from __future__ import annotations
import hashlib
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
from urllib.parse import quote, unquote

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/telea_residual_a_auto_masks_20261019'
METHODS=('input','telea','A_seed42','A_seed7','A_seed123')
LEVELS=('light','medium','heavy')
LABELS={'clean':'配对参考','input':'原图不修复','overlay':'检出／漏检／误检','telea':'自动掩码 · Telea',
        'A_seed42':'自动掩码 · A42','A_seed7':'自动掩码 · A7','A_seed123':'自动掩码 · A123'}
LN={'light':'轻度','medium':'中度','heavy':'重度'}

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def local(path):
    value=(ROOT/path).resolve()
    value.relative_to(ROOT.resolve())
    return value
def url(path): return quote(Path(os.path.relpath(path,OUT)).as_posix(),safe='/')
def identity(source): return hashlib.sha256(source.encode()).hexdigest()[:12]


def overlay(row,pred):
    import numpy as np
    from PIL import Image
    original=np.array(Image.open(local(row['degraded_path'])).convert('RGB'))
    truth=np.array(Image.open(local(row['mask_path'])).convert('L'))>0
    detected=np.array(Image.open(local(pred['mask']['path'])).convert('L'))>0
    result=original.copy()
    for where,color in ((truth&detected,(34,197,94)),(truth&~detected,(239,68,68)),(~truth&detected,(245,174,11))):
        result[where]=np.rint(.35*original[where]+.65*np.array(color)).astype(np.uint8)
    destination=OUT/'overlays'/f"{row['id']}.png"
    destination.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(result).save(destination)
    return destination


def path_for(row,method,lookup,overlays):
    if method=='clean': return local(row['clean_path'])
    if method=='overlay': return overlays[row['id']]
    return local(lookup[(row['id'],method)]['outputs']['writeback']['path'])


def sheet(source,rows,lookup,overlays,det):
    from PIL import Image,ImageDraw,ImageFont
    columns=('clean','input','overlay','telea','A_seed42','A_seed7','A_seed123')
    panel=220
    width=40+7*panel+6*12
    height=105+3*290+35
    image=Image.new('RGB',(width,height),'#f3f6fa')
    draw=ImageDraw.Draw(image)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',12)
    title=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',24)
    draw.text((20,12),source+' · 固定阈值 0.4 的自动掩码',font=title,fill='#163547')
    draw.text((20,49),'绿色：正确检出   红色：漏检   黄色：误检；叠图仅供分析，未用于修复。数值为真实破损区 MSE。',font=font,fill='#4b6476')
    for col,method in enumerate(columns): draw.text((20+col*(panel+12),79),LABELS[method],font=font,fill='#163547')
    for index,level in enumerate(LEVELS):
        row=next(r for r in rows if r['level']==level)
        y=105+index*290
        draw.text((20,y),LN[level],font=font,fill='#4b6476')
        for col,method in enumerate(columns):
            x=20+col*(panel+12)
            with Image.open(path_for(row,method,lookup,overlays)) as im:
                image.paste(im.convert('RGB').resize((panel,panel),Image.Resampling.LANCZOS),(x,y+23))
            if method=='clean': label='参考图不参与推理'
            elif method=='overlay': label=f"召回 {det[row['id']]['recall']*100:.1f}% · 预测面积 {det[row['id']]['predicted_coverage']*100:.1f}%"
            else: label=f"真实破损 MSE {lookup[(row['id'],method)]['primary_metrics']['masked_mse']:.2f}"
            draw.text((x,y+251),label,font=small,fill='#163547')
    draw.text((20,height-25),'历史验证集 · 所有方法共享同一自动掩码 · 三份 A 独立推理，无图像融合 · 缩图供预览，报告含原生 512 图',font=small,fill='#4b6476')
    dest=OUT/'comparisons'/f'{identity(source)}.png'
    dest.parent.mkdir(parents=True,exist_ok=True)
    image.save(dest)
    return dest


def main():
    p=read(OUT/'protocol.json')
    s=read(OUT/'evaluation_summary.json')
    v=read(OUT/'verification.json')
    assert v['status']=='passed' and v['summary_sha256']==sha(OUT/'evaluation_summary.json')
    assert v['records_sha256']==sha(OUT/'evaluation_records.json')
    assert v['prediction_sha256']==sha(OUT/'prediction_records.json') and v['detection_sha256']==sha(OUT/'detection_records.json')
    records=read(OUT/'evaluation_records.json')
    lookup={(r['id'],r['method']):r for r in records}
    predictions={r['id']:r for r in read(OUT/'prediction_records.json')}
    det={r['id']:r for r in read(OUT/'detection_records.json')}
    for pred in predictions.values():
        for asset in [pred['mask'],pred['response'],*(a for outputs in pred['outputs'].values() for a in outputs.values())]:
            assert sha(local(asset['path']))==asset['sha256']
    overlays={row['id']:overlay(row,predictions[row['id']]) for row in p['samples']}
    by_source={source:[r for r in p['samples'] if r['source_id']==source] for source in sorted({r['source_id'] for r in p['samples']})}
    fixed=p['visual_sources']
    extra=[]
    for baseline,key in (('input','full_mse_delta'),('telea','damaged_mse_delta')):
        ranked=sorted([r for r in s['failures'] if r['baseline']==baseline and r[key]>0],key=lambda r:r[key],reverse=True)
        extra.extend(list(dict.fromkeys(r['source_id'] for r in ranked))[:3])
    chosen=list(dict.fromkeys([*fixed,*extra]))
    sheets=[dict(source_id=source,path=sheet(source,by_source[source],lookup,overlays,det),
                 selection='预先固定的六个来源' if source in fixed else '事后按退步大小选取，未排除任何结果') for source in chosen]
    render(p,s,v,lookup,predictions,det,overlays,by_source,sheets)
    class Links(HTMLParser):
        def __init__(self): super().__init__(); self.links=[]; self.ids=[]
        def handle_starttag(self,tag,attrs):
            a=dict(attrs)
            self.links.extend(a[k] for k in ('href','src') if k in a)
            if 'id' in a: self.ids.append(a['id'])
    parser=Links()
    parser.feed((OUT/'index.html').read_text(encoding='utf-8'))
    assert len(parser.ids)==len(set(parser.ids))
    for link in parser.links:
        assert (link[1:] in parser.ids) if link.startswith('#') else (OUT/unquote(link)).is_file(),link
    manifest=dict(status='passed',report_sha256=sha(OUT/'index.html'),links_checked=len(parser.links),source_galleries=len(by_source),
        overlays=len(overlays),summary_sha256=sha(OUT/'evaluation_summary.json'),verification_sha256=sha(OUT/'verification.json'),
        comparison_sheets=[dict(source_id=r['source_id'],path=r['path'].relative_to(ROOT).as_posix(),sha256=sha(r['path']),selection=r['selection']) for r in sheets],
        rendering_only=True,visual_review='Contact sheets still require human/assistant image inspection; link audit does not certify browser rendering.')
    (OUT/'report_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(report=str(OUT/'index.html'),sheets=len(sheets),links=manifest['links_checked'])),flush=True)


def render(p,s,v,lookup,predictions,det,overlays,by_source,sheets):
    means=s['means']
    d=s['detection']['overall']
    seed=s['seed_summary']
    overall=[]
    for method in METHODS:
        m=means[method]
        known=m['masked_mse'] if method=='input' else s['known_mask_comparison'][method]['masked_mse']['known_mask']
        c=s['contrasts'].get(method+'_vs_telea')
        extra=f"{c['reduction_percent']:.3f}% · {c['source_wins']}/54" if c else '—'
        overall.append(f'<tr><th>{LABELS[method]}</th><td>{known:.2f}</td><td>{m["masked_mse"]:.2f}</td><td>{extra}</td><td>{m["full_mse"]:.3f}</td><td>{m["normal_mse"]:.4f}</td><td>{m["normal_changed_fraction"]*100:.3f}%</td></tr>')
    levels=[]
    for level in LEVELS:
        dl=s['detection']['by_level'][level]
        cells=''.join(f'<td>{s["by_level"][level][m]["masked_mse"]:.2f}</td>' for m in METHODS)
        levels.append(f'<tr><th>{LN[level]}</th><td>{100*dl["macro"]["recall"]:.2f}%</td><td>{100*dl["pixel_micro"]["precision"]:.2f}%</td>{cells}</tr>')
    failures=[]
    failure_ids={r['id'] for r in s['failures']}
    for row in sorted(s['failures'],key=lambda r:r['full_mse_delta'],reverse=True):
        failures.append(f'<tr><td><a href="#source-{identity(row["source_id"])}">{html.escape(row["source_id"])}</a></td><td>{LN[row["level"]]}</td><td>{LABELS[row["method"]]}</td><td>{LABELS[row["baseline"]]}</td><td>{row["damaged_mse_delta"]:+.3f}</td><td>{row["full_mse_delta"]:+.3f}</td></tr>')
    galleries=[]
    for source,rows in by_source.items():
        blocks=[]
        for row in rows:
            figures=[]
            for method in ('clean','input','overlay','telea','A_seed42','A_seed7','A_seed123'):
                src=url(path_for(row,method,lookup,overlays))
                caption='' if method in ('clean','overlay') else f'MSE {lookup[(row["id"],method)]["primary_metrics"]["masked_mse"]:.2f}'
                figures.append(f'<figure><figcaption>{LABELS[method]}</figcaption><a href="{src}" target="_blank"><img loading="lazy" src="{src}" width="512" height="512" alt="{html.escape(source)} {LN[row["level"]]} {LABELS[method]}"></a><small>{caption}</small></figure>')
            detection=det[row['id']]
            precision='无检出' if detection['precision'] is None else f'{detection["precision"]*100:.2f}%'
            blocks.append(f'<h4>{LN[row["level"]]} · <small>{row["id"]}</small></h4><p>召回 {detection["recall"]*100:.2f}% · 精确率 {precision} · <a href="{url(local(row["mask_path"]))}">真实掩码</a> · <a href="{url(local(predictions[row["id"]]["mask"]["path"]))}">自动掩码</a></p><div class="images">'+''.join(figures)+'</div>')
        flagged=any(r['id'] in failure_ids for r in rows)
        galleries.append(f'<details class="source" data-name="{html.escape(source)}" data-failure="{str(flagged).lower()}" id="source-{identity(source)}"><summary>{html.escape(source)} <small>{"含退步记录" if flagged else "无退步记录"}</small></summary>'+''.join(blocks)+'</details>')
    comparisons=''.join(f'<figure class="sheet"><figcaption>{html.escape(r["source_id"])} · {r["selection"]}</figcaption><a href="{url(r["path"])}" target="_blank"><img loading="lazy" src="{url(r["path"])}" alt="{html.escape(r["source_id"])} 比较图"></a></figure>' for r in sheets)
    gate_labels={'damage_reduction_at_least5pct':'破损区改善不足 5%', 'source_wins_at_least36':'胜出来源不足 36 个',
        'full_mse_no_worse_than_telea':'整图误差高于 Telea', 'full_mse_no_worse_than_input':'整图误差高于原图',
        'normal_mse_no_worse_than_telea':'正常区误差高于 Telea', 'boundary_mae_no_worse_than_telea':'边缘误差高于 Telea',
        'outside_predicted_mask_unchanged':'预测掩码外发生改动'}
    gate_text='；'.join(f'A{seed_id}：'+('通过' if gate['status']=='passed' else '未通过（'+'、'.join(gate_labels[k] for k,vv in gate['clauses'].items() if not vv)+'）') for seed_id,gate in s['gates'].items())
    decomposition=[]
    for method in METHODS[1:]:
        m=means[method]
        fp=m['false_positive_full_mse_contribution']
        benefit=means['input']['full_mse']-(m['full_mse']-fp)
        decomposition.append(f'<tr><th>{LABELS[method]}</th><td>{benefit:.3f}</td><td>{fp:.3f}</td><td>{m["full_mse"]-means["input"]["full_mse"]:+.3f}</td></tr>')
    retention='；'.join(f'A{seed_id} {s["known_mask_comparison"][f"A_seed{seed_id}"]["masked_mse"]["gain_retained_percent"]:.2f}%' for seed_id in (42,7,123))
    ci=seed['A_over_telea_reduction_bootstrap95']
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A 组自动掩码诊断 · 54 来源</title><style>
*{box-sizing:border-box}body{margin:0;background:#edf2f6;color:#173346;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1780px;margin:auto;padding:28px}h1{font-size:32px;line-height:1.3}h2{font-size:23px;margin-top:0}h3{font-size:18px}p{max-width:1250px}a{color:#007d92}section,.hero{background:white;border:1px solid #d5e0e8;border-radius:12px;padding:24px;margin:18px 0}.muted,small{color:#607587}.tag{font-size:13px;letter-spacing:.05em;color:#007d92}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.card{background:#f0f6fa;padding:16px;border-radius:8px}.card strong{display:block;font-size:30px}.scroll{overflow-x:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:14px}td,th{text-align:right;padding:11px 13px;border-bottom:1px solid #dce5eb}th:first-child,td:first-child{text-align:left}thead{background:#eff5f8}.source{margin:14px 0;border:1px solid #cbdbe6;border-radius:8px;padding:14px}.source>summary{cursor:pointer;font-size:18px;font-weight:650}.source small{font-size:12px;font-weight:400;margin-left:10px}.images{display:grid;grid-template-columns:repeat(7,minmax(150px,1fr));gap:10px;overflow-x:auto}.images figure{margin:0}.images img{display:block;width:100%;height:auto}.images figcaption{font-size:12px;margin-bottom:7px}.sheet{margin:22px 0}.sheet img{max-width:100%;display:block}.sheet figcaption{margin-bottom:10px}.controls{display:flex;gap:20px;flex-wrap:wrap;align-items:center}input[type=search]{padding:11px;font:inherit;border:1px solid #b9cdd9;border-radius:6px}button{padding:10px;font:inherit;background:#eef6f9;border:1px solid #b9cdd9;border-radius:6px;cursor:pointer}code{word-break:break-all}li{margin:6px 0}[hidden]{display:none!important}@media(max-width:760px){main{padding:12px}section,.hero{padding:17px}.cards{grid-template-columns:1fr 1fr}.images{grid-template-columns:repeat(7,165px)}h1{font-size:26px}}
</style><main>'''
    page+=f'''<div class="hero"><span class="tag">PHOTO REVIVAL / 冻结配置的自动掩码评测</span><h1>54 个来源：A 的收益能穿过检测环节吗？</h1><p>162 对既有合成破损图 · 原图、Telea、A42 / A7 / A123 · 默认检测器 local-unet-overlap-v1，阈值 0.4。真实掩码仅用于评分。</p><div class="cards"><div class="card">来源平均召回率<strong>{d['macro']['recall']*100:.2f}%</strong><small>全部 162 对，含空掩码</small></div><div class="card">像素合并精确率<strong>{d['pixel_micro']['precision']*100:.2f}%</strong><small>全部 TP / (TP + FP)</small></div><div class="card">A 相对自动 Telea<strong>{seed['A_over_telea_reduction_percent']:.3f}%</strong><small>三份 A 的指标均值</small></div><div class="card">未检出的原始误差<strong>{s['missed_error_floor']['percent_of_input_damaged_error']:.2f}%</strong><small>固定掩码下无法被修复的误差</small></div></div></div>
<section><h2>结论和适用范围</h2><p>已知掩码下，A 相对 Telea 的破损区 MSE 降幅为 {seed['known_mask_A_over_telea_reduction_percent']:.2f}%；使用固定自动掩码后为 {seed['A_over_telea_reduction_percent']:.3f}%（来源 bootstrap 95% 区间 {ci[0]:.3f}% 至 {ci[1]:.3f}%，条件于三份现有权重）。这些数值不是对三张预测图进行融合。</p><p>与各自已知掩码结果相比，自动掩码保留的修复收益：{retention}。定义为「原图误差 − 自动掩码误差」除以「原图误差 − 已知掩码误差」。漏检区的破损 MSE 贡献为 {s['missed_error_floor']['masked_mse']:.2f}；即使掩码内修复完美，当前掩码也无法消除这部分误差。</p><p>新冻结的自动掩码工程筛选：{html.escape(gate_text)}。此筛选同时检查破损区至少改善 5%、至少 36/54 个来源胜出、整图和正常区误差、边缘误差及预测范围外不改动；不代表上线许可。</p><p class="muted">这 54 个来源已在历史实验中被观察，并非新的盲测。预训练检测器的原始训练来源重叠未知。真实掩码只描述本次合成损伤；参考图自带的旧缺陷不在该标注内。本轮没有训练、调阈值或读取封存测试集。</p></section>
<section><h2>同一批来源的已知掩码与自动掩码对照</h2><p>所有 MSE 使用 0–255 RGB；先平均每个来源的三个强度，再平均 54 个来源。正常区指真实合成掩码外，原图在该区域误差为零。数值越小越好。</p><div class="scroll"><table><thead><tr><th>方法</th><th>已知掩码破损 MSE</th><th>自动掩码破损 MSE</th><th>相对自动 Telea 降幅 · 来源胜数</th><th>自动整图 MSE</th><th>正常区 MSE</th><th>正常像素被改动</th></tr></thead><tbody>{''.join(overall)}</tbody></table></div></section>
<section><h2>检测与损伤强度</h2><p>空掩码 {d['empty_masks']}/162；像素合并召回 {d['pixel_micro']['recall']*100:.2f}%，F1 {d['pixel_micro']['f1']*100:.2f}%。平均真实破损覆盖 {d['macro']['true_coverage']*100:.2f}%，预测覆盖 {d['macro']['predicted_coverage']*100:.2f}%。精确率的逐图平均排除空预测，实际计入 {d['precision_nonempty_pairs']} 对；所有召回率均包含空预测。</p><div class="scroll"><table><thead><tr><th>强度</th><th>平均召回</th><th>像素合并精确率</th><th>原图 MSE</th><th>Telea MSE</th><th>A42 MSE</th><th>A7 MSE</th><th>A123 MSE</th></tr></thead><tbody>{''.join(levels)}</tbody></table></div></section>
<section><h2>为什么破损区有所改善，整图反而退步</h2><p>下面把整图 MSE 分成真实破损区的修复收益与误检区域新增损伤。两部分使用同一个整图分母；漏检区保持原图，因此没有收益。此配置下，误检损伤超过了破损区修复收益。</p><div class="scroll"><table><thead><tr><th>方法</th><th>破损修复减少的整图 MSE</th><th>误检新增整图 MSE</th><th>整图净变化（正数为退步）</th></tr></thead><tbody>{''.join(decomposition)}</tbody></table></div><p>另外，在共享自动掩码下，A 三种子平均的已检出破损误差贡献为 {seed['means']['detected_damage_mse_contribution']:.3f}，Telea 为 {means['telea']['detected_damage_mse_contribution']:.3f}。因此问题不只有漏检；A 对自动掩码形态的适应性也需要单独检验，当前结果尚不能确认具体机制。</p><h3>下一步优先修检测环节</h3><p>先核对现有候选检测器的训练来源，在开发来源上同时检查召回与正常区损伤，并以固定 Telea 的整图收益筛选配置。选定后冻结权重和阈值，再在这 54 个来源回测；不在这 54 个来源上调阈值。待检测链路取得净收益后，再检验 A 是否需要用自动掩码训练来适应掩码误差。</p></section>
<section><h2>预先选定的来源与退步案例</h2><p>绿色为正确检出，红色为漏检，黄色为误检。叠图只用于此报告；点击图片查看大图。六个预选来源沿用第一轮，额外案例按整图或破损区退步选取。</p>{comparisons}</section>
<section><h2>全部 54 个来源</h2><div class="controls"><input id="search" type="search" placeholder="输入来源名" aria-label="搜索来源"><label><input id="only-fail" type="checkbox"> 只显示含退步记录的来源</label><button id="expand">展开当前结果</button><button id="collapse">收起</button><span id="count"></span></div>{''.join(galleries)}</section>
<section><h2>全部退步记录</h2><p>只要相对所列基线的破损区 MSE 或整图 MSE 上升，就纳入表内；正数表示退步。可能有破损区改善而整图变差的案例，不应忽略。</p><details><summary>展开 {len(failures)} 条方法／基线记录</summary><div class="scroll"><table><thead><tr><th>来源</th><th>强度</th><th>方法</th><th>基线</th><th>破损 MSE 差</th><th>整图 MSE 差</th></tr></thead><tbody>{''.join(failures)}</tbody></table></div></details></section>
<section><h2>复核和可重现资料</h2><p>独立重算 810 条最终图像指标，重新生成 162 张 Telea，重建 162 张阈值掩码；在固定六来源上重放 {len(v['detector_replays'])} 次检测、核验 {len(v['independent_A_forwards'])} 次 A 独立前向。检测重放复用冻结的网络定义，另写预处理；SSIM 使用相同库。所有输入和旧实验哈希保持一致。</p><p><a href="protocol.json">冻结协议</a> · <a href="evaluation_summary.json">完整汇总</a> · <a href="detection_records.json">逐图检测</a> · <a href="evaluation_records.json">逐图修复指标</a> · <a href="prediction_records.json">预测溯源</a> · <a href="verification.json">独立复核</a> · <a href="../telea_residual_a_seeds_20261019/index.html">上一轮已知掩码三种子报告</a></p><p class="muted">协议 SHA-256：<code>{s['protocol_sha256']}</code></p></section></main>'''
    page+='''<script>const all=[...document.querySelectorAll('.source')];function filter(){const q=document.querySelector('#search').value.toLowerCase();const f=document.querySelector('#only-fail').checked;let n=0;all.forEach(e=>{e.hidden=!e.dataset.name.toLowerCase().includes(q)||(f&&e.dataset.failure!=='true');if(!e.hidden)n++});document.querySelector('#count').textContent=n+' / 54 个来源'}document.querySelector('#search').addEventListener('input',filter);document.querySelector('#only-fail').addEventListener('change',filter);document.querySelector('#expand').onclick=()=>all.filter(e=>!e.hidden).forEach(e=>e.open=true);document.querySelector('#collapse').onclick=()=>all.forEach(e=>e.open=false);document.querySelectorAll('a[href^="#source-"]').forEach(a=>a.addEventListener('click',()=>{const d=document.querySelector(a.getAttribute('href'));d.hidden=false;d.open=true}));filter();</script></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')


if __name__=='__main__': main()
