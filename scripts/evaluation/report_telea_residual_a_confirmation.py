"""Read verified confirmation results and render a local Chinese review report."""
from __future__ import annotations

import csv
from datetime import datetime,timedelta,timezone
import hashlib
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/telea_residual_a_confirmation_20261019'
LEVELS=('light','medium','heavy')
LEVEL_LABELS={'light':'轻度','medium':'中度','heavy':'重度'}
METHOD_LABELS={'input':'原图（不修复）','telea':'Telea','A':'A · Telea＋残差修正'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def url(path):
    return quote(Path(os.path.relpath(path,OUT)).as_posix(),safe='/')


def local(path):
    result=(ROOT/path).resolve()
    result.relative_to(ROOT.resolve())
    return result


def number(value,places=2):
    return '—' if value is None else f'{value:.{places}f}'


def asset(row,method,lookup):
    return local(row['clean_path']) if method=='clean' else local(lookup[(row['id'],method)]['outputs']['writeback']['path'])


def contact_sheet(source,rows,lookup,destination):
    from PIL import Image,ImageDraw,ImageFont
    panel=288
    margin=20
    gap=12
    width=margin*2+4*panel+3*gap
    top=112
    row_height=354
    canvas=Image.new('RGB',(width,top+3*row_height+48),'#f6f8fb')
    draw=ImageDraw.Draw(canvas)
    font_path='C:/Windows/Fonts/msyh.ttc'
    bold_path='C:/Windows/Fonts/msyhbd.ttc'
    font=ImageFont.truetype(font_path,16)
    small=ImageFont.truetype(font_path,13)
    heading=ImageFont.truetype(bold_path,25)
    draw.text((margin,16),f'{source}  ·  轻／中／重三档',font=heading,fill='#142b3b')
    draw.text((margin,56),'固定权重确认 · 原生 512×512 · 已知合成掩码 · 显示缩图，原文件不变',font=font,fill='#52657a')
    methods=('clean','input','telea','A')
    labels=('配对参考图','原图（不修复）','Telea','A · Telea＋残差修正')
    for column,label in enumerate(labels):
        draw.text((margin+column*(panel+gap),84),label,font=font,fill='#142b3b')
    for index,level in enumerate(LEVELS):
        row=next(r for r in rows if r['level']==level)
        y=top+index*row_height
        draw.text((margin,y),LEVEL_LABELS[level],font=font,fill='#52657a')
        for column,method in enumerate(methods):
            x=margin+column*(panel+gap)
            with Image.open(asset(row,method,lookup)) as im:
                canvas.paste(im.convert('RGB').resize((panel,panel),Image.Resampling.LANCZOS),(x,y+24))
            if method!='clean':
                metrics=lookup[(row['id'],method)]['primary_metrics']
                draw.text((x,y+318),f"破损 MSE {metrics['masked_mse']:.2f} · 边缘 MAE {metrics['inner_boundary_mae']:.2f}",font=small,fill='#142b3b')
            else:
                draw.text((x,y+318),'现有配对参考；不作为模型输入',font=small,fill='#52657a')
    draw.text((margin,canvas.height-30),'这是历史上已观察的验证数据，不是封存盲测；本轮未训练、未调整参数。',font=small,fill='#52657a')
    destination.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(destination,'PNG')


def main():
    p=read(OUT/'protocol.json')
    summary=read(OUT/'evaluation_summary.json')
    verification=read(OUT/'verification.json')
    assert summary['status']=='complete' and verification['status']=='passed'
    assert sha(OUT/'evaluation_summary.json')==verification['summary_sha256']
    assert sha(OUT/'evaluation_records.json')==verification['records_sha256']
    assert sha(OUT/'protocol.json')==summary['protocol_sha256']==verification['protocol_sha256']
    records=read(OUT/'evaluation_records.json')
    lookup={(r['id'],r['method']):r for r in records}
    source_lookup={(r['source_id'],r['method']):r for r in summary['source_metrics']}
    for r in records:
        for value in r['outputs'].values():
            assert sha(local(value['path']))==value['sha256']
    contrast=summary['contrasts']['A_vs_telea']
    means=summary['means']
    losses=sorted(summary['source_losses_vs_telea'],key=lambda r:r['delta'],reverse=True)
    case_losses=[]
    for row in p['samples']:
        a=lookup[(row['id'],'A')]['primary_metrics']['masked_mse']
        b=lookup[(row['id'],'telea')]['primary_metrics']['masked_mse']
        if a>b:
            case_losses.append(dict(id=row['id'],source_id=row['source_id'],level=row['level'],
                telea_masked_mse=b,A_masked_mse=a,delta=a-b,increase_percent=100*(a/b-1)))
    case_losses.sort(key=lambda r:r['delta'],reverse=True)
    (OUT/'case_losses_vs_telea.json').write_text(json.dumps(case_losses,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    input_comparison={method:dict(wins=0,ties=0,losses=0) for method in ('telea','A')}
    input_losses=[]
    for row in p['samples']:
        values={method:lookup[(row['id'],method)]['primary_metrics']['masked_mse'] for method in ('input','telea','A')}
        for method in ('telea','A'):
            key='wins' if values[method]<values['input'] else 'losses' if values[method]>values['input'] else 'ties'
            input_comparison[method][key]+=1
        if any(values[method]>values['input'] for method in ('telea','A')):
            input_losses.append(dict(id=row['id'],source_id=row['source_id'],level=row['level'],**values))
    (OUT/'case_comparison_vs_input.json').write_text(json.dumps(dict(counts=input_comparison,losses=input_losses),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    selected=p['visual_review']['sources']
    sheets=[]
    source_rows={s:[r for r in p['samples'] if r['source_id']==s] for s in sorted({r['source_id'] for r in p['samples']})}
    filenames={s:hashlib.sha256(s.encode()).hexdigest()[:12] for s in source_rows}
    failure_sources=list(dict.fromkeys(r['source_id'] for r in case_losses))[:6]
    for source in dict.fromkeys([*selected,*[r['source_id'] for r in losses[:6]],*failure_sources]):
        destination=OUT/'comparisons'/(filenames[source]+'.png')
        contact_sheet(source,source_rows[source],lookup,destination)
        sheets.append(dict(source_id=source,path=destination.relative_to(ROOT).as_posix(),sha256=sha(destination),
                           selection='preregistered' if source in selected else 'posthoc_failure'))
    (OUT/'comparisons/manifest.json').write_text(json.dumps(dict(sheets=sheets,preregistered_sources=selected,
        source_losses=[r['source_id'] for r in losses],individual_losses=case_losses,rendering_only=True),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    table=''.join(f'<tr><th>{METHOD_LABELS[m]}</th><td>{number(means[m]["masked_mse"])}</td><td>{number(means[m]["full_mse"])}</td><td>{number(means[m]["inner_boundary_mae"])}</td><td>{number(means[m]["full_psnr_db"])}</td><td>{number(means[m]["full_ssim"],4)}</td></tr>' for m in ('input','telea','A'))
    severity=''.join(f'<tr><th>{LEVEL_LABELS[level]}</th>'+''.join(f'<td>{number(summary["by_level"][level][m]["masked_mse"])}</td>' for m in ('input','telea','A'))+f'<td>{summary["per_level_wins"][level]["A_wins_vs_telea"]}/54</td></tr>' for level in LEVELS)
    losses_html=''.join(f'<tr><th><a href="#source-{filenames[r["source_id"]]}">{html.escape(r["source_id"])}</a></th><td>{number(r["telea_masked_mse"])}</td><td>{number(r["A_masked_mse"])}</td><td>+{number(r["delta"])}</td></tr>' for r in losses)
    case_losses_html=''.join(f'<tr><th><a href="#source-{filenames[r["source_id"]]}">{html.escape(r["source_id"])}</a></th><td>{LEVEL_LABELS[r["level"]]}</td><td>{number(r["telea_masked_mse"])}</td><td>{number(r["A_masked_mse"])}</td><td>+{number(r["delta"])}</td><td>+{number(r["increase_percent"]) }%</td></tr>' for r in case_losses)
    input_losses_html=''.join(f'<tr><th><a href="#source-{filenames[r["source_id"]]}">{html.escape(r["source_id"])}</a></th><td>{LEVEL_LABELS[r["level"]]}</td><td>{number(r["input"])}</td><td>{number(r["telea"])}</td><td>{number(r["A"])}</td></tr>' for r in input_losses)
    galleries=[]
    for source,rows in source_rows.items():
        a=source_lookup[(source,'A')]['masked_mse'];b=source_lookup[(source,'telea')]['masked_mse']
        gain=100*(1-a/b)
        status='improved' if a<b else 'regressed'
        columns=[]
        for level in LEVELS:
            row=next(r for r in rows if r['level']==level)
            pictures=[]
            for method,label in (('clean','配对参考'),('input','原图'),('telea','Telea'),('A','A 组')):
                path=asset(row,method,lookup)
                metric='' if method=='clean' else f'<span>破损 MSE {number(lookup[(row["id"],method)]["primary_metrics"]["masked_mse"])}</span>'
                pictures.append(f'<figure><figcaption>{label}</figcaption><a href="{url(path)}" target="_blank"><img loading="lazy" src="{url(path)}" alt="{html.escape(source)} {LEVEL_LABELS[level]} {label}" width="512" height="512"></a>{metric}</figure>')
            columns.append(f'<h4>{LEVEL_LABELS[level]} <small>{row["id"]}</small></h4><div class="image-grid">'+''.join(pictures)+'</div>')
        galleries.append(f'<details id="source-{filenames[source]}" class="source {status}"><summary><span>{html.escape(source)}</span><span>Telea {b:.2f} → A {a:.2f}</span><b>{gain:+.2f}%</b></summary>'+''.join(columns)+'</details>')
    selected_html=''.join(f'<a class="sheet" href="comparisons/{filenames[source]}.png" target="_blank"><img loading="lazy" src="comparisons/{filenames[source]}.png" alt="预先固定来源 {html.escape(source)} 对照图"><span>{html.escape(source)}</span></a>' for source in selected)
    failure_html=''.join(f'<a class="sheet" href="comparisons/{filenames[source]}.png" target="_blank"><img loading="lazy" src="comparisons/{filenames[source]}.png" alt="包含退步样本的来源 {html.escape(source)} 对照图"><span>{html.escape(source)}</span></a>' for source in failure_sources)
    gate='通过' if summary['gate']['status']=='passed' else '未通过'
    interval=contrast['delta_bootstrap95']; reduction_interval=contrast['reduction_bootstrap95']
    all_outside=max(r['primary_metrics']['outside_changed_pixels'] for r in records)
    generated=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M UTC+8')
    head=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Telea 残差 A · 54 来源确认</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#f4f7fa;color:#173044;font:16px/1.7 "Microsoft YaHei",system-ui,sans-serif}}main{{max-width:1240px;margin:auto;padding:48px 24px 72px}}a{{color:#176d9a;text-decoration:none}}a:hover{{text-decoration:underline}}.eyebrow{{color:#5b7285;letter-spacing:2px;font-size:13px}}h1{{font-size:38px;line-height:1.3;margin:12px 0 18px}}h2{{font-size:23px;margin:0 0 16px}}h3{{font-size:18px}}h4{{margin:18px 0 6px}}p{{margin:10px 0}}.muted,small{{color:#60778b}}.tag{{display:inline-block;border-radius:20px;padding:4px 13px;background:#e1eee9;color:#205d49;font-size:13px;margin-right:8px}}.lead{{font-size:19px;max-width:1000px}}.kpis{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:28px 0}}.card,section{{background:white;border:1px solid #dce5ed;border-radius:14px;padding:24px}}.card strong{{display:block;font-size:34px;color:#136b60;line-height:1.4}}.card span{{color:#60778b}}section{{margin-top:24px}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}th,td{{padding:12px 14px;border-bottom:1px solid #e6edf2;text-align:right;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}thead{{background:#f1f6f8;color:#50697d}}tbody tr:last-child{{background:#eef6f3}}.note{{border-left:4px solid #78a99e;padding:12px 18px;background:#f3f8f6;margin-top:18px}}.links{{display:flex;gap:18px;flex-wrap:wrap}}.sheets{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}.sheet{{border:1px solid #dce5ed;border-radius:8px;overflow:hidden}}.sheet img{{width:100%;display:block}}.sheet span{{display:block;padding:8px 12px}}.source{{border:1px solid #dce5ed;border-radius:8px;margin:10px 0;padding:0 14px}}.source.regressed{{border-color:#dfaf9c}}summary{{cursor:pointer;display:flex;justify-content:space-between;gap:12px;padding:15px 0;align-items:center;font-variant-numeric:tabular-nums}}summary b{{color:#226f57}}.regressed summary b{{color:#a44129}}.image-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:18px}}figure{{margin:0;font-size:13px}}figure img{{width:100%;height:auto;display:block;image-rendering:auto}}figcaption{{font-weight:600;margin:6px 0}}figure span{{display:block;color:#5b7285;margin-top:5px}}.filter{{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:16px 0}}input[type=search]{{border:1px solid #b8cbd8;border-radius:6px;padding:9px 12px;font:inherit;min-width:250px}}footer{{margin-top:30px;color:#60778b;font-size:13px}}@media(max-width:760px){{main{{padding:24px 14px}}h1{{font-size:28px}}.kpis,.sheets{{grid-template-columns:1fr}}.image-grid{{grid-template-columns:repeat(2,1fr)}}section{{padding:18px}}summary{{font-size:13px;flex-wrap:wrap}}}}@media print{{body{{background:white}}.source:not([open]){{display:none}}.filter{{display:none}}}}
    </style></head><body><main><div class="eyebrow">PHOTOREVIVAL / 固定权重扩大验证</div><h1>Telea 残差 A：54 个来源确认</h1>
    <span class="tag">162 对 · 三档损伤</span><span class="tag">486 条结果完整核验</span><span class="tag">原生 512 × 512</span>
    <p class="lead">A 组相对 Telea 的来源平均破损区误差下降 <b>{contrast['reduction_percent']:.2f}%</b>，在 <b>{contrast['source_wins']}/54</b> 个来源上改善。按单张损伤样本统计，<b>{sum(r['A_wins_vs_telea'] for r in summary['per_level_wins'].values())}/162</b> 张改善，另有 <b>{len(case_losses)}</b> 张退步，均在下文列出。预先冻结的工程确认判据：<b>{gate}</b>。</p>
    <p class="muted">使用 10 月 18 日已有 A 权重，模型与参数未调整。本轮排除了用于筛选的 12 个开发来源；这些剩余照片在历史实验中已被观察，因此不属于封存盲测。</p>
    <div class="kpis"><div class="card"><span>破损区 MSE · 越低越好</span><strong>{means['telea']['masked_mse']:.2f} → {means['A']['masked_mse']:.2f}</strong><span>Telea → A；按照片来源等权</span></div>
    <div class="card"><span>获益来源</span><strong>{contrast['source_wins']} / 54</strong><span>{len(losses)} 个退步来源全部保留</span></div>
    <div class="card"><span>内边缘 MAE · 越低越好</span><strong>{means['telea']['inner_boundary_mae']:.2f} → {means['A']['inner_boundary_mae']:.2f}</strong><span>原掩码内部一像素边界</span></div></div>
    <section><h2>整体结果</h2><div class="scroll"><table><thead><tr><th>方法</th><th>破损区 MSE ↓</th><th>整图 MSE ↓</th><th>边缘 MAE ↓</th><th>整图 PSNR ↑</th><th>整图 SSIM ↑</th></tr></thead><tbody>{table}</tbody></table></div>
    <p class="note">每张来源先平均轻、中、重三档，再对 54 个来源等权。A 为确定性推理，每张只计算一次；162 对图片不等于 162 个独立来源。</p>
    <p>配对来源平均 MSE 差（A − Telea）：<b>{contrast['masked_mse_delta']:.3f}</b>；按来源重采样的探索性 95% 区间 <b>[{interval[0]:.3f}, {interval[1]:.3f}]</b>。相对降幅区间 [{reduction_interval[0]:.2f}%, {reduction_interval[1]:.2f}%]。</p></section>
    <section><h2>轻、中、重损伤分别报告</h2><div class="scroll"><table><thead><tr><th>损伤程度</th><th>原图 MSE</th><th>Telea MSE</th><th>A MSE</th><th>A 优于 Telea</th></tr></thead><tbody>{severity}</tbody></table></div></section>
    <section><h2>本轮确认与适用边界</h2><p>开始前冻结的判据：A 相对 Telea 的来源平均破损区 MSE 至少下降 5%；至少 36/54 来源获益；整图误差不高于 Telea 和原图；边缘 MAE 不高于 Telea；掩码外像素不变。本轮不改变上一轮 C 组未通过的结论。</p>
    <p>3 张旧样本逐像素复现；全部 486 条指标独立重算；162 张 Telea 重新核验；18 张预选 A 输出用独立前向公式复核。掩码外变化像素最大值为 <b>{all_outside}</b>，这一性质来自最终写回规则。</p>
    <p>仅涉及 v3 合成损伤、已知掩码及一个训练种子。不代表自动检测、真实损伤或训练随机性的验证。</p>
    <div class="links"><a href="protocol.json">冻结协议</a><a href="verification.json">独立核验</a><a href="evaluation_summary.json">完整统计</a><a href="per_image.csv">逐图 CSV</a><a href="per_source.csv">逐来源 CSV</a><a href="implementation_parity.json">旧结果一致性</a></div></section>
    <section><h2>事前固定的六个目视来源</h2><p class="muted">按固定来源哈希顺序选取，含每个来源的三档损伤。点击查看完整对照图。</p><div class="sheets">{selected_html}</div></section>
    <section><h2>逐来源与逐图退步检查</h2><p>三档平均后没有来源级退步；逐图仍有 {len(case_losses)} 张退步。下表按 MSE 增量降序完整列出，未删除任何样本。</p><div class="scroll"><table><thead><tr><th>来源</th><th>损伤</th><th>Telea</th><th>A</th><th>A − Telea</th><th>增幅</th></tr></thead><tbody>{case_losses_html or '<tr><td colspan="6">无逐图退步</td></tr>'}</tbody></table></div><p class="muted">下列六个来源按逐图退步的绝对误差增量事后选取，用于检查失败；与上方事前固定的目视来源分开呈现。</p><div class="sheets">{failure_html}</div><details><summary>三档平均后的退步来源列表</summary><div class="scroll"><table><thead><tr><th>来源</th><th>Telea</th><th>A</th><th>A − Telea</th></tr></thead><tbody>{losses_html or '<tr><td colspan="4">无来源级退步</td></tr>'}</tbody></table></div></details></section>
    <section><h2>与原图不修复的比较</h2><p>按逐图破损区 MSE，Telea 在 {input_comparison['telea']['wins']}/162 张上优于原图，A 在 {input_comparison['A']['wins']}/162 张上优于原图。下表完整列出任一修复方法输给原图的样本。</p><div class="scroll"><table><thead><tr><th>来源</th><th>损伤</th><th>原图 MSE</th><th>Telea MSE</th><th>A MSE</th></tr></thead><tbody>{input_losses_html or '<tr><td colspan="5">两种方法均无退步</td></tr>'}</tbody></table></div><p class="note">image-299 的轻度样本中，A 虽优于 Telea，仍明显不如不修复。这说明平均收益并不保证逐图获益；该样本也包含在事前选定的六组对照图中。</p><p class="muted">已目视检查六个事前来源与六个失败来源的三档缩图。这是辅助检查，不是盲评；不少细微差异在缩图中不易辨别，不能将像素误差的降幅直接解释为同幅度的感知质量提升。</p></section>
    <section><h2>全部 54 个来源与原尺寸图片</h2><p class="muted">展开后可比较参考、原图、Telea、A；点击图片打开原尺寸 PNG。</p><div class="filter"><input id="search" type="search" placeholder="搜索来源编号" aria-label="搜索来源编号"><label><input id="lossOnly" type="checkbox"> 只看退步来源</label><span id="visibleCount"></span></div>{''.join(galleries)}</section>
    <footer>生成时间 {generated} · checkpoint {p['checkpoint']['sha256'][:16]}… · 协议 {summary['protocol_sha256'][:16]}…</footer>
    </main><script>const sources=[...document.querySelectorAll('.source')];function filter(){{const q=document.querySelector('#search').value.toLowerCase();const losses=document.querySelector('#lossOnly').checked;let n=0;for(const el of sources){{const show=el.querySelector('summary').textContent.toLowerCase().includes(q)&&(!losses||el.classList.contains('regressed'));el.hidden=!show;if(show)n++;}}document.querySelector('#visibleCount').textContent=`显示 ${{n}} / 54`;}}document.querySelector('#search').addEventListener('input',filter);document.querySelector('#lossOnly').addEventListener('change',filter);document.querySelectorAll('a[href^="#source-"]').forEach(a=>a.addEventListener('click',()=>{{document.querySelector('#search').value='';document.querySelector('#lossOnly').checked=false;filter();document.querySelector(a.getAttribute('href')).open=true;}}));filter();</script></body></html>'''
    (OUT/'index.html').write_text(head,encoding='utf-8')
    with (OUT/'source_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['source_id','input_masked_mse','telea_masked_mse','A_masked_mse','A_vs_telea_reduction_percent','A_wins'])
        writer.writeheader()
        for source in source_rows:
            a=source_lookup[(source,'A')]['masked_mse'];b=source_lookup[(source,'telea')]['masked_mse']
            writer.writerow(dict(source_id=source,input_masked_mse=source_lookup[(source,'input')]['masked_mse'],telea_masked_mse=b,
                                 A_masked_mse=a,A_vs_telea_reduction_percent=100*(1-a/b),A_wins=a<b))
    print(json.dumps(dict(report=str(OUT/'index.html'),comparison_sheets=len(sheets),source_losses=len(losses))),flush=True)


if __name__=='__main__':
    main()
