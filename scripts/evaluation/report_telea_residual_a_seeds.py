"""Chinese, local, source-backed report for verified A training seed replication."""
from __future__ import annotations

import hashlib
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/telea_residual_a_seeds_20261019'
METHODS=('input','telea','A_seed42','A_seed7','A_seed123')
LABELS={'clean':'配对参考','input':'原图不修复','telea':'Telea','A_seed42':'A · seed42','A_seed7':'A · seed7','A_seed123':'A · seed123'}
LEVELS=('light','medium','heavy')
LEVEL_NAMES={'light':'轻度','medium':'中度','heavy':'重度'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local(path):
    value=(ROOT/path).resolve()
    value.relative_to(ROOT.resolve())
    return value


def url(path):
    return quote(Path(os.path.relpath(path,OUT)).as_posix(),safe='/')


def identity(source):
    return hashlib.sha256(source.encode()).hexdigest()[:12]


def asset(row,method,lookup):
    return local(row['clean_path']) if method=='clean' else local(lookup[(row['id'],method)]['outputs']['writeback']['path'])


def sheet(source,rows,lookup):
    from PIL import Image,ImageDraw,ImageFont
    panel=256
    gap=10
    margin=20
    width=2*margin+6*panel+5*gap
    height=108+3*318+38
    image=Image.new('RGB',(width,height),'#f4f7fa')
    draw=ImageDraw.Draw(image)
    regular='C:/Windows/Fonts/msyh.ttc'
    title=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',25)
    font=ImageFont.truetype(regular,15)
    small=ImageFont.truetype(regular,12)
    draw.text((margin,14),f'{source} · 同一来源，三个训练种子',font=title,fill='#143448')
    draw.text((margin,53),'固定 1500 步 · 原生 512×512 · 已知合成掩码 · 下方显示缩图，点击报告中的单图查看原尺寸',font=font,fill='#567080')
    methods=('clean',*METHODS)
    for col,method in enumerate(methods):
        draw.text((margin+col*(panel+gap),80),LABELS[method],font=font,fill='#143448')
    for index,level in enumerate(LEVELS):
        row=next(r for r in rows if r['level']==level)
        y=108+index*318
        draw.text((margin,y),LEVEL_NAMES[level],font=font,fill='#567080')
        for col,method in enumerate(methods):
            x=margin+col*(panel+gap)
            with Image.open(asset(row,method,lookup)) as original:
                image.paste(original.convert('RGB').resize((panel,panel),Image.Resampling.LANCZOS),(x,y+23))
            if method=='clean':
                label='配对参考，不作为推理输入'
            else:
                metric=lookup[(row['id'],method)]['primary_metrics']
                label=f"破损 MSE {metric['masked_mse']:.2f} · 边缘 MAE {metric['inner_boundary_mae']:.2f}"
            draw.text((x,y+284),label,font=small,fill='#143448')
    draw.text((margin,height-25),'历史上已观察的验证来源；三种子平均指指标平均，没有将三张预测图融合。',font=small,fill='#567080')
    destination=OUT/'comparisons'/(identity(source)+'.png')
    destination.parent.mkdir(parents=True,exist_ok=True)
    image.save(destination,'PNG')
    return destination


def main():
    p=read(OUT/'protocol.json')
    summary=read(OUT/'evaluation_summary.json')
    verification=read(OUT/'verification.json')
    assert verification['status']=='passed' and summary['status']=='complete'
    assert sha(OUT/'evaluation_summary.json')==verification['summary_sha256']
    assert sha(OUT/'evaluation_records.json')==verification['records_sha256']
    records=read(OUT/'evaluation_records.json')
    lookup={(r['id'],r['method']):r for r in records}
    for row in records:
        for value in row['outputs'].values():
            assert sha(local(value['path']))==value['sha256']
    rows_by_source={source:[r for r in p['confirmation_samples'] if r['source_id']==source]
        for source in sorted({r['source_id'] for r in p['confirmation_samples']})}
    fixed=p['evaluation']['prior_visual_sources']
    ranked=sorted(summary['case_losses'],key=lambda r:r['delta'],reverse=True)
    failure_sources=list(dict.fromkeys(r['source_id'] for r in ranked))[:6]
    sheets=[]
    for source in dict.fromkeys([*fixed,*failure_sources]):
        destination=sheet(source,rows_by_source[source],lookup)
        sheets.append(dict(source_id=source,path=destination.relative_to(ROOT).as_posix(),sha256=sha(destination),
            selection='inherited_preregistered_source' if source in fixed else 'posthoc_largest_case_regression'))
    (OUT/'comparisons/manifest.json').write_text(json.dumps(dict(sheets=sheets,rendering_only=True),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    build_html(p,summary,verification,lookup,rows_by_source,fixed,failure_sources)
    print(json.dumps(dict(report=str(OUT/'index.html'),comparison_sheets=len(sheets))),flush=True)


def build_html(p,s,v,lookup,rows_by_source,fixed,failure_sources):
    means=s['means']
    overall_rows=[]
    for method in METHODS:
        m=means[method]
        if method.startswith('A_seed'):
            seed=method.removeprefix('A_seed')
            c=s['contrasts'][method+'_vs_telea']
            extra=f'<td>{c["reduction_percent"]:.2f}%</td><td>{c["source_wins"]}/54</td><td>{c["pair_wins"]}/162</td><td>{"通过" if s["gates"][seed]["status"]=="passed" else "未通过"}</td>'
        else:
            extra='<td>—</td><td>—</td><td>—</td><td>基线</td>'
        overall_rows.append(f'<tr><th>{LABELS[method]}</th><td>{m["masked_mse"]:.2f}</td><td>{m["inner_boundary_mae"]:.2f}</td><td>{m["full_psnr_db"]:.2f}</td><td>{m["full_ssim"]:.4f}</td>{extra}</tr>')
    severity=[]
    for level in LEVELS:
        cells=''.join(f'<td>{s["by_level"][level][m]["masked_mse"]:.2f}</td>' for m in METHODS)
        wins=' / '.join(str(s['contrasts'][f'A_seed{seed}_vs_telea']['wins_by_level'][level]) for seed in (42,7,123))
        severity.append(f'<tr><th>{LEVEL_NAMES[level]}</th>{cells}<td>{wins}</td></tr>')
    failures=[]
    for row in s['failure_recurrence']['cases']:
        values=row['masked_mse']
        cells=''.join(f'<td class="{ "bad" if m.startswith("A_") and values[m]>values["telea"] else ""}">{values[m]:.2f}</td>' for m in METHODS)
        tag='原有失败' if row['prior_seed42_Telea_failure'] or row['prior_seed42_input_failure'] else '新出现'
        repeated=', '.join(map(str,row['worse_than_telea_seeds'])) or '无'
        failures.append(f'<tr><th><a href="#source-{identity(row["source_id"])}">{html.escape(row["source_id"])}</a><small>{tag}</small></th><td>{LEVEL_NAMES[row["level"]]}</td>{cells}<td>{repeated}</td></tr>')
    source_lookup={(r['source_id'],r['method']):r for r in s['source_metrics']}
    galleries=[]
    failure_ids={r['id'] for r in s['case_losses']}
    for source,rows in rows_by_source.items():
        is_failure=any(row['id'] in failure_ids for row in rows)
        summary_values=' · '.join(f'{seed}: {source_lookup[(source,f"A_seed{seed}")]["masked_mse"]:.2f}' for seed in (42,7,123))
        blocks=[]
        for level in LEVELS:
            row=next(r for r in rows if r['level']==level)
            pictures=[]
            for method in ('clean',*METHODS):
                path=asset(row,method,lookup)
                value='' if method=='clean' else f'<span>MSE {lookup[(row["id"],method)]["primary_metrics"]["masked_mse"]:.2f}</span>'
                pictures.append(f'<figure><figcaption>{LABELS[method]}</figcaption><a target="_blank" href="{url(path)}"><img loading="lazy" src="{url(path)}" width="512" height="512" alt="{html.escape(source)} {LEVEL_NAMES[level]} {LABELS[method]}"></a>{value}</figure>')
            blocks.append(f'<h4>{LEVEL_NAMES[level]} <small>{row["id"]}</small></h4><div class="image-grid">'+''.join(pictures)+'</div>')
        galleries.append(f'<details class="source {"failure" if is_failure else "clean-case"}" id="source-{identity(source)}"><summary><strong>{html.escape(source)}</strong><span>来源平均 MSE · {summary_values}</span></summary>'+''.join(blocks)+'</details>')
    def sheets(sources):
        return ''.join(f'<a class="sheet" href="comparisons/{identity(source)}.png" target="_blank"><img loading="lazy" src="comparisons/{identity(source)}.png" alt="{html.escape(source)} 六栏三档对照"><span>{html.escape(source)}</span></a>' for source in sources)
    avg=s['seed_summary']
    low,high=avg['reduction_percent_seed_range']
    rec=s['failure_recurrence']
    gate='三个种子均通过' if s['overall_gate']=='passed' else '至少一个种子未通过'
    page=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A 组三训练种子复验 · PhotoRevival</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#f3f6f9;color:#18384c;font:16px/1.7 "Microsoft YaHei",system-ui,sans-serif}}main{{max-width:1440px;padding:40px 24px 70px;margin:auto}}h1{{font-size:36px;line-height:1.3;margin:10px 0 18px}}h2{{font-size:23px;margin:0 0 16px}}h4{{margin:20px 0 4px}}p{{margin:12px 0}}.eyebrow,small,.muted{{color:#5c7486}}.eyebrow{{font-size:13px;letter-spacing:2px}}.lead{{font-size:19px}}a{{color:#156c93;text-decoration:none}}a:hover{{text-decoration:underline}}section,.card{{border:1px solid #dce5ec;border-radius:12px;padding:24px;background:white}}section{{margin-top:22px}}.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:24px 0}}.card b{{display:block;font-size:32px;color:#147261}}.card span{{color:#5c7486}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}th,td{{padding:11px 12px;border-bottom:1px solid #e1e9ee;text-align:right;white-space:nowrap}}th:first-child{{text-align:left}}thead{{background:#edf3f6}}th small{{display:block;font-weight:400;font-size:11px}}.bad{{color:#a33e28;background:#fff3ef}}.note{{padding:12px 16px;border-left:4px solid #74a89a;background:#f0f7f4}}.links{{display:flex;flex-wrap:wrap;gap:16px}}.sheets{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}.sheet{{border:1px solid #dce5ec;border-radius:6px;overflow:hidden}}.sheet img{{width:100%;display:block}}.sheet span{{display:block;padding:8px 12px}}.source{{border:1px solid #dce5ec;border-radius:7px;margin:10px 0;padding:0 12px}}.source.failure{{border-color:#d4af96}}summary{{display:flex;align-items:center;justify-content:space-between;gap:16px;cursor:pointer;padding:14px 0}}summary span{{font-size:13px}}.image-grid{{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:16px}}figure{{margin:0;font-size:12px}}figcaption{{font-weight:600}}figure img{{display:block;width:100%;height:auto}}figure span{{color:#5c7486}}.filters{{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin:16px 0}}input[type=search]{{padding:8px 12px;font:inherit;border:1px solid #abc0cd;border-radius:6px}}footer{{font-size:12px;color:#5c7486;margin:24px 0}}@media(max-width:900px){{.image-grid{{grid-template-columns:repeat(3,1fr)}}.sheets{{grid-template-columns:repeat(2,1fr)}}.card b{{font-size:26px}}}}@media(max-width:600px){{main{{padding:22px 12px}}h1{{font-size:27px}}section{{padding:16px}}.cards,.sheets{{grid-template-columns:1fr}}.image-grid{{grid-template-columns:repeat(2,1fr)}}summary{{flex-wrap:wrap}}}}
    </style></head><body><main><div class="eyebrow">PHOTOREVIVAL / A 组训练稳定性复验</div><h1>同一方法，三个独立训练种子</h1>
    <p class="lead">新增 seed7、seed123 两次从头训练，与已有 seed42 一起在相同 54 来源、162 对验证图上比较。预先冻结的逐种子判据：<b>{gate}</b>。</p>
    <p class="muted">64 个训练来源 / 192 对 · 各 1500 次更新 · 相同网络、损失与数据 · 改变初始化、训练顺序和配对翻转 · 所有种子均报告</p>
    <div class="cards"><div class="card"><span>三个种子的破损区 MSE 降幅</span><b>{low:.2f}%—{high:.2f}%</b><span>各自相对 Telea；未挑选最佳种子</span></div><div class="card"><span>三种子指标平均后的 MSE</span><b>{avg['metric_means']['masked_mse']:.2f} ± {avg['masked_mse_seed_sample_sd']:.2f}</b><span>± 为三个训练种子间的样本标准差</span></div><div class="card"><span>原有 9 张 Telea 退步样本</span><b>{rec['prior_Telea_failures_repeated_all3']} / {rec['prior_Telea_failures']}</b><span>在三个种子中均重复退步</span></div></div>
    <section><h2>每个种子分别报告</h2><div class="scroll"><table><thead><tr><th>方法</th><th>破损 MSE ↓</th><th>边缘 MAE ↓</th><th>整图 PSNR ↑</th><th>整图 SSIM ↑</th><th>MSE 降幅</th><th>获益来源</th><th>获益单图</th><th>判据</th></tr></thead><tbody>{''.join(overall_rows)}</tbody></table></div>
    <p class="note">先对同一来源的轻、中、重三档求均值，再对 54 个来源等权。三种子均值是指标的算术平均，没有融合输出图片；不能把 3 × 162 当作 486 个独立来源。</p>
    <p>来源重采样 10,000 次、固定种子 20261019。三种子平均指标相对 Telea 的降幅为 {avg['reduction_percent_mean']:.2f}%，按来源重采样的探索性 95% 区间为 [{avg['source_bootstrap_reduction95'][0]:.2f}%, {avg['source_bootstrap_reduction95'][1]:.2f}%]；该区间以这三个已训练种子为条件。</p></section>
    <section><h2>损伤程度分开比较</h2><div class="scroll"><table><thead><tr><th>程度</th>{''.join(f'<th>{LABELS[m]} MSE</th>' for m in METHODS)}<th>获益单图 42 / 7 / 123（各 /54）</th></tr></thead><tbody>{''.join(severity)}</tbody></table></div></section>
    <section><h2>核验与适用范围</h2><p>两次新训练共 12,000 个小步的实际输入、配对翻转和学习率逐条核验。新入口复现旧 seed42 前 12 个训练小步；两次正式训练均重新加载事前保存的初始权重。</p><p>486 条既有结果绑定到上轮独立核验；324 条新输出及其原始网络输出重新计算指标；36 张事前固定图片使用独立前向公式复核。所有最终输出的掩码外像素不变，这来自最终写回规则。</p><p>每个种子须同时满足：破损 MSE 比 Telea 至少下降 5%；至少 36/54 来源获益；整图误差不高于 Telea 和原图；内边缘 MAE 不高于 Telea；掩码外像素不变。</p><p class="muted">数据是历史上已观察的验证来源，使用已知合成掩码。这里只复验三个训练种子的稳定性，没有验证自动掩码、真实损伤或部署效果。</p><div class="links"><a href="protocol.json">冻结协议</a><a href="preflight.json">训练入口预检</a><a href="verification.json">独立核验</a><a href="evaluation_summary.json">完整统计</a><a href="per_image.csv">逐图 CSV</a><a href="per_source.csv">逐来源 CSV</a><a href="failure_recurrence.json">失败复现记录</a></div></section>
    <section><h2>事前固定的六个来源</h2><p class="muted">继承上一轮的固定来源，展示参考图、原图、Telea 和三个 A 权重，均包含轻、中、重三档。点击打开完整图。</p><div class="sheets">{sheets(fixed)}</div></section>
    <section><h2>全部失败样本及跨种子复现</h2><p>共 {rec['any_seed_Telea_failure_pairs']} 张图片在至少一个种子上输给 Telea，{rec['any_seed_input_failure_pairs']} 张在至少一个种子上输给原图。原有的 1 张“输给原图”反例，有 {rec['prior_input_failures_repeated_all3']} 张在三个种子中均重复。</p><p class="muted">下表完整保留任一新旧种子发生退步的样本；红色数值表示该 A 权重输给 Telea。比较单位均为破损区 MSE。</p><div class="scroll"><table><thead><tr><th>来源</th><th>程度</th>{''.join(f'<th>{LABELS[m]}</th>' for m in METHODS)}<th>输给 Telea 的种子</th></tr></thead><tbody>{''.join(failures)}</tbody></table></div><p class="muted">下列来源按逐图退步的绝对 MSE 增量事后选取，用于检查失败；不参与参数选择。</p><div class="sheets">{sheets(failure_sources)}</div></section>
    <section><h2>全部 54 个来源与原尺寸输出</h2><div class="filters"><input type="search" id="query" placeholder="搜索来源" aria-label="搜索来源"><label><input type="checkbox" id="failuresOnly"> 只看含退步图片的来源</label><span id="count"></span></div>{''.join(galleries)}</section>
    <footer>核验时间 {v['at']} · 协议 {s['protocol_sha256'][:16]}… · 未修改生产权重或已有实验文件</footer></main>
    <script>const items=[...document.querySelectorAll('.source')];function filter(){{let n=0;const q=document.querySelector('#query').value.toLowerCase(),f=document.querySelector('#failuresOnly').checked;for(const el of items){{const show=el.querySelector('summary').textContent.toLowerCase().includes(q)&&(!f||el.classList.contains('failure'));el.hidden=!show;if(show)n++;}}document.querySelector('#count').textContent=`显示 ${{n}} / 54`;}}document.querySelector('#query').addEventListener('input',filter);document.querySelector('#failuresOnly').addEventListener('change',filter);document.querySelectorAll('a[href^="#source-"]').forEach(a=>a.addEventListener('click',()=>{{document.querySelector('#query').value='';document.querySelector('#failuresOnly').checked=false;filter();document.querySelector(a.getAttribute('href')).open=true;}}));filter();</script></body></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')


if __name__=='__main__':
    main()
