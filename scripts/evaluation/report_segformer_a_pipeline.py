"""Small local evidence page; no external dependencies or new model inference."""
from pathlib import Path
from html import escape
from html.parser import HTMLParser
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.evaluation.check_segformer_a_pipeline import OUT, read, write, image, sha, budget


def link(path):
    return os.path.relpath(Path(path), OUT).replace('\\', '/')


def main():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    p, a, d, verification = [read(OUT/f) for f in ('protocol.json', 'analysis.json', 'decision.json', 'verification.json')]
    assert verification['status'] == 'passed'
    cases = {r['id']: r for r in p['cases']}
    predictions = {r['id']: r for r in read(OUT/'prediction_records.json')}
    evaluation = {r['id']: r for r in read(OUT/'evaluation_records.json')}
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 19)
    titlefont = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 24)
    assets = []

    def overlay(x, mask):
        y = x.copy()
        selected = mask > 0
        y[selected] = np.rint(.35*x[selected] + .65*np.array([255, 45, 70])).astype(np.uint8)
        return y

    def board(name, title, panels, width=384, crop=None):
        photos = []
        for label, data in panels:
            if crop:
                x, y, w, h = crop
                data = data[y:y+h, x:x+w]
            im = Image.fromarray(data)
            if not crop:
                im.thumbnail((width, 600))
            photos.append((label, im))
        cell = width if not crop else crop[2]
        height = max(im.height for _, im in photos)
        canvas = Image.new('RGB', (cell*len(photos), height+100), '#f4f5f7')
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), title, font=titlefont, fill='#182131')
        for i, (label, im) in enumerate(photos):
            draw.text((i*cell+10, 55), label, font=font, fill='#182131')
            canvas.paste(im, (i*cell+(cell-im.width)//2, 95))
        path = OUT/'gallery'/(name+'.png')
        path.parent.mkdir(parents=True, exist_ok=True)
        assert not path.exists()
        canvas.save(path)
        assets.append({'path': link(path), 'sha256': sha(path), 'size': list(canvas.size), 'crop': crop, 'title': title})
        return f'<figure><a href="{link(path)}"><img loading="lazy" src="{link(path)}" alt="{escape(title)}"></a><figcaption>{escape(title)}</figcaption></figure>'

    synthetic_html = []
    fixed = p['report_selection']['synthetic']
    worst_source = max(a['by_source'], key=lambda s: a['by_source'][s]['A']['masked_mse']-a['by_source'][s]['telea']['masked_mse'])
    worst = max((r for r in evaluation.values() if r['source_id']==worst_source and not r['control']),
                key=lambda r: r['metrics']['A']['masked_mse']-r['metrics']['telea']['masked_mse'])['id']
    for ident in list(dict.fromkeys([*fixed, worst])):
        row, r = cases[ident], predictions[ident]
        x, c = image(ROOT/row['input']['path']), image(ROOT/row['clean']['path'])
        mask = image(ROOT/r['outputs']['mask']['path'], True)
        t, own = image(ROOT/r['outputs']['telea']['path']), image(ROOT/r['outputs']['A']['path'])
        label = '预定示例' if ident in fixed else '事后失败例（已标明，未据此排除样本）'
        title = f'{ident} · {label}'
        synthetic_html.append(board(ident, title, [('破损输入', x), ('红色：预测选区', overlay(x, mask)), ('Telea', t), ('A组', own), ('合成前参考', c)]))

    real_html = []
    for r in read(OUT/'real_records.json'):
        x, mask, t, own = [image(ROOT/r['assets'][k]['path'], k=='mask') for k in ('input', 'mask', 'telea', 'A')]
        panels = [('原图', x), ('红色：预测选区', overlay(x, mask)), ('Telea', t), ('A组', own)]
        h, w = mask.shape
        full = board(r['id']+'_full', r['id']+' · 整图缩略，仅供视觉比较', panels)
        crop = [(w-512)//2, (h-512)//2, 512, 512]
        center = board(r['id']+'_center', r['id']+' · 固定中央512，原像素显示', panels, crop=crop)
        # Exact 512-window count, tie broken by topmost/leftmost; display selection only.
        integral = np.pad((mask>0).astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        sums = integral[512:, 512:] - integral[:-512, 512:] - integral[512:, :-512] + integral[:-512, :-512]
        yy, xx = np.unravel_index(np.argmax(sums), sums.shape)
        dense_crop = [int(xx), int(yy), 512, 512]
        dense = board(r['id']+'_selected', r['id']+' · 预测选区最多的512窗口，原像素显示', panels, crop=dense_crop)
        assetlinks = ' / '.join(f'<a href="{link(ROOT/r["assets"][k]["path"])}">{label}</a>' for k, label in [('input','原图'),('mask','完整预测掩码'),('telea','Telea整图'),('A','A组整图')])
        real_html.append(f'<article><h3>{r["id"]}</h3><p>选区 {r["mask_pixels"]} 像素；A相对Telea改变 {r["changed_from_telea"]} 像素。这些数量不是准确率。{assetlinks}</p>{full}{center}{dense}</article>')

    m = a['means']
    metric_rows = ''.join('<tr><th>'+label+'</th>'+''.join(f'<td>{m[k][field]:.6f}</td>' for k in ('input','telea','A'))+'</tr>'
                          for field, label in [('masked_mse','破损区 MSE'),('full_mse','整图 MSE'),('boundary_mae','破损边界 MAE'),('uninjected_mse','未注入区域 MSE')])
    source_rows = ''.join(f'<tr><th>{s}</th><td>{v["telea"]["masked_mse"]:.4f}</td><td>{v["A"]["masked_mse"]:.4f}</td><td>{(1-v["A"]["masked_mse"]/v["telea"]["masked_mse"])*100:+.4f}%</td></tr>' for s, v in a['by_source'].items())
    case_rows = ''.join(f'<tr><td>{r["id"]}</td><td>{r["metrics"]["input"]["full_mse"]:.5f}</td><td>{r["metrics"]["telea"]["full_mse"]:.5f}</td><td>{r["metrics"]["A"]["full_mse"]:.5f}</td><td><a href="{link(ROOT/predictions[r["id"]]["outputs"]["mask"]["path"])}">掩码</a> · <a href="{link(ROOT/predictions[r["id"]]["outputs"]["telea"]["path"])}">Telea</a> · <a href="{link(ROOT/predictions[r["id"]]["outputs"]["A"]["path"])}">A</a></td></tr>' for r in evaluation.values())
    check_labels = {'masked_mse_reduction':'破损区MSE至少降低5%', 'source_wins':'至少8/12来源改善',
                    'full_mse_vs_telea':'整图MSE不差于Telea','full_mse_vs_input':'整图MSE不差于输入',
                    'boundary':'边界MAE不差于Telea','uninjected':'未注入区域MSE增幅≤1%',
                    'control':'底图MSE增加≤0.0001','outside_predicted':'预测掩码外逐像素不变',
                    'severity_light':'轻度破损区不退步','severity_medium':'中度破损区不退步','severity_heavy':'重度破损区不退步'}
    checkrows = ''.join(f'<tr><td>{check_labels[k]}</td><td class="{"pass" if v else "fail"}">{"通过" if v else "未通过"}</td></tr>' for k,v in d['checks'].items())
    recall = a['detection']['detection_visible_ge3']['source_macro_recall']*100
    missed = m['telea']['missed_damage_contribution']/m['telea']['masked_mse']*100
    save = (1-m['A']['uninjected_mse']/m['telea']['uninjected_mse'])*100
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SegFormer + A 修复验证 · 2026-10-27</title>
<style>body{{margin:0;background:#f3f5f8;color:#182131;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:1280px;margin:auto;padding:28px}}section,header{{background:white;border:1px solid #dce1e8;border-radius:12px;padding:24px;margin-bottom:20px}}h1{{font-size:30px;line-height:1.3}}h2{{font-size:23px}}h3{{font-size:19px}}.tag{{color:#9b351d;background:#fff0e8;padding:6px 12px;border-radius:7px}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:9px 12px;border-bottom:1px solid #dce1e8;text-align:left}}th{{font-weight:600}}.scroll{{overflow:auto}}.pass{{color:#13734b}}.fail{{color:#b23a21}}a{{color:#165abe}}figure{{margin:18px 0}}img{{width:100%;height:auto;border:1px solid #dce1e8}}figcaption{{font-size:13px;color:#596474}}.note{{border-left:4px solid #d28729;padding-left:16px}}summary{{cursor:pointer;font-weight:600}}code{{overflow-wrap:anywhere}}article{{padding-bottom:24px}}nav a{{margin-right:16px}}</style>
<main><header><span class="tag">固定组合未通过接入门槛</span><h1>现有检测器，能否发挥 A组修复收益？</h1><p>2026-10-27 · 12个已使用开发来源 × 轻/中/重三档，36张合成输入；12张底图控制；3张真实照片。</p><p><strong>这次组合没有带来划痕修复收益。</strong>A组破损区MSE相对Telea增加 {-d['masked_mse_reduction_fraction']*100:.4f}%，仅 {d['improving_sources']}/12来源改善。保留结果，继续使用Telea对照；不追加训练、不改阈值、不替换产品默认。</p><nav><a href="#results">数值结果</a><a href="#real">真实照片</a><a href="#synthetic">合成示例</a><a href="#audit">复核记录</a></nav></header>
<section><h2>为什么两种修复几乎没有效果</h2><p>固定0.39阈值的原生512 SegFormer，在这批旧版 texture_v3 修复数据上的可见破损来源宏平均召回仅 <strong>{recall:.3f}%</strong>。Telea修复后破损区误差的 <strong>{missed:.2f}%</strong> 来自未检出位置；这些位置在两种修复中都保持原样。</p><p>这不是此前合成长线成绩的复现数据。这里复用的是旧512像素修复数据，目标图可能经历过上游缩放，破损外观也不同。低覆盖限制了A的发挥，但本轮不能单独确定是尺度、破损外观还是其他分布差异导致，也不能推断所有检测器或A模型无效。</p><p class="note">A相对Telea的未注入区域MSE降低 {save:.2f}%，整图均值也略降；这项局部收益保留，但不能代替“修复划痕更好”。真实照片没有像素真值，选区面积不等于召回率。</p></section>
<section id="results"><h2>固定同掩码对照</h2><p>每个来源先平均三档，再对12个来源等权平均。MSE使用0–255 RGB单位，越低越好；破损区沿用原数据的注入支持标签。</p><div class="scroll"><table><tr><th>指标</th><th>原图</th><th>Telea</th><th>A组</th></tr>{metric_rows}</table></div><p>修复后整图误差比输入更大的病例：Telea {a['worse_than_input']['telea']}/36，A {a['worse_than_input']['A']}/36。底图平均MSE：Telea {a['control_mse']['telea']:.6f}，A {a['control_mse']['A']:.6f}；底图未被认证为完全无损。</p><details><summary>全部12来源与提前冻结的门槛</summary><table><tr><th>来源</th><th>Telea破损MSE</th><th>A破损MSE</th><th>A降低幅度</th></tr>{source_rows}</table><table><tr><th>门槛</th><th>结果</th></tr>{checkrows}</table></details><details><summary>全部48张的输出与整图MSE</summary><div class="scroll"><table><tr><th>输入</th><th>原图</th><th>Telea</th><th>A</th><th>输出</th></tr>{case_rows}</table></div></details></section>
<section id="real"><h2>3张真实照片：原尺寸输出与固定局部</h2><p>直接复用10月24日原生512 SegFormer的掩码和Telea，仅补A修复。A采用既有512分块、64像素上下文、384核心拼接。中央窗口与选区最密窗口仅用于展示；推理没有人工选区。</p>{''.join(real_html)}</section>
<section id="synthetic"><h2>预定合成示例与失败披露</h2><p>前两个固定来源的全部三档，加上按规则披露的最大来源退步病例。下图整幅512图缩为384显示，可点击查看。</p>{''.join(synthetic_html)}</section>
<section id="audit"><h2>执行与证据边界</h2><p>检测器参数3,449,569，A参数267,963；均为现有冻结权重，无训练、下载或阈值搜索。36张有合成参考的输入和12底图完成推理后才打开参考评分。3张真实照片只作定性回归。</p><p>独立复核通过48张整数指标、全部Telea/同掩码A输出、38次非空A前向与33个真实A分块；3张合成和3张真实CPU检测掩码与GPU或缓存完全一致。首次启动因CUDA确定性配置停止，未产出预测；补齐环境配置后使用同一冻结脚本完成，未改协议。</p><p>这些12个来源此前参与开发和A候选选择，不是盲测；未使用54历史来源或封存测试。写回保证预测掩码外不变，不代表模型识别出了真实正常区域。浏览器排版未实测；本地资源与图板另行检查。</p><p><a href="protocol.json">冻结协议</a> · <a href="plan.json">必要性与预算</a> · <a href="analysis.json">完整统计</a> · <a href="decision.json">停止决定</a> · <a href="verification.json">独立复核</a></p></section></main></html>'''
    report = OUT/'index.html'
    with report.open('x', encoding='utf-8') as stream:
        stream.write(html)
    class Links(HTMLParser):
        def __init__(self):
            super().__init__(); self.values=[]
        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in ('href','src') and value and not value.startswith('#'):
                    self.values.append(value)
    parser = Links(); parser.feed(html)
    for path in parser.values:
        assert (OUT/path).is_file(), path
    write(OUT/'gallery_manifest.json', assets)
    write(OUT/'report_verification.json', {'status':'passed','local_links_checked':len(parser.values),
         'boards':len(assets),'browser_layout_verified':False,'bytes':budget(read(OUT/'plan.json')),
         'report_sha256':sha(report),'runner_sha256':sha(__file__)})
    print(json.dumps({'report':str(report),'boards':len(assets),'bytes':budget(read(OUT/'plan.json'))}))


if __name__ == '__main__':
    main()
