"""Dataset card and fixed, source-balanced visual review; no model evaluation."""
from pathlib import Path
import html
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.data import build_mixed_damage_diagnostic as data
from scripts.evaluation.report_spot_detection_smallfit import table
OUT=data.OUT
read,write,sha,rel=data.read,data.write,data.sha,data.rel


def report():
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    p=data.frozen();v=read(OUT/'verification.json');s=read(OUT/'summary.json')
    assert v['status']=='passed' and not (OUT/'index.html').exists()
    for name,h in v['hashes'].items():assert sha(OUT/name)==h
    rows=read(OUT/'manifest.json');groups=read(OUT/'groups.json');index={r['id']:r for r in rows}
    selected=[]
    for role in ('train','development'):
        sources=[r for r in p['sources'] if r['role']==role][:2]
        for i,source in enumerate(sources):
            combinations=[('sparse','separated'),('dense','crossing')] if i==0 else [('sparse','crossing'),('dense','separated')]
            for density,layout in combinations:
                selected.append(next(g for g in groups if g['source_id']==source['source_id'] and g['density']==density and g['layout']==layout))
    labels={'control':'无新增损伤','line_only':'仅划痕','spot_only':'仅点状',
            'line_then_spot':'先划痕，后点状','spot_then_line':'先点状，后划痕'}
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20);small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    previews=[]
    for i,g in enumerate(selected,1):
        role='训练来源' if g['role']=='train' else '开发来源'
        title=f'{role} | {g["source_id"]} | {g["density"]} / {g["layout"]}'
        canvas=Image.new('RGB',(2612,1168),'#f2f5f8');draw=ImageDraw.Draw(canvas)
        draw.text((10,8),title,font=font,fill='#172b43')
        for j,kind in enumerate(data.KINDS):
            r=index[g['id']+'__'+kind];x,clean,m=data.load_case(r)
            overlay=x.astype(float).copy()
            for region,color in [(m['ignore_any'],[255,170,0]),(m['line_visible'],[20,220,110]),
                                 (m['spot_visible'],[255,45,55]),(m['visible_overlap'],[220,55,240]),
                                 (m['ambiguous_visible'],[255,220,0])]:
                overlay[region]=.35*overlay[region]+.65*np.array(color)
            left=10+j*520
            draw.text((left,48),labels[kind],font=small,fill='#172b43')
            canvas.paste(Image.fromarray(x),(left,78))
            draw.text((left,606),f'标签：线{r["counts"]["line_visible"]} / 点{r["counts"]["spot_visible"]} / 交叠{r["counts"]["visible_overlap"]}',font=small,fill='#172b43')
            canvas.paste(Image.fromarray(overlay.clip(0,255).astype('uint8')),(left,636))
        dest=OUT/'previews'/f'{i:02d}.png';dest.parent.mkdir(exist_ok=True);assert not dest.exists();canvas.save(dest)
        previews.append({'id':f'{i:02d}','group_id':g['id'],'title':title,'path':rel(dest),'sha256':sha(dest),
            'selection':'First two sources in each frozen role; complementary layout-density pairs, without pixel-quality or model-based selection.',
            'panel_shape':[512,512],'resize':False})
    write(OUT/'previews.json',previews)
    source_table=[[r['role'],r['source_id'],str(r['native_crop_box']),r['ignore_pixels']] for r in p['sources']]
    count_table=[]
    for kind,item in s['by_condition'].items():
        count_table.append([labels[kind],item['rows'],f'{item["line_visible"]:,}',f'{item["spot_visible"]:,}',
                            f'{item["visible_overlap"]:,}',f'{item["ambiguous_visible"]:,}'])
    body=['''<header><div class="eyebrow">PHOTO REVIVAL · 2026-10-27 · 数据准备 / 未训练</div>
    <h1>同一底图上的划痕、点状与混合破损</h1>
    <p>8个训练来源、12个既有开发来源。原图直接裁取512×512像素，复用已有底图。
    单独保存两类生成图层，按需重建输入；没有把原纹理总掩码直接充当分类真值。</p></header>
    <section class="callout"><strong>数据正确性核验通过；尚无模型性能结论。</strong>
    20张底图 × 稀疏/密集 × 分离/相交 = 80组配对。每组包含无新增损伤、仅划痕、仅点状和两种叠加顺序的混合图，
    共400个条件（训练160、开发240）。去掉重复底图、重复线状图及不相交时的等价顺序后，共240张不同输入；这些不是400张独立照片。</section>''',
    '<h2>这套数据要回答什么</h2><p>后续可在相同底图和相同生成图层下，比较单类与混合输入：'
    '点状出现后是否影响划痕检测，划痕是否诱发点状误检，交叠与叠加顺序是否改变可见性。'
    '本轮只准备、核验数据，没有训练检测器、运行修复或比较模型。</p>',
    '<h2>四类场景，混合场景保留两种顺序</h2>',
    table(['条件','条目数','可见划痕像素','可见点状像素','两类均可见像素','可见但类别贡献不足像素'],count_table),
    '<p class="note">像素数包含相关条件的重复计数，不能作为独立样本量。两类正标签可重叠；大量其它损伤未纳入本诊断的类别范围。</p>',
    '<h2>交叠处如何标注</h2><ol>'
    '<li>先比较最终图与底图：最大RGB差≥3才记为可见新增损伤。</li>'
    '<li>再分别移除划痕层、点状层，重新合成；最终像素变化≥3且仍属于可见损伤，才记为该类的可见贡献。</li>'
    '<li>两类都满足时保留双标签。被遮住、相互抵消或低于可见阈值的生成区域进入对应类别忽略区。</li>'
    '<li>最终能看见变化、但两类各自移除的变化都不足3的像素，保留总损伤正标签，类别监督忽略；不强迫分类。</li></ol>'
    '<p>这是可复现的合成贡献约定，不是人工语义标注。正常区域只表示合成支撑及已知原生不确定区之外，底图仍可能含旧损伤。</p>',
    '<h2>固定预览</h2><p>上排依次是原图、仅划痕、仅点状、先线后点、先点后线；下排是对应标签。'
    '<b>绿：划痕；红：点状；紫：两类共同可见；橙：总损伤忽略区；黄：可见但类别贡献不足。</b>'
    '每格512×512原像素，点击图片查看完整尺寸。</p>']
    for item in previews:
        href='previews/'+Path(item['path']).name
        body.append(f'<figure><figcaption>{html.escape(item["title"])}</figcaption><a href="{href}"><img src="{href}" loading="lazy" alt="{html.escape(item["title"])}"></a></figure>')
    body += ['<h2>原图来源与坐标</h2>',table(['角色','source_id','原图裁块坐标','已有不确定区像素'],source_table),
    '<p>训练与开发按source_id、content_group及图像哈希核查不重叠。12个开发来源曾在历史实验中反复使用；'
    '这是新的合成条件，不是新的盲测照片。历史54回归来源未参与本轮。</p>',
    '<h2>读取与存储</h2><p>manifest引用已有底图和压缩的整数图层/标签包；RGB输入即时重建，不保存完整图片副本。'
    '参考加载器返回输入图、底图及独立布尔掩码。检测器只能接收重建的输入图，标签仅用于训练与计分。</p>',
    '<pre>from scripts.data.build_mixed_damage_diagnostic import read, OUT, load_case\n'
    'record = read(OUT / "train_manifest.json")[0]\n'
    'image, clean, masks = load_case(record)\n'
    'line_target = masks["line_visible"]\n'
    'point_target = masks["spot_visible"]\n'
    'line_valid = ~masks["ignore_line"]\n'
    'point_valid = ~masks["ignore_spot"]</pre>',
    '<h2>独立核验与使用限制</h2><p>20个原生裁块重放一致；80组图层可由记录的绘制参数重建；'
    '独立浮点合成与整数合成的400个RGB条件逐像素一致；6400个标签位平面逐项一致。'
    '另验证了完全遮挡、相互抵消、弱效果叠加、同色冗余四种边界情况，以及40个参考加载器条件。</p><ul>'+''.join('<li>'+html.escape(t)+'</li>' for t in p['limitations'])+'</ul>',
    '<p><a href="DATASET_CARD.md">数据说明与读取方式</a> · <a href="protocol.json">冻结协议</a> · '
    '<a href="train_manifest.json">训练清单</a> · <a href="development_manifest.json">开发清单</a> · '
    '<a href="summary.json">统计</a> · <a href="verification.json">核验记录</a></p>']
    css='''body{margin:0;background:#f4f6f8;color:#172b43;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1240px;margin:auto;padding:36px 24px 80px}header{padding:24px 0}.eyebrow{font-size:13px;color:#52657a}h1{font-size:34px;line-height:1.4}h2{margin-top:40px;font-size:23px}.callout{background:#e8f0f7;border-left:5px solid #3675a5;padding:20px}.note{color:#57677b;font-size:14px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}th,td{padding:10px 13px;border-bottom:1px solid #dfe5eb;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#e8edf3}figure{margin:28px 0;background:white;padding:12px}figcaption{font-weight:650;margin-bottom:8px}img{width:100%;height:auto;display:block}a{color:#1666a1}strong{display:block;margin-bottom:8px}pre{overflow:auto;background:#e8edf3;padding:18px;font-size:14px}@media(max-width:600px){main{padding:18px 12px}h1{font-size:27px}}'''
    (OUT/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>混合破损诊断数据集</title><style>'+css+'</style><main>'+''.join(body)+'</main></html>',encoding='utf-8')
    card='''# 混合破损诊断数据集 v1

状态：已生成并通过独立数据核验；未训练、未运行检测或修复。仅供受控合成诊断，不是已经验证有效的分类训练方案。

- 底图：8个训练来源、12个历史开发来源；原图直接512像素裁块，未缩放。
- 场景：稀疏32点/密集160点 × 与划痕分离/相交，共80配对组。
- 条件：无新增损伤、仅划痕、仅点状、先划痕后点状、先点状后划痕。共400逻辑条件，训练160/开发240；240张不同RGB输入，20个来源。
- 生成类别：划痕层6条亮暗曲线，点状层亮暗椭圆与有限软边。类别来自生成层，不从检测器预测或纹理总掩码猜测。
- 两类可能交叠。保留二类可见贡献、合成支撑、支撑交叠、可见交叠、隐藏/抵消、总损伤及类别忽略、原生不确定区和正常代理区。

## 标签约定

最终输入与底图最大RGB差至少3为总可见损伤。分别去掉某类别层重建输入，其变化也至少3且最终确有可见损伤时，为该类别可见贡献。小于阈值、被遮挡或抵消的类别生成像素进入类别ignore；可见但两类贡献各自不足阈值的像素为总损伤正样本、类别忽略。两个类别通道可以同时为正，不应强制互斥softmax。

底图可能含旧损伤。normal_proxy仅指本次注入支撑与已有原生不确定区之外，不是人审确认的无损区域。已知原生ignore之外也可能存在未知损伤。

## 动态读取

无需导出整套RGB图片。运行环境使用项目已有的NumPy、OpenCV和Pillow。

```python
from scripts.data.build_mixed_damage_diagnostic import read, OUT, load_case
rows = read(OUT / 'train_manifest.json')
x, clean, masks = load_case(rows[0])
line_target = masks['line_visible']
spot_target = masks['spot_visible']
line_valid = ~masks['ignore_line']
spot_valid = ~masks['ignore_spot']
binary_target = masks['any_visible']
binary_valid = ~masks['ignore_any']
# 模型推理只接收x；clean和masks只供训练、核验和计分。
```

packs里的line_alpha/line_paint/spot_alpha/spot_paint为uint8；各条件的*_labels为uint16位图。位编号见protocol.json的labels.packed_uint16_bits。加载器以allow_pickle=False读取，并校验文件和重建像素哈希。clean/ignore引用既有文件；不要移动或覆盖这些父级资源。

## 后续实验应遵守

这次数据准备不自动授权训练。未来须另冻结实验方案；同一组的单类和混合条件一起计分，按来源汇总。分别报告线状、点状、交叠、忽略区之外正常代理区，以及固定自动检测→预测掩码→修复的质量；不将重复条件当作独立照片。不用真值类别在推理时选择模型。

训练与开发来源不交叉，但12个开发来源已多次使用，不能称为盲测。仅一个程序生成器，不能推出真实点状破损或复杂纹理泛化；没有大片缺损、污渍和全局老化标签。原线状/点状权重与产品默认均未改变。

## 文件

- protocol.json / protocol.sha256：冻结规则、来源、坐标、图层生成及标签语义。
- manifest.json、train_manifest.json、development_manifest.json：配方索引和重建哈希。
- groups.json、metadata/：每组的种子、逐笔/逐点参数与叠加顺序。
- packs/：压缩整数图层和逐条件分类标签，无浮点分数缓存。
- summary.json、verification.json：数量统计、独立像素重放与标签核验。
- index.html、previews/：固定8组原尺寸预览；颜色说明见页面。
'''
    (OUT/'DATASET_CARD.md').write_text(card,encoding='utf-8')
    data.frozen()
    print('Report,8previews and dataset card written;bytes',sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()),flush=True)


if __name__=='__main__':report()
