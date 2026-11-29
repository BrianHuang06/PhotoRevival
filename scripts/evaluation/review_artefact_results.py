"""Human-readable full-image review supplement; does not alter frozen results."""
from pathlib import Path
import json,html
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/artefact_current_20261103'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')

cases=[
 ('AF015','合照：主要是温和增强带来的改善','人物和衣服层次更清楚，但原图与未增强修复图差别很小。这是观感改善，不能说大量破损被修好了。','enhancement_benefit'),
 ('AF044','猫与人物脚部：折痕局部减淡','上部横向折痕部分减淡，左上缺角和其他痕迹仍保留。只能算局部改善。','partial_repair'),
 ('AF041','桌边人物：长折痕还在','背景上方的竖向折痕减淡了一部分，但仍连续可见；增强也加深了背景和衣服。','partial_repair'),
 ('AF114','庭院人物：多条折痕没有修干净','部分横向折痕减弱，但屋顶、天空及下半部多条裂痕仍明显。不能列为完整修复成功。','incomplete'),
 ('AF005','推婴儿车：缺失和裂痕漏检','作者标出的大片缺角及多段裂痕没有被完整选中，同时树枝、电杆等正常结构出现误选。','miss_and_false_detection'),
 ('AF001','桥梁：正常结构被破坏','细长桥梁结构、路灯和标牌附近出现明显误修，水面、天空的原有痕迹仍有残留。增强不能补救这些内容损失。','false_repair'),
 ('AF056','公交车：检测高分不等于修复最好','这是本批检测 F1 最高的一例，但显著变化是底部手写题字被擦除并出现脏边。作者把 Writing 也列为损伤；我们不应默认删除历史文字，更不能把它作为最佳修复案例。','label_semantics_warning'),
]

def main():
    results=read(OUT/'results.json');by_id={r['review_id']:r for r in results};summary=read(OUT/'summary.json')
    reviewed=[];cards=[]
    for rid,title,note,verdict in cases:
        row=by_id[rid];folder='images/'+row['id']
        reviewed.append(dict(review_id=rid,id=row['id'],title=title,note=note,verdict=verdict))
        cards.append(f'<article><h2>{rid} · {html.escape(title)}</h2><p>{html.escape(note)}</p><a href="{folder}/comparison.jpg"><img src="{folder}/comparison.jpg" loading="lazy" alt="整图对照"></a><details><summary>作者标注与自动检测对照</summary><img src="{folder}/detection.jpg" loading="lazy"></details><p><a href="{folder}/comparison.jpg">单独打开整图对照</a> · <a href="{folder}/own_A.png">原尺寸修复图</a></p></article>')
    metrics=[('全部损伤标注像素检出率',summary['recall']),('划痕像素检出率',summary['classes']['4']['recall']),('裂缝像素检出率',summary['classes']['9']['recall']),('剥落像素检出率',summary['classes']['2']['recall']),('检测精确率',summary['precision']),('正常像素实际改动比例（增强前）',summary['clean_changed_rate'])]
    table=''.join(f'<tr><td>{label}</td><td>{value*100:.2f}%</td></tr>' for label,value in metrics)
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ARTeFACT 实际修复结果</title><style>
    body{{margin:0;background:#f5f3ed;color:#23382e;font:17px/1.7 system-ui}}main{{max-width:1720px;margin:auto;padding:24px}}article,section{{background:white;border-radius:12px;padding:24px;margin:24px 0}}img{{width:100%;height:auto}}a{{color:#17604c}}td{{padding:6px 30px 6px 0;border-bottom:1px solid #ddd}}summary{{cursor:pointer}}.note{{background:#fff0d7}}</style><main>
    <h1>ARTeFACT：130 张照片的实际修复结果</h1><p>完整下载 418 条数据，照片子集 130 张：纸质 77、玻璃底片 31、胶片 22。全部照片已按原尺寸处理，无裁切选样，无训练，无人工修复掩码。</p>
    <section class="note"><h2>当前结论：局部有效，整体仍有明显漏检与误修</h2><p>温和增强在部分照片上改善观感；划痕、折痕及大片破损仍常残留，正常细节也可能被误改。这批真实标注更适合帮助我们找准训练目标，不能把当前输出包装成修复成功集。</p><table>{table}</table><p>以上为严格像素比较、全体像素汇总；大图权重较高。排除 255 背景，0 为正常，1–15 为作者损伤类别。全部损伤统计包含污渍、漏光、题字等不同任务。平均每张照片的损伤像素检出率为 {summary['per_image_mean_recall']*100:.2f}%。这些数字不是“成功修好的照片比例”。</p></section>
    <p><a href="index.html">查看全部 130 张完整对照</a> · <a href="summary.json">完整统计</a> · <a href="verification.json">文件与计算验证</a> · <a href="https://huggingface.co/datasets/danielaivanova/damaged-media">作者数据页</a></p>
    <p>下面是人工查看后的不同类型结果，包含改善和失败。三列依次为原图、当前模型修复、修复后温和增强。</p>{''.join(cards)}
    <section><h2>数据接下来怎么用</h2><p>先明确要清理的划痕、裂缝、灰尘、污点、剥落；题字、印章等不默认作为需要擦除的内容。用真实标签训练前，应按原始照片及相近来源分组，避免把同一照片的裁块分到训练和验证两边。这 130 张已经被评估和查看，不能再宣称是完全未接触的盲测集。</p><p>作者标注指出损伤位置，但没有提供原本完好的修复目标，因此这次没有报告修复 PSNR 或“修好率”，也不能保证用它训练后一定解决大面积缺失。</p></section></main></html>'''
    (OUT/'reviewed.html').write_text(page,encoding='utf-8')
    write(OUT/'visual_review.json',dict(full_comparisons_reviewed=['AF001','AF005','AF015','AF041','AF044','AF056','AF107','AF114'],overview_screened=24,
        cases=reviewed,all_130_visually_certified=False,selection='Mixed informative cases, not claimed best restoration ranking',
        conclusion='Severe recall gap and normal-structure false repairs persist. Some mild enhancement benefits and partial crease reduction. Writing semantics must be separated before training.'))
    completion=read(OUT/'completion.json');completion['visual_review']='selected full-image cases reviewed; see visual_review.json';write(OUT/'completion.json',completion)
    storage=read(ROOT/'docs/download_storage.json');storage.setdefault('dataset_overrides',{})['artefact']=dict(root=str(ROOT/'data/datasets/artefact'),reason='User explicitly requested C drive on 2026-11-03');write(ROOT/'docs/download_storage.json',storage)
    findings_path=ROOT/'artifacts/research/real_damage_data_20261103/findings.json';findings=read(findings_path);item=findings['datasets'][0]
    item.update(local_status='All 28 parquet files downloaded and SHA256 verified; all 418 records indexed; 130 Photo records extracted and automatically repaired without training.',
        local_path=str(ROOT/'data/datasets/artefact'),photo_count=130,actual_record_count=418,
        annotation_encoding_note='Actual extracted labels include TIFF I-mode arrays. Original encoded files and numeric IDs retained.',
        evaluation=str(OUT/'reviewed.html'));write(findings_path,findings)
    focus_path=ROOT/'docs/restoration_current_focus.json';focus=read(focus_path);focus['latest_external_labeled_evaluation']=dict(dataset='ARTeFACT',photos=130,summary=str(OUT/'summary.json'),report=str(OUT/'reviewed.html'),training=False);write(focus_path,focus)
    print('Reviewed gallery and dataset records updated')

if __name__=='__main__':main()
