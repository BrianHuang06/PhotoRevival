from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/broad_mild500_20261102'
selected=[
('N060','牌楼建筑','整体泛灰减轻，屋檐与雕饰层次更明显；小斑点仍有残留。'),
('E067','人物肖像','脸部、头发与衣物层次更明显；深色衣物变暗，尚不能声称所有细节无损。'),
('N038','多人合照','人物轮廓、衣服和砖墙更容易分辨；整体色调也变深。'),
('E133','窗边室内生活','桌面与人物层次更分明，保留原来的窗边明暗关系；暗背景更深。'),
('P099','城市远景','前景屋顶层次改善；远处仍然泛灰，天空痕迹仍在，属于部分改善。')]
review=dict(processed=500,overview_screened=50,overview_selection='每个弱标签题材按增强变化幅度选10张，仅用于安排查看，不代表质量排名',full_comparisons_reviewed=['N060','E067','N038','E133','P099','P226'],selected=[dict(id=i,title=t,note=n) for i,t,n in selected],rejected_full_review={'P226':'大片边缘损伤与横向深色痕迹仍在，增强不能算修好。'},limits='第一轮候选筛选，不是500张逐张精审后的最优榜。入选主要体现全局增强，不能归功于A模型单独贡献，也不能视为完整破损恢复。严重破损不预先排除，但本轮复查未确认重损完整修好例。',severity_exclusions=False)
(OUT/'visual_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf-8')
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>广范围处理后 · 首批展示样例</title><style>body{max-width:1500px;margin:auto;padding:24px;background:#f7f5ef;color:#24352d;font:18px/1.7 sans-serif}img{width:100%}article{background:white;margin:26px 0;padding:20px}a{color:#176649}</style><h1>500张处理后 · 首批5个展示样例</h1><p>左原图，中现有A修复，右A+温和增强。500张均完成增强；首轮查看50张候选缩略对比，再复查6张整图，选出以下5张展示。不是500张逐张精审后的最佳榜。主要收益为反差与层次改善，不代表破损全部去除。</p><p>不按严重程度排除。严重破损如果实际修得好也可入选；目前没有确认重损完整修好的案例。</p><a href="index.html">查看全部500张</a>'''
for rid,title,note in selected:
    assert (OUT/rid/'comparison.jpg').is_file()
    page+=f'<article><h2>{rid} · {title}</h2><p>{note}</p><a href="{rid}/comparison.jpg"><img src="{rid}/comparison.jpg"></a></article>'
page+='</html>'
(OUT/'selected.html').write_text(page,encoding='utf-8')
verification_path=OUT/'verification.json'
verification=json.loads(verification_path.read_text(encoding='utf-8'))
verification['visual_review']='50 candidate overview comparisons, 6 full comparisons; 5 presentation examples; see visual_review.json'
verification_path.write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
print(OUT/'selected.html')
