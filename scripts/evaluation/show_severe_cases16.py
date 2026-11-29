"""Display inspected severe defects and separate severe low-contrast examples."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'artifacts/evaluations'
SOURCE=BASE/'broad_mild500_20261102'
OUT=BASE/'severe_cases16_20261103'
OUT.mkdir(exist_ok=True)
cases=[
('E047','合照：贯穿裂痕','裂痕与划伤','右侧长裂痕部分减轻，但仍有残线；手部与衣物存在既有误修，不能算完整修复。'),
('N052','坐姿人物：密集划伤','裂痕与划伤','额头细线有局部改善，衣服、背景及边缘的大量划伤仍在。'),
('N025','黑衣人物：划伤与边缘磨损','裂痕与划伤','部分右侧细线减轻，边缘磨损与底部残痕仍在。'),
('P235','女性：分叉裂痕','裂痕与划伤','右上方主要分叉裂痕仍在，增强主要加深反差。'),
('P154','肖像：密集交叉划痕','裂痕与划伤','交叉划痕仍覆盖背景及衣服，没有明显整体修复。'),
('P048','肖像：厚白斑与剥落','白斑磨损与缺损','右上方宽白斑与周边剥落仍在，主体对比度变化不等于缺损恢复。'),
('E034','肖像：大片磨损','白斑磨损与缺损','左侧大面积磨损、顶部白斑仍大量残留。'),
('P101','肖像：底部剥落与面部细痕','白斑磨损与缺损','底部大片白色缺损以及穿过面部的细线仍在。'),
('N089','双人照：左侧大块发白','白斑磨损与缺损','左侧人物区域缺失的信息没有恢复，增强使边界更明显。'),
('P015','框装肖像：斑驳与变色','白斑磨损与缺损','大范围变色、斑驳和面部线状痕迹仍在。'),
('P027','坐姿人物：褪淡叠加磨损','褪淡叠加斑点','衣物层次增加，但左侧磨损、斑点未去除，整图也变暗。'),
('P033','女孩：褪淡叠加斑点','褪淡叠加斑点','头发与脸部轮廓更明显，但衣物信息仍弱，背景污点更显眼。'),
('N106','建筑：严重泛白','严重低反差对照','建筑轮廓仍很淡，主要是边框变暗，未恢复清晰结构。'),
('N127','建筑：暗淡低反差','严重低反差对照','进一步压暗后细节仍不可辨，不作为好案例。'),
('P182','户外人物：严重泛白','严重低反差对照','树木和人物轮廓稍清楚，但大块白色区域没有恢复细节。'),
('P090','建筑风景：明显褪淡','严重低反差对照','建筑和树木层次改善，但属于反差增强，不能证明严重物理损伤已修复。')]
groups=list(dict.fromkeys(c[2] for c in cases))
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>16个重损与严重退化案例</title><style>body{max-width:1550px;margin:auto;padding:24px;background:#f7f5ef;color:#263a30;font:18px/1.7 sans-serif}article{background:white;padding:18px;margin:26px 0}img{width:100%;height:auto}a{color:#146448}nav{display:flex;gap:15px;flex-wrap:wrap}</style><h1>16个重损与严重退化案例</h1><p>来自已完成的500张结果，每张完整画面均已复查。左原图，中现有A修复，右A+温和增强。没有新训练、重跑检测器或人工补标；这是重损结果展示，不是成功榜。</p><p>前12例为明显裂痕、磨损、白斑、斑驳或褪淡叠加损伤；最后4例另列严重低反差对照，不能仅凭泛白就认定为严重物理破损。这里的类型是视觉描述，不是经鉴定的损伤成因。</p><nav>'''+''.join(f'<a href="#g{i}">{g}</a>' for i,g in enumerate(groups))+'</nav>'
for i,group in enumerate(groups):
    page+=f'<h2 id="g{i}">{group}</h2>'
    for rid,title,g,note in cases:
        if g!=group:continue
        assert (SOURCE/rid/'comparison.jpg').is_file()
        stem=f'../{SOURCE.name}/{rid}'
        page+=f'<article><h3>{rid} · {title}</h3><p>{note}</p><a href="{stem}/comparison.jpg"><img loading="lazy" src="{stem}/comparison.jpg" alt="{title}完整对比"></a><p><a href="{stem}/mild.png">查看1024尺寸增强结果</a></p></article>'
page+='</html>'
(OUT/'index.html').write_text(page,encoding='utf-8')
(OUT/'review.json').write_text(json.dumps(dict(date='2026-11-03',count=16,all_full_comparisons_visually_reviewed=True,new_inference=False,success_gallery=False,cases=[dict(id=a,title=b,group=c,note=d) for a,b,c,d in cases]),ensure_ascii=False,indent=2),encoding='utf-8')
assert len(cases)==16 and len({c[0] for c in cases})==16
print(OUT/'index.html')
