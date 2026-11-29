from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'artifacts/evaluations'
SOURCE=BASE/'broad_mild500_20261102'
OUT=BASE/'other_heavy_damage7_20261103'
OUT.mkdir(exist_ok=True)
cases=[
('P119','室内人物：明显斑驳、褪淡','人物和桌面反差增加，但斑驳与颗粒仍大量存在。损伤成因未确认。'),
('P160','四格人物照片：不均匀泛白、边缘斑驳','右侧画面层次增强，左侧大范围泛白仍在；没有恢复缺失细节。'),
('P235','坐姿女性：明显分叉裂痕','右上方分叉裂痕仍然残留；增强只改变反差。'),
('E047','多人合照：贯穿长裂痕','右侧长裂痕部分减轻，但有残线；既有手部、衣物误修仍需解决。'),
('N089','双人旧照：大块发白、信息缺失','左侧人物大面积细节缺失没有恢复，不算成功修复。'),
('P027','坐姿人物：大片磨损叠加褪色','人物衣物层次增强，左侧磨损和污点依然明显。'),
('P033','女孩照片：明显污点、褪淡','脸与头发更容易分辨，但衣服仍很淡，背景污点更加突出。')]
excluded=['P154','P048','E034','P101','N052','N025','P015','P226']
records=[dict(id=i,title=t,observation=n) for i,t,n in cases]
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>其他较重损伤 · 7个完整对比</title><style>body{max-width:1550px;margin:auto;padding:24px;background:#f7f5ef;font:18px/1.7 sans-serif;color:#25392f}img{width:100%}article{background:white;padding:20px;margin:28px 0}a{color:#166348}</style><h1>其他较重损伤：7个完整对比</h1><p>按用户要求，排除类似P154的满幅密集划伤、严重边缘磨损老肖像。本页换为明显裂痕、局部大片发白、污点、斑驳及褪淡叠加损伤。类型为视觉描述，非损伤成因鉴定；不是成功榜。</p><p>左原图，中现有A修复，右A+温和增强。全部来自既有500张结果，无新增训练或人工补标；每张均复查过完整对比。未将仅反差增加视作破损消失。</p>'''
for rid,title,note in cases:
    assert (SOURCE/rid/'comparison.jpg').is_file()
    stem=f'../{SOURCE.name}/{rid}'
    page+=f'<article><h2>{rid} · {title}</h2><p>{note}</p><a href="{stem}/comparison.jpg"><img src="{stem}/comparison.jpg" loading="lazy" alt="{title}"></a><p><a href="{stem}/mild.png">查看增强结果</a></p></article>'
page+='</html>'
(OUT/'index.html').write_text(page,encoding='utf-8')
(OUT/'review.json').write_text(json.dumps(dict(date='2026-11-03',excluded_style='满幅密集划伤与严重边缘磨损老肖像',excluded_examples=excluded,selected=records,full_frame_reviewed=True,new_inference=False,not_success_gallery=True),ensure_ascii=False,indent=2),encoding='utf-8')
scope=ROOT/'docs/restoration_current_focus.json'
p=json.loads(scope.read_text(encoding='utf-8'))
p.update(user_direction='先广范围处理再看效果，但展示与当前选样排除用户截图P154所代表的满幅密集划伤、严重边缘磨损老肖像，寻找其他较高破损类型。',presentation_excluded_style='满幅密集划伤与严重边缘磨损老肖像',presentation_excluded_examples=excluded,current_damage_gallery=str(OUT/'index.html'))
scope.write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding='utf-8')
print(OUT/'index.html')
