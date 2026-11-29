"""Expose all500 existing results by content, without selecting only portraits."""
from pathlib import Path
import json,collections,html,re
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'artifacts/evaluations'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
names={'single_portrait':'单人像','group_portrait':'合照','architecture':'建筑','outdoor_scene':'户外','indoor_scene':'室内'}
batches=[('expanded_real150_20261102','expanded_real150_own_A_20261102'),('more150_own_A_20261102','more150_own_A_20261102'),('more200_own_A_20261102','more200_own_A_20261102')]
items=[]
for source,output in batches:
 for r in read(BASE/source/'protocol.json')['items']:
  rid=r['review_id'];assert (BASE/output/rid/'own_A.png').is_file()
  items.append(dict(id=rid,kind=r['content_type'],directory=output,source_id=r['source_id']))
assert len(items)==500
counts=collections.Counter(r['kind'] for r in items)
buttons='<button data-filter="all">全部500张</button>'+''.join(f'<button data-filter="{k}">{v} {counts[k]}张</button>' for k,v in names.items())
cards=[]
for r in items:
 stem=f'{r["directory"]}/{r["id"]}'
 cards.append(f'<article data-kind="{r["kind"]}" id="{r["id"]}"><h2>{r["id"]} · {names[r["kind"]]}</h2><a href="{stem}/comparison.jpg"><img loading="lazy" src="{stem}/comparison.jpg" alt="{r["id"]} 原图与修复对比"></a><p><a href="{stem}/detail.jpg">局部放大</a> · <a href="{stem}/own_A.png">A模型原尺寸结果</a></p></article>')
highlights=[('N073','果园采摘／生活场景','more150_own_A_20261102','有少量选区，整体变化不大，不能当作修复成功。'),('P192','街头表演／多人场景','more200_own_A_20261102','变化有限，需检查人物和正常道具细节。'),('N084','城市街景','more150_own_A_20261102','部分窗框和建筑边缘被误选，不作为好例。'),('E063','瀑布／自然风景','expanded_real150_own_A_20261102','选区很少，整体变化不大。'),('E009','家庭聚会／室内','expanded_real150_own_A_20261102','边框、顶部文字及白衣区域被选中，存在误修。'),('P028','动物／海岸','more200_own_A_20261102','选区主要在边框及船体，整体改善有限。')]
examples=''.join(f'<li><a href="{d}/{rid}/comparison.jpg">{rid} {title}</a>：{note}</li>' for rid,title,d,note in highlights)
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>500张A修复 · 按题材查看</title><style>body{max-width:1700px;margin:auto;padding:24px;font:17px/1.7 system-ui;background:#f5f4ef;color:#23352e}nav{position:sticky;top:0;background:#f5f4ef;padding:12px 0;z-index:1;display:flex;gap:8px;flex-wrap:wrap}button{font:inherit;padding:8px 16px;background:white;border:1px solid #9bafa4;border-radius:8px;cursor:pointer}button[aria-pressed=true]{background:#24583f;color:white}article{background:white;padding:18px;margin:24px 0}img{width:100%;height:auto}a{color:#17614b}[hidden]{display:none}</style><h1>500张A模型修复 · 按题材查看</h1><p>此前推荐样例偏向同类旧人像；此页展示全部既有结果，不是成功案例榜。类别来自数据集弱标签，具体题材可能标错。未新增训练或手工选区。</p><h2>其他题材示例</h2><ul>'''+examples+'</ul><nav>'+buttons+'</nav><p id="count">当前显示500张</p>'+''.join(cards)+'''<script>const buttons=[...document.querySelectorAll('button')],cards=[...document.querySelectorAll('article')];function show(kind){let n=0;for(const c of cards){c.hidden=kind!=='all'&&c.dataset.kind!==kind;if(!c.hidden)n++}for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.filter===kind));document.getElementById('count').textContent='当前显示'+n+'张'}for(const b of buttons)b.addEventListener('click',()=>show(b.dataset.filter));show('all');</script></html>'''
out=BASE/'own_A_by_content_20261102.html';out.write_text(page,encoding='utf-8')
refs=re.findall(r'(?:src|href)="([^"]+)"',page);assert all((BASE/x).is_file() for x in refs)
report=dict(total=500,content_counts=dict(counts),source_scope='All three batches drawn from MarkedImages only; other repository datasets not included.',prior_example_bias='Previous three recommended improvements all portrait/group-portrait cases; not representative of all photo subjects.',corrective_action='All500 grouped by content; six diverse existing comparisons reviewed and linked with limitations, not falsely promoted as successes.',local_references_verified=len(refs),browser_interaction_tested=False)
(BASE/'own_A_content_review_20261102.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
with (ROOT/'docs/scratch_detection.md').open('a',encoding='utf-8') as f:f.write('\n\n## 2026-11-02 用户纠正展示题材偏差\n\n此前推荐的三例全部偏向旧人像，不能代表500张。重新核对：126单人像、78合照、124建筑、138户外、34室内（弱标签）。本轮三批来源仅MarkedImages，未覆盖项目其他照片目录。新增按题材查看全500页artifacts/evaluations/own_A_by_content_20261102.html；复查果园采摘N073、街头表演P192、街景N084、瀑布E063、家庭聚会E009、动物海岸P028，变化有限或有正常结构误选，不作为成功榜。后续效果汇报须按题材和破损类型交叉检查，不再只展示少数同类旧人像。\n')
print(json.dumps(report,ensure_ascii=False))
