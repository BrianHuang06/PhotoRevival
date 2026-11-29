"""Publish the frozen real-photo run and all assistant visual observations."""
from pathlib import Path
from collections import Counter
from html import escape
from html.parser import HTMLParser
import json
import os
import hashlib

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/diverse_real50_20261029'

def read(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))

def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def main():
    protocol, results = read('protocol.json'), read('results.json')
    visual, verification = read('visual_review.json'), read('verification.json')
    assert verification['status'] == 'passed'
    observations = {r['review_id']: r for r in visual['items']}
    assert len(results) == len(observations) == len(protocol['items']) == 50
    assert set(observations) == {r['review_id'] for r in results}
    counts = Counter(r['status'] for r in visual['items'])
    cards = []
    for item in protocol['items']:
        rid = item['review_id']
        observation = observations[rid]
        group = item['annotation']['group']
        source = ROOT / 'MarkedImages' / item['export_path']
        original = Path(os.path.relpath(source, OUT)).as_posix()
        links = [(original, '原始照片'), (f'images/{rid}/mask.png', '修复选区'),
                 (f'images/{rid}/telea.png', 'Telea 原尺寸结果'), (f'images/{rid}/lama.png', 'LaMa 原尺寸结果')]
        link_html = ' · '.join(f'<a href="{escape(url, quote=True)}" target="_blank">{label}</a>' for url, label in links)
        cards.append(f'''<article id="{rid}" data-group="{group}" data-status="{observation['status']}" data-search="{rid.lower()} {item['dataset_id'].lower()}">
<div class="cardhead"><h2>{rid} <span>{group}</span></h2><b class="tag">{observation['status']}</b></div>
<p class="meta">{item['dataset_id']} · 选区占整图 {item['coverage']:.2%} · 原图 {item['native_size'][0]} × {item['native_size'][1]}</p>
<p class="observation">{escape(observation['note'])}</p>
<a href="images/{rid}/comparison.jpg" target="_blank"><img loading="lazy" src="images/{rid}/comparison.jpg" alt="{rid} 原图、红色选区、Telea、LaMa 整图对比"></a>
<details><summary>查看局部放大</summary><a href="images/{rid}/detail.jpg" target="_blank"><img loading="lazy" src="images/{rid}/detail.jpg" alt="{rid} 同一区域四列局部对比"></a></details>
<p class="links">{link_html} · <a href="{escape(item['source_url'], quote=True)}" target="_blank" rel="noreferrer">数据集记录的来源页</a></p></article>''')
    groups = ''.join(f'<option>{escape(k)}</option>' for k in protocol['group_counts'])
    statuses = ''.join(f'<option>{escape(k)}</option>' for k in counts)
    chips = ''.join(f'<span>{escape(k)} <b>{v}</b></span>' for k, v in protocol['group_counts'].items())
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>50 张真实照片 · 修复效果对比</title><style>
:root{color-scheme:light;--ink:#243936;--muted:#667571;--line:#dbe3db;--accent:#216853}
*{box-sizing:border-box}body{margin:0;background:#f1f3ee;color:var(--ink);font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1360px;margin:auto;padding:34px 24px 80px}header{padding:20px 0 22px}.eyebrow{font-size:13px;letter-spacing:.15em;color:var(--accent)}
h1{font-size:clamp(30px,4vw,50px);line-height:1.2;letter-spacing:-.03em;margin:14px 0}h2{font-size:23px;margin:0}h2 span{font-size:16px;font-weight:500;margin-left:12px}
a{color:var(--accent);text-underline-offset:3px}.intro{max-width:960px;font-size:18px}.stats,.chips{display:flex;gap:12px;flex-wrap:wrap}.stats{margin:22px 0}
.stat{background:white;border:1px solid var(--line);border-radius:14px;padding:14px 28px}.stat strong{font-size:32px;display:block;line-height:1.2}.stat span,.meta{color:var(--muted);font-size:13px}
.chips span{border:1px solid var(--line);border-radius:30px;padding:5px 15px;background:white}.chips b{margin-left:10px}.notice{background:#fff7e6;border-left:4px solid #b18335;padding:17px 21px;border-radius:7px;margin:20px 0}
.takeaways{display:grid;grid-template-columns:repeat(3,1fr);gap:15px;margin:22px 0}.takeaways section{background:#e6ece4;padding:20px;border-radius:14px}.takeaways h3{margin:0 0 8px;font-size:18px}.takeaways p{margin:0}
.controls{position:sticky;top:0;z-index:2;display:flex;align-items:center;gap:12px;flex-wrap:wrap;background:#f1f3eef5;backdrop-filter:blur(8px);padding:15px 0;border-bottom:1px solid var(--line);margin:22px 0}
select,input,button{font:inherit;border:1px solid #bccbc1;border-radius:8px;padding:8px 12px;background:white;color:var(--ink)}input{width:190px}button,summary{cursor:pointer}.counter{margin-left:auto;font-size:14px}
article{padding:23px;background:white;border:1px solid var(--line);border-radius:17px;margin:24px 0;scroll-margin-top:100px}article[hidden]{display:none}.cardhead{display:flex;align-items:center;justify-content:space-between;gap:14px}.tag{font-size:13px;background:#edf1e8;border-radius:6px;padding:4px 10px;white-space:nowrap}.observation{border-left:3px solid #a4bba9;padding-left:13px}img{display:block;width:100%;height:auto;border-radius:6px;background:#faf9f6}details{margin:12px 0}summary{color:var(--accent);padding:8px 0}details img{margin-top:10px}.links{font-size:13px;margin-bottom:0}footer{margin-top:38px;color:var(--muted);font-size:14px}#empty{padding:30px;text-align:center}
@media(max-width:700px){main{padding:20px 10px}.takeaways{grid-template-columns:1fr}article{padding:13px}.controls{position:static}h2 span{display:block;margin:0}.stat{padding:12px 18px}.counter{margin-left:0}}
</style><main><header><div class="eyebrow">PHOTOREVIVAL / 2026.10.29 / 实际图片试修</div><h1>50 张真实照片，逐张看修复效果</h1>
<p class="intro">从已有数据集选取不同破损外观的照片，在相同手工选区内比较 Telea 与 LaMa。所有结果均保留，包括残留破损、结构失真和选区偏差。</p>
<div class="stats"><div class="stat"><strong>50</strong><span>原始照片</span></div><div class="stat"><strong>100</strong><span>修复结果</span></div><div class="stat"><strong>6</strong><span>主要破损分组</span></div><div class="stat"><strong>50 / 50</strong><span>已逐张目视检查</span></div></div>
<div class="chips">__CHIPS__</div></header>
<div class="notice"><b>这是一轮局部试修，不是 50 张整图已经修好。</b>红色表示助手手绘的局部选区，部分细线和破损边缘存在明显漏选、错位；宽选区也可能包含正常纹理。这些选区不是精准破损真值，结果不能用于计算修复成功率或判断自动检测能力。样本以老肖像为主（47 张单人、1 张合照、1 张建筑、1 张室内），不代表所有照片场景。</div>
<div class="takeaways"><section><h3>大片区域：涂抹减轻</h3><p>LaMa 在多处背景、衣服选区比 Telea 少条带和放射状糊块，但仍会补入斑驳、偏软的纹理。可看 <a href="#R19">R19</a>、<a href="#R21">R21</a>、<a href="#R44">R44</a>。</p></section>
<section><h3>人脸缺失：仍不可靠</h3><p>严重缺失的五官未恢复，有的被补成背景或头发状纹理。不能作为人物还原结果使用。可看 <a href="#R12">R12</a>、<a href="#R35">R35</a>、<a href="#R49">R49</a>。</p></section>
<section><h3>长裂痕：先修正选区</h3><p>多张长划痕未被手绘线完整包住，残痕既有选区原因，也可能有填补原因，当前无法分开判断。可看 <a href="#R25">R25</a>、<a href="#R29">R29</a>、<a href="#R38">R38</a>。</p></section></div>
<details><summary>比较方式、数据来源与核验</summary><p>先看输入、固定 50 张名单和局部选区，再各修复一次。两种方法均使用保持比例、最长边不超过 1024 像素的同一输入与选区；Telea 半径为 3，LaMa 使用 big-LaMa 模型。回到原尺寸后仅写入选区内像素。已核验 100 张结果尺寸、文件记录与选区外像素，原始文件未变；Telea 结果重算一致，LaMa 保存的工作尺寸输出回贴一致。未重新推理 LaMa 进行数值复现。</p>
<p>每张四列顺序为：原图 → 红色选区 → Telea → LaMa。局部窗口在修复前固定，可能没有覆盖所有破损；点击图片可单独查看，底部提供原尺寸文件。观察为助手非盲目视，没有干净目标图，页面标签仅概括主要问题，不是互斥的质量评分。</p>
<p>LaMa <a href="https://github.com/advimman/lama">原作者项目</a>；本轮使用 <a href="https://github.com/enesmsahin/simple-lama-inpainting">第三方 TorchScript 导出</a>。下载文件的本地 SHA256 已固定，发布方未提供独立校验摘要。数据集来源与版权记录保留在清单中。</p>
<p><a href="protocol.json">冻结方案与 50 张来源清单</a> · <a href="visual_review.json">逐张观察记录</a> · <a href="verification.json">输出核验</a> · <a href="annotation_review.json">修复前选区检查</a></p></details>
<div class="controls"><label>破损 <select id="group"><option value="">全部类型</option>__GROUPS__</select></label><label>观察 <select id="status"><option value="">全部结果</option>__STATUSES__</select></label><input id="search" placeholder="搜索 R14 或数据集编号" aria-label="搜索照片编号"><button id="reset">重置</button><span class="counter" id="counter" aria-live="polite">显示 50 / 50 张</span></div>
<div id="gallery">__CARDS__</div><p id="empty" hidden>没有符合条件的照片。</p>
<footer><p>下一步建议：先纠正长裂痕和破损边缘的选区，再按小划痕、大片背景／衣料、人脸结构缺失分别验证。LaMa 可作为大片填补候选，当前证据不足以替换默认修复流程。</p><p>本轮没有训练或修改产品默认。50 张结果均公开在此页，未按结果筛掉失败照片。</p></footer></main>
<script>
const cards = [...document.querySelectorAll('article')];
const group = document.getElementById('group'), status = document.getElementById('status'), search = document.getElementById('search');
function filter(){let count=0; const q=search.value.trim().toLowerCase(); for(const card of cards){const show=(!group.value||card.dataset.group===group.value)&&(!status.value||card.dataset.status===status.value)&&(!q||card.dataset.search.includes(q));card.hidden=!show;if(show)count++;}document.getElementById('counter').textContent=`显示 ${count} / 50 张`;document.getElementById('empty').hidden=count!==0;}
function reset(){group.value='';status.value='';search.value='';filter();}
group.addEventListener('change',filter);status.addEventListener('change',filter);search.addEventListener('input',filter);document.getElementById('reset').addEventListener('click',reset);
for(const link of document.querySelectorAll('a[href^="#R"]'))link.addEventListener('click',reset);
</script></html>'''
    for key, value in [('CHIPS', chips), ('GROUPS', groups), ('STATUSES', statuses), ('CARDS', '\n'.join(cards))]:
        html = html.replace('__' + key + '__', value)
    (OUT / 'index.html').write_text(html, encoding='utf-8')

    class Audit(HTMLParser):
        def __init__(self):
            super().__init__(); self.files = []; self.ids = []; self.anchors = []
        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == 'article': self.ids.append(attrs['id'])
            for key in ['src', 'href']:
                url = attrs.get(key, '')
                if url.startswith('#'): self.anchors.append(url[1:])
                elif url and '://' not in url: self.files.append(url)
    audit = Audit(); audit.feed(html)
    assert len(audit.ids) == len(set(audit.ids)) == 50
    assert all(target in audit.ids for target in audit.anchors)
    assert all((OUT / path).is_file() for path in audit.files)
    write('report_verification.json', {'status': 'passed', 'cards': 50, 'observations': 50,
          'local_links_checked': len(audit.files), 'all_local_files_exist': True,
          'visual_status_counts_not_success_rates': dict(counts),
          'index_sha256': hashlib.sha256((OUT / 'index.html').read_bytes()).hexdigest()})
    print(json.dumps({'status': 'passed', 'cards': 50, 'links': len(audit.files)}, ensure_ascii=True))

if __name__ == '__main__':
    main()
