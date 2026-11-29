"""Publish manual visual observations of existing cached outputs, not pixel labels."""
from pathlib import Path
import json, html, os, collections
from urllib.parse import quote
from review_existing_cases_20261104 import OUT, read, save

# Case-level observations from full-photo contact sheets; details checked separately below.
# These are review notes, never masks or training labels.
NOTES = '''N083|目标不显著,类别有误|实际是多人合照，旧类别却是建筑。局部斑点有选中，整图难以确认明显修复收益。
P080|目标不显著|庭院建筑与树木；可见改动很少，不应作为划痕修复成功证据。
N081|误选正常结构,误伤已确认|检测选中墙体本身的裂缝及右下原有字迹；字迹被擦除一部分，百叶边线局部被填乱。墙体裂缝不等于照片破损。
P238|目标不显著|建筑主体大体不变；整图未看到明显待修划痕，保留作低改动观察。
P237|局部有效,漏检或覆盖不全|天空左上孤立暗点被减轻，但其他小点仍在；仅支持局部小点处理，不代表整图修好。
N109|目标不显著|屋顶建筑主体大体不变，整图看不出明确划痕去除收益。
P002|全局退化,漏检或覆盖不全|褪色和边缘磨损仍在；检测只选到少量位置，A没有解决整体退化。
P053|全局退化|泛黄和低对比度主导观感；A前后变化有限，不能把后续增强收益归于修补。
N108|目标不显著|庭院主体基本保留；当前整图不足以判定有效去除破损。
N061|局部有效|右侧暗柱上的短白色竖痕有减轻；整图观感变化较小，尚未逐像素审定。
P069|全局退化,类别有误|实际为海岸山景，旧类别为多人合照；严重偏淡，A几乎不能改变整体可辨性。
N113|目标不显著|双人合照，主体变化很少；不等于证明修复能力或全图无损。
P096|目标不显著|队列场景，地面亮斑属性不确定；不能直接当破损或漏检计数。
N169|全局退化|群像明显低对比度、泛黄；A未处理主要观感问题。
N110|目标不显著|双目卡片照片，改动很少；目前无明确划痕修复结论。
N039|目标不显著|双人合照较完整，整图难以看到明确修复收益。
N131|目标不显著|儿童合照与桌椅细节大体保留；本轮仅整图筛查，不能作精细安全保证。
N065|目标不显著|人物和车轮场景基本不变；有效破损去除证据不足。
P039|误选正常结构,误伤已确认,类别有误|实际为建筑树木场景，旧类别为多人合照；多条正常树枝被检测选中，修复后变浅、局部连续性受损。
P095|漏检或覆盖不全,边框干扰|背景和衣服附近大量白点保留，检测却沿椭圆照片边界形成长线；主体破损覆盖不足。
N091|误选正常结构,误伤已确认|楼梯支柱的正常亮边被当划痕；修复后亮边变暗、斑驳，已经影响真实结构。
N015|目标不显著|街景整图变化很少；局部零星检测无法确认属于真实破损。
N092|目标不显著|室内柱廊主要结构保留，明确划痕收益不足。
N069|全局退化|室内照片偏模糊、低对比度；A前后几乎无明显差异，主要退化不在此次划痕任务范围。
N040|误选正常结构|教堂拱顶和长椅边缘多处被选中；整图可定位误选，微小结构损伤程度仍需原尺寸核对。
N068|全局退化|室内明暗和泛黄主导观感；修补前后变化很小。
N043|边框干扰|左上照片圆角边界被成片选中；主体修复收益有限，不能把边缘改动当划痕收益。
N067|误选正常结构|工棚梁架和栅格边线被选中；正常细线与划痕混淆，整图下不评定全部改动有害。
N014|目标不显著,类别有误|实际为单人肖像，旧类别为室内；主体基本不变，局部细痕是否改善尚不确定。
N042|误选正常结构|石拱门边线和窗格附近被选中；应作为建筑细节保护检查，不能仅凭红色覆盖算检测成功。
N134|误选正常结构,误伤已确认|车体成排铆钉被误当斑点；放大可见数个铆钉高光和轮廓明显削弱。
P099|全局退化|远景泛黄、低对比度明显；A对整体观感改善很小，增强应独立评价。
P170|局部有效,全局退化|部分孤立点有减轻，图顶边界也被选中；全局偏淡依旧。
P169|边框干扰,误选正常结构|弧形照片边界、村落屋顶的部分亮细节被选中；整体变化较小，不能据此认定全图安全。
P111|目标不显著|园林场景基本保持，未见足以证明划痕能力的变化。
P100|目标不显著|山景和边缘基本保持；整图缺乏明确划痕修复收益。
N118|误选正常结构|楼梯、门楼附近的结构边线被选中；山坡白线属性不确定，不把它们强行计作漏检。
P110|边框干扰|弧形相片边界被连续选中；主体几乎不变，主要是边框处理。
N157|误选正常结构|左侧树干、树枝有正常细线被选中；保护纹理仍需关注，不把全部红点都判为误检。
Q012|全局退化|泛黄和远景偏淡主导，零星检测没有解决整体观感。
Q043|误选正常结构,边框干扰,类别有误|实际为建筑场景，旧类别为单人肖像；窗框及照片边界被选中，修复整体变化较小。
P078|目标不显著|劳动人物照片主体大体不变，未见明确划痕收益。
P089|漏检或覆盖不全,排除主任务|旧板材肖像，大面积磨损与密集细痕残留；按用户要求不作为下一阶段主目标。
N179|误选正常结构,类别有误|实际为树林，旧类别为单人肖像；部分枝干被选中，应作为正常结构保护观察。
P048|漏检或覆盖不全,排除主任务|旧板材肖像，上方大片白损和全片磨损未得到覆盖和修复；只保留边界记录。
N025|局部有效,漏检或覆盖不全,排除主任务|旧板材肖像，部分细线变淡，但大面积磨损仍在；不列入下一阶段主任务。
P236|目标不显著|人物、树干和手持器具基本保持，整图未见明显修复收益。
P015|漏检或覆盖不全,排除主任务|带框旧肖像，面部多重线痕与边缘退化仍在；不作为本轮轻中度任务主目标。
P154|漏检或覆盖不全,排除主任务|用户明确要求排除的密集划痕旧板材肖像；未修好的情况留档，默认展示中折叠。
N121|误选正常结构,疑似误伤|衣服、领口附近出现密集检测与局部平滑；正常服装结构和真实磨损混杂，不能把全部覆盖都算误检。
D005|漏检或覆盖不全,排除主任务|用户此前要求暂不主攻的旧肖像类型；四周磨损大量漏掉，少量细痕变淡并不等于修好。
D021|局部有效,覆盖后残留,疑似误伤|贯穿合照的暗裂痕已选中并有所减轻，但右半段仍明显，手部附近也被选中并出现局部平滑；覆盖宽度与填补两者影响未完全分离。
D033|漏检或覆盖不全,排除主任务|左侧大片磨损和厚白斑几乎未被选中；属于覆盖不足的明确边界案例，不作为当前攻关重点。
D038|漏检或覆盖不全,粗损伤边界|宽白带内部大量区域未进入掩膜，修复后仍白；不能单凭此图断定纯修补能力不足。上方黑线按用户确认属于应去掉的破损。
D070|局部有效,覆盖后残留,误选正常结构,误伤已确认|右侧白划痕明显减弱但变成暗接缝；烟卷也被选中，边缘变模糊。是去除能力与保护能力同时暴露问题的关键回归图。
D071|漏检或覆盖不全,覆盖后残留,误选正常结构,误伤已确认,粗损伤边界|眉眼附近白痕变灰、残边仍在，眼部正常细节也被选中并改变；肩部亮衣料被大块误选。不能用修后更平滑作为合格。
D072|漏检或覆盖不全,疑似误伤,粗损伤边界|大片网状折痕未覆盖；眼睛、头发与衣领附近有检测，部分脸部线痕变淡但整体远未修好。
D073|误选正常结构|树枝和围栏附近被选中，整图修复收益很小；作为场景结构保护观察。
D074|目标不显著|建筑树木场景前后很接近，不能仅凭视觉完整算修复成功。
D075|误选正常结构|树梢、建筑和电杆附近部分细线被选中；有真实内容混淆风险，未逐点建立正常标签。'''

def href(p):
    return quote(os.path.relpath(p,OUT).replace('\\','/'),safe='/.:')

def main():
    rows=read(OUT/'records.json');notes={}
    for line in NOTES.splitlines():
        rid,tags,note=line.split('|',2); notes[rid]=dict(tags=tags.split(','),note=note)
    assert set(notes)=={r['id'] for r in rows}
    detailed={'N091','P039','N121','D021','D038','D070','D071','D072','N081','N134'}
    primary=['D070','D021','N091','N134','N081','P039','D038','D071','D072','P095','N121','P237']
    for r in rows:
        r.update(notes[r['id']]);r['inspection']='整图及关键细节复核' if r['id'] in detailed else '整图三列预览筛查'
        r['scope']='暂排除类型' if '排除主任务' in r['tags'] else '粗损伤边界' if '粗损伤边界' in r['tags'] else '当前方向观察'
        r['priority_example']=r['id'] in primary
    counts=collections.Counter(t for r in rows for t in r['tags'])
    summary=dict(date='2026-11-04',cases=60,screened_whole_photos=60,detailed_cases=sorted(detailed),
        tag_counts=dict(counts),labels_overlap=True,counts_are_not_error_rates=True,
        all_current_pipeline=True,detector_threshold=.1,automatic_masks=True,
        limitation='Retrospective, content-stratified screening + deliberately selected failures. Not damage-stratified blind validation. Weak category labels have errors; no complete clean references or complete pixel damage labels. No accuracy, population failure-rate, universal A gain, or low-cost claim.',
        priorities=[
            '当前轻中度方向先解决正常细线/亮点/结构被误当破损；已有正常约束训练并未在这些真实案例上根治。',
            '同时固定D070、D021作为去除能力约束，不能靠少改动换取表面安全。',
            'D038等宽白缺损先判清覆盖不足，暂不拿它决定整个方法更换。',
            '全局增强单独评估；已有案例不够证明速度/显存优势。'],
        next_action='先把已确认的真实结构误伤与轻中度真实划痕组成固定回归清单，核查现有训练中对应正常区域和破损标签；训练数据与评测照片按来源隔离。随后只改一个已确认瓶颈，模型方法保持不变。')
    save(OUT/'visual_review.json',rows);save(OUT/'summary.json',summary)
    esc=html.escape
    cards=[]
    for r in sorted(rows,key=lambda r:(not r['priority_example'],primary.index(r['id']) if r['id'] in primary else 999)):
        rid=r['id'];detail=OUT/(rid+'_detail.jpg')
        links=' · '.join(f'<a href="{href(r[k])}">{label}</a>' for k,label in [('source','原始整图'),('mask','自动掩膜'),('repair','修复原尺寸')])
        cards.append(f'''<article data-tags="{esc(' '.join(r['tags']))}" data-scope="{esc(r['scope'])}" data-priority="{int(r['priority_example'])}">
<h2>{rid} <small>{esc(r['scope'])} · {esc(r['inspection'])}</small></h2><p class="tags">{' · '.join(map(esc,r['tags']))}</p>
<p>{esc(r['note'])}</p><a href="{rid}.jpg"><img loading="lazy" width="1920" height="676" src="{rid}.jpg" alt="{rid} 原图、自动检测、当前修复完整三列对照"></a>
<p>{links} · 检测覆盖 {r['verification']['mask_fraction']:.2%}（不是准确率）</p>
{f'<details><summary>补充细节（整图见上方）</summary><img loading="lazy" src="{rid}_detail.jpg" alt="{rid} 局部复核"></details>' if detail.exists() else ''}
<details><summary>案例来源</summary><p>{esc(r['group'])}；旧内容类别 {esc(r['kind'])}；{esc(r['note']) if '类别有误' in r['tags'] else '旧类别未做全面人工校正。'}</p><a href="{href(r['provenance'])}">原评测记录</a></details></article>''')
    options=''.join(f'<option>{esc(t)}</option>' for t in counts)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>已有60例 · 问题归因复核</title>
<style>body{margin:0;background:#f3f2ed;color:#24352e;font:17px/1.7 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1500px;margin:auto;padding:28px}header,article,.box{background:#fffdf8;padding:24px;border-radius:12px;margin:18px 0}h1{font-size:32px;margin:0}h2{font-size:24px}small{font-size:14px;font-weight:400;color:#66766e}img{max-width:100%;height:auto;display:block}a{color:#14644f}button,select{font:inherit;padding:9px;margin:5px;border:1px solid #b6c8be;border-radius:6px;background:white}nav{position:sticky;top:0;background:#e5eee7f5;padding:10px;z-index:1}.tags{color:#87611e;font-size:15px}table{border-collapse:collapse;width:100%}td,th{padding:12px;text-align:left;border-bottom:1px solid #ddd}details{margin:10px 0}summary{cursor:pointer}article[hidden]{display:none}strong{color:#173f31}</style>
<main><header><small>2026-11-04 · 复用已有结果 · 未训练、未改默认方案</small><h1>先分清：漏掉了、没修净，还是修错了</h1>
<p>60 个已有案例均查看了原图—自动掩膜—修复的整图三列预览，其中 10 个做了关键细节或大图复核。统一使用保留方案：hard 检测阈值 0.1 → Telea → A；没有混入后续实验模型的结果。</p>
<p><strong>优先问题是正常结构误选，以及划痕覆盖与边界处理不完整。</strong>没有证据支持把所有残留都归因于 A，也不能因输出变化小就认为细节保护已经做好。</p></header>
<section class="box"><table><tr><th>优先级</th><th>发现</th><th>证据</th></tr>
<tr><td>1</td><td>正常结构被当作破损，随后确实被改变</td><td>N091 栏杆亮边、N134 铆钉、N081 字迹、P039 树枝；D070 烟卷</td></tr>
<tr><td>2</td><td>检出了仍有暗缝、残边；不能只提高修复强度</td><td>D070 白痕变暗缝；D021 右侧暗裂痕仍在；覆盖宽度与填补影响尚未完全分离</td></tr>
<tr><td>3</td><td>宽缺损首先存在覆盖不足</td><td>D038 白带内部大量未选中，D072 多数网状折痕未选中</td></tr>
<tr><td>评测基础</td><td>旧案例池含大量目标不显著或全局退化照片，旧类别也有误</td><td>例如 P069 海岸被归为合照、Q043 建筑被归为肖像；不能把张数当有效划痕案例数</td></tr></table>
<p>下一步应在<strong>现有方法</strong>内，先处理已确认的正常结构误伤，同时以 D070、D021 的划痕去除作为约束。过去已经加过正常样本和保护损失，这次不能仅重复“再加一点”，而要核实这些具体错误在训练标签中是否被正确覆盖。固定评测来源不得再混入训练。</p>
<p>旧板材密集磨损肖像暂从主展示隐藏，只留边界档案。温和增强仍可保留，但本页不叠加增强，避免掩盖修补本身的问题。</p></section>
<details class="box"><summary>这60例怎么选、哪些结论不能下</summary>
<p>从三个已有完整流程图库中，按旧内容标签五类各取10例，以源文件哈希排序、去除相同源哈希，不依据修复输出排序；另加10例明确历史诊断案例。此次发现旧类别不完全可靠，所有60例仍保留供审查。</p>
<p>这是回顾性诊断，不是随机总体样本、严格按破损分层的盲测或60个成功案例。只做了源哈希去重，不保证近似场景完全独立。弱破损标签没有当真值用。没有逐图完整像素标注或无损原图，因此不报告真实照片PSNR、整体漏检率或误检率。</p>
<p>“目标不显著”仅表示整图筛查不能确认明显划痕，不等于照片完全无损。正常结构参照不等于严格干净对照。某些正常区域已在先前训练/评测中出现，这批照片仅作回归诊断。</p>
<p>已重新检查60例图像尺寸与掩膜匹配，掩膜外修改像素为0；这只是实现约束，不代表掩膜内修改正确。没有重新测量完整检测+修复耗时和显存，不能据此宣称成本优势。也未隔离Telea与A各自贡献。</p>
<p><a href="visual_review.json">逐例判断与来源</a> · <a href="summary.json">归纳结果</a> · <a href="selection.json">选择记录</a> · <a href="verification.json">文件检查</a></p></details>
<nav><button data-mode="key">关键案例</button><button data-mode="main">当前方向</button><button data-mode="all">全部60例</button><button data-mode="excluded">暂排除类型</button><select id="tag"><option value="">全部问题类型</option>OPTIONS</select><span id="count"></span></nav>
CARDS
<script>let mode='key';const cards=[...document.querySelectorAll('article')];function update(){let n=0;const t=document.querySelector('#tag').value;for(const c of cards){const keep=(mode==='all'||mode==='key'&&c.dataset.priority==='1'||mode==='main'&&c.dataset.scope==='当前方向观察'||mode==='excluded'&&c.dataset.scope==='暂排除类型')&&(!t||c.dataset.tags.split(' ').includes(t));c.hidden=!keep;if(keep)n++}document.querySelector('#count').textContent=`显示 ${n} / 60 例`}document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;update()});document.querySelector('#tag').onchange=update;update();</script></main></html>'''
    page=page.replace('OPTIONS',options).replace('CARDS','\n'.join(cards))
    (OUT/'index.html').write_text(page,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
