"""Unblind only after scores and original-only predictions have been saved."""
from collections import Counter, defaultdict
from html import escape
from statistics import mean
from real_blind_contours_20261125 import OUT, OLD, read, sha, Image, ImageDraw

sites=read(OUT/'sites.json')
pred=read(OUT/'predictions.json')
locked=read(OUT/'scores_locked.json')
assert sha(OUT/'key.json')==locked['key_sha256']
assert sha(OUT/'predictions.json')==locked['prediction_sha256']==read(OUT/'prediction_lock.json')['predictions']
keys=read(OUT/'key.json')
eligible=[(r,p) for r,p in zip(sites,pred) if p['lines']]
assert set(keys)==set(locked['scores'])=={str(r['i']) for r,_ in eligible}
names={'inverse':'反演','mix':'固定各半','sdxl':'SDXL＋LoRA'}
states={'visible':'仍可辨认','partial':'部分可辨','interrupted':'明显中断'}
rows=[];counts=Counter();by_source=defaultdict(list);raw=defaultdict(list)
for j,(r,p) in enumerate(eligible):
    i=str(r['i'])
    entries,note=locked['scores'][i]
    scores=dict(zip(keys[i],entries))
    rank={k:(min(v),sum(v)) for k,v in scores.items()}
    best=[k for k,v in rank.items() if v==max(rank.values())]
    credit={k:int(k in best)/len(best) for k in names}
    chosen=p['predict']
    by_source[r['id']].append(dict(rule=credit[chosen],**credit))
    for k in names:raw[k].append(scores[k])
    counts['unique']+=len(best)==1;counts['strict']+=best==[chosen]
    counts['inclusive']+=chosen in best;counts['alltie']+=len(best)==3
    counts['excellent']+=any(min(v)==2 for v in scores.values())
    rows.append((r,p,scores,best,note))
metrics={k:[mean(a[k] for group in by_source.values() for a in group),
            mean(mean(a[k] for a in group) for group in by_source.values())] for k in ['rule',*names]}
print('counts',counts,'metrics',metrics)
print('states',Counter(p['state'] for _,p in eligible),'sources',len(by_source))
print('sites',[(r['i'],r['id'],p['predict'],best) for r,p,_,best,_ in rows])
print('criteria',{k:[mean(v[0] for v in arr),mean(v[1] for v in arr),sum(min(v)==2 for v in arr)] for k,arr in raw.items()})
docs=OUT.parents[2]/'docs'
md=['# 真实划痕下的可辨轮廓与修复方法盲评（2026-11-25）','',
    f'筛过 38 张已标真实照片，其中 26 张有红标。在这些照片上取了 {len(sites)} 个局部，原图阶段判定 {len(rows)} 处可评，来自 {len(by_source)} 张照片，其余弃判。评分对象是红标掩膜内的三种修复，检测漏检不计入本轮。','',
    '候选中心按已标区域及其周边边缘强度选取，每张至多两处，避免两个窗口紧邻。先审原图与已有红标，画出仍能跟踪的轮廓或中断处两侧锚点；仅保留描线距红标不超过 6 个原图像素的位置。青线表示可见结构（褶皱可用中轴表示），红标表示原有损伤，两种用途分开。标线以 144 像素局部为坐标，原图左上角坐标见 sites.json。','',
    '预判规则固定为可辨→反演，部分可辨→固定各半，中断→SDXL。三种方法都用整张照片的同一原尺寸红标，只在选区写回。反演估计局部背景与不透明度；SDXL 复用 CFG=1、长边 1024 的全素材 LoRA 输出；固定混合取两者 RGB 等权均值。输入、掩膜及复用输出通过哈希或像素一致性核验。','',
    '每处独立随机排列 A/B/C。预测锁定后才制作比较图，匿名评分落盘后才读取映射。去痕、保细节各评 0–2 分；先比较两项较低分，再比较总分。并列第一时每法均分一分。观察的是原图可见锚点的连续性，真实遮挡处缺少干净参考。单一助手评阅，知道自己的原图预判，且部分照片在此前实验中已见过。','',
    '| 策略 | 局部等权得分 | 照片等权得分 |','|---|---:|---:|']
for k,v in metrics.items():md.append(f"| {names.get(k,'按原图预判')} | {v[0]:.1%} | {v[1]:.1%} |")
md+=['','原图预判在两种计权下都低于始终各半的得分；本次未显示能可靠提前选法。7 处判为仍可辨、4 处部分可辨、仅 1 处明显中断，因此尤其无法检验“中断时用 SDXL”能否推广。R16 的帘褶符合原预测，R21 的肩章交点则由固定各半独胜。']
md+=['',f"唯一赢家 {counts['unique']} 处，预判独中 {counts['strict']} 处；含并列命中 {counts['inclusive']} 处，其中三法完全并列 {counts['alltie']} 处。两项均得 2 分的候选只出现在 {counts['excellent']} 个局部。并列或相对胜出都不代表修好。",'',
     '| 局部／照片 | 原图判断与预测 | 反演 | SDXL | 各半 | 排名第一（含并列） | 匿名观察 |','|---|---|---:|---:|---:|---|---|']
for r,p,s,b,n in rows:
    md.append('| '+' | '.join([f"{r['i']}／{r['id']}",states[p['state']]+' → '+names[p['predict']],*['/'.join(map(str,s[k])) for k in ['inverse','sdxl','mix']],'、'.join(names[k] for k in b),n])+' |')
md+=['','表内分数顺序为去痕／保细节。本次样本按能辨认结构筛选，未标区域未知。结果属于这些局部的探索性观察。','',
     '[原图标注、匿名复评入口和原始记录](../artifacts/evaluations/real_blind_contours_20261125/index.html)']
(docs/'real_blind_contours_20261125.md').write_text('\n'.join(md)+'\n',encoding='utf8')
body='<meta charset="utf-8"><title>实拍轮廓盲评</title><style>body{max-width:980px;margin:2em auto;font:17px/1.65 system-ui}img{max-width:100%}</style><h1>真实照片轮廓盲评</h1>'
body+='<p>原图先审。第一组每对为原图和已有划痕红标，第二组为原图和青色结构描线。匿名修复从左至右为原图、A、B、C，每处顺序独立。可自行记录去痕和保细节各 0–2 分，再打开末尾报告。</p>'
for title,pattern in [('50 个原图局部','original_*.png'),('原图轮廓标注','marked_*.png'),('三种修复匿名对照','blind_*.png'),('轮廓交点三倍放大','focus_*.png')]:
    body+=f'<details><summary>{title}</summary>'
    for f in sorted(OUT.glob(pattern)):
        if pattern.startswith('blind'):
            with Image.open(f) as board: pic=board.copy()
            pen=ImageDraw.Draw(pic)
            for offset,(r,_) in enumerate(eligible[(int(f.stem.split('_')[-1])-1)*5:][:5]):
                y=offset*162
                pen.rectangle((0,y,575,y+17),fill='white')
                for col,name in enumerate(['Original','A','B','C']):pen.text((col*144+2,y+1),f"{r['i']} {name}",fill='black')
            pic.save(OUT/('labeled_'+f.name));f=OUT/('labeled_'+f.name)
        body+=f'<p><img loading="lazy" src="{escape(f.name)}"></p>'
    body+='</details>'
body+='<p><a href="../../../docs/real_blind_contours_20261125.md">揭晓与逐处评分</a> · <a href="predictions.json">锁定的原图标注</a> · <a href="scores_locked.json">揭晓前评分</a> · <a href="key.json">方法对应表</a></p>'
(OUT/'index.html').write_text(body,encoding='utf8')
examples=Image.new('RGB',(5*144,2*168),'white')
pen=ImageDraw.Draw(examples)
for n,idx in enumerate([32,38]):
    j=next(i for i,(r,_) in enumerate(eligible) if r['i']==idx)
    blind=Image.open(OUT/f'blind_{j//5+1}.png')
    mark=Image.open(OUT/f'marked_{j//12+1}.png')
    x=j%3*288+144;y=j%12//3*162+18
    crops=[mark.crop((x,y,x+144,y+144))]
    for col in [0]+[keys[str(idx)].index(k)+1 for k in ['inverse','sdxl','mix']]:
        x=col*144;y=j%5*162+18
        crops.append(blind.crop((x,y,x+144,y+144)))
    for col,(title,crop) in enumerate(zip(['Contour','Original','Inverse','SDXL+LoRA','50/50'],crops)):
        examples.paste(crop,(col*144,n*168+21));pen.text((col*144+2,n*168+2),f'{idx} {title}',fill='black')
examples.save(OUT/'two_examples.png')
