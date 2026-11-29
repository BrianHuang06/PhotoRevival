"""Record user-directed scope and present existing mild-enhancement working cases."""
from pathlib import Path
import json
from PIL import Image, ImageOps, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'artifacts/evaluations'
SOURCE = BASE/'global_enhancement24_20261102'
OUT = BASE/'focused_mild_restoration_20261102'
OUT.mkdir(exist_ok=True)
ids = ['E060','E063','N009','N073','E108','E109','E003','N084']
policy = {
    'date':'2026-11-02',
    'user_direction':'温和增强效果获认可；密集划痕、严重磨损、边框损伤叠加的类似照片退出当前改进范围，集中容易取得改善的方向。',
    'deferred_types':['密集交叉划痕叠加磨损','大片剥落和内容缺失','严重底片或相纸损伤'],
    'deferred_examples':['N052','N025','P015','P048','E034','P154','P235','N089','E047'],
    'priorities':['温和全图增强：适应亮度和反差，保留高光与暗部','轻微斑点和孤立细划痕清理','减少建筑边缘、衣纹、手脸的误修'],
    'working_examples':ids,
    'limitations':'8例只是第一批工作样例，非成功榜，不代表覆盖所有题材；基线修复仍可能误选正常结构。暂缓困难样例后的结果不得解释为全数据集成功率。',
    'data_deleted':False,
    'manual_masks':False,
    'new_training':False,
    'default_pipeline_changed':False,
    'next_comparison':'固定原图和A修复输出，比较当前温和增强与自适应强度版本；分别看人物/衣物、建筑线条、天空和暗部；保持正常照片不过度增强。'
}
(ROOT/'docs/restoration_current_focus.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding='utf-8')
records = {r['id']:r for r in json.loads((SOURCE/'records.json').read_text(encoding='utf-8'))}
font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
cards = []
for rid in ids:
    ims = [Image.open(SOURCE/rid/f'{name}.png').convert('RGB') for name in ['original','repair','mild']]
    assert len({im.size for im in ims})==1
    w,h = 520,min(740,round(ims[0].height*520/ims[0].width))
    board = Image.new('RGB',(3*w+40,h+60),'#f7f5ef')
    d = ImageDraw.Draw(board)
    for j,(im,label) in enumerate(zip(ims,['原图','现有 A 修复','A + 温和增强'])):
        im = ImageOps.contain(im,(w,h),Image.Resampling.LANCZOS)
        x = 10+j*(w+10)
        board.paste(im,(x+(w-im.width)//2,50+(h-im.height)//2))
        d.text((x,10),label,font=font,fill='#253a30')
    board.save(OUT/f'{rid}.jpg',quality=95)
    cards.append(f'<article><h2>{rid} · {records[rid]["title"]}</h2><a href="{rid}.jpg"><img src="{rid}.jpg" loading="lazy"></a></article>')
page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>当前重点：温和增强与轻度破损</title><style>body{max-width:1700px;margin:24px auto;padding:16px;background:#f7f5ef;color:#253a30;font:18px/1.7 sans-serif}img{width:100%}article{margin:30px 0;background:white;padding:18px}</style><h1>当前重点：温和增强与轻度破损</h1><p>首批8个工作样例，完整照片对比：左原图，中现有A修复，右修复后温和增强。来自已有实验，没有新训练或人工补标；这不是成功榜，已有误修仍需处理。</p><p>当前暂缓密集划痕、大片磨损与剥落的复杂病例。原数据和历史实验保留。后续优先改进增强强度、高光暗部保护、小斑点细划痕清理与正常结构保护。</p>'+''.join(cards)+'</html>'
(OUT/'index.html').write_text(page,encoding='utf-8')
(OUT/'scope.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding='utf-8')
assert all((OUT/f'{rid}.jpg').is_file() for rid in ids)
print(OUT)
