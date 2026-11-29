"""Native-pixel boards across all three supports, aligned to the previous blind-review sites."""
import re
from html import escape
from audit_real12_masks_20261125 import OUT, BLIND, read, im, sha, Image, ImageDraw, np


def render():
    wide={r['i']:r for r in read(OUT/'audit.json')}
    tight={r['i']:r for r in read(OUT/'tight/audit.json')}
    predictions={r['i']:r for r in read(BLIND/'predictions.json')}
    inspect=[]
    for i,r in wide.items():
        o=OUT/str(i);t=OUT/'tight'/str(i)
        if not (t/'execution.json').exists():continue
        assert sha(t/'test_mask.png')==tight[i]['test_mask_sha256']
        wt=im(o/'test_mask.png','L');tt=im(t/'test_mask.png','L')
        assert not np.any((tt>0)&(wt==0))
        tabs=[im(o/'comparison.png'),im(t/'comparison.png')]
        # Full windows plus a 2x native-pixel view centered at the historical contour.
        pics=[tabs[0][:,:144],tabs[1][:,288:432],tabs[0][:,288:432],
              *[im(d/(a+'.png')) for d,a in [(o,'old_inverse'),(o,'old_sdxl'),(t,'new_inverse'),(t,'new_sdxl'),(o,'new_inverse'),(o,'new_sdxl')]]]
        assert np.array_equal(im(t/'old_sdxl.png'),pics[4]) and np.array_equal(im(t/'old_inverse.png'),pics[3])
        center=np.median(sum(predictions[i]['lines'],[]),axis=0)
        x,y=np.clip(center.astype(int)-36,0,72)
        board=Image.new('RGB',(9*144,2*144+23),'white');pen=ImageDraw.Draw(board)
        for j,(a,n) in enumerate(zip(pics,['Input','Tight mask','Wide mask','Old inverse','Old SDXL','Tight inverse','Tight SDXL','Wide inverse','Wide SDXL'])):
            pen.text((144*j+2,2),n,fill='black')
            board.paste(Image.fromarray(a),(144*j,21))
            board.paste(Image.fromarray(a[y:y+72,x:x+72]).resize((144,144),Image.Resampling.NEAREST),(j*144,166))
        board.save(o/'audit.png')
        inspect.append((i,r['id'],board))
    for start in range(0,len(inspect),4):
        chunk=inspect[start:start+4]
        sheet=Image.new('RGB',(6*144,162*len(chunk)),'white');pen=ImageDraw.Draw(sheet)
        for j,(i,name,board) in enumerate(chunk):
            for k,col in enumerate([0,1,3,4,5,6]):
                sheet.paste(board.crop((col*144,166,(col+1)*144,310)),(k*144,j*162+17))
                pen.text((k*144+2,j*162),f"{i} "+['Input','Tight mask','Old inv','Old SD','Tight inv','Tight SD'][k],fill='black')
        sheet.save(OUT/f'tight_review_{start}.png')
    return wide,tight


def publish(wide,tight,notes):
    assert set(wide)==set(tight)==set(map(int,notes))
    md=['# 真实划痕 12 处的红标与修复归因（2026-11-25）','',
        '沿用上一轮 11 张照片、12 个原尺寸 144×144 局部和锁定的盲评分。只替换诊断用选区，未改动原始训练标注和选择器。原掩膜外像素逐像素与输入相同。既核查明显痕迹有没有落在红标外，也比较补标后反演、SDXL 在交点能否兼顾去痕与细节。','',
        '原图复描的是本次排查的划痕中心线；上轮青线标的是希望保住的正常结构。对能复描的局部，手工指定走向与明暗，再在法向 ±2 像素内按局部对比度微调线芯。命中率只统计这段中心线的像素，未测得真实完整破损面积。','',
        '对十个可疑失败局部做两种干预。窄补沿线芯补漏，并加入相邻、同明暗且有局部对比的像素；宽补沿同一轨迹加入含两侧边缘的带状区域。两者均保留所有原红标，且只修改当前局部。宽补可能带入正常纹理。以相同原图重新运行全图反演和固定 SDXL＋LoRA（长边 1024、CFG=1、强度 0.95、28 步、种子 42），再按原尺寸回写；两批均用 8 号的旧掩膜逐像素复现历史 SDXL。两法的旧局部也与上轮匿名图片逐像素对齐。共 20 次新掩膜扩散与 2 次旧掩膜复现，10、32 号沿用原结果。','',
        '| 编号／照片 | 原红标命中复描线芯 | 窄补／宽补新增像素 | 归因 | 切换掩膜后的证据 |','|---|---:|---:|---|---|']
    html=['<!doctype html><meta charset="utf-8"><title>12 处真实划痕排查</title><style>body{max-width:1350px;margin:2em auto;font:16px/1.6 system-ui}img{width:100%;height:auto}article{margin-bottom:3em}</style><h1>12 处真实划痕排查</h1><p>每组第一行是原尺寸局部，第二行将上轮判读的结构交点放大两倍。九列从左到右为原图、窄补掩膜、宽补掩膜、原红标反演／SDXL、窄补反演／SDXL、宽补反演／SDXL。红色为原红标，青色为新增选区。点击图片可看原尺寸。</p>']
    for i,r in wide.items():
        category,detail=notes[str(i)]
        hit=f"{r['center_in_old']}/{r['center']}" if r['center'] else '不可判'
        md.append(f"| [{i}／{r['id']}](../artifacts/evaluations/real12_mask_audit_20261125/{i}/audit.png) | {hit} | {tight[i]['added']}／{r['added']} | {category} | {detail} |")
        html.append(f"<article><h2>{i} · {r['id']} · {escape(category)}</h2><p>{escape(detail)}　原红标命中线芯 {hit}。</p><a href='{i}/audit.png'><img loading='lazy' src='{i}/audit.png'></a></article>")
    md+=['','作为辅助检查，在宽补和原红标以外寻找与线芯相距 8–12 像素、两侧颜色接近的成对原始像素。对原始局部色差至少 12 的探针，记录修复后相对两侧均色的最大通道绝对差，再取中位数。没有足够锚点就跳过。低色差可能来自涂平纹理；这是痕迹对比度代理量，不能度量细节还原准确率。文件列有旧红标内外分项。','',
        '此次是同一评阅者已知掩膜和方法的配对诊断。图中的窄补、宽补均为局部假设，不能当作独立人工真值；照片未损前的纹理未知。未重评选择器或重新计算上一轮盲评成功率。','',
        '[12 处整套放大对照](../artifacts/evaluations/real12_mask_audit_20261125/index.html) · [旧红标内外探针对比](../artifacts/evaluations/real12_mask_audit_20261125/contrast.json) · [上轮盲评](real_blind_contours_20261125.md)']
    (OUT.parents[2]/'docs/real12_mask_audit_20261125.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    (OUT/'index.html').write_text(''.join(html),encoding='utf8')


if __name__=='__main__':
    wide,tight=render()
    if (OUT/'findings.json').exists():publish(wide,tight,read(OUT/'findings.json'))
