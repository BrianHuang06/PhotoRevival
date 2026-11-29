"""Matched reanalysis of the discrete selector and the observation-corrected SDXL expert."""
from pathlib import Path
from html import escape
import numpy as np
import cv2
from PIL import Image, ImageDraw
from observation_trial_20261118 import BASE, OUT as PRIOR, cases, im, read, write
from report_contour_trial_20261118 import interval

RUN = BASE / 'local_selector_20261118'
OUT = RUN / 'observation_comparison'


def summarize(rows):
    result = {}
    for metric in ('visible', 'normal'):
        valid = [r for r in rows if r['metrics']['opacity'][metric] is not None]
        if not valid:
            continue
        values = np.array([[r['metrics'][arm][metric] for arm in ('opacity','selector','inverse')] for r in valid])
        diff = values[:,1] - values[:,0]
        result[metric] = dict(n=len(valid), means=values.mean(0).tolist(), sources=len({r['source'] for r in valid}),
                              ci=interval(valid,diff), win_tie_loss=[int((diff<0).sum()),int((diff==0).sum()),int((diff>0).sum())])
    count = sum(r['seam_pairs'] for r in rows)
    if count:
        result['seams'] = dict(n=count, means=[sum(r['seam_sums'][arm] for r in rows)/count for arm in ('opacity','selector')])
    return result


def main():
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    summary = {}
    cal = set(read(BASE/'detector_fusion_20261116/calibration.json')['sources'])
    for group in ('original','original_auto','expanded','stress'):
        rows = read(RUN/(group+'.json'))
        damaged = [r for r in rows if r['tone']!='identity']
        summary[group] = {'all':summarize(damaged)}
        for tone in sorted({r['tone'] for r in rows}):
            summary[group][tone] = summarize([r for r in rows if r['tone']==tone])
        if group.startswith('original'):
            summary[group]['assessment19'] = summarize([r for r in rows if r['source'] not in cal])
    write(OUT/'paired.json', summary)
    page = ['<!doctype html><html lang="zh-CN"><meta charset=utf-8><title>局部选择与 SDXL＋观测纠正</title>',
            '<style>body{max-width:960px;margin:36px auto;padding:0 12px;font:17px system-ui;color:#24342f}details{margin:12px 0}summary{cursor:pointer}img{max-width:100%}td,th{padding:6px 9px;text-align:right}a{color:#12634c}</style>',
            '<h1>局部选择器与 SDXL＋观测纠正</h1><p>相同 SDXL、掩膜和输入。按案例等权比较可见破损区 RGB 均方误差，越低越好。胜／平／负表示选择器相对观测纠正的逐例结果。差值区间按照片来源聚类重采样。</p>',
            '<table><tr><th>分组</th><th>观测纠正</th><th>选择器</th><th>单独反演</th><th>胜／平／负</th><th>差值 95% 区间</th></tr>']
    for k,label in [('original','原 250 给定掩膜'),('original_auto','原 250 自动掩膜'),('expanded','细痕 96 自动掩膜'),('stress','新组合 6')]:
        s=summary[k]['all']['visible']; a,b,c=s['means'];lo,hi=s['ci']
        page.append(f'<tr><td>{label}</td><td>{a:.2f}</td><td>{b:.2f}</td><td>{c:.2f}</td><td>{"/".join(map(str,s["win_tie_loss"]))}</td><td>[{lo:.2f}, {hi:.2f}]</td></tr>')
    page+=['</table><p><a href="paired.json">分层统计、正常区及切换边界误差</a></p>',
           '<h2>真实照片 38 张，每张两种掩膜</h2><p>三列依次为原图、SDXL＋观测纠正、局部选择器。裁剪取两种输出差异最集中的同一原尺寸窗口，用来检查方法差异。点击链接可看整图。实拍缺少配对干净参考。</p>']
    for c in cases('real'):
        cid=c['id']
        paths=[Path(c['input']),PRIOR/'real'/(cid+'_corrected.png'),RUN/'real'/(cid+'.png')]
        src,obs,sel=[im(p) for p in paths]
        mask=im(c['mask'],'L')>0
        assert np.array_equal(obs[~mask],src[~mask]) and np.array_equal(sel[~mask],src[~mask])
        h,w=mask.shape
        k=min(h,w,224)
        density=np.abs(obs.astype('int16')-sel).mean(2).astype('float32')
        yy,xx=np.unravel_index(cv2.boxFilter(density,-1,(k,k)).argmax(),mask.shape)
        x=int(np.clip(xx-k//2,0,w-k));y=int(np.clip(yy-k//2,0,h-k))
        panel=Image.new('RGB',(3*k,k+20),'white');draw=ImageDraw.Draw(panel)
        for j,(pix,title) in enumerate(zip((src,obs,sel),('Input','SDXL + observation correction','Local selector'))):
            panel.paste(Image.fromarray(pix[y:y+k,x:x+k]),(j*k,0))
            draw.text((j*k+3,k+2),title,fill='black')
        panel.save(OUT/(cid+'.png'))
        name=escape(cid)
        page.append(f'<details><summary>{name}</summary><img loading="lazy" src="{name}.png"><p><a href="../../{PRIOR.name}/real/{name}_corrected.png">观测纠正整图</a> · <a href="../real/{name}.png">选择器整图</a></p></details>')
    html='\n'.join(page+['</html>'])
    import re
    assert all((OUT/url).is_file() for url in re.findall('(?:src|href)="([^"]+)"',html))
    (OUT/'index.html').write_text(html,encoding='utf8')


if __name__=='__main__':
    main()
