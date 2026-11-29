"""Collate contour-pair outputs, retaining case and source as different units."""
from pathlib import Path
from html import escape
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw
from contour_pair_trial_20261118 import OUT, cases, im, read, sha, write


def interval(rows, differences):
    by_source = defaultdict(list)
    for row,diff in zip(rows,differences,strict=True):
        by_source[row['source']].append(diff)
    totals=np.array([sum(v) for v in by_source.values()])
    sizes=np.array([len(v) for v in by_source.values()])
    samples=np.random.default_rng(42).integers(0,len(sizes),(10000,len(sizes)))
    return np.quantile(totals[samples].sum(1)/sizes[samples].sum(1),[.025,.975]).tolist()


def summary(rows):
    result=dict(cases=len(rows),sources=len({r['source'] for r in rows}),
                pairs=sum(len(r['pairs']) for r in rows),with_pairs=sum(bool(r['pairs']) for r in rows),
                changed=sum(r['changed'] for r in rows),selected=sum(r['selected'] for r in rows))
    if 'metrics' not in rows[0]:
        return result
    for key in ('nearest_scores','support_scores'):
        values=np.array([s for r in rows for s in r[key]])
        if len(values):
            result[key]=dict(n=len(values),high=int((values>=.75).sum()),low=int((values<=.25).sum()),mean=float(values.mean()))
    for tag in ('visible','normal_mae'):
        valid=[r for r in rows if r['metrics']['base'][tag] is not None]
        if not valid:
            continue
        values={k:np.array([r['metrics'][k][tag] for r in valid]) for k in ('base','guided','nearest','flat')}
        diff=values['guided']-values['base']
        result[tag]=dict(means={k:float(v.mean()) for k,v in values.items()},n=len(valid),
                         delta_ci=interval(valid,diff),win_tie_loss=[int((diff<0).sum()),int((diff==0).sum()),int((diff>0).sum())])
    return result


def diffusion_board(row,c):
    mask=im(c['mask'],'L')>0
    base=im(c['base'])
    panels=[('Input',im(c['input'])),('SDXL',base)]
    for name in ('flat','guided'):
        path=OUT/'diffusion'/(c['id']+'_'+name+'.png')
        assert sha(path)==row['arms'][name]['sha256']
        pixels=im(path)
        assert np.array_equal(pixels[~mask],base[~mask])
        panels.append((name.capitalize(),pixels))
    if 'target' in c:
        panels.append(('Reference',im(c['target'])))
    # Select the crop with the strongest intervention to make any differences inspectable.
    import cv2
    density=np.abs(panels[3][1].astype(float)-base).mean(2)
    if density.max()==0:
        density=mask.astype(float)
    k=min(164,*mask.shape)
    cy,cx=np.unravel_index(cv2.boxFilter(density,-1,(k,k)).argmax(),mask.shape)
    x=int(np.clip(cx-k//2,0,mask.shape[1]-k));y=int(np.clip(cy-k//2,0,mask.shape[0]-k))
    canvas=Image.new('RGB',(k*len(panels),k+19),'white')
    draw=ImageDraw.Draw(canvas)
    for j,(label,pixels) in enumerate(panels):
        canvas.paste(Image.fromarray(pixels[y:y+k,x:x+k]),(j*k,0))
        draw.text((j*k+2,k+2),label,fill='black')
    canvas.save(OUT/'diffusion'/(c['id']+'_board.png'))


def main():
    groups={k:read(OUT/(k+'.json')) for k in ('original','expanded','stress','real')}
    stats={}
    for g,rows in groups.items():
        stats[g]={'all':summary(rows)}
        if g=='real':
            for arm in ('red_only','new_auto'):
                stats[g][arm]=summary([r for r in rows if r['id'].endswith(arm)])
        else:
            for tone in sorted({r['tone'] for r in rows}):
                stats[g][tone]=summary([r for r in rows if r['tone']==tone])
            rep=read(OUT/(g+'_replay.json'))
            stats[g]['replay']={}
            for k in ('inverse','corrected'):
                values=np.array([r['metrics'][k] for r in rep])
                diff=values[:,1]-values[:,0]
                stats[g]['replay'][k]=dict(means=values.mean(0).tolist(),delta_ci=interval(rep,diff))
    diffusion=read(OUT/'diffusion/results.json')
    assert len(diffusion)==8
    known={r['id']:r for g in ('stress','real') for r in cases(g)}
    for row in diffusion:
        diffusion_board(row,known[row['id']])
    write(OUT/'summary.json',stats)
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>跨划痕轮廓配对试验</title>',
          '<style>body{font:16px system-ui;max-width:1050px;margin:2rem auto;padding:0 1rem;background:#f8f7f4;color:#24231f}summary{cursor:pointer;padding:.45rem 0}details{margin:.4rem}img{max-width:100%}a{color:#165776}small{color:#514e47}</style>',
          '<h1>跨划痕轮廓配对试验</h1><p>展开编号查看原尺寸局部对照。红线标出算法连接的两端。Guided 是加入轮廓后的结果，Reference 是合成前的参考照片。真实照片可打开整图。</p>']
    labels={'stress':'6 个新形状与颜色组合','real':'38 张真实照片 × 两种掩膜','original':'250 例素材合成','expanded':'96 例扩展细痕与 24 例无新增破损'}
    for g in ('stress','real','original','expanded'):
        html.append('<details><summary><b>'+labels[g]+'</b></summary>')
        for r in groups[g]:
            name=escape(r['id'])
            extra=f' · <a href="{g}/{name}.png">打开纠正后整图</a>' if g=='real' else ''
            html.append(f'<details><summary>{name} · {len(r["pairs"])} 处配对</summary><img loading="lazy" src="{g}/{name}_board.png">{extra}</details>')
        html.append('</details>')
    html.append('<h2>轮廓提示送入 SDXL</h2><p>Flat 为相同位置的平坦颜色提示，Guided 保留轮廓两侧的明暗差。局部取改动最集中的位置。</p>')
    for r in diffusion:
        name=escape(r['id'])
        html.append(f'<details><summary>{name}</summary><img loading="lazy" src="diffusion/{name}_board.png"> · <a href="diffusion/{name}_guided.png">生成结果整图</a></details>')
    html.append('</html>')
    page='\n'.join(html)
    import re
    assert all((OUT/link).is_file() for link in re.findall('(?:src|href)="([^"]+)"',page))
    (OUT/'index.html').write_text(page,encoding='utf8')


if __name__=='__main__':
    main()
