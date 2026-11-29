"""Paired evaluation of seam handling with identical masks and historical seam locations."""
from html import escape
import re
import numpy as np
from selector_transition_20261118 import OUT, GROUPS, BASE, read, write
from report_contour_trial_20261118 import interval
from observation_trial_20261118 import ROOT

ARMS=('Inverse','SDXL','Observation','Hard','Smooth','Structure')
LABELS={'original':'原素材 250，给定掩膜','original_auto':'原素材 250，自动掩膜','expanded':'细痕 96，自动掩膜',
        'identity':'24 例无新增破损','stress':'6 例新形状与颜色'}


def summary(rows):
    totals=dict(n=len(rows),sources=len({r['source'] for r in rows}),changed=sum(r['altered'] for r in rows),
                selected=sum(r['selected'] for r in rows))
    if 'metrics' not in rows[0]:
        return totals
    for metric in ('visible','normal'):
        valid=[r for r in rows if r['metrics']['Hard'][metric] is not None]
        if not valid:
            continue
        scores={k:np.array([r['metrics'][k][metric] for r in valid]) for k in ARMS}
        stats=dict(means={k:float(v.mean()) for k,v in scores.items()})
        for key in ('Observation','Hard','Smooth','Inverse'):
            delta=scores['Structure']-scores[key]
            stats[key]=dict(delta=float(delta.mean()),ci=interval(valid,delta),
                            win_tie_loss=[int((delta<0).sum()),int((delta==0).sum()),int((delta>0).sum())])
        totals[metric]=stats
    n=sum(r['seam_pairs'] for r in rows)
    totals['seam_n']=n
    if n:
        totals['seams']={k:sum(r['seam_sums'][k] for r in rows)/n for k in ARMS}
    return totals


def main():
    groups={g:read(OUT/(g+'.json')) for g in GROUPS}
    assert [len(groups[g]) for g in GROUPS]==[76,250,250,120,6]
    cal=set(read(BASE/'detector_fusion_20261116/calibration.json')['sources'])
    stats={}
    for g,rows in groups.items():
        stats[g]={'all':summary([r for r in rows if r['tone']!='identity'])}
        for tone in sorted({r['tone'] for r in rows}):
            stats[g][tone]=summary([r for r in rows if r['tone']==tone])
        if g.startswith('original'):
            stats[g]['assessment19']=summary([r for r in rows if r['source'] not in cal])
    write(OUT/'summary.json',stats)
    page=['<!doctype html><html lang="zh-CN"><meta charset=utf-8><title>局部选择器接缝对照</title>',
          '<style>body{max-width:1220px;margin:32px auto;padding:0 12px;font:16px system-ui;color:#253330}table{border-collapse:collapse}td,th{padding:6px 12px;border-bottom:1px solid #ddd}img{max-width:100%}details{margin:8px}summary{cursor:pointer}a{color:#236248}</style>',
          '<h1>局部选择器的接缝试验</h1><p>只改变反演与 SDXL 的混合权重。普通平滑沿掩膜内相邻像素传播权重；结构引导平滑在 SDXL 图像颜色变化大时减少传播。两组步数相同。以下为可见破损区 RGB 均方误差，案例等权，越低越好。</p>',
          '<table><tr><th>分组</th><th>单独反演</th><th>SDXL</th><th>SDXL＋观测纠正</th><th>原硬切</th><th>普通平滑</th><th>结构平滑</th></tr>']
    for g in ('original','original_auto','expanded','stress'):
        means=stats[g]['all']['visible']['means']
        page.append('<tr><td>'+LABELS[g]+'</td>'+''.join(f'<td>{means[k]:.2f}</td>' for k in ARMS)+'</tr>')
    page+=['</table><h2>原切换边界的误差</h2><p>固定原硬切换处相邻的可信像素对，比较横跨边界的 RGB 差分与配对参考图的绝对误差，按像素对汇总。</p>',
           '<table><tr><th>分组</th><th>像素对数</th><th>SDXL＋观测纠正</th><th>原硬切</th><th>普通平滑</th><th>结构平滑</th></tr>']
    for g in ('original','original_auto','expanded','stress'):
        s=stats[g]['all']
        page.append(f'<tr><td>{LABELS[g]}</td><td>{s["seam_n"]}</td>'+''.join(f'<td>{s["seams"][k]:.2f}</td>' for k in ARMS[2:])+'</tr>')
    band=read(OUT/'automatic_seam_band.json')
    primary=stats['original_auto']['all']
    desc=['# 局部选择器的平滑过渡试验','',
          '冻结上一轮局部选择器、已保存的 32×32 路由、掩膜、单独反演和 SDXL＋LoRA（CFG=1、长边 1024）的结果。两种新方法均只混合两个修复候选的像素。训练更新和新扩散推理均为零。','',
          '以原尺寸掩膜内的八邻域像素构图，对角边权重为 1/√2，保留自权重，传播原二值选择 48 步。普通平滑只依据掩膜连通性。结构引导还依据经 3×3 高斯轻微平滑的 SDXL 图像，将边权重乘以 1/(1+(RGB 差异均方根/18)²)。两组使用共同的空间邻域归一化因子。传播后权重取 8 位，输出在反演与 SDXL 之间线性插值，掩膜外逐像素等于受损输入。使用相同权重的连通区域保持原选择。参数在整批评分前确定。','',
          '## 破损区域与正常区域','',
          '可见破损区用逐例等权 RGB MSE，可信正常区用 RGB MAE。下表括号内是结构引导相对硬切的误差差值，按来源聚类重采样 10000 次的 95% 区间。','',
          '| 分组 | 反演 | SDXL | SDXL＋观测纠正 | 原硬切 | 普通平滑 | 结构引导 | 差值区间 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in ('original','original_auto','expanded','stress'):
        s=stats[g]['all']['visible'];l,h=s['Hard']['ci']
        desc.append('| '+LABELS[g]+' | '+' | '.join(f'{s["means"][k]:.2f}' for k in ARMS)+f' | [{l:.2f}, {h:.2f}] |')
    desc+=['','| 分组 | 硬切→普通→结构的正常区 MAE | 原接缝像素对 | 观测纠正／硬切／普通／结构的接缝误差 |',
           '|---|---:|---:|---:|']
    for g in ('original','original_auto','expanded','stress','identity'):
        s=stats['expanded']['identity'] if g=='identity' else stats[g]['all']
        n=s['normal']['means'];seams=s.get('seams',{})
        desc.append('| '+LABELS[g]+' | '+' → '.join(f'{n[k]:.7f}' for k in ('Hard','Smooth','Structure'))+
                    f' | {s["seam_n"]} | '+('／'.join(f'{seams[k]:.2f}' for k in ARMS[2:]) if seams else '无切换边界')+' |')
    desc+=['','原接缝在评分前按历史硬切结果固定，统计跨边界的一对相邻可信像素在修复图与参考图上的 RGB 差分绝对误差。补充评价将原自动 250 例的切换边界向两侧各扩 4 像素，在带内所有相邻可信掩膜像素上计分。'
           +f'共 {band["n"]} 对，观测纠正／硬切／普通／结构分别为 '+ '／'.join(f'{band["means"][k]:.2f}' for k in ARMS[2:])+'。','',
           '## 分层与适用范围','']
    for g in ('original_auto','expanded'):
        for tone in ('light','dark'):
            v=stats[g][tone]['visible']['means']
            desc.append(LABELS[g]+('亮色' if tone=='light' else '暗色')+'在观测纠正／硬切／普通／结构下的破损误差分别为 '+'／'.join(f'{v[k]:.2f}' for k in ARMS[2:])+'。')
    held=stats['original_auto']['assessment19']['visible']['means']
    desc+=['',f'自动组排除用于历史检测阈值校准的 10 个来源后，另 19 个来源的观测纠正／硬切／普通／结构为 '+ '／'.join(f'{held[k]:.2f}' for k in ARMS[2:])+'。原 250 例共 29 个背景，扩展组 24 个背景，新组合 6 例仅 3 个背景。素材与案例均为历史开发数据。','',
           '原自动 250 例中，结构引导相对硬切的逐例改善／持平／退化为 '+'／'.join(map(str,primary['visible']['Hard']['win_tie_loss']))+
           '；相对普通平滑为 '+'／'.join(map(str,primary['visible']['Smooth']['win_tie_loss']))+'。','',
           '实拍 38 张各跑红标与自动掩膜两个版本，共 76 组。D038 红标白带上的方块交界变缓，反演候选带入的红紫斑和黑线仍明显，这处局部以观测纠正更自然。D071 眉部、D021 长缝与 R12 碎痕仍有残线。实拍没有干净配对参考。','',
           '原自动素材上的主要收益来自在掩膜内连续过渡。加入颜色引导未比同等步数的普通平滑带来额外平均收益。普通平滑适合作为后续研究对照，真实宽破损仍需单独处理候选残留。','',
           '图册为 `artifacts/evaluations/selector_transition_20261118/index.html`。合成与实拍共 702 组，保存两种混合权重、逐例结果与并排图；每个实拍版本另存两张原尺寸输出。']
    (ROOT/'docs/selector_transition_20261118.md').write_text('\n'.join(desc)+'\n',encoding='utf8')
    page+=['</table><p><a href="summary.json">逐组统计、亮暗分层、正常区与来源聚类区间</a></p>',
           '<h2>逐图对照</h2><p>从左到右为输入、观测纠正、硬切、普通平滑、结构引导平滑；配对样本最后另附参考照片。展示原硬切界面改动集中的同一局部。</p>']
    for g in GROUPS:
        label=('38 张实拍 × 自动和红标' if g=='real' else LABELS[g]+('，另含 24 个正常对照' if g=='expanded' else ''))
        page.append(f'<details><summary><b>{label}</b></summary>')
        for r in groups[g]:
            name=escape(r['id'])
            links=f'<p><a href="{g}/{name}_structure.png">结构引导整图</a> · <a href="{g}/{name}_smooth.png">普通平滑整图</a></p>' if g=='real' else ''
            page.append(f'<details><summary>{name}</summary><img loading="lazy" src="{g}/{name}_board.png">{links}</details>')
        page.append('</details>')
    html='\n'.join(page+['</html>'])
    assert all((OUT/path).is_file() for path in re.findall('(?:src|href)="([^"]+)"',html))
    (OUT/'index.html').write_text(html,encoding='utf8')


if __name__=='__main__':
    main()
