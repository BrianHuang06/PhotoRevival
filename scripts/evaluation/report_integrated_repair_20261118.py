"""Report paired source-level uncertainty, detector attribution, and native real images."""
import re
import zipfile
from html import escape
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from integrated_repair_20261118 import OUT,REAL,RED,BASE,ROOT,ARMS,GROUPS,read,write,sha
from report_contour_trial_20261118 import interval

NAMES={'material_fusion':'素材 250 · 原融合自动','material_candidate':'素材 250 · 红标微调自动','material_given':'素材 250 · 给定可见掩膜',
       'thin_fusion':'扩展细痕 96 · 原融合自动','thin_candidate':'扩展细痕 96 · 红标微调自动','stress_given':'新组合 6 · 给定掩膜',
       'line_fusion':'历史细线 6 · 原融合自动','line_candidate':'历史细线 6 · 红标微调自动',
       'real_fusion':'原融合自动','real_candidate':'红标微调自动','real_given':'给定红标'}
PAIRED=[k for k in NAMES if not k.startswith('real')]
REAL_GROUPS=('real_fusion','real_candidate','real_given')
ARMTEXT=('输入','单独 SDXL','单独反演','观测纠正','硬切选择','平滑选择','组合','组合＋轮廓')


def summarize(rr):
    result=dict(n=len(rr),sources=len({r['source'] for r in rr}))
    if 'metrics' not in rr[0]:
        labeled=sum(r['labeled'] for r in rr)
        return dict(result,labeled=labeled,labeled_coverage=sum(r['labeled_hit'] for r in rr)/labeled if labeled else None)
    for what in ('visible','thin','normal'):
        valid=[r for r in rr if r['metrics']['Input'].get(what) is not None]
        if not valid:
            continue
        values={k:np.array([r['metrics'][k][what] for r in valid]) for k in ARMS}
        stats=dict(n=len(valid),means={k:float(v.mean()) for k,v in values.items()})
        for k in ('Inverse','Observation','Smooth','CombinedContour'):
            d=values['Combined']-values[k]
            stats[k]=dict(delta=float(d.mean()),ci=interval(valid,d),wins_ties_losses=[int((d<0).sum()),int((d==0).sum()),int((d>0).sum())])
        result[what]=stats
    result['pixels']={k:sum(r[k] for r in rr) for k in ('visible','hit','miss','residual_inside','below_inside','normal','fp','normal_harm','seam_n')}
    totals=result['pixels']
    assert totals['visible']==totals['miss']+totals['residual_inside']+totals['below_inside']
    if totals['seam_n']:
        result['seam_mae']={k:sum(r['seams'][k] for r in rr)/totals['seam_n'] for k in ARMS}
    return result


def whole_board():
    paths=[REAL/'outputs/D038/original.png']+[OUT/g/'D038_combined.png' for g in REAL_GROUPS]
    labels=['受损原图','原融合检测＋组合','红标微调检测＋组合','给定红标＋组合']
    board=Image.new('RGB',(1608,1300),'white');draw=ImageDraw.Draw(board)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',24)
    for i,(p,label) in enumerate(zip(paths,labels)):
        x=(i%2)*808;y=(i//2)*650
        pic=Image.open(p).convert('RGB');pic.thumbnail((800,604),Image.Resampling.LANCZOS)
        draw.text((x+6,y+2),label,font=font,fill='#202020');board.paste(pic,(x,y+40))
    board.save(OUT/'D038_full.jpg',quality=94)


def main():
    groups={g:read(OUT/(g+'.json')) for g in NAMES}
    assert all(len(v)==GROUPS.get(g,6) for g,v in groups.items())
    cal=set(read(RED/'protocol_v2.json')['calibration_sources'])
    summary={}
    for g,rows in groups.items():
        valid=[r for r in rows if r['tone']!='identity']
        s={'all':summarize(valid)}
        for t in sorted({r['tone'] for r in rows}):
            s[t]=summarize([r for r in rows if r['tone']==t])
        if g.startswith('material'):
            sub=[r for r in rows if r['source'] not in cal]
            assert len({r['source'] for r in sub})==19
            s['assessment19']=summarize(sub)
        if g.startswith('real'):
            for role in {r['role'] for r in rows}:
                s[role]=summarize([r for r in rows if r['role']==role])
        summary[g]=s
    write(OUT/'summary.json',summary)
    whole_board()
    with zipfile.ZipFile(OUT/'real38_fusion_combined.zip','w',compression=zipfile.ZIP_STORED) as z:
        for r in groups['real_fusion']:
            name=r['id']+'_combined.png';z.write(OUT/'real_fusion'/name,arcname=name)
    with zipfile.ZipFile(OUT/'real38_fusion_combined.zip') as z:
        assert len(z.namelist())==38 and z.testzip() is None

    doc=['# 全流程组合推理评测','',
         '固定 SDXL Inpainting＋LoRA、CFG=1、长边 1024、强度 0.95、种子 42、非空掩膜 28 个实际去噪步。原融合检测器是主评测，红标微调检测器逐例对照，给定掩膜用于定位检测损失。局部选择器沿用原权重、原始 SDXL 候选特征和 32 像素分块。原有 48 步掩膜内普通平滑给出逐像素 SDXL 权重 w。','',
         '本次预先指定的组合为 (1−w) × 单独反演 + w ×（SDXL＋观测纠正）。观测纠正基于估计的透射率和背景支持修正 SDXL，不需要参考图。对照中的平滑选择为 (1−w) × 单独反演 + w × 原 SDXL。“组合＋轮廓”在相同组合图上，仅对配得上的跨缺口边缘进行局部纠正。轻去雾只单独导出真实图，强度 0.35，统计使用本次输入掩膜排除选区，自动版本不读取红标来决定色调。','',
         '## 可见破损区 MSE','',
         '逐例计算三个 RGB 通道平方误差后对案例等权取均值。扩展组另有 24 张无新增破损的正常对照。历史细线为 4 个背景，压力测试为 3 个背景。各行按相同照片、掩膜和 SDXL 基线配对；不同分组和检测器版本不能当作独立样本相加。','',
         '| 分组 | '+' | '.join(ARMTEXT)+' |','|---'+'|---:'*len(ARMS)+'|']
    for g in PAIRED:
        v=summary[g]['all']['visible']['means'];doc.append('| '+NAMES[g]+' | '+' | '.join(f'{v[k]:.2f}' for k in ARMS)+' |')
    doc+=['','## 相对现有平滑选择器','',
          '差值为组合减平滑选择，负值表示误差下降。区间按照片来源聚类重采样 10000 次。接缝误差在固定的原硬切边界统计可信相邻像素对的 RGB 差分误差。','',
          '| 分组 | 差值 [95% 区间] | 组合更好／平／更差 | 正常区 MAE，平滑→组合 | 接缝 MAE，平滑→组合 |',
          '|---|---:|---:|---:|---:|']
    for g in PAIRED:
        s=summary[g]['all'];v=s['visible']['Smooth'];lo,hi=v['ci'];n=s['normal']['means'];se=s.get('seam_mae')
        seam=f'{se["Smooth"]:.2f} → {se["Combined"]:.2f}' if se else '无切换对'
        doc.append(f'| {NAMES[g]} | {v["delta"]:+.2f} [{lo:+.2f}, {hi:+.2f}] | '+ '／'.join(map(str,v['wins_ties_losses']))+
                   f' | {n["Smooth"]:.6f} → {n["Combined"]:.6f} | {seam} |')
    doc+=['','## 分层与误差归因','',
          '| 自动组 | 亮色 MSE 平滑→组合 | 暗色 MSE 平滑→组合 | 可见像素漏检 | 已检仍残留／全部可见 | 正常区误检 |',
          '|---|---:|---:|---:|---:|']
    for g in ('material_fusion','material_candidate','thin_fusion','thin_candidate'):
        s=summary[g];v=s['all']['pixels'];cell=[]
        for tone in ('light','dark'):
            a=s[tone]['visible']['means'];cell.append(f'{a["Smooth"]:.2f} → {a["Combined"]:.2f}')
        doc.append('| '+NAMES[g]+' | '+' | '.join(cell)+f' | {v["miss"]/v["visible"]:.2%} | {v["residual_inside"]/v["visible"]:.2%} | {v["fp"]/v["normal"]:.4%} |')
    doc+=['','可见区依据配对参考定义。残留阈值为最大 RGB 通道绝对误差 ≥24。未检像素按可见区统计；掩膜外回写严格保留输入。正常区 MAE、正常区误改阈值计数、123 例原素材操作性细痕分层、校准以外 19 个来源、24 例正常对照以及来源聚类区间可查 summary.json。真实部分红标只有确认正例；被覆盖的比例仅为对已标像素的召回，未标像素不可作为假阳性真值。','',
          '## 推理与可复核输出','',
          '38 张原始实拍重新运行两个冻结检测器（76 张掩膜，全部精确复现）；原融合自动掩膜的 38 张实拍重新运行冻结 SDXL，与存档逐像素一致；两版检测器 × 6 个历史细线对照额外执行 12 次 SDXL。其余固定的 SDXL 基线按输入、掩膜和输出记录核验复用。1122 个案例版本均重新执行反演、观测纠正、选择器和混合，匹配相同的历史轮廓坐标可复用。参考图、正常支持和实拍红标召回在输出后用于评分。','',
          '自动主结果包 real38_fusion_combined.zip 包含 38 张原尺寸 PNG。图册还提供整图、原尺寸局部、两版自动检测和红标对照、叠加轮廓及轻去雾预览。合成输出按掩膜索引无损保存，正常像素复用原输入。历史开发数据与已知供体的结果不代表独立盲测。']
    doc+=['','## 检测器对最终组合结果的影响','',
          '两版检测器逐例比较同一输入上的最终组合 MSE，差值为红标微调版减原融合版。']
    for stem in ('material','thin','line'):
        a=[r for r in groups[stem+'_fusion'] if r['tone']!='identity']
        b=[r for r in groups[stem+'_candidate'] if r['tone']!='identity']
        assert [r['id'] for r in a]==[r['id'] for r in b]
        delta=np.array([v['metrics']['Combined']['visible']-u['metrics']['Combined']['visible'] for u,v in zip(a,b)])
        lo,hi=interval(a,delta)
        doc+=['',f"{NAMES[stem+'_fusion']}的检测器切换差值为 {delta.mean():+.2f}，来源聚类区间 [{lo:+.2f}, {hi:+.2f}]。"]
    doc+=['','## 实拍判断与使用范围','',
          'D038 的两个自动掩膜只覆盖该照片已有红标正像素的 3.47% 和 3.87%。两版自动修复都留下横贯天空的白带，给定红标后白带大幅淡化，右端仍有红紫色残块与细轮廓。D021 的给定红标输出仍留斜缝，D071 的自动结果仍见眉部残线，N081 自动掩膜中的数字笔画有损伤。没有实拍干净参考，以上为整图及局部视觉观察。共抽查 12 张局部对照板及 D038 的四张整图对照。','',
          '主组中，平滑选择与新组合几乎持平，原融合检测器用于宽泛素材仍更好。扩展细痕组中，两种检测器下的组合误差均低于各自的平滑基线，加入轮廓后均值继续下降。历史细线、新形状和颜色组各自只有 4、3 个来源；新组合样本中单独反演的均值更低。观察到的细痕收益和整图接缝改善不足以推导所有实拍损伤均已修好。']
    (ROOT/'docs/integrated_repair_20261118.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
    page=['<!doctype html><html lang="zh-CN"><meta charset=utf-8><title>全流程组合修复评测</title>',
          '<style>body{font:16px/1.6 system-ui;max-width:1250px;margin:30px auto;padding:0 16px;color:#23332e}td,th{padding:6px;text-align:right;border-bottom:1px solid #ddd}img{max-width:100%}details{margin:.7em}summary{cursor:pointer}a{color:#14634a}</style>',
          '<h1>老照片全流程组合修复</h1><p>组合在反演和经过观测纠正的 SDXL 修复间使用学习到的平滑权重。可见破损区 MSE 越低越好。</p>',
          '<table><tr><th>分组</th>'+''.join('<th>'+x+'</th>' for x in ARMTEXT)+'</tr>']
    for g in PAIRED:
        v=summary[g]['all']['visible']['means']
        page.append('<tr><td>'+NAMES[g]+'</td>'+''.join(f'<td>{v[k]:.2f}</td>' for k in ARMS)+'</tr>')
    page+=['</table><p><a href="real38_fusion_combined.zip">下载 38 张原融合自动组合整图</a> · <a href="summary.json">分层计分与区间</a></p>',
           '<h2>D038 整图</h2><img src="D038_full.jpg"><h2>真实照片</h2><p>展开照片编号查看完整原图与原尺寸输出。图板依次为输入、观测纠正、平滑选择、组合、组合叠加轮廓。</p>']
    for r in groups['real_fusion']:
        cid=escape(r['id'])
        page.append(f'<details><summary>{cid}</summary><a href="../{REAL.name}/outputs/{cid}/original.png">受损原图</a>')
        for g in REAL_GROUPS:
            page.append(f'<p>{NAMES[g]} · <a href="{g}/{cid}_combined.png">组合整图</a> · <a href="{g}/{cid}_contour.png">加轮廓</a> · <a href="{g}/{cid}_light.png">轻去雾</a></p><img loading="lazy" src="{g}/{cid}.jpg">')
        page.append('</details>')
    for g in PAIRED:
        page.append(f'<details><summary><b>{NAMES[g]}（{len(groups[g])} 个案例版本）</b></summary>')
        for r in groups[g]:
            name=escape(r['id'])
            page.append(f'<details><summary>{name}</summary><img loading="lazy" src="{g}/{name}.jpg"></details>')
        page.append('</details>')
    html='\n'.join(page+['</html>'])
    assert all((OUT/u).is_file() for u in re.findall('(?:src|href)="([^"]+)"',html))
    (OUT/'index.html').write_text(html,encoding='utf8')
    n=sum(map(len,groups.values()));assert n==1122
    fresh=read(OUT/'fresh_sdxl.json');assert len(fresh)==38 and all(r['exact'] for r in fresh)
    write(OUT/'completion.json',dict(cases=n,unique_input_file_hashes=len({r['input_sha256'] for rows in groups.values() for r in rows}),
          real_outputs=38*3*3,real_fresh_auto_masks=76,real_sdxl_nonempty=sum(r['steps']>0 for r in fresh),real_noop=sum(r['steps']==0 for r in fresh),
          fresh_legacy_sdxl=12,other_fixed_bases_reused=n-50,all_real_primary_matches=True,gallery=sha(OUT/'index.html'),summary=sha(OUT/'summary.json')))


if __name__=='__main__':
    main()
