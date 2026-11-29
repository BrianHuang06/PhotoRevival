"""Generate the numerical sections and source-separated comparisons for the final report."""
from observation_trial_20261118 import ROOT,BASE,read,write
from build_selector_pairs_20261118 import OUT
from evaluate_local_selector_20261118 import stats


def main():
    summary=read(OUT/'summary.json')
    training=read(OUT/'training.json')
    cal=set(read(BASE/'detector_fusion_20261116/calibration.json')['sources'])
    separate={}
    for g in ('original','original_auto'):
        rows=[r for r in read(OUT/(g+'.json')) if r['source'] not in cal]
        assert len({r['source'] for r in rows})==19
        separate[g]=stats(rows)
    write(OUT/'assessment19.json',separate)
    names={'original':'给定掩膜 250 例','original_auto':'同一批 250 例，自动掩膜','expanded':'细痕扩展 96 例，自动掩膜','stress':'新形状与颜色 6 例'}
    doc=['# 反演与 SDXL 的局部选择器','',
         '固定原反演估计器和 SDXL Inpainting＋LoRA。训练时直接比较两种候选与合成前参考图的像素误差，预测每个原尺寸 32×32 块应采用哪种修复。只在破损掩膜内写回。','',
         f"取自既有训练划分的 40 张来源不同的照片和 40 份不同素材，按亮／暗、给定可见掩膜／自动融合掩膜四组各 10 张取样。实际有 {len(training['sources'])} 个来源、{training['tiles']} 个非平局块、{sum(r['supervised_pixels'] for r in training['sources'])} 个受监督像素进入训练。SDXL 采用 CFG=1、长边 1024、实际 28 步、强度 0.95、种子 42。生成训练数据前验证了一例历史 SDXL 输出和一例历史融合掩膜的逐像素复现。",'',
         f"输入为掩膜占比、估计透射率相关信息、局部背景支持、颜色偏离、反演饱和和两种修复的边缘与输出分歧等 42 项局部统计。两层隐藏层宽度为 32、16，共 {training['parameters']} 个可训练参数。按每块净误差收益绝对值和所在照片的有效像素数加权，训练 60 轮后固定最终权重。网络前向 CUDA BF16，训练主权重、损失和优化器状态 FP32。推理使用 CPU FP32。推理输入只需要受损图、掩膜和对应 SDXL 输出。反演、特征统计和选区写回都在原始像素尺寸完成。",'',
         '## 可见破损区的误差','',
         '每例对可见区域三个 RGB 通道的像素平方误差取均值，随后案例等权。按 32×32 块择优列是看过干净参考后，理想选择能达到的误差。95% 区间按照片来源聚类重采样 10000 次，针对学习选择减单独反演的差值。','',
         '| 分组 | 单独反演 | 单独 SDXL | 原不透明度加权 | 学习选择 | 理想选择 | 改善／平／退化 | 差值 95% 区间 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g,label in names.items():
        s=summary[g]['all']['visible']
        v=s['means'];ci=s['ci']
        doc.append(f"| {label} | {v['inverse']:.2f} | {v['sdxl']:.2f} | {v['opacity']:.2f} | {v['selector']:.2f} | {s['oracle']:.2f} | {'／'.join(map(str,s['wins_ties_losses']))} | [{ci[0]:.2f}, {ci[1]:.2f}] |")
    doc+=['','原评测使用 29 个背景，扩展评测使用 24 个背景，新组合复用其中 3 个背景。训练背景来源及目标图哈希与上述评测分离。素材供体沿用已有项目素材，评测数据已反复用于开发。扩展组另有 24 例无新增破损的正常对照。','',
          '## 亮暗破损、正常区域与接缝','',
          '| 分组 | 亮色反演 → 选择 | 暗色反演 → 选择 | 正常区 MAE 反演 → 选择 | 采用 SDXL 的掩膜像素 |',
          '|---|---:|---:|---:|---:|']
    for g,label in names.items():
        group=summary[g];a=group['all']
        v=[group[k]['visible']['means'] for k in ('light','dark')]
        normal=a['normal']['means']
        if g=='expanded':
            normal={k:(group['light']['normal']['means'][k]+group['dark']['normal']['means'][k])/2 for k in normal}
            n=sum(group[t]['sdxl_pixels'] for t in ('light','dark'));den=sum(group[t]['selected'] for t in ('light','dark'))
        else:
            n=a['sdxl_pixels'];den=a['selected']
        doc.append(f"| {label} | {v[0]['inverse']:.2f} → {v[0]['selector']:.2f} | {v[1]['inverse']:.2f} → {v[1]['selector']:.2f} | {normal['inverse']:.6f} → {normal['selector']:.6f} | {n/den:.1%} |")
    normal=summary['expanded']['identity']['normal']['means']
    doc+=['',f"24 个正常对照中，反演／原 SDXL／选择器的可信正常区 MAE 分别为 {normal['inverse']:.7f}／{normal['sdxl']:.7f}／{normal['selector']:.7f}。掩膜外逐像素与输入一致。",'']
    for g in ('original','original_auto','expanded'):
        s=summary[g]['all']
        if s['seam_pairs']:
            m=s['seam_gradient_mae']
            doc.append(f"{names[g]}中，检查落在相邻选择不同的块、两端都可信且在掩膜内的 {s['seam_pairs']} 对相邻像素。在这些相同位置，横跨边界的 RGB 差分相对参考图的绝对误差为反演 {m['inverse']:.2f}、SDXL {m['sdxl']:.2f}、选择器 {m['selector']:.2f}。这是块切换接缝的局部指标。")
            doc.append('')
    for g,s in separate.items():
        v=s['visible']['means']
        doc.append(f"排除融合检测器曾用于阈值校准的 10 个来源后，{names[g]}余下 {s['n']} 例来自 19 个来源，可见 MSE 反演 {v['inverse']:.2f}，选择器 {v['selector']:.2f}。")
        doc.append('')
    res=read(OUT/'expert_residuals.json')
    doc+=['## 哪些破损选对方法也修不好','',
          '在合成可见区按 RGB 最大通道绝对误差 ≥24 标记残差。每个像素只计入一类。此处按像素汇总，大缺损贡献较大。','',
          '| 分组 | 掩膜未覆盖 | 只有反演有残差 | 只有 SDXL 有残差 | 两者都有残差 | 两者都低于阈值 |',
          '|---|---:|---:|---:|---:|---:|']
    for g,r in res.items():
        doc.append('| '+names[g]+' | '+' | '.join(f"{r[k]/r['visible']:.2%}" for k in ('missed','inverse_only_residual','sdxl_only_residual','both_residual','both_below_threshold'))+' |')
    doc+=['','## 实物照片与复核材料','',
          '38 张真实照片分别使用原自动掩膜和红标掩膜，共 76 张原尺寸选择器输出。真实照片没有修复前的干净参考，按照片检查残线、错用方法和正常结构。图库的全图与局部标明输入、反演、SDXL、选择器，路由图橙色为 SDXL、青色为反演。局部取掩膜内候选分歧集中的位置。','',
          '图册和逐例结果在 `artifacts/evaluations/local_selector_20261118/`。模型权重在 `D:/PhotoRevivalData/experiments/local_selector_20261118/selector.pt`。现有结果可用 `scripts/evaluation/local_selector_20261118.py apply --input 原图 --mask 掩膜 --sdxl 原尺寸SDXL结果 --output 修复.png --route 选择.png` 重现。所有评测输出都验证了从保存的二值路由与两个候选重新合成的一致性。']
    doc+=['','实际抽查 18 张对照板，含 10 张真实照片版本与 8 张配对样本。D038 红标宽白带中，SDXL 淡化了反演产生的彩斑，但选择器在同一条白带间硬切，出现矩形色块。D021 红标斜裂缝的亮侧主要沿用反演，仍十分明显，两种候选都留有残线。D071 眉部主裂纹减弱，残线仍在。R12 红标密集碎痕中有些用 SDXL 更淡，选择器在局部保留了反演残线。N081 自动掩膜包含字迹，选择器多处用反演，字形比原 SDXL 更连贯，但与输入相比仍有笔画损伤。','',
          '选中 SDXL 且会改变可见区误差的块中，原组自动掩膜有 10270 块选对、7683 块选错；扩展组有 120 块选对、205 块选错。按块计数与按误差收益计分的权重不同。训练中的亮暗素材各自仅用一种合成颜色。颜色、强度、形状和背景都可能影响迁移，本轮无法分解各因素的作用。','',
          '当前判断是在原素材分布内保留研究权重。原 250 例两种掩膜均改善，扩展细痕和新颜色形状组合均未胜过单独反演，真实宽破损出现块接缝。维持现有默认修复。']
    (ROOT/'docs/local_selector_20261118.md').write_text('\n'.join(doc)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
