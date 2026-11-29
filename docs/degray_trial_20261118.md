# 修复后轻度去灰试验（2026-11-18）

完成38张真实照片、新检测器自动修复和红色标注修复两种底图，共76组三级对照、152张新增增强图。仅修复底图全部原字节复制；不重训、不再执行SDXL推理、不替换生产默认。

处理发生在原尺寸掩膜写回之后，是全图视觉增强，会改变划痕掩膜之外的像素。浮点Lab仅调整亮度，1/99百分位估计（排除2%边框及已知红色标注），全局增益上限1.2；CLAHE clipLimit=1.5、8×8网格；局部调整场裁剪并以sigma2平滑；亮暗端衰减。轻/中强度0.35/0.70，混合前亮度改变量上限18/255。无锐化、无生成、无物理大气去雾模型。统计排除标注用于本轮所有底图，不是完全无人工输入的部署实现；未标破损仍可能影响统计。

轻度去灰能小幅改善明暗层次，整体变化克制；中度更明显，但颗粒和残留划痕也可能更显眼。严重磨损、缺损和修复残线没有解决。建议保留轻档可选，不默认启用中档。

## 核验与局限

- 152张PNG均验证原尺寸、输出哈希及变化量；76张关闭版与对应历史底图文件完全相同，并核对历史修复元数据哈希。图册所有本地链接有效。
- 轻档每图平均绝对RGB变化均值2.368/255，中档4.749/255；这些是修改幅度，不是质量或准确率。
- 76个底图合计，轻档新增灰度0/255像素均为0；中档新增纯黑494、纯白195像素（包括量化影响，两个修复底图重复来源）。不等于完全无暗部/高光损失。
- 实际看完20张缩略总览，覆盖38图×两底图，另看9张原生局部和1张整图；没有宣称检查了全部局部。重度磨损和残线未解决。无真实干净参考，不能计算真实修复提升率。
- 整体收益偏小，尚不支持默认开启中档。未改生产流程；试验输出单独保留。

## 视觉记录

- R18/D071: modest facial separation and contrast, sepia appearance retained; R18 texture remains coarse.
- R12: slightly stronger garment/face separation, dense residual wear remains; no claim of more scratches repaired.
- R16/R21: already clear; small tonal change, little need for enhancement.
- D070: grain remains visible and somewhat stronger at medium; no denoising.
- D021: broad gray/mottled region and fracture remain, including native center crop.
- D038: building contrast slightly stronger; sky repair seams and unfilled regions remain.
- R02/R06/R07: heavy damage dominates all versions; enhancement is insufficient.

图册：`artifacts/evaluations/degray_trial_20261118/index.html`；完整PNG包：同目录 `degray_photos.zip`。
