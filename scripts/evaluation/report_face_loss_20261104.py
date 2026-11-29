"""Readable result report; do not promote an intervention that misses its purpose."""
from pathlib import Path
import sys,re,html
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from photo_revival.face_loss_research import OUT,read,write
def main():
    p=read(OUT/'protocol.json');summary=read(OUT/'paired_summary.json');decision=read(OUT/'decision.json')
    notes={
      'D070':'抽烟女孩：整图与右侧划痕/香烟局部未见明显改善；不能据此宣称更好保护嘴部或手部。',
      'D071':'男孩：眼部裂痕修复后仍显模糊，三种修复结果接近，未见五官保护方面的明显提升。',
      'D021':'合照：手部附近仍有修补痕迹，未因人脸专用损失得到明显改善。',
      'N134':'铆钉：正常铆钉被改成浅环的问题仍在，人脸损失没有解决此类正常结构误伤。'}
    write(OUT/'visual_review.json',dict(reviewed_historical=notes,reviewed_paired={'F102_bright_wide':'粗白线有残留；额外人脸损失未带来明显整图改善。','F029_dark_wide':'暗线已大部分去掉，但接缝仍在；三个版本视觉差别小。'},
        coverage='60张全部完成自动修复和掩码外像素一致性校验；目视重点核对4张历史案例和2张有参照案例，并非对60张逐张给出主观评分。',
        outcome='No clear visual normal-structure protection gain from the additional face objective.'))
    decision['status']='Do not promote: extra face losses did not improve normal-face protection over matched control; no clear visual gain in inspected regressions.'
    decision['visual_review']='visual_review.json';write(OUT/'decision.json',decision)
    f=summary['confirmation']['faces']
    labels={'normal_mae':'正常人脸误差 MAE ↓','local_normal_mae':'眼口正常区域误差 MAE ↓','damage_mse':'检测命中的破损区误差 MSE ↓','identity_cosine_distance':'人脸特征距离 ↓'}
    table='<table><thead><tr><th>最终确认组指标</th><th>现有 A</th><th>普通保护训练</th><th>加人脸损失</th></tr></thead><tbody>'
    for k,label in labels.items():
        table+='<tr><td>'+label+'</td>'+''.join(f'<td>{f[a][k]["mean"]:.4f}</td>' for a in ['A','control','face'])+'</tr>'
    table+='</tbody></table><p>按原始照片先平均，再对照片平均。10张最终确认人脸、70种合成条件；眼口正常误差有9张存在有效像素。MAE/MSE均只统计自动掩码命中的有效区域。没有检测到的划痕不进入此项MSE；完整破损区指标也保存在指标明细中。身份距离是训练时同一个网络给出的辅助分数，不是独立质量评价。</p>'
    conclusion='<section class="result"><h2>结果：人脸损失暂不进入默认方案</h2><p>相比相同训练条件的普通保护组，额外人脸损失让确认组破损误差降低2.8%，但正常人脸误差上升1.6%，眼口正常区域误差上升2.4%。验证组的正常人脸误差也没有改善。未满足“优先减少正常结构误伤”的目标。</p><p>相比现有A，普通保护训练和人脸损失训练都改善了一些合成样本；因此不能把相对A的全部进步归功于人脸损失。重点真实照片中仍未看到明显改善，原默认模型保留。</p>'+table+'<p><a href="report.md">详细实验说明</a><a href="uncertainty.json">按来源重采样的不确定性</a><a href="verification.json">核验记录</a></p></section>'
    page=(OUT/'index.html').read_text(encoding='utf8')
    page=page.replace('<main><h1>','<main><h1>',1).replace('<h2 id="actual">',conclusion+'<h2 id="actual">',1)
    page=page.replace('</style>','table{border-collapse:collapse;width:100%;background:white}th,td{text-align:left;padding:12px;border-bottom:1px solid #ddd}.result{padding:18px;background:#eaf0e8;margin:25px 0}.note{color:#685222}</style>')
    # Put face examples first; explicitly label previously excluded plate portraits.
    matches=re.findall(r'<article><h3>([A-Z]\d+)</h3>.*?</article>',page,re.S)
    articles={k:re.search(r'<article><h3>'+k+r'</h3>.*?</article>',page,re.S).group(0) for k in matches}
    excluded={'P089','P048','N025','P015','P154','D005','D033'}
    for k,article in list(articles.items()):
        note=notes.get(k,'')
        if k in excluded:note='此前已排除的困难肖像，仅留作诊断回归，不作为主打效果案例。 '+note
        if note:articles[k]=article.replace('</h3>','</h3><p class="note">'+note+'</p>',1)
    priority=['D070','D071','D021','D072','D073','D074','D075','N134']
    order=priority+[k for k in matches if k not in priority and k not in excluded]+[k for k in matches if k in excluded]
    start=page.index('<article><h3>');end=page.index('<h2>量化结果</h2>')
    page=page[:start]+''.join(articles[k] for k in order)+page[end:]
    page=re.sub(r'<h2>量化结果</h2><pre>.*?</pre>','',page,flags=re.S)
    (OUT/'index.html').write_text(page,encoding='utf8')
    text='''# 人脸专用损失对照：2026-11-04

结论：本轮不替换现有 A。额外人脸损失没有比相同训练条件的普通保护组更好地保护正常人脸。只证明这一组数据、权重和训练预算下的结果，不证明所有人脸损失都无效。

## 做了什么

- 保留 hard010 检测器和 A 的原结构，包括以 Telea 为基底、每通道最大修正 64/255 的限制。实际修复只用一个原有检测器和 A；人脸检测与识别网络仅用于准备训练监督。
- 三个对照：未继续训练的现有 A；普通保护损失微调 A；在相同损失上增加冻结 IR-SE50 身份特征损失与眼口局部重建的 A。
- 两组从同一 A 出发，各800步、相同学习率1e-5、相同318个训练样本池和完全相同采样序列。身份与局部损失一起加入，本轮没有进一步分开消融，不能把效果单独归因于 ArcFace。
- 57张目视接受的人脸来源，38训练、9验证、10最终确认；另有16张旧来源用于一般修复回放，其中13训练、3验证。总计51张独立训练原图。合成版本不是额外的独立照片。
- 145个留出配对样本：75验证、70确认。所有破损掩码由原检测器生成，未手绘实际修复掩码。目标脸上的正常椭圆范围和眼口位置是训练权重区域，不是送给修复器的破损标注。
- 自动五点对齐固定使用目标位置；RGB112、[-1,1]归一化；人脸网络冻结，但保留输出到 A 的梯度。监督外未知区域在两个特征输入里固定为同一参照，不当作干净标签。

## 量化结果

最终确认组，按来源平均，数值越低越好：

| 指标 | 现有 A | 普通保护 | 加人脸损失 |
|---|---:|---:|---:|
| 正常人脸 MAE | 9.1595 | 7.7823 | 7.9085 |
| 眼口正常区域 MAE | 10.0481 | 8.2685 | 8.4647 |
| 检测命中破损 MSE | 425.9833 | 416.5526 | 404.9035 |
| 全部有效破损 MSE，含漏检 | 463.7126 | 456.0592 | 446.8468 |
| 人脸身份特征距离 | 0.030618 | 0.030444 | 0.029661 |

额外人脸损失相对普通保护：正常人脸误差+1.6%，眼口正常误差+2.4%，破损误差-2.8%。验证组正常误差+0.1%、破损误差-0.5%。两个组均未达到预先设定的“正常人脸误差至少降低10%，破损误差不恶化超过5%”条件。

确认组按10个来源做10000次配对重采样，正常MAE变化区间约+0.7%到+2.4%；眼口正常MAE区间约-0.3%到+5.2%。这是小样本来源内部的不确定性，不能代表所有真实老照片。识别分数来自训练使用的同一个网络，不是独立质量指标。

一般回放的总体破损MSE较A下降约1.8%，但分类型磨损误差由421.3升到458.1；不能用总均值掩盖这一退化。白色缺损和粗白线仍有残留。

## 真实图片结果

60张历史照片全部重新经过同一个当前检测器，三种修复使用完全相同的自动掩码；没有温和增强。全部保留完整画面对照与原尺寸结果。主范围53张，原来排除的7张困难肖像仅作诊断回归。

重点目视检查：D070抽烟女孩、D071男孩眼部裂痕、D021合照手部、N134铆钉。三种结果总体很接近，未见值得替换默认方案的正常结构保护提升。男孩眼部模糊、手部修补痕迹、铆钉变浅环等问题仍在。实际照片无干净修复真值，不能据图像差计算“真实修复准确率”。并未对60张逐张给出主观评分。

## 核验与局限

- 所有 A 参数确实更新，模型保存重载输出完全一致；身份损失和局部损失均验证有非零梯度传入 A，人脸教师参数没有梯度。
- 两组训练序列一致；73个来源之间没有跨分组pHash近重复，也没有与60张历史案例近重复（全图/内裁/镜像，阈值10）。这不保证不同照片的同一人物身份完全分开。
- 配对评估和历史评估均断言自动掩码外像素不变；默认A与检测器哈希保持不变。
- 确认组正常区域在64/255限制下的理论最低MAE为0；因此这轮正常保护收益不足不能简单归咎于该输出幅度限制。
- 这些是人工目视筛选的相对完整人脸与合成损伤，不是独立专家确认的真实配对修复真值。历史案例反复看过，属于回归测试。
- 本轮不继续根据确认组结果调整权重，避免把确认组变成调参集。候选仅作为实验留档。

## 可复现入口

`protocol.json`、`manifest.json`、两组的 `protocol.json` / `training.json` / `schedule.json`、`paired_records.json`、`paired_summary.json`、`damage_types.json`、`uncertainty.json`、`verification.json` 保存完整数据和结果。

训练专用权重下载到 D:/PhotoRevivalData/models/face_loss_20261104；A 及实验权重未覆盖现有文件。

方法依据：官方[facexlib](https://github.com/xinntao/facexlib)的识别网络与五点对齐实现，及[IR-SE50 原实现的输入预处理](https://github.com/TreB1eN/InsightFace_Pytorch/blob/master/config.py)。使用训练监督思路，不引入这些模型作为新的修复器。
'''
    (OUT/'report.md').write_text(text,encoding='utf8')
    (ROOT/'docs/face_loss_experiment_20261104.md').write_text(text,encoding='utf8')
    # Validate delivered local links after final editorial changes.
    links=[v for v in re.findall(r'(?:href|src)="([^"]+)"',page) if not v.startswith(('#','http'))]
    for link in links:assert (OUT/link).is_file(),link
    verification=read(OUT/'verification.json');verification['html_links_checked']=len(links);verification['historical_images']=60;write(OUT/'verification.json',verification)
    print('REPORT READY',len(links),'local links checked',flush=True)
if __name__=='__main__':main()
