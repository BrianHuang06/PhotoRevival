"""Summarize observed results without conflating synthetic metrics with real success."""
from pathlib import Path
import sys,collections,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from photo_revival.structure_A_research import *
ARMS=['A','data_control','protect']
def main():
    records=read(OUT/'paired_records.json');aggregate={}
    for arm in ARMS:
        aggregate[arm]={}
        for key in ['normal_mae','local_normal_mae','damage_mse','all_damage_mse']:
            groups=collections.defaultdict(list)
            for r in records:
                if r['pool']=='old' and r['face'] and r['arm']==arm and r[key] is not None:groups[r['source']].append(r[key])
            aggregate[arm][key]=dict(mean=float(np.mean([np.mean(v) for v in groups.values()])),sources=len(groups))
    write(OUT/'combined_face_regression.json',aggregate)
    visual=dict(reviewed_historical={
        'D070':'整图中划痕较原图减少，但新版相对现有A未见明显五官/手部保护优势。',
        'D071':'眼部裂痕修复后仍显模糊，三个修复版本视觉接近。',
        'D021':'手部附近修补痕迹、右侧裂痕残留未明显解决。',
        'D038':'顶部大白缺损仍大幅残留，不能宣称粗缺损已解决。',
        'N134':'正常铆钉变浅环的问题仍然明显。',
        'N081':'正常字迹仍被擦掉一部分，三版本接近。',
        'P039':'树干/枝条局部涂抹未见明显恢复。'},
        reviewed_paired={'F102_bright_wide':'粗白线部分残留，版本差别小。'},
        coverage='60张均完成全图修复与掩码外一致性检查；重点目视核对7张历史案例和1张合成案例，不是60张逐张主观评分。',
        conclusion='No clear visual resolution of the inspected historical structural damage cases.')
    write(OUT/'visual_review.json',visual)
    d=read(OUT/'decision.json');d.update(status='not_promoted; paired metrics improve over A, extra objective fails added normal-protection gate, wear regresses, inspected historical defects remain',visual_review='visual_review.json',default_changed=False);write(OUT/'decision.json',d)
    text='''# 固定检测器，改进 A 的训练：2026-11-05

结论：有参照样本取得小幅进步，但重点真实照片的正常结构误伤没有明显解决，暂不替换现有 A。检测器、阈值、自动掩码与 A 架构均未改变。

## 相比上一轮改了什么

1. 去掉身份相似度与额外眼口破损损失。直接监督正常区域像素、正常结构，并强调误差最大的20%正常像素。
2. 从已有来源中挖掘固定检测器真实选中的正常结构：轻微缩放、旋转、明暗变换后，保留误选较多的条件；补充划痕旁正常结构被一并选中的混合样本。所有修复掩码均重新来自固定检测器，没有手工扩大掩码。
3. 每次更新包含一份明确具有正常结构误选的样本和一份破损样本。保护流轮换正常人脸、划痕与正常人脸混合区域、一般正常结构、旧人脸混合样本。
4. 增加破损重建约束：训练样本的破损MSE超过冻结现有A的1.02倍时施加惩罚。这是软训练目标，不是对未知照片的保证。
5. 普通训练对照与保护训练使用完全相同的数据、顺序、学习率和预算。两组都从现有A开始；原默认权重未覆盖。

## 实际数据和训练

- 独立训练原图51张，其中38张用于人脸目标，另13张一般回放；没有新增独立照片。扩充的是现有照片的有效误检和损伤条件。
- 训练候选726对；留出321对，其中145对是前轮的原配对，176对是新误伤压力条件。来源分组保持不变。
- 两组各1200次参数更新，每次2份样本，共2400份采样。600份正常对照、1800份含损伤样本。
- 每次更新指定的保护样本均有至少16个已知正常结构被自动掩码选中的像素；像素数中位数120.5。全部2400份采样中2323份有有效正常结构监督。
- A 的22个参数张量均有更新，保存重载误差为0；检测器和原A哈希未变。
- 一般损失为破损MSE + 正常L1 + 0.1梯度项。保护版再加入0.5正常结构L1 + 0.25最差20%正常L1 + 10破损退化惩罚。
- 完整日志采用窗口内所有样本平均，修复了上一轮每40步恰好只记录回放样本、看不到人脸损失的日志问题。

## 19张原留出人脸的合并结果

按原始来源先平均，再对来源平均；眼口有效来源18张，其余19张。破损为合成，正常区域为目视接受的参照，不是专家独立标注的真实修复真值。

| 指标，越低越好 | 现有 A | 新数据普通训练 | 正常结构保护训练 |
|---|---:|---:|---:|
| 正常人脸像素 MAE | 9.8961 | 8.1995 | 8.3308 |
| 眼口正常像素 MAE | 10.5823 | 8.7251 | 8.8010 |
| 自动掩码命中的破损 MSE | 1166.5969 | 1142.3727 | 1128.6718 |
| 全部有效破损 MSE，含漏检 | 1309.4825 | 1299.2036 | 1280.3561 |

保护版相对现有A：正常人脸误差降低15.8%，眼口正常误差降低16.8%，选中破损误差降低3.3%，含漏检的全部破损误差降低2.2%。这些是误差变化，不是误检率变化，也不是“真实照片修好百分比”。

普通训练组本身已取得正常误差-17.1%、眼口正常误差-17.6%、选中破损误差-2.1%。保护组合相对普通训练用约1.6%的正常误差上升，换得约1.2%的破损误差下降。因此额外保护组合没有进一步改善正常保护；不能将相对原A的所有进步归给它。数据、采样、训练预算也一起变化，本轮没有分别消融这些因素。

旧验证组9张与旧确认组10张已在前轮查看过，均属于历史留出回归，不再称全新盲测。分组指标仍完整保留在 paired_summary.json，配对来源重采样的不确定性在 uncertainty.json。

## 分类结果和真实照片

按所有留出来源统计，细白线、粗白线、暗线及白缺损的平均误差未明显退化；一般回放划痕误差+4.5%，磨损误差+6.0%。磨损超过预先设定的5%退化上限。保护版也未达到比匹配普通训练减少至少5%正常误差的条件，未通过全部预设标准。

之前60张真实照片全部生成完整画面对照，用的就是上一轮缓存并验证哈希的同一自动掩码；没有温和增强。掩码外像素均完全不变。原排除的7张困难肖像只列作诊断回归，未当作主打案例。

重点目视检查D070女孩、D071男孩眼部、D021合照手部、D038顶部白缺损，以及N134铆钉、N081字迹、P039树枝。旧问题仍然存在，未见足够明显的视觉改善。这里不把合成配对指标提升冒充真实难例已经解决。

## 可复现与结论边界

冻结记录为 protocol.json、manifest.json、mining.json、两组训练记录与同序列schedule.json。pretraining_coverage_revision记录：训练开始前，根据纯正常人脸误检稀疏的挖掘结果，加入混合区域保护流；没有根据模型留出表现修改该安排。

保留原源码与权重；新增实验权重位于data_control/head.pt和protect/head.pt。321对配对结果、60张完整画面、分类指标、源级统计与核验都在本目录。数据来自同一批小规模来源，压力样本又按误检筛选，不能用来推断全数据集成功率。

研究候选保留，默认检测器＋Telea＋A及可选温和增强不变。本轮证明增加有效监督后有参照指标能改善，但尚未证明正常结构误伤与真实划痕残留已经同时解决。
'''
    (OUT/'report.md').write_text(text,encoding='utf8');(ROOT/'docs/structure_A_experiment_20261105.md').write_text(text,encoding='utf8')
    page=(OUT/'index.html').read_text(encoding='utf8')
    table='<table><tr><th>19张原留出人脸合并指标</th><th>现有 A</th><th>新数据普通训练</th><th>正常结构保护训练</th></tr>'
    for key,label in [('normal_mae','正常人脸像素 MAE ↓'),('local_normal_mae','眼口正常像素 MAE ↓'),('damage_mse','命中破损 MSE ↓'),('all_damage_mse','全部有效破损 MSE ↓')]:
        table+='<tr><td>'+label+'</td>'+''.join(f'<td>{aggregate[a][key]["mean"]:.3f}</td>' for a in ARMS)+'</tr>'
    table+='</table>'
    page=re.sub(r'<table>.*?</table>',table,page,count=1,flags=re.S)
    intro='<section style="padding:18px;background:#e7eee6;margin:20px 0"><h2>有参照指标改善，真实旧问题仍未明显解决</h2><p>保护版相对现有A：正常人脸像素误差降低15.8%，眼口正常误差降低16.8%，命中破损误差降低3.3%。普通训练组也改善，不能把收益全归给新增损失。磨损误差上升约6%，重点真实照片仍未见明显改善，因此不替换默认A。</p><p><a href="report.md">实验说明</a> · <a href="verification.json">训练核验</a> · <a href="visual_review.json">目视记录</a></p></section>'
    page=page.replace('<table>',intro+'<table>',1)
    for key,note in visual['reviewed_historical'].items():page=page.replace(f'<h3>{key}</h3>',f'<h3>{key}</h3><p>{note}</p>')
    (OUT/'index.html').write_text(page,encoding='utf8')
    links=[s for s in re.findall(r'(?:href|src)="([^"]+)"',page) if not s.startswith(('#','http'))]
    for link in links:assert (OUT/link).is_file(),link
    verification=read(OUT/'delivery_verification.json');verification['local_links_checked']=len(links);verification['visual_reviewed_historical']=7;write(OUT/'delivery_verification.json',verification)
    focus=read(ROOT/'docs/restoration_current_focus.json');focus['latest_A_structure_training']=dict(date='2026-11-05',status='trained_evaluated_not_promoted',report='artifacts/evaluations/structure_A_20261105/index.html',decision='artifacts/evaluations/structure_A_20261105/decision.json',detector_frozen=True,normal_mae_change_vs_A=-.1581796276307953,damage_mse_change_vs_A=-.032509199198714755,real_visual_improvement='not clearly observed in seven inspected historical cases',default_changed=False);write(ROOT/'docs/restoration_current_focus.json',focus)
    print('FINAL REPORT',len(links),'links verified',flush=True)
if __name__=='__main__':main()
