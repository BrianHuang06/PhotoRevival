"""Publish the completed matched experiment, including full-frame comparisons."""
from pathlib import Path
import sys,html,os
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training.fullflow_A_20261107 import OUT,read,write,average

def main():
    s=read(OUT/'summary.json');records=read(OUT/'paired_records.json');visual=read(OUT/'visual_review.json')
    names={'A':'现有 A','local':'图块输入训练','full':'整图流程训练'}
    keys={'normal_mae':'被掩码选中的正常像素 MAE','damage_mse':'检测命中的破损 MSE','all_damage_mse':'全部破损 MSE，含漏检'}
    table='| 指标（越低越好） | 现有 A | 图块输入训练 | 整图流程训练 |\n|---|---:|---:|---:|\n'
    for k,label in keys.items():table+='| '+label+' | '+' | '.join(f'{s[a][k]["mean"]:.4f}' for a in names)+' |\n'
    types={k:{a:average([r for r in records if r['arm']==a and r['kind']==k],'damage_mse')['mean'] for a in names} for k in ['bright','dark','white_loss']}
    typed='| 合成破损类别 | 整图训练相对现有 A | 整图训练相对图块训练 |\n|---|---:|---:|\n'
    for k,label in [('bright','亮划痕'),('dark','暗划痕'),('white_loss','白缺损＋亮划痕')]:typed+=f'| {label} | {(types[k]["full"]/types[k]["A"]-1)*100:+.1f}% | {(types[k]["full"]/types[k]["local"]-1)*100:+.1f}% |\n'
    notes='\n'.join('- '+r['id']+'：'+r['finding'] for r in visual['cases'])
    report=f'''# A 整图流程输入训练对照（2026-11-07）

结论：完成训练与60张真实照片回归，但未达到“正常结构更稳、划痕去除不退步”的共同目标，不替换默认 A。

整图流程训练相对匹配的图块输入组：正常像素误差上升1.0%，命中破损误差下降3.2%。相对现有 A：正常误差下降9.0%，命中破损误差上升3.5%。纯正常条件的误差相对 A 仅下降0.7%，相对图块训练上升3.6%；平均正常误差下降主要发生在含合成损伤的条件，不能当作正常结构误伤已普遍解决。

## 本轮真正改变的内容

固定 hard0.1 检测器的权重、阈值，以及 A 的网络结构。两组均从现有 A 初始化，各训练1200次更新、每次2份采样，学习率2e-5、种子20261107；采样序列相同。损失均为破损MSE＋正常L1＋0.1梯度项，无新增人脸损失。

图块组在512图块中单独自动检测、执行Telea；整图组先按生产代码整图自动检测、缩小到最长边1024执行Telea、放回原尺寸，再捕获A实际收到的512输入。两组采用相同原始RGB、目标图和384有效中心监督。被修改的仍是自动掩码；合成破损的已知位置只参与监督与评估，不替代检测器。

这验证的是检测上下文与Telea预处理合在一起的输入差异，不能拆开归因。图块组保留旧式输入生成方式，并统一了中心监督范围；不是上一轮数据集的原样重跑。训练目标是参照图，不是现有A的输出。

## 数据与一致性

- 35张已有目视接受的正常来源，29训练、6历史留出；不新增独立照片。每张构造正常、亮线、暗线、白缺损4种条件，共140张整图输入。
- 从每张整图确定性抽取首个与中位有效网格图块，共274块：训练227、留出47。训练只用两种方法均有选中像素的共同219块；两组实际都覆盖29个训练来源。
- 每组2400份采样：正常1200、亮线397、暗线426、白缺损377。整图组2396份具有有效正常像素，中位409；图块组2380份，中位428。
- 274块保存输入均与实际A输入逐元素一致，重放选中输出与生产输出最大像素差为0。272块两种方法的掩码不完全相同；这证明存在输入差异，不证明它是主要失败原因。
- 训练与留出来源、这35个来源与历史60张之间未发现pHash近重复；这是有限的近重复筛查，不能排除所有变体。原图、权重、输入、采样序列与代码均有哈希记录。

## 有参照结果

6张留出原图各4个条件，24张完整照片，三种A共72条结果。先在来源内平均，再对来源平均；灰度/颜色误差按0—255像素尺度计算。这些是合成破损，不是真实破损修复成功率。

{table}

{typed}

亮划痕与白缺损有小幅收益，但暗划痕相对现有A明显退步。整图组也未达到预设的“比图块组正常误差至少低10%”门槛。总体破损均值在相对A的5%容差内，并不能掩盖暗线分类退步。

留出仅6个来源，而且只有clean_190一张超过1024；该张整图组相对图块组正常误差+5.1%、破损误差-5.9%，相对A破损误差+7.9%。不能据此声称高分辨率照片普遍受益。两组只跑一个种子，未估计训练随机性；本轮不足以否定更大规模输入对齐训练的可能收益。

## 真实照片

60张历史照片全部生成四列全图对照，并保留新两组原尺寸PNG。统一使用已缓存且校验过的hard0.1自动掩码；无温和增强，无手工修复掩码。所有输出掩码外像素不变，这不表示掩码内正常结构没有受伤。

重点目视检查以下7例的整图与局部（不将其作为独立盲测或60例成功率）：

{notes}

{visual['conclusion']}

## 保留内容与解释

保留两组研究端点、输入构建代码、日志、配对数据和完整对照；产品默认检测器＋Telea＋原A及可选温和增强不变。当前证据只支持“输入确实存在差异，整图训练部分改善破损重建”，尚不支持“这种差异是正常结构误伤的主要原因”或“输入对齐已同时解决误伤和残留”。不基于本轮结果继续盲目加步数或加保护权重。

复现顺序：fullflow_A_20261107.py prepare → verify_fullflow_A_20261107.py sources → fullflow_A_20261107.py local → full → evaluate → 人工审阅visual_review.json → report_fullflow_A_20261107.py → verify_fullflow_A_20261107.py final。预设条件在protocol.json，核验与状态在verification.json和completion.json。既有历史照片用于回归，不能充当新的盲测集。
'''
    (OUT/'report.md').write_text(report+'\n[60张全图对照](index.html)\n',encoding='utf8')
    (ROOT/'docs/fullflow_A_experiment_20261107.md').write_text(report+'\n[60张全图对照](../artifacts/evaluations/fullflow_A_20261107/index.html)\n',encoding='utf8')
    old={r['id']:r for r in read(ROOT/'artifacts/evaluations/face_loss_20261104/historical_records.json')};cases=read(OUT/'historical_records.json')
    order=['D070','D071','D021','D038','N134','N081','P039'];cases.sort(key=lambda r:(order.index(r['id']) if r['id'] in order else 99,r['id']))
    note={r['id']:r['finding'] for r in visual['cases']};excluded={'P089','P048','N025','P015','P154','D005','D033'}
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A整图流程训练对照</title><style>body{font:17px system-ui;background:#f5f4ed;color:#243830;margin:24px}p,li{line-height:1.8}h1{font-size:30px}img{width:100%;height:auto}article,header{margin:24px 0;background:white;padding:20px;border-radius:12px}a{color:#006d70;margin-right:14px}table{border-collapse:collapse;width:100%;max-width:950px}th,td{padding:12px;text-align:left;border-bottom:1px solid #ddd}small{color:#58645e}.result{border-left:5px solid #b88937;padding:14px;background:#fff5df}</style><header><h1>固定检测器与A：完整流程输入训练对照</h1><p class="result"><b>结论：未达到共同改进目标，保留现有默认方案。</b><br>整图训练比图块训练：正常误差＋1.0%，命中破损误差－3.2%。比现有A：正常误差－9.0%，破损误差＋3.5%；暗划痕退步。旧真实难例仍未明显解决。</p><p>两组各1200次更新，固定检测器与阈值、A结构、初始权重、训练预算、损失和采样顺序；只比较输入生成方式。修复均走同一完整推理流程、使用同一自动掩码，不开启温和增强。</p><table><tr><th>有参照指标（越低越好）</th><th>现有 A</th><th>图块输入训练</th><th>整图流程训练</th></tr>'''
    for k,label in keys.items():page+='<tr><td>'+label+'</td>'+''.join(f'<td>{s[a][k]["mean"]:.3f}</td>' for a in names)+'</tr>'
    page+='</table><p>仅6个留出来源，其中大于1024的1个；合成误差不代表真实照片修复成功率。60张为历史回归，重点目视检查7张。训练来源29张，两组实际训练图块219个。</p><p><a href="report.md">完整实验报告</a><a href="summary.json">配对指标</a><a href="protocol.json">冻结协议</a></p><p>跳转重点案例：'+''.join(f'<a href="#{k}">{k}</a>' for k in order)+'</p></header>'
    for r in cases:
        k=r['id'];source=html.escape(Path(os.path.relpath(r['source'],OUT)).as_posix(),quote=True);base=html.escape(Path(os.path.relpath(old[k]['outputs']['A']['path'],OUT)).as_posix(),quote=True)
        label=' · 困难旧肖像，仅诊断回归' if k in excluded else ''
        page+=f'<article id="{k}"><h2>{k}{label}</h2><p>{html.escape(note.get(k,"已完成全图输出；未作独立逐例质量评分。"))}</p><a href="historical/{k}/comparison.jpg"><img loading="lazy" src="historical/{k}/comparison.jpg" alt="{k}原图、现有A、图块训练、整图流程训练完整画面对照"></a><p><a href="{source}">原图原尺寸</a><a href="{base}">现有A原尺寸</a><a href="historical/{k}/local.png">图块训练原尺寸</a><a href="historical/{k}/full.png">整图训练原尺寸</a></p></article>'
    page+='<h2>合成留出：参照 / 输入 / 现有A / 图块训练 / 整图训练</h2>'
    for r in read(OUT/'held_sources.json'):page+=f'<article><h3>{r["id"]}</h3><img loading="lazy" src="held/{r["id"]}.jpg"></article>'
    (OUT/'index.html').write_text(page+'</html>',encoding='utf8')
    print('Report, documentation and full-frame gallery written.')

if __name__=='__main__':main()
