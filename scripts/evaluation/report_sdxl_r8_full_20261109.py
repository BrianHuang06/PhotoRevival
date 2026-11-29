"""Full-photo gallery and source-averaged metrics; visual conclusions recorded separately."""
from pathlib import Path
import html
import json
import sys
import shutil
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate_sdxl_r8_full_20261109 import OUT,read,write,sha,rgb,mask_array,cases,np,Image
from PIL import ImageDraw,ImageFont


def panel(images,labels,path,width=480):
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
    thumb=[Image.fromarray(x).resize((width,round(x.shape[0]*width/x.shape[1])),Image.Resampling.LANCZOS) for x in images]
    canvas=Image.new('RGB',(len(images)*(width+12)+12,max(i.height for i in thumb)+66),'#f8f6ef')
    draw=ImageDraw.Draw(canvas)
    for i,(im,label) in enumerate(zip(thumb,labels)):
        draw.text((12+i*(width+12),10),label,font=font,fill='#243c35')
        canvas.paste(im,(12+i*(width+12),52))
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    canvas.save(path,quality=95)


def changes(summary,group='held',kind='all'):
    data=summary[group][kind]
    result={}
    for reference in ('base','A','input'):
        result[reference]={}
        for key in ('normal_mae','damage_mse','all_damage_mse','whole_normal_mae'):
            a=data[reference][key]['mean'];b=data['lora'][key]['mean']
            result[reference][key]=(b/a-1) if a and b is not None else None
    return result


def render():
    summary=read(OUT/'metrics_summary.json'); protocol=read(OUT/'protocol.json')
    training=read(OUT/'training_execution.json'); metrics=read(OUT/'paired_metrics.json')
    review=read(OUT/'visual_review.json') if (OUT/'visual_review.json').exists() else {'conclusion':'结果已生成，视觉审阅尚未完成。','cases':[]}
    schedule_review=read(OUT/'schedule_check/review.json') if (OUT/'schedule_check/review.json').exists() else None
    notes={r['id']:r['finding'] for r in review['cases']}
    boxes=read(ROOT/'artifacts/evaluations/existing_case_review_20261104/detail_boxes.json')
    real=[]
    for row in cases('real'):
        dest=OUT/'real'/row['id'];x=rgb(row['input']);m=mask_array(row['mask'])>0
        images=[x,rgb(row['A']['path']),rgb(dest/'base.png'),rgb(dest/'lora.png')]
        # Local copies keep every gallery link inside the delivered folder.
        if not (dest/'original.png').exists():Image.fromarray(x).save(dest/'original.png')
        if not (dest/'A.png').exists():shutil.copyfile(row['A']['path'],dest/'A.png')
        overlay=x.copy();overlay[m]=np.rint(.55*overlay[m]+.45*np.array([255,30,30])).astype(np.uint8)
        Image.fromarray(overlay).save(dest/'mask_overlay.jpg',quality=93)
        panel(images,['原图','现有 A','扩散基础模型','新 LoRA · rank 8'],dest/'comparison.jpg')
        if row['id'] in boxes:
            h,w=x.shape[:2];left,top,right,bottom=np.rint(np.array(boxes[row['id']])*[w,h,w,h]).astype(int)
            panel([a[top:bottom,left:right] for a in images],['原图局部','现有 A','扩散基础模型','新 LoRA'],dest/'detail.jpg',420)
        item=dict(id=row['id'],selected_pixels=int(m.sum()),size=[x.shape[1],x.shape[0]],
                  base_lora_selected_mean_change=float(abs(images[2].astype(float)-images[3].astype(float))[m].mean()) if m.any() else 0,
                  finding=notes.get(row['id'],'已生成完整对照，未单独作视觉结论。'))
        real.append(item)
    write(OUT/'real_summary.json',real)
    for row in cases('held'):
        dest=OUT/'held'/row['id']
        panel([rgb(row['target']),rgb(row['input']),rgb(dest/'A.png'),rgb(dest/'base.png'),rgb(dest/'lora.png')],
              ['参照','无新增破损输入' if row['kind']=='normal' else '已有合成破损','现有 A','扩散基础模型','新 LoRA'],dest/'comparison.jpg',340)
    labels={'normal_mae':'选区内正常区域 MAE','damage_mse':'命中破损区域 MSE','all_damage_mse':'全部破损 MSE（含漏检）'}
    table='| 已有自动掩码留出指标（越低越好） | 现有 A | 扩散基础模型 | 新 LoRA | LoRA 相对扩散基线 |\n|---|---:|---:|---:|---:|\n'
    ch=changes(summary)
    known_change=changes(summary,'validation','all')['base']
    interpretation=(f'自动掩码诊断相对历史A：正常选区MAE {ch["A"]["normal_mae"]*100:+.2f}%，命中破损MSE {ch["A"]["damage_mse"]*100:+.2f}%。'
        f'相对受损输入，命中破损MSE {ch["input"]["damage_mse"]*100:+.2f}%，包含漏检的全部破损MSE {ch["input"]["all_damage_mse"]*100:+.2f}%。'
        '6个诊断来源的命中破损误差均高于基础模型，正常选区误差均低于基础模型；两项量纲不同，不直接相加，结合可见残留与伪影判断取舍。')
    for key,label in labels.items():
        values=[summary['held']['all'][a][key]['mean'] for a in ('A','base','lora')]
        table+='| '+label+' | '+' | '.join(f'{v:.4f}' if v is not None else '—' for v in values)+' | '+(f'{ch["base"][key]*100:+.2f}%' if ch['base'][key] is not None else '—')+' |\n'
    pertype='| 类别 | 正常误差相对扩散基线 | 命中破损误差相对扩散基线 |\n|---|---:|---:|\n'
    for kind in ('normal','bright','dark','white_loss'):
        k=changes(summary,kind=kind)['base']
        pertype+='| '+kind+' | '+' | '.join('—' if k[v] is None else f'{k[v]*100:+.2f}%' for v in ('normal_mae','damage_mse'))+' |\n'
    overall_changes={group:{kind:changes(summary,group,kind) for kind in summary[group]} for group in summary}
    write(OUT/'changes.json',overall_changes)
    known_table='| 已知掩码旧验证指标（越低越好） | 现有 A | 扩散基础模型 | 新 LoRA |\n|---|---:|---:|---:|\n'
    for key,label in labels.items():
        values=[summary['validation']['all'][a][key]['mean'] for a in ('A','base','lora')]
        known_table+='| '+label+' | '+' | '.join(f'{v:.4f}' if v is not None else '—' for v in values)+' |\n'
    intro=html.escape(review['conclusion'])
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SDXL rank 8 · 完整照片对比</title><style>body{font:17px system-ui;background:#f5f3ed;color:#243c35;margin:20px;line-height:1.7}header,article{background:white;padding:18px;margin:20px auto;max-width:1800px;border-radius:10px}img{display:block;width:100%;height:auto}a{color:#00696b;margin-right:18px}details{margin:14px 0}td,th{padding:10px;border-bottom:1px solid #ddd}table{border-collapse:collapse}nav{position:sticky;top:0;background:#f5f3ed;padding:10px;z-index:3}.badge{font-size:14px;color:#52645c}</style>'''
    page+=f'<header><h1>SDXL＋LoRA · 512 / rank 8 / BF16</h1><p>{intro}</p><p>完成1713对样本的一整轮训练，429次参数更新。固定检测器hard 0.1和原有自动掩码；所有照片按原尺寸512分块修复，再拼回完整画面。未启用温和增强。</p><p>列顺序：原图／现有A／未训练LoRA的扩散模型／新LoRA。点击图片查看大图，下方可打开各组原尺寸输出。60张是反复使用的历史回归，不是新盲测；当前网页模型未替换。</p><table><tr><th>6来源自动掩码留出指标</th><th>现有A</th><th>扩散基础模型</th><th>新LoRA</th></tr>'
    for key,label in labels.items():
        page+='<tr><td>'+label+'</td>'+''.join('<td>'+f'{summary["held"]["all"][a][key]["mean"]:.4f}'+'</td>' for a in ('A','base','lora'))+'</tr>'
    page+='</table><p>上表仅代表已有配对样本。掩码外不变由写回规则保证，不能算成学会保护；正常指标主要看掩码内被误选的正常区域。</p><a href="report.md">完整报告</a><a href="metrics_summary.json">分来源指标</a><a href="protocol.json">固定实验设置</a></header><nav><a href="#real">60张真实照片</a><a href="#held">24张配对诊断</a></nav><div id="real"></div>'
    if schedule_review:
        page+='<header><h2>补充核验：同一权重，实际4步与12步</h2><p>'+html.escape(schedule_review['conclusion'])+'</p><p>看到主实验伪影后的补充诊断，四张固定整图，不混入上表。</p><a href="schedule_check/index.html">查看四张完整步数对照</a></header>'
    for row in real:
        k=row['id'];prefix=f'real/{k}'
        page+=f'<article id="{k}"><h2>{k}</h2><p>{html.escape(row["finding"])}</p><p class="badge">原尺寸 {row["size"][0]} × {row["size"][1]}；所有列使用同一自动选区。</p><a href="{prefix}/comparison.jpg"><img loading="lazy" src="{prefix}/comparison.jpg"></a><p>'
        for arm,label in [('original','原图'),('A','现有A'),('base','扩散基础模型'),('lora','新LoRA')]:
            page+=f'<a href="{prefix}/{arm}.png">{label}原尺寸</a>'
        page+=f'</p><details><summary>查看固定的自动检测区域</summary><img loading="lazy" src="{prefix}/mask_overlay.jpg"></details>'
        if (OUT/prefix/'detail.jpg').exists():page+=f'<details><summary>辅助局部放大（完整照片见上方）</summary><img loading="lazy" src="{prefix}/detail.jpg"></details>'
        page+='</article>'
    page+='<div id="held"></div>'
    for row in cases('held'):
        page+=f'<article><h2>配对诊断：{row["id"]}</h2><img loading="lazy" src="held/{row["id"]}/comparison.jpg"></article>'
    (OUT/'index.html').write_text(page+'</html>',encoding='utf-8')
    notes_text='\n'.join('- '+r['id']+'：'+r['finding'] for r in review['cases'])
    text=f'''# SDXL rank8一轮正式训练与完整照片对照（2026-11-09启动）

{review['conclusion']}

## 实际训练

固定检测器hard010。SDXL Inpainting基础权重与主干冻结，重新初始化q/k/v/out LoRA，rank8/alpha8。512分辨率、BF16前向、FP32可训练参数/AdamW状态/损失，FP32 VAE；单次1张、累积4、梯度检查点。学习率2e-5，warmup15、cosine，沿用已有掩码归一扩散损失及0.05上下文环。本轮没有移植A的保护损失，也没有新增破损合成。

训练571来源、1713对样本完整遍历一轮，共429次更新；最后一组只有1份样本。使用固定final端点，没有按验证结果挑选150/300步检查点。数据标签为assistant_visual，不能称人工金标准；正式完成预算不等于模型已收敛。

训练循环{training['summary']['elapsed_seconds']:.1f}秒；整卡采样峰值{training['device_peak_MiB']/1024:.2f}GiB。权重保存于D盘 `{training['summary']['checkpoint']}`。

## 已有自动掩码留出诊断

6个来源、24张已有条件图：正常/亮痕/暗痕/白色缺损。按来源内平均，再对来源等权平均。破损定义是相对提供参照的RGB最大差超过2/255，仅代表已有注入变化；原图旧伤和弱标注不因此变成可靠真值。

{table}

{pertype}

{interpretation}

另有66来源、198对旧验证图片的已知掩码评测，完整指标在metrics_summary.json。已知掩码结果与自动流程诊断分开，不以已知掩码改善冒充检测后的实际改善。

{known_table}

在同一旧数据分布的已知掩码验证上，相对扩散基础模型正常MAE {known_change['normal_mae']*100:+.2f}%、破损MSE {known_change['damage_mse']*100:+.2f}%。这点小幅去痕收益没有转化为自动掩码诊断的收益。已知掩码正常MAE有46个有效来源，破损MSE有66个；逐来源记录见source_direction_summary.json。

MAE使用0–255像素尺度，MSE使用该尺度平方。每项先来源内平均，再来源间等权；没有对应有效区域的来源不进入该项均值。以上误差不是实际修复成功率。

## 60张历史真实照片

完整原尺寸输出均已生成；512图块、halo64、有效中心384，保持同一自动掩码。对照为原图、现有Telea＋A、同一扩散基础模型、新LoRA。不启用增强，不人工修改检测掩码。无干净真实参照时不计算所谓真实修复准确率。

固定检测掩码并非完整破损标注。D038粗白带存在大片未选中区域；这部分不会进入最终写回，不能把所有残留都归咎于生成器。D070/D071已选中区域内的高亮和彩色伪影，以及N134铆钉等正常内容的改写，则是当前修复输出中实际观察到的问题。

{notes_text}

## 结论边界

单个训练种子、同一推理种子42。推理strength0.4、计划10步、实际4次UNet去噪、CFG7.5，设置在训练前冻结；各臂使用相同输入与精度。VAE以FP32编解码，跳过可选水印。掩码外不变由合成保证，不是学习到的正常保护。只对当前固定工作点下的结果下结论。

这里的同精度指基础SDXL和新LoRA两个扩散臂。A沿用历史FP32流程，只作不同方法的质量参照；本轮也没有同预算FP32扩散训练对照，不能把质量变化单独归因于BF16。

没有同预算正式rank4对照，因此不能把训练收益单独归因于升秩。历史60和诊断6来源已反复查看，不能称新盲测。训练/验证来源隔离、历史原图来源ID/哈希未发现训练交叉；未宣称穷尽所有近重复图像。

生产默认未替换。[60张完整照片对照](index.html)。
'''
    if schedule_review:
        text+='\n## 看到主实验结果后的12步补充核验\n\n'+schedule_review['conclusion']+'\n\n固定D070、D071、D038、N134四张照片；基础模型和本轮最终LoRA各做一次12步推理。仅计划步数10→30，实际4→12；强度0.4、CFG7.5、种子42、512原尺寸分块和原检测掩码保持一致。旧参考为256整图，本次仅借用其步数，不能称旧实验复现。这是明确标注的事后诊断，不与主实验282张指标混合。\n\n[四张完整步数对照](schedule_check/index.html)。\n'
    (OUT/'report.md').write_text(text,encoding='utf-8')
    print('Rendered60 full-photo panels and24 held panels',flush=True)


if __name__=='__main__':
    render()
