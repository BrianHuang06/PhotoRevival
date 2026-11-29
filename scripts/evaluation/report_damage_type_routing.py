"""Render verified frozen-expert routing results, without model inference."""
from pathlib import Path
import html
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.evaluation import damage_type_routing as exp
from scripts.evaluation.report_spot_detection_smallfit import table, pct
OUT = exp.OUT
read, write, sha, rel, image = exp.read, exp.write, exp.sha, exp.rel, exp.image


def render():
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    p = exp.frozen(); v = read(OUT/'verification.json')
    assert v['status'] == 'passed' and not (OUT/'index.html').exists()
    for name, digest in v['hashes'].items(): assert sha(OUT/name) == digest
    a, d, selection = (read(OUT/name) for name in ('analysis.json','decision.json','selection.json'))
    records = read(OUT/'evaluation_records.json'); index = {(r['arm'],r['kind'],r['id']):r for r in records}
    pp, _, _, points, lines = exp.load_context()
    names = {'line':'原线状模型','union':'两路直接合并','routed':'按形状筛选后合并'}
    b,u,r = (a[arm]['heldout'] for arm in exp.ARMS)
    interpretation = {'status':'retained_limited_routing_gain_not_promoted',
        'point_mse_reduction_vs_line':1-r['point_mse']/b['point_mse'],
        'point_mse_relative_increase_vs_union':r['point_mse']/u['point_mse']-1,
        'point_precision_gain_vs_union_pp':100*(r['pixel_precision']-u['pixel_precision']),
        'point_recall_loss_vs_union_pp':100*(u['source_macro_recall']-r['source_macro_recall']),
        'retained_extra_point_tp_vs_union':d['retained_extra_point_tp_vs_union'],
        'control_fpr_reduction_vs_union':1-r['control_fpr']/u['control_fpr'],
        'uninjected_mse_reduction_vs_union':1-r['uninjected_mse']/u['uninjected_mse'],
        'line_precision_loss_vs_line_pp':100*(a['line']['line']['precision']-a['routed']['line']['precision']),
        'line_mask_preserved_exactly':True, 'all_frozen_gates_passed':d['all_gates_passed'],
        'conclusion':'Separate frozen weights preserve baseline line detections and gain point recall. Compact-component filtering removes some harmful additions but does not sufficiently distinguish normal texture from point damage; final combined line precision and repair remain far worse than line-only.',
        'next_decision':'Retain both original experts and this bounded comparison; do not replace default, scan heldout thresholds, expand geometry grids, or train a router automatically. Any later proposal needs evidence that image-context discrimination can address remaining normal-texture candidates.',
        'limits':p['limitations'], 'new_training':False,'new_inference':False,'new_downloads':False}
    write(OUT/'interpretation.json',interpretation)
    recipe={'schema':'frozen_mask_routing_recipe_v1','research_only':True,'product_default':False,
        'line_detector_config':pp['init'], 'point_detector_config':read(exp.PARENT/'spot_research_detector.json'),
        'routing_rule':selection['rule'],'preserve_entire_line_mask':True,
        'implementation':rel(ROOT/'scripts/evaluation/damage_type_routing.py')+'::combine',
        'protocol_sha256':sha(OUT/'protocol.json'),'selection_sha256':sha(OUT/'selection.json'),
        'validation':'Replay only on stored512 binary predictions; not integrated into production detector API.'}
    for cfg in (recipe['line_detector_config'],recipe['point_detector_config']):
        assert sha(Path(cfg['checkpoint']))==cfg['checkpoint_sha256']
    write(OUT/'research_recipe.json',recipe)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    boards=[]
    def overlay(x,target,ignore=None):
        z=x.astype(float).copy()
        if ignore is not None: z[ignore]=.55*z[ignore]+.45*np.array([255,175,0])
        z[target]=.45*z[target]+.55*np.array([255,40,70])
        return z.clip(0,255).astype('uint8')
    def board(ident,title,kind,source_row,selection_rule):
        rid=source_row['id']; rr={arm:index[arm,kind,rid] for arm in exp.ARMS}
        x=image(ROOT/rr['line']['input_path'])
        if kind=='point':
            _,clean,_,_,target,ignore,*_=exp.prior.data.arrays(source_row)
            truth=overlay(x,target,ignore);truth_label='红：点状真值；橙：忽略区'
        elif kind=='point_control':
            clean=x;truth=x;truth_label='无新增损伤；非人审无损真值'
        else:
            clean=image(source_row['clean_path']);target=image(source_row['files']['truth']['path'],True)>0
            ignore=image(source_row['files']['ignore']['path'],True)>0
            truth=overlay(x,target,ignore);truth_label='红：线状真值；橙：忽略区'
        masks={arm:image(ROOT/rr[arm]['mask']['path'],True) for arm in exp.ARMS}
        panels=[('输入图',x),(truth_label,truth),('合成前底图（参考）',clean)]
        panels += [(names[arm]+'：掩码',overlay(x,masks[arm]>0)) for arm in exp.ARMS]
        panels += [(names[arm]+' → Telea',cv2.inpaint(x,masks[arm],3,cv2.INPAINT_TELEA)) for arm in exp.ARMS]
        canvas=Image.new('RGB',(1572,1738),'#f2f5f8');draw=ImageDraw.Draw(canvas)
        draw.text((10,8),title,font=font,fill='#172b43')
        for i,(label,array) in enumerate(panels):
            xx=10+(i%3)*520;yy=48+(i//3)*558
            draw.text((xx,yy),label,font=small,fill='#172b43')
            assert array.shape==(512,512,3)
            canvas.paste(Image.fromarray(array),(xx,yy+30))
        dest=OUT/'boards'/(ident+'.png');dest.parent.mkdir(exist_ok=True)
        assert not dest.exists();canvas.save(dest)
        boards.append({'id':ident,'path':rel(dest),'sha256':sha(dest),'title':title,'kind':kind,
            'case_id':rid,'selection':selection_rule,'native_panel_size':[512,512],'resize':False})
    previews=read(exp.prior.data.OUT/'previews.json')
    for i,chosen in enumerate(previews,1):
        row=points[chosen['id']];role='训练来源' if chosen['role']=='fit' else '留出来源'
        board(f'{i:02d}',f'{role} | {row["source_id"]} | {row["level"]}','point',row,
              'Reuse the six examples fixed before prior specialist training, no new metric-based selection.')
    # Reuse prior worst-control case rather than selecting a newly favorable case.
    worst=next(r for r in records if r['arm']=='routed' and r['kind']=='point_control' and r['id']=='image-272_control')
    board('07','无新增损伤底图 | image-272 | 复用上一轮失败例','point_control',worst,
          'Prior experiment fixed failure example; not selected on this routed result.')
    first=pp['line_regression'][0]
    board('08','线状回归 | '+first['id'],'line',first,'First case in frozen parent line protocol.')
    write(OUT/'boards.json',boards)
    point_rows=[]
    for label,key,formatting in [
        ('点状像素召回↑','source_macro_recall',pct),('点状实例召回（覆盖≥50%）↑','source_macro_instance_recall50',pct),
        ('点状可评区域精确率↑','pixel_precision',pct),('点状区域修复MSE↓','point_mse',lambda x:f'{x:.4f}'),
        ('全图修复MSE↓','full_mse',lambda x:f'{x:.4f}'),('未注入区域修复MSE↓','uninjected_mse',lambda x:f'{x:.4f}'),
        ('无新增损伤底图候选率↓','control_fpr',lambda x:f'{100*x:.4f}%'),('底图修复MSE↓','control_mse',lambda x:f'{x:.4f}')]:
        point_rows.append([label]+[formatting(a[arm]['heldout'][key]) for arm in exp.ARMS])
    body=[f'''<header><div class="eyebrow">PHOTO REVIVAL · 2026-10-27 · 两份固定权重 / 无训练回放</div>
    <h1>按类别分工保住了线状检出，简单形状筛选仍挡不住误检</h1>
    <p>原线状模型 + 已有点状分支；阈值均0.39。按候选区域的面积、跨度、长宽比和填充率筛选点状输出，
    再与完整线状掩码合并。最终掩码统一接 Telea，半径3。</p></header>
    <section class="callout"><strong>保留本次对照，默认模型不变。</strong>
    筛选后点状召回 {pct(r['source_macro_recall'])}，点状修复MSE比原模型下降 {pct(interpretation['point_mse_reduction_vs_line'])}；
    保留直接合并 {pct(d['retained_extra_point_tp_vs_union'])} 的新增正确点状像素。
    但最终线状精确率仍仅 {pct(a['routed']['line']['precision'])}（原模型 {pct(a['line']['line']['precision'])}）。
    这次证明简单几何筛选不足以完成可靠的类别分工，不能据此否定所有专家组合方法。</section>''',
    '<h2>三组留出对照：12来源、36张点状合成图</h2>',table(['指标',*names.values()],point_rows),
    '<p class="note">点状像素/实例召回按来源等权；精确率按可评像素汇总，忽略其它损伤，不能当全图语义准确率。'
    'MSE使用0–255 RGB。底图可能有旧损伤，候选率是合成协议下误检代理。原图不修复的点状MSE为952.8492，全图MSE为97.5688。</p>',
    '<h2>线状能力与修复代价：144张线状合成图</h2>',
    table(['方案','线状召回↑','线状精确率↑','全图修复MSE↓','底图候选率↓'],
          [[names[arm],pct(a[arm]['line']['source_macro_recall']),pct(a[arm]['line']['precision']),
            f'{a[arm]["line"]["full_mse"]:.4f}',f'{100*a[arm]["line"]["control_fpr"]:.4f}%'] for arm in exp.ARMS]),
    '<p>每一张图的原线状预测像素都被完整保留，因此线状召回不会下降。'
    '精确率仍大幅下降，是点状分支增加了大量非目标选区；这些选区也会进入Telea修复。保留权重并不等于保留最终输出质量。</p>',
    '<h2>筛选规则如何确定</h2><p>仅使用点状模型训练过的4个来源：12张损伤图和4张无新增损伤底图。'
    '预先固定9套规则（面积上限16/64/256 × 长宽比上限2/3/6），跨度≤32、填充率≥0.2。'
    '先要求保留直接合并至少70%的新增正确点状像素、底图候选率≤0.2%，再选择来源宏平均F0.5最高的一套。'
    'F0.5更重视精确率。选中后写入哈希锁定，再运行留出评估，没有按留出结果继续调规则。</p>',
    table(['规则','训练F0.5','训练底图候选率','新增正确点状像素保留','选择资格'],
          [[s['rule']['id'],f'{s["source_macro_f0_5"]:.4f}',f'{100*s["control_fpr"]:.4f}%',pct(s['retained_extra_point_tp']),
            ('通过；选中' if s['rule']==selection['rule'] else '通过') if s['eligible'] else '未通过'] for s in selection['results']]),
    '<p>选中 <b>a256_r3</b>：面积1–256、最大跨度32、长宽比≤3、填充率≥0.2。以上都在点状预测的连通组件上计算，'
    '路由函数只读取两个预测掩码，不读取真值、参考底图或文件名。</p>',
    '<h2>相对于直接合并，筛选实际改变了什么</h2>',
    table(['变化','结果'],[
        ['点状召回损失',f'{interpretation["point_recall_loss_vs_union_pp"]:.2f}个百分点'],
        ['点状精确率增加',f'{interpretation["point_precision_gain_vs_union_pp"]:.2f}个百分点'],
        ['底图候选率下降',pct(interpretation['control_fpr_reduction_vs_union'])],
        ['未注入区域MSE下降',pct(interpretation['uninjected_mse_reduction_vs_union'])],
        ['点状修复MSE增加',pct(interpretation['point_mse_relative_increase_vs_union'])]]),
    '<p>筛选有局部收益，但未达到预设25%的误改下降要求，也没有恢复原模型的线状精确率与修复质量。'
    '没有继续尝试更严的留出阈值，也没有把门槛降低后宣布通过。</p>',
    '<h2>完整的预设判定</h2>',table(['检查项','结果'],[[key,'通过' if value else '未通过'] for key,value in d['checks'].items()])]
    source_rows=[]
    for sid,item in r['per_source'].items():
        source_rows.append([sid,pct(b['per_source'][sid]['recall']),pct(u['per_source'][sid]['recall']),pct(item['recall']),
                            pct(item['precision']),f'{item["point_mse"]:.2f}',f'{item["uninjected_mse"]:.2f}'])
    body += ['<h2>全部留出来源</h2>',table(['来源','原召回','合并召回','筛选召回','筛选精确率','点状MSE','未注入MSE'],source_rows),
    '<h2>原尺寸对照图</h2><p>每格512×512，无图片缩放。第一行：输入 / 真值可视化 / 合成前底图；'
    '第二行：三组预测；第三行：对应Telea修复。点击查看原图。复用上一轮固定例图，包含成功与失败，未手工修改掩码。</p>']
    for item in boards:
        href='boards/'+Path(item['path']).name
        body.append(f'<figure><figcaption>{html.escape(item["title"])}</figcaption><a href="{href}"><img src="{href}" loading="lazy" alt="{html.escape(item["title"])}"></a></figure>')
    body += ['<h2>结果边界与下一步判断</h2><p>这是简单形状分工的有限验证。正常纹理也会产生紧凑小组件，'
    '形状规则没有充分区分损伤与图像内容。若后续研究继续，新的方案应证明它能利用周边图像内容识别这些混淆；'
    '本轮不自动扩展规则、训练选择器或修改默认检测器。</p><ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in p['limitations'])+'</ul>',
    '<h2>资源与核验</h2><p>无训练、无新增神经网络推理、无下载。复用两份既有权重及440份预测记录；'
    '原模型220条结果复用，新保存440张合并二值掩码。没有浮点分数缓存或整套输入副本。'
    '独立使用SciPy连通组件实现复核9套训练规则、660条掩码/Telea结果、来源宏平均及全部判定门槛。</p>',
    '<p><a href="protocol.json">冻结协议</a> · <a href="selection.json">训练侧选择记录</a> · <a href="analysis.json">完整指标</a> · '
    '<a href="verification.json">独立核验</a> · <a href="decision.json">判定</a> · <a href="research_recipe.json">研究组合配置</a></p>']
    style='''body{margin:0;background:#f4f6f8;color:#172b43;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1160px;margin:auto;padding:36px 24px 80px}header{padding:25px 0}.eyebrow{font-size:13px;color:#52657a}h1{font-size:33px;line-height:1.4}h2{margin-top:40px;font-size:23px}.callout{background:#e8f0f7;border-left:5px solid #3675a5;padding:20px}.note{color:#57677b;font-size:14px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}th,td{padding:10px 13px;border-bottom:1px solid #dfe5eb;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#e8edf3}figure{margin:28px 0;background:white;padding:12px}figcaption{font-weight:650;margin-bottom:8px}img{width:100%;height:auto;display:block}a{color:#1666a1}strong{display:block;margin-bottom:8px}@media(max-width:600px){main{padding:18px 12px}h1{font-size:26px}}'''
    (OUT/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>按破损类别分工对照</title><style>'+style+'</style><main>'+''.join(body)+'</main></html>',encoding='utf-8')
    exp.frozen()
    print('Report complete;8boards;bytes',sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()),flush=True)


if __name__ == '__main__':render()
