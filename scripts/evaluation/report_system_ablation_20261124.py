"""Render the measured system ablation tables from the matched summary."""
from system_ablation_20261124 import BASE, OUT, read
from integrated_repair_20261118 import inventory, process, PREVIOUS, im, blend, np, cv2, Image, ImageDraw

ROOT=BASE.parents[1]
LABELS={'current':'SegFormer','eomt':'EoMT','fusion':'双检测器融合'}
ARMS={'SDXL':'仅 SDXL＋LoRA','Inverse':'仅反演','Equal':'两分支各半','Hard':'局部硬选择','Smooth':'局部平滑选择'}


def visual_examples():
    board=Image.new('RGB',(5*176,6*202),'white')
    draw=ImageDraw.Draw(board)
    for number,(group,cache) in enumerate([('material_fusion','original_auto'),('thin_fusion','expanded')]):
        baseline=read(OUT/(group+'_current.json'))
        full=read(OUT/(group+'_fusion.json'))
        records=sorted((b['metrics']['Smooth']['visible']-a['metrics']['SDXL']['visible'],a['id'])
                       for a,b in zip(baseline,full) if a['metrics']['SDXL']['visible'] is not None)
        cases={c['id']:c for c in inventory(group)}
        for j,(_,cid) in enumerate([records[0],records[len(records)//2],records[-1]]):
            c=cases[cid]
            y,base,mask,gt=im(c['input']),im(c['base']),im(c['mask'],'L')>0,im(c['target'])
            first=im(c['base'].parent/'current.png')
            inv=process(y,mask,base)[1]
            with np.load(PREVIOUS/cache/(cid+'.npz')) as z:
                smooth=blend(inv,base,mask,z['plain'])
            vis=im(c['visible'],'L')>0
            true=next(r['metrics']['Smooth']['visible'] for r in full if r['id']==cid)
            assert np.isclose(((smooth[vis].astype(float)-gt[vis])**2).mean(),true)
            mass=np.abs(first.astype('int16')-smooth).mean(2).astype('float32')
            cy,cx=np.unravel_index(cv2.boxFilter(mass,-1,(176,176)).argmax(),mask.shape)
            x=int(np.clip(cx-88,0,mask.shape[1]-176)); top=int(np.clip(cy-88,0,mask.shape[0]-176))
            row=(number*3+j)*202
            for k,img in enumerate([y,first,base,smooth,gt]):
                board.paste(Image.fromarray(img[top:top+176,x:x+176]),(k*176,row))
            draw.text((2,row+177),cid+'  |  Input / SegFormer+SDXL / Fusion+SDXL / Full / Reference',fill='black')
    board.save(OUT/'comparison.jpg',quality=95)


def report():
    data=read(OUT/'summary.json')
    main=[data[k] for k in ['material_fusion/all','material_fusion/assessment','thin_fusion/all']]
    identity=data['thin_fusion/identity']
    assert [r['n'] for r in main]==[250,167,96] and identity['n']==24
    lines=['# 从检测器＋SDXL＋LoRA 起步的整套方法消融（2026-11-24）','',
           '主基线取融合前的混合窗口 SegFormer，接项目固定的 SDXL Inpainting＋全素材 LoRA。完整研究方法取冻结 SegFormer 和全量 EoMT 的原融合检测器，加反演、局部选择器和掩膜内平滑。选择器分给 SDXL 的区域仍使用同一 LoRA。观测纠正和轮廓匹配另列，便于判断附加改动是否值得保留。','',
           '所有比较共享输入、参考、LoRA、CFG=1、长边 1024、强度 0.95 和种子 42。替换检测器时允许掩膜随之变化，比较修复模块时固定同一张掩膜。对三种检测器均核对原输入、掩膜与 SDXL 输出哈希。复用已有融合检测器结果；在两套单检测器的掩膜与原尺寸候选上执行反演、固定混合、硬选择和平滑。没有新增训练和扩散采样。','',
           '## 检测与修复交叉对照','',
           '可见破损 MSE 逐例等权，可信正常区 MAE 用于观察误修，两者越低越好。167 例来自原 250 例中未参与检测阈值校准的 19 个来源。扩展 96 例覆盖 24 个来源，24 张无新增破损对照单列。','',
           '| 检测器 | 修复器 | 原素材 250 MSE | 其中 167 MSE | 扩展 96 MSE | 原素材正常 MAE | 扩展正常 MAE | 24 张正常对照 MAE |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for det,label in LABELS.items():
        for arm,desc in ARMS.items():
            key=det+'/'+arm
            values=[f"{r['means']['visible'][key]:.2f}" for r in main]
            values += [f"{r['means']['normal'][key]:.6f}" for r in [main[0],main[2],identity]]
            lines.append('| '+' | '.join([label,desc]+values)+' |')
    lines+=['','## 哪一步贡献了多少','',
            '每项为前者减后者的可见 MSE，负值表示前者更好。区间按照片来源配对重采样 10,000 次；同一照片不同素材始终一起抽取。逐项差值依赖所固定的另一环节。','',
            '| 对照 | 原素材 250 差值 [95% 区间] | 其中 167 | 扩展 96 |','|---|---:|---:|---:|']
    pairs=[('完整方法相对主基线','fusion/Smooth','current/SDXL'),
           ('仅换融合检测器，固定 SDXL','fusion/SDXL','current/SDXL'),
           ('仅换融合检测器，固定完整修复','fusion/Smooth','current/Smooth'),
           ('融合相对单 EoMT，固定完整修复','fusion/Smooth','eomt/Smooth'),
           ('完整修复相对仅 SDXL，固定融合','fusion/Smooth','fusion/SDXL'),
           ('完整修复相对仅反演，固定融合','fusion/Smooth','fusion/Inverse'),
           ('硬选择相对固定各半','fusion/Hard','fusion/Equal'),
           ('平滑相对硬选择','fusion/Smooth','fusion/Hard'),
           ('另加观测纠正','fusion/Combined','fusion/Smooth'),
           ('在纠正上另加轮廓','fusion/CombinedContour','fusion/Combined')]
    for label,x,y in pairs:
        contrasts=[r['contrasts']['visible'][x+' minus '+y] for r in main]
        lines.append('| '+label+' | '+' | '.join(f"{c['delta']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}]" for c in contrasts)+' |')
    lines+=['','## 亮暗损伤与误修','',
            '| 数据 | 色调 | 主基线 MSE → 完整方法 | 正常 MAE → 完整方法 |','|---|---|---:|---:|']
    for group,label in [('material_fusion','原素材'),('thin_fusion','扩展细痕')]:
        for tone,name in [('light','亮'),('dark','暗')]:
            r=data[group+'/'+tone]['means']
            lines.append(f"| {label} | {name} | {r['visible']['current/SDXL']:.2f} → {r['visible']['fusion/Smooth']:.2f} | {r['normal']['current/SDXL']:.6f} → {r['normal']['fusion/Smooth']:.6f} |")
    lines+=['','扩展细痕、原素材和无新增破损组使用项目已有开发照片，属于已知素材上的配对结果。实拍缺少干净参考，D038 宽白带漏检和 D021 残裂仍是已知失败。旧版与新版 LoRA、红标检测微调、22 个难例、选择器空间权重、给定掩膜诊断和去灰已分别有配对报告。LoRA 是本表基线的固定部分。','',
            '[逐项均值、正常区差值和来源区间](../artifacts/evaluations/system_ablation_20261124/summary.json) · [固定比例及选择器内部对照](selector_location_ablation_20261121.md) · [给定掩膜与真实图](integrated_repair_20261118.md) · [LoRA 版本对照](all_materials_cfg1_20261112.md) · [真实红标](real_red_fusion_20261118.md) · [难例](hard22_fusion_20261119.md)']
    lines+=['','## 结论','',
            '原素材 250 例中，完整方法比主基线的可见误差低 32.2%，正常区 MAE 同时下降。按先换检测、再换修复的顺序，误差分别下降 192.80 和 89.54。在 19 个评估来源上两步的方向也一致。单独拿掉平滑，在原素材和扩展细痕上均会退步；硬选择相对固定各半的差值区间均跨零。','',
            '扩展细痕的完整方法较主基线平均降低 12.4%，来源区间跨零。固定完整修复，单 SegFormer 掩膜的破损 MSE 为 462.60，融合掩膜为 473.70；两者可信正常区 MAE 分别为 0.006788 和 0.001435。细痕覆盖和正常区保护之间有取舍。原素材最大退步案例 tex148 的复杂纹理被改成平滑暗斑，扩展案例 000090 的深色横痕在完整方法下仍可见。']
    visual_examples()
    lines+=['','按完整方法相对主基线的逐例 MSE 差，分别从原素材和扩展组取收益最大、中位和退步最大各一例。局部按两输出差异选取。每行从左至右是输入、主基线、仅换检测融合、完整方法、干净参考。','',
            '![六例配对局部图](../artifacts/evaluations/system_ablation_20261124/comparison.jpg)']
    (ROOT/'docs/system_ablation_20261124.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    report()
