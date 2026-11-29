"""Summarize the frozen EoMT trial and record reviewed boards."""
from pathlib import Path
import json,hashlib,re
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/eomt_all250_20261115'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=read(OUT/'protocol.json');s=read(OUT/'summary.json');rr=read(OUT/'records.json');sel=read(OUT/'visual_selection.json')
    assert sha(ROOT/'scripts/evaluation/try_eomt_all250_20261115.py')==p['script_sha256']
    assert sha(ROOT/'scripts/evaluation/infer_author_eomt.py')==p['shared_inference_sha256']
    assert len(p['cases'])==264 and len(sel)==18
    notes=['边缘及右侧破损覆盖更宽，颈部等正常内容仍有误选。','跨脸白裂痕及顶部宽裂痕更连续，衣领亦有选区；仅划痕类漏掉多数粗裂痕。','暗色横向长裂纹覆盖更连续，非整条完整；部分局部误选仍在。','顶部宽白带覆盖明显比当前完整，周边亦有额外选区。','金属表面局部点状区域入选，无人工真值不能判断均为照片损伤。','砖缝和文字误选明显少，仍有零星砖面选区。','总体选区少，细碎缺陷仍难判断覆盖。','额头上方暗线大量漏检，边角磨损仅部分入选。','人像右侧大片磨损局部覆盖，其他碎痕明显漏检。','只选头发附近少数区域，密集亮痕大部分未选中。','左侧暗色磨损仅少数片段入选。','人物及棋盘亮色密集磨损几乎未覆盖。','暗色点线磨损大部分未覆盖。','机器细痕大部分漏检，底部有块状选区。','补上部分大片亮磨损，但也选入部分背景，仍未覆盖整条。','石刻下部块状选区与正常结构交织，大片磨损仍漏检。','天空暗色磨损覆盖成块，台阶暗痕大量漏检。','石刻底座正常结构被大片选中，主要暗痕未被覆盖。']
    write(OUT/'visual_review.json',{'reviewed_cases':18,'scope':'8 real full-image boards and10 material boards; scaled display qualitative AI review, not human GT or all250 visual acceptance','cases':[{'id':cid,'note':note,'board_sha256':sha(OUT/cid/'comparison.jpg')} for cid,note in zip(sel,notes)]})
    # Independently reconstruct class unions and all material confusion counts.
    lookup={r['id']:r for r in rr}
    for c in p['cases']:
        d=OUT/c['id'];rec=read(d/'record.json');pred=np.asarray(Image.open(d/'classes.png'))
        assert rec['protocol_sha256']==sha(OUT/'protocol.json') and rec['input_sha256']==sha(c['input'])
        assert rec['classes_sha256']==sha(d/'classes.png') and rec['mask_sha256']==sha(d/'mask.png')
        m=np.isin(pred,p['primary_class_ids']);assert np.array_equal(m,np.asarray(Image.open(d/'mask.png'))>0)
        if c['group']=='materials':
            v=np.asarray(Image.open(c['mask']))>0;n=(np.asarray(Image.open(c['alpha_support']))==0)&(np.asarray(Image.open(c['trusted_reference']))>0)
            assert int(np.count_nonzero(m[v]))==lookup[c['id']]['eomt']['tp']
            assert int(np.count_nonzero(m[n]))==lookup[c['id']]['eomt']['fp']
        if c['group']=='real':
            cached=ROOT/'artifacts/evaluations/mixed_windows_repair_cfg1_20261114'/c['id']
            det=read(cached/'new_detection.json');assert det['input_sha256']==sha(c['input'])
            assert det['mask_sha256']==sha(cached/'new_mask.png')
            a=np.asarray(Image.open(cached/'new_mask.png'))>0
            b=np.asarray(Image.open(ROOT/'artifacts/evaluations/detector_mixed_windows_20261114'/c['id']/'new_calibrated.png'))>0
            assert np.array_equal(a,b)
    material=[r for r in rr if r['group']=='materials'];g=s['all'];den=g['current']['positive'];normal=g['current']['normal']
    class_counts=np.sum([r['class_visible_pixels'] for r in material],axis=0).tolist()
    union_recall=100*(g['current']['tp']+g['overlap']['added_tp'])/den
    union_fpr=100*(g['current']['fp']+g['overlap']['added_fp'])/normal
    sources={source:{arm:{key:sum(r[arm][key] for r in material if r['source']==source) for key in ('tp','positive','fp','normal')} for arm in ('current','eomt','scratch')} for source in sorted({r['source'] for r in material})}
    write(OUT/'per_source.json',sources)
    write(OUT/'supplement.json',dict(visible_class_counts=class_counts,visible_predicted_clean_pct=100*class_counts[0]/den,
        all_nonclean_nonbackground_recall_ceiling_pct=100*sum(class_counts[1:16])/den,
        union_diagnostic_only=dict(recall_pct=union_recall,normal_fpr_pct=union_fpr,applied=False),
        eomt_more_hits_cases=sum(r['eomt']['tp']>r['current']['tp'] for r in material)))
    lines=['# EoMT现成检测器全量试用（2026-11-15）','','结论：作者默认整图512设置不能替换当前检测器。250素材召回显著下降；真实粗裂痕/白色缺失带有局部覆盖优势，保留为粗破损研究候选。本轮只做检测，不做修复推理、训练、阈值搜索或生产替换。','','## 设置与范围','','264次新检测：250素材（29重复照片来源，明暗各125）、6细线控制、8真实全图。当前比较器为普通/难例混合SegFormer的冻结校准掩膜。使用已有作者EoMT–DINOv3权重修订031376d0d18550a0bcc027aeab225a48441762e1，FP32作者推理，独立Transformers运行时；这是历史作者推理复现例外，不是训练精度变更。','','保留原图坐标，作者预处理内部按最长边512缩小并补边，类别分数先去补边再还原到原图；矩形坐标检查通过。当前比较器用原生512滑窗，所以这是现成流程比较，不能把差异唯一归因于模型结构，亦未测试EoMT原生分块或微调。修复主线1024约定未改变，本轮没有运行修复。','','主选区固定沿用既有作者接入类别：缺失、剥落、灰尘、划痕、毛发、污物、折痕、裂缝、穿孔；另存仅划痕结果。文字、印章、贴纸、污渍、烧灼、漏光、背景不进入主选区；类别规则在运行前冻结。已知注入的明显像素为检测正例，可信且无注入区域为正常负例，淡纹理/不可信区域另记ignored_selected。','','## 像素汇总结果','','| 范围 | 当前召回 | EoMT召回 | 当前正常误选率 | EoMT正常误选率 |','|---|---:|---:|---:|---:|']
    for name in ('all','light','dark','assessment','assessment_light','assessment_dark'):
        a=s[name]['current'];b=s[name]['eomt'];lines.append(f"| {name} | {100*a['recall']:.2f}% | {100*b['recall']:.2f}% | {100*a['normal_fpr']:.4f}% | {100*b['normal_fpr']:.4f}% |")
    a=s['line']['current_cached'];b=s['line']['eomt'];lines.append(f"| 6细线控制 | {100*a['recall']:.2f}% | {100*b['recall']:.2f}% | {100*a['normal_fpr']:.4f}% | {100*b['normal_fpr']:.4f}% |")
    lines+=['','19来源167例未参与当前阈值校准，EoMT无本地阈值选择，但都属于已反复使用的开发资料。表中不是语义准确率或修复成功率。JSON中的trusted_precision仅用明显正例与可信正常负例作分母，排除淡纹理，与历史selected_trusted精度分母不同，不可混比。', '', '## 漏检与互补性', '',f"250例只有9例EoMT命中像素比当前更多。仅划痕类别召回为{100*g['scratch']['recall']:.2f}%；使用9类相关破损后仍只有{100*g['eomt']['recall']:.2f}%。{100*class_counts[0]/den:.2f}%明显破损被判为Clean，{100*class_counts[10]/den:.2f}%被判为Staining。即把除Clean/Background外所有类别都算成破损，理论类别覆盖也仅{100*sum(class_counts[1:16])/den:.2f}%，因此不是只漏选了某一个破损类别。此项是解释性计数，没有修改正式掩膜。",'',f"EoMT独有命中134,308像素，但独有正常误选206,834像素。简单并集的离线计数将召回从35.76%增至{union_recall:.2f}%，正常误选率却从0.2064%升至{union_fpr:.4f}%。未实际合并用于修复，不能据此认为融合有净收益。",'','## 视觉结果与决定','','预定18张对照图已核看（8真实、10素材），逐例记录见visual_review.json。真实D071跨脸粗白裂痕、D038顶部宽白缺失、D021长暗裂纹的EoMT覆盖比当前连续；N081砖缝及文字误选更少。D005额头细暗线仍明显漏检。素材047/056/116/173等密集点线磨损大量漏掉；051/182有局部大片磨损收益；229/002石刻底座与正常纹理出现大片误选。','','现成默认设置未达到减少整体漏检且保留细线的目标，不替换默认检测器。真实粗破损优势仅为无GT视觉证据，尚未证明接SDXL后的修复净收益。若继续研究，应先区分缩小输入与损伤域不匹配，并针对粗裂痕验证，不能把本轮说成EoMT全部使用方式无效。当前不自动扩展分块/微调/融合或修复推理。','','## 核验与交付','','264份输出、原图和权重哈希通过，主掩膜由保存类别图独立重建，250份素材TP/FP独立重算相等，8真实当前掩膜与既有修复检测记录逐像素相同。6细线当前端复用冻结汇总；所有类别、输入来源与协议均保留。作者训练照片暴露未知；非未知素材或真实照片盲测。','','[全部264例检测对照](../artifacts/evaluations/eomt_all250_20261115/index.html) · [分组统计](../artifacts/evaluations/eomt_all250_20261115/summary.json) · [逐例记录](../artifacts/evaluations/eomt_all250_20261115/records.json)','']
    report=ROOT/'docs/eomt_all250_20261115.md';report.write_text('\n'.join(lines),encoding='utf-8')
    for v in re.findall(r'src="([^"]+)"',(OUT/'index.html').read_text(encoding='utf-8')):assert (OUT/v).is_file()
    completion=dict(status='completed_not_promoted',fresh_detections=264,reviewed_boards=18,report_sha256=sha(report),independent_material_count_checks=250,real_comparator_mask_checks=8,training=False,repair_inference=False,production_changed=False)
    write(OUT/'completion.json',completion);write(OUT/'progress.json',dict(completed=264,total=264,status='completed'))
    mainline=ROOT/'docs/research_mainline.json';d=read(mainline);d['eomt_all250_trial']=dict(completion,report='docs/eomt_all250_20261115.md',all_material_recall=g['eomt']['recall'],current_material_recall=g['current']['recall']);write(mainline,d)
    agents=ROOT/'AGENTS.md';text=agents.read_text(encoding='utf-8');entry='- EoMT pretrained trial complete (2026-11-15): `docs/eomt_all250_20261115.md`;264 fresh author FP32 whole-image512 detections (250 material/6 thin-line/8 real), pinned DINOv3 revision and geometry verified. Fixed9 related damage classes: material recall6.67% vs current mixed-window35.76%;light8.22% vs30.11%,dark4.03% vs45.37%;normalFPR0.1739% vs0.2064%.19-source recall8.72% vs37.20%,FPR0.1700% vs0.1655%. Thin-line69.97% vs96.57%,FPR2.146% vs0.0903%.86.38% visible material pixels predicted Clean;9/250 more hits.18 boards reviewed: real D071/D038/D021 coarse cracks better coverage, D005 thin misses and material misses/stone false selections persist. Author downscaled512 vs current native512 tiles, not isolated architecture test; no repair/training/promotion or auto-extension.\n\n'
    if entry not in text:agents.write_text(text.replace('# Project training conventions\n\n','# Project training conventions\n\n'+entry,1),encoding='utf-8')
    print(json.dumps(completion))
if __name__=='__main__':main()
