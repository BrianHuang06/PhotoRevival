"""Close the fixed local proposal probe without claiming a correct-mask upper bound."""
from pathlib import Path
import json
import hashlib
import shutil
import cv2
import numpy as np
from PIL import Image
from scripts.diagnostics.local_abrasion_repair_probe import ROOT,OUT,PRIOR,ROI,RECIPES,proposal


def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def main():
    assert not (OUT/'completion.json').exists()
    p=read(OUT/'protocol.json');r=read(OUT/'results.json')
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text()
    assert sha(ROOT/'scripts/diagnostics/local_abrasion_repair_probe.py')==p['script_sha256']
    image=np.array(Image.open(PRIOR/'input.png'));gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    a,b,c,d=ROI;details=[]
    for name,k in RECIPES.items():
        mask=np.array(Image.open(OUT/f'{name}_mask.png'))
        assert np.array_equal(mask,proposal(image,k))
        resp=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
        raw=(resp>=16)[b:d,a:c]
        fraction=float((mask[b:d,a:c]>0).mean())
        details.append(dict(recipe=name,raw_candidate_fraction=float(raw.mean()),expanded_candidate_fraction=fraction,
            positive_pixels=int((mask>0).sum()),roi_pixels=raw.size))
        for method in ['telea','A']:
            out=np.array(Image.open(OUT/f'{name}_{method}.png'))
            assert np.array_equal(out[mask==0],image[mask==0])
            if method=='telea': assert np.array_equal(out,cv2.inpaint(image,mask,3,cv2.INPAINT_TELEA))
        assert not np.any(mask[:b]) and not np.any(mask[d:]) and not np.any(mask[:,:a]) and not np.any(mask[:,c:])
    findings=dict(status='completed_no_usable_improvement_proposal_failure',
        conclusion='两套固定局部亮痕提议过度覆盖，修复后产生大面积平滑色块。A在相同范围下也没有可见补救。停止本次两套配方，不推广。',
        intervention='仅在用户指出的左侧观察窗内用形态学局部亮差自动提议；并非神经检测器改善，也不是正确损伤掩码。窗外原图硬保留，脸部未改不构成自动保护能力的证据。',
        measurements=details,
        observations={'fine_left_and_detail':'白痕减少的同时，背景被大量平滑多边形斑块替代；A叠加细碎纹理但保留明显色块，不能称为真实结构恢复。',
            'broad_left_and_detail':'几乎整块被修补，Telea产生更大的平滑区域与扇形接缝；A同样保留块状失真。',
            'full':'完整照片左侧出现明显矩形范围内的人工填补痕迹，两种配方都不优于保留原图。'},
        attribution='局部亮差把照片细颗粒、纹理和损伤一起选中，1像素扩展又使候选趋近整窗。当前两套规则未实现损伤与内容分离；只支持否定这两套固定设置，不能否定所有传统提取方法。',
        unresolved='准确定位后的真实修复上限仍未测得。本轮掩码过宽，不能用失败结果证明正确掩码下Telea或A也无法修复，更不能说原始照片不可修。',
        prior_evidence={'path':'artifacts/evaluations/oracle_repair_diagnostic_20260917/findings.md',
            'reading':'已有受控合成纹理实验中，已知范围配合不扩展Telea有明显收益；但那不是本张真实图，不能把结果当本图上限。'},
        next_action='停止在这张图上继续扫亮度、阈值或扩大范围。下一项应先复核已有磨损训练数据与模型的对应失败，确定能区分磨损和正常颗粒的新证据后再冻结训练试验；当前不自动启动训练。',
        process_lesson='后续先检查候选范围和原图叠图；本次近全窗覆盖应在修复推理前被识别，避免用错误范围比较修复器。',
        scope='一张已观察真实照片、固定左窗、两套自动规则、两种固定修复。助手非盲目视，没有干净参考、像素准确率或保真提升量化。',
        training_updates=0,repair_network_calls=6,detector_network_calls=0,product_default_changed=False)
    write(OUT/'findings.json',findings)
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>左侧磨损局部修复对照</title><style>body{font:17px/1.7 system-ui;max-width:1240px;margin:32px auto;padding:0 18px;background:#faf9f6;color:#263342}img{max-width:100%}section{background:white;padding:18px;margin:20px 0}td,th{padding:8px;border-bottom:1px solid #ddd}</style><h1>左侧磨损：局部范围 × 修复方法</h1>'
    page+='<p><strong>'+findings['conclusion']+'</strong></p><p>'+findings['intervention']+'</p>'
    page+='<table><tr><th>固定配方</th><th>扩展前占观察窗</th><th>扩展1像素后占观察窗</th></tr>'
    for v in details: page+=f'<tr><td>{v["recipe"]}</td><td>{v["raw_candidate_fraction"]:.2%}</td><td>{v["expanded_candidate_fraction"]:.2%}</td></tr>'
    page+='</table><p>这些数字是候选范围占比，不是损伤召回率。两套范围均不作为标注或训练标签。</p>'
    for title,file in [('整图对照','full_comparison.png'),('细尺度提议：局部细节','fine_detail.png'),('细尺度提议：范围及两种修复','fine_left.png'),('宽尺度提议：范围及两种修复','broad_left.png'),('宽尺度提议：局部细节','broad_detail.png')]:
        page+=f'<section><h2>{title}</h2><img src="{file}" alt="{title}"></section>'
    for key in ['attribution','unresolved','next_action','scope']:page+='<p>'+findings[key]+'</p>'
    (OUT/'index.html').write_text(page+'</html>',encoding='utf8')
    statepath=ROOT/'docs/scratch_detector_iteration.json';timeline=ROOT/'docs/scratch_detection.md'
    for source in [statepath,timeline]:shutil.copy2(source,OUT/('before_'+source.name))
    state=read(statepath);rel=OUT.relative_to(ROOT).as_posix()
    state['last_completed_diagnostic']=dict(id=OUT.name,status=findings['status'],completed_date='2026-10-29',report=rel+'/index.html',decision_record=rel+'/findings.json',verification=rel+'/verification.json',real_photos=1,training_updates=0,model_inference_calls=6,product_default_changed=False)
    state['repair_first_priority'].update(status='local_brightness_proposal_failed_real_damage_localization_unresolved',evidence=rel+'/findings.json',reason=findings['conclusion'],next_action=findings['next_action'])
    write(statepath,state)
    with timeline.open('a',encoding='utf8') as f:
        f.write('\n\n## 2026-10-29：左侧磨损局部自动提议与同范围修复\n\n'+findings['conclusion']+'\n\n'+findings['intervention']+'\n\n')
        for v in details:f.write(f'{v["recipe"]}扩展前选中{v["raw_candidate_fraction"]:.2%}，1像素扩展后{v["expanded_candidate_fraction"]:.2%}。\n\n')
        f.write(findings['attribution']+'\n\n'+findings['unresolved']+'\n\n'+findings['next_action']+' 无训练、无新标注、无默认替换；A仅6次CPU分块调用。完整证据：`'+rel+'/index.html`、`findings.json`、`verification.json`。\n')
    from html.parser import HTMLParser
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for name,value in attrs:
                if name in ('src','href'):assert (OUT/value).is_file()
    Links().feed(page)
    write(OUT/'verification.json',dict(status='passed',automatic_masks_reconstructed=2,telea_exact_replays=2,
        outside_mask_preserved_outputs=4,outside_roi_preserved_outputs=4,protocol_and_runner_hashes_unchanged=True,
        proposal_pre_and_post_expansion_counts_recomputed=True,html_local_assets_exist=True,
        visually_inspected=['fine_left.png','fine_detail.png','broad_left.png','broad_detail.png','full_comparison.png'],
        output_sha256={f.name:sha(f) for f in OUT.glob('*.png')}))
    assert sum(f.stat().st_size for f in OUT.iterdir())<40000000
    write(OUT/'completion.json',dict(status='completed_failed_candidate_not_promoted',findings_sha256=sha(OUT/'findings.json'),verification_sha256=sha(OUT/'verification.json'),report='index.html'))
    print(json.dumps(details))


if __name__=='__main__':main()
