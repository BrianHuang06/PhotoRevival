"""Verify the bounded diagnosis and render paired detector evidence."""
from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from photo_revival.training.supervision_lora_trainer import read, write, sha
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from scripts.diagnostics.diagnose_detector_materials_20261112_v2 import IDS, counts, total, arr
from scripts.data.build_mixed_damage_diagnostic import line_layer, apply_layer

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/detector_diagnosis_20261112'
AUDIT=ROOT/'artifacts/evaluations/detector_materials_20261112'

def main():
    torch.set_num_threads(4)
    p=read(OUT/'protocol_v2.json'); amendment=read(OUT/'amendment_v2.json')
    assert sha(ROOT/'scripts/diagnostics/diagnose_detector_materials_20261112_v2.py')==p['script_sha256']
    assert sha(OUT/'protocol.json')==amendment['original_protocol_sha256']
    for n,h in amendment['completed_outputs'].items(): assert sha(OUT/n)==h
    assert read(OUT/'verification.json')['passed']
    cfg=ROOT/read(ROOT/'configs/research_method_lock.json')['detector_config']
    assert sha(cfg)==p['detector_config_sha256']
    c=read(cfg);assert sha(c['checkpoint'])==c['checkpoint_sha256']
    controls=read(OUT/'controls.json');s=read(OUT/'control_summary.json');grid=read(OUT/'threshold_sweep.json')
    assert len(controls)==30 and len(read(OUT/'input_checks.json'))==6
    for arm in s: assert total([r for r in controls if r['arm']==arm])==s[arm]
    prior=read(AUDIT/'summary.json')['counts']
    assert grid['0.1']['tp']==prior['tp'] and grid['0.1']['normal_fp']==prior['hit_normal']
    assert grid['0.1']['positive']==prior['tp']+prior['fn']
    rows={r['id']:r for r in read(ROOT/'artifacts/evaluations/all_textures1024_20261112/evaluation_cases.json')}
    detector=NativeZooScratchDetector(cfg,'cuda')
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    pages=[]; verified=[]
    for cid in IDS:
        r=rows[cid];vis=arr(r['mask'],'L')>0;trust=arr(r['trusted_reference'],'L')>0
        normal=(arr(r['alpha_support'],'L')==0)&trust
        _,x,y=max((int(vis[y:y+512,x:x+512].sum()),x,y) for x in [0,256,512] for y in [0,256,512])
        clean=arr(r['target'])[y:y+512,x:x+512];material=arr(r['input'])[y:y+512,x:x+512];valid=trust[y:y+512,x:x+512]
        alpha,paint,_=line_layer({'line_seed':2026111200+IDS.index(cid)})
        line=apply_layer(clean,alpha,paint)
        lv=(np.abs(line.astype('int16')-clean.astype('int16')).max(2)>=24)&(alpha>0)&valid
        board=Image.new('RGB',(1536,1140),'#ffffff');draw=ImageDraw.Draw(board)
        for idx,(name,a,label,n,title) in enumerate([
            ('material_crop',material,vis[y:y+512,x:x+512],normal[y:y+512,x:x+512],'用户素材'),
            ('historical_lines',line,lv,(alpha==0)&valid,'历史细线生成方式')]):
            score=detector.detect_with_details(a).score;pred=score>=.1
            cc=counts(score,label,n,valid);original=next(v for v in controls if v['id']==cid and v['arm']==name)
            assert all(cc[k]==original[k] for k in cc)
            overlay=a.copy()
            for mask,color in [(label&~pred,(255,35,35)),(label&pred,(30,225,70)),(pred&n,(30,90,255))]:
                overlay[mask]=np.rint(a[mask]*.3+np.asarray(color)*.7).astype('uint8')
            yy=idx*570
            titles=[title+'：输入',f"检测选区：覆盖 {cc['tp']/cc['positive']:.2%}",'红=漏检 绿=命中 蓝=未注入区误选']
            for col,im in enumerate([a,np.repeat((pred*255).astype('uint8')[...,None],3,2),overlay]):
                draw.text((col*512+8,yy+8),titles[col],fill='black',font=font)
                board.paste(Image.fromarray(im),(col*512,yy+42))
            Image.fromarray((pred*255).astype('uint8')).save(OUT/cid/(name+'_detected.png'))
        board.save(OUT/cid/'comparison.jpg',quality=94)
        pages.append(f'<h2>{cid}</h2><img src="{cid}/comparison.jpg" style="max-width:100%">')
        verified.append(cid)
    html='<!doctype html><meta charset="utf-8"><title>检测器漏检诊断</title><h1>相同背景：素材破损与历史细线</h1><p>六例诊断子集。红色漏检、绿色命中、蓝色可信未注入区域误选；不是独立实拍测试。下排旧式细线只用于对照，不用于新增训练或修复数据。</p>'+''.join(pages)
    (OUT/'index.html').write_text(html,encoding='utf-8')
    for cid in IDS: assert (OUT/cid/'comparison.jpg').is_file()
    refs=['src/photo_revival/native_zoo_detection.py','src/photo_revival/line_method_models.py','scripts/training/pilot_normal_texture_20261102.py','scripts/training/pilot_native_point_coverage.py','scripts/data/build_mixed_damage_diagnostic.py','artifacts/evaluations/normal_texture_pilot_20261102/protocol.json']
    write(OUT/'evidence_verification.json',dict(passed=True,controls_reaggregated=30,paired_counts_reproduced=12,original_threshold_outputs_unchanged=True,original_audit_baseline_equal=True,detector_checkpoint_unchanged=True,source_hashes={r:sha(ROOT/r) for r in refs},finalizer_sha256=sha(__file__),gallery_cases=verified))
    print(json.dumps({'verified':True,'historical_line_recall':s['historical_lines']['recall'],'material_crop_recall':s['material_crop']['recall']}))

if __name__=='__main__':main()
