"""Inference-only capability diagnosis; hand regions are not detector labels."""
from pathlib import Path
import sys, time, json, shutil, argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/evaluation')]
from evaluate_sdxl_legacy_repro_20261110 import read,write,sha,picture
OUT=ROOT/'artifacts/evaluations/sdxl_fill_diagnostic_20261110'
OLD=ROOT/'artifacts/evaluations/sdxl_legacy_repro_20261110'
ARMS={'manual256':(256,.4,10,'diagnostic'), 'manual1024_low':(1024,.4,10,'diagnostic'),
      'auto1024_high':(1024,.95,30,'auto'), 'manual1024_high':(1024,.95,30,'diagnostic')}
LABELS={'original':'原图','auto256':'自动掩膜 / 旧256', 'manual256':'诊断掩膜 / 256',
 'manual1024_low':'诊断掩膜 / 1024低强度','auto1024_high':'自动掩膜 / 1024高强度',
 'manual1024_high':'诊断掩膜 / 1024高强度','restricted':'同一生成 / 仅自动选区写回','raw':'生成原始结果（未保护选区外）'}

def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 rows={r['id']:r for r in read(OLD/'real_cases.json')}
 specs={
 'D038':dict(polygons=[[(.035,.198),(.30,.201),(.46,.167),(.54,.172),(.73,.124),(.85,.133),(1,.194),(1,.229),(.83,.172),(.73,.159),(.54,.225),(.46,.214),(.30,.248),(.11,.25),(.035,.24)],[(.105,.21),(.139,.21),(.149,.378),(.118,.381)]],lines=[],description='上方宽白色缺口及其左侧竖直分支；不声称覆盖整张照片全部损伤'),
 'D071':dict(polygons=[[(.925,.05),(1,.07),(1,.34),(.93,.27)],[(.90,.72),(1,.72),(1,.94),(.94,1),(.84,1),(.94,.86)]],lines=[([(.0,.445),(.18,.413),(.32,.38),(.48,.345),(.65,.302),(.81,.26),(.97,.20)],.045)],description='横穿眉眼的裂痕及右侧边缘缺损；其他裂痕沿用自动掩膜'),
 'D072':dict(polygons=[[(0,0),(.24,0),(.235,.115),(.135,.20),(.015,.19)]],lines=[([(.02,.27),(.13,.23),(.23,.24),(.32,.32),(.44,.43),(.48,.51)],.026),([(.43,.46),(.49,.63),(.54,.83),(.60,.99)],.027),([(.35,.86),(.47,.89),(.56,.94),(.75,.96)],.035)],description='左上剥落及指定跨面部/胸前裂痕；保留原图供核对，不作为精确真值')}
 cases=[]
 for name,spec in specs.items():
  row=rows[name];folder=OUT/name;folder.mkdir(exist_ok=True)
  im=picture(row['input']);auto=picture(row['mask'],'L');w,h=im.size
  add=Image.new('L',im.size);draw=ImageDraw.Draw(add)
  for poly in spec['polygons']:draw.polygon([(round(x*w),round(y*h)) for x,y in poly],fill=255)
  for pts,width in spec['lines']:draw.line([(round(x*w),round(y*h)) for x,y in pts],fill=255,width=max(3,round(width*min(w,h))),joint='curve')
  # Small explicit safety margin around assistant-defined regions; auto mask stays frozen.
  margin=max(1,round(min(w,h)*.008));add=add.filter(ImageFilter.MaxFilter(2*margin+1))
  diag=Image.fromarray(np.maximum(np.asarray(auto),np.asarray(add)))
  im.save(folder/'original.png');auto.save(folder/'auto.png');add.save(folder/'added_region.png');diag.save(folder/'diagnostic.png')
  for tag,mask in [('auto',auto),('diagnostic',diag)]:
   overlay=np.array(im).copy();sel=np.asarray(mask)>0;overlay[sel]=(overlay[sel]*.5+np.array([255,25,25])*.5).astype('uint8');Image.fromarray(overlay).save(folder/(tag+'_overlay.png'))
  record=read(OLD/'real'/name/'42/base.json');assert sha(record['output'])==record['output_sha256'];assert sha(row['input'])==record['input_sha256'];assert sha(row['mask'])==record['mask_sha256']
  shutil.copy2(record['output'],folder/'auto256.png')
  cases.append(dict(id=name,description=spec['description'],specification=spec,input_sha256=sha(folder/'original.png'),auto_sha256=sha(folder/'auto.png'),diagnostic_sha256=sha(folder/'diagnostic.png'),auto_fraction=float((np.asarray(auto)>0).mean()),diagnostic_fraction=float((np.asarray(diag)>0).mean()),cached_baseline=record))
 write(OUT/'protocol.json',dict(base_model='D:/PhotoRevivalData/models/sdxl-inpainting-0.1',lora=None,precision='fp16 historical inference; no training',seed=42,guidance_scale=7.5,prompt='restored old photo, repaired, clean, no scratches',arms=ARMS,cases=cases,limits=['assistant-defined diagnostic regions, not ground truth or detector output','targeted coverage, not exhaustive damage labels','high setting changes strength and steps together, cannot isolate either','1024 upsamples small portrait sources, adds no actual source detail','no clean ground truth; no quantitative restoration accuracy claim']))
 print('Prepared',[(r['id'],r['auto_fraction'],r['diagnostic_fraction']) for r in cases],flush=True)

def infer():
 import torch
 from photo_revival.two_stage_restoration import TwoStageRestorationPipeline
 from photo_revival import restoration_inputs as inp
 p=read(OUT/'protocol.json');protocol_sha=sha(OUT/'protocol.json')
 runner=TwoStageRestorationPipeline(p['base_model'],device='cuda');runner.load_sdxl();runner.sdxl_pipe.set_progress_bar_config(disable=True);runner.sdxl_pipe.unet.eval()
 assert not getattr(runner.sdxl_pipe.unet,'peft_config',None)
 start=time.monotonic();completed=0
 try:
  for case in p['cases']:
   folder=OUT/case['id'];original=picture(folder/'original.png');auto=picture(folder/'auto.png','L')
   for arm,(size,strength,steps,maskname) in ARMS.items():
    dest=folder/(arm+'.json')
    if dest.exists():
     r=read(dest);assert r['protocol_sha256']==protocol_sha and sha(folder/(arm+'.png'))==r['output_sha256'];completed+=1;continue
    mask=picture(folder/(maskname+'.png'),'L');work,fitted=inp.prepare_working_image(original,size);wm=inp.mask_to_working(mask,fitted,work.size)
    calls=[];tick=time.monotonic();torch.cuda.reset_peak_memory_stats()
    def hook(module,args,output):
     value=output[0] if isinstance(output,tuple) else output.sample
     assert torch.isfinite(value).all();calls.append(str(value.dtype))
     write(OUT/'status.json',dict(completed=completed,total=12,id=case['id'],arm=arm,step=len(calls),expected_steps=int(steps*strength),seconds=time.monotonic()-start))
    handle=runner.sdxl_pipe.unet.register_forward_hook(hook)
    try:
     with torch.inference_mode():raw=runner._run_sdxl(work,wm,p['prompt'],strength,42,7.5,steps)
    finally:handle.remove()
    assert len(calls)==int(steps*strength)
    projected=inp.to_original(inp.composite_writeback(raw,work,wm),fitted,original.size)
    final=inp.composite_writeback(projected,original,mask)
    x=np.asarray(original);z=np.asarray(final);m=np.asarray(mask)>0
    assert np.array_equal(x[~m],z[~m])
    raw.save(folder/(arm+'_raw_work.png'));inp.to_original(raw,fitted,original.size).save(folder/(arm+'_raw.png'));final.save(folder/(arm+'.png'))
    if arm=='manual1024_high':
     # Same generated image and working composite; ONLY final writeback changes.
     inp.composite_writeback(projected,original,auto).save(folder/'restricted.png')
    write(dest,dict(protocol_sha256=protocol_sha,output_sha256=sha(folder/(arm+'.png')),seconds=time.monotonic()-tick,actual_steps=len(calls),working_size=work.size,outside_mask_changed=0,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,unet_dtypes=sorted(set(calls))))
    completed+=1;print(case['id'],arm,len(calls),round(time.monotonic()-tick,1),flush=True)
 finally:runner.cleanup()
 write(OUT/'completion.json',dict(completed=completed,seconds=time.monotonic()-start,training=False))

def report():
 font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20);sections=[]
 for case in read(OUT/'protocol.json')['cases']:
  folder=OUT/case['id']
  groups=[('main',['original','auto256','manual1024_high']),('mask_effect',['original','auto1024_high','manual1024_high']),('scale_strength',['manual256','manual1024_low','manual1024_high']),('writeback',['original','manual1024_high','restricted'])]
  for name,arms in groups:
   sheet=Image.new('RGB',(1500,660),'#f7f6f1');d=ImageDraw.Draw(sheet)
   for i,arm in enumerate(arms):
    im=picture(folder/(arm+'.png'));scale=min(480/im.width,600/im.height);im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS);sheet.paste(im,(i*500+(500-im.width)//2,50+(600-im.height)//2));d.text((i*500+8,10),LABELS[arm],font=font,fill='#222222')
   sheet.save(folder/(name+'.jpg'),quality=96)
  body=f'<section><h2>{case["id"]}</h2><p>{case["description"]}</p>'
  for name,_ in groups:body+=f'<a href="{case["id"]}/{name}.jpg"><img src="{case["id"]}/{name}.jpg"></a>'
  body+='<p>原尺寸完整结果：'+' | '.join(f'<a href="{case["id"]}/{a}.png">{LABELS[a]}</a>' for a in ['original','auto256',*ARMS,'restricted'])+'</p>'
  body+='<details><summary>掩膜与未合成原始生成结果</summary>'
  for key in ['auto_overlay','diagnostic_overlay','manual1024_high_raw']:
   body+=f'<p>{key}</p><a href="{case["id"]}/{key}.png"><img src="{case["id"]}/{key}.png"></a>'
  body+='</details></section>';sections.append(body)
 review=read(OUT/'visual_review.json')['conclusion'] if (OUT/'visual_review.json').exists() else '推理完成，视觉复核中。'
 page='<meta charset="utf-8"><title>SDXL 大缺损能力诊断</title><style>body{font:17px system-ui;margin:24px;background:#f7f6f1}section{background:white;padding:16px;margin:20px 0}img{max-width:100%;max-height:950px;object-fit:contain}p{max-width:1200px}</style><h1>未微调原版 SDXL：缺损覆盖与生成能力诊断</h1><p>'+review+'</p><p>三张真实照片，seed42，CFG7.5，FP16推理，无LoRA、无增强。低强度：0.4 / 10计划步（4实际步）；高强度：0.95 / 30计划步（28实际步）。诊断掩膜由助手根据指定破损补充，绝非自动检测成果或精确真值。1024对小尺寸人像是放大，不增加原始信息。没有干净真值，不声称恢复了真实缺失细节。</p>'+''.join(sections)
 (OUT/'index.html').write_text(page,encoding='utf-8')
 import re
 for rel in re.findall(r'(?:href|src)="([^"]+)"',page):assert (OUT/rel).is_file()
 write(OUT/'delivery.json',dict(all_links_exist=True,full_photos=True,cases=3,new_inferences=12))

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','infer','report']);a=ap.parse_args();globals()[a.action]()
