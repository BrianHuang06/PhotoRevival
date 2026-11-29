"""Restore the supplied real photograph with the project's v3 LoRA and v4 detector."""
from __future__ import annotations
import argparse,gc,hashlib,json,math,os,shutil,sys,time
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import cv2,numpy as np,psutil
from PIL import Image,ImageDraw,ImageFilter,ImageFont,ImageOps

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts/evaluation'))
from photo_revival import learned_scratch_detection as detector
from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
import scratch_candidate_verifier as candidate

OUT=ROOT/'artifacts/restorations/user_20260917_da577068_lora_v3'
INPUT=OUT/'input.jpg'
BASE=ROOT/'models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1'
LORA=ROOT/'models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909/final'
DETECTOR_RUN=ROOT/'artifacts/evaluations/v4_general_damage_segmentation_fp32_20260917'
DETECTOR_CKPT=DETECTOR_RUN/'decoder_step300.pt'
THRESHOLD=.4

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def open_rgb(path):
    with Image.open(path) as im:return ImageOps.exif_transpose(im).convert('RGB')

def verify():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for path,digest in p['dependencies'].items():assert sha(path)==digest,f'Changed dependency: {path}'
    return p

def generate_mask():
    import torch
    assert INPUT.is_file() and not (OUT/'protocol.json').exists()
    assert read(DETECTOR_RUN/'audit.json')['status']=='passed'
    deps=[Path(__file__),INPUT,DETECTOR_CKPT,DETECTOR_RUN/'protocol.json',DETECTOR_RUN/'audit.json',Path(detector.__file__),detector.CHECKPOINT,Path(candidate.__file__),ROOT/'src/photo_revival/two_stage_restoration.py',LORA/'adapter_model.safetensors',LORA/'adapter_config.json',LORA/'photo_revival_adapter.json']
    p={'experiment':OUT.name,'input':str(INPUT),'input_sha256':sha(INPUT),'detector':{'checkpoint':str(DETECTOR_CKPT),'threshold':THRESHOLD,'inference':'max(original,inverted), full image, no manual mask or ROI'},'repair':{'base':str(BASE),'lora':str(LORA),'seed':42,'strength':.55,'steps':30,'guidance':7.5,'working_long_side':1024,'swinir':False,'stage2':False,'prompt':'restored historical photograph of two people, repaired emulsion damage and stains, preserve identity and composition, natural sepia tone, photographic detail'},'dependencies':{str(x):sha(x) for x in deps}}
    write(OUT/'protocol.json',p);(OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'),encoding='ascii')
    image=open_rgb(INPUT);g=np.asarray(image.convert('L'),np.uint8)
    detector._load_model.cache_clear();model,provenance=detector._load_model();model.cpu().float().eval().requires_grad_(False)
    state=torch.load(DETECTOR_CKPT,map_location='cpu',weights_only=True);assert state['base_sha256']==provenance['weights_sha256'];params=dict(model.named_parameters())
    with torch.no_grad():
        for name,value in state['trainable_state'].items():params[name].copy_(value)
    a,b=candidate.predict(model,g);prob=np.maximum(a,b);np.savez_compressed(OUT/'damage_probability.npz',probability=prob)
    coverages={}
    for threshold in (.3,.4,.5,.6):
        mask=prob>=threshold;coverages[str(threshold)]=float(mask.mean());Image.fromarray(mask.astype(np.uint8)*255).save(OUT/f'mask_{threshold:.1f}.png')
    selected=Image.open(OUT/'mask_0.4.png').convert('L');red=Image.new('RGB',image.size,'#ed3151');overlay=Image.composite(Image.blend(image,red,.55),image,selected);overlay.save(OUT/'mask_overlay.png')
    write(OUT/'mask_record.json',{'status':'complete','coverage_by_threshold':coverages,'selected_threshold':THRESHOLD,'selected_pixels':int((prob>=THRESHOLD).sum()),'image_pixels':int(prob.size),'probability_min':float(prob.min()),'probability_max':float(prob.max())})
    write(OUT/'status.json',{'status':'mask_ready'})
    print(json.dumps(read(OUT/'mask_record.json'),indent=2),flush=True)

def restore():
    import threading,torch
    p=verify();assert read(OUT/'status.json')['status']=='mask_ready';assert torch.cuda.is_available()
    if psutil.virtual_memory().available<10*2**30:raise RuntimeError('Less than 10 GiB available RAM before SDXL load')
    if shutil.disk_usage(OUT).free<4*2**30:raise RuntimeError('Less than 4 GiB free disk')
    source=open_rgb(INPUT);writeback=Image.open(OUT/'mask_0.4.png').convert('L');radius=math.ceil(4*max(source.size)/512);generation=writeback.filter(ImageFilter.MaxFilter(radius*2+1));generation.save(OUT/'generation_mask.png')
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.9,0);torch.cuda.reset_peak_memory_stats();process=psutil.Process();resource={'min_available_ram_GiB':psutil.virtual_memory().available/2**30,'max_process_rss_GiB':0.};stop=threading.Event()
    def monitor():
        while not stop.wait(.5):resource['min_available_ram_GiB']=min(resource['min_available_ram_GiB'],psutil.virtual_memory().available/2**30);resource['max_process_rss_GiB']=max(resource['max_process_rss_GiB'],process.memory_info().rss/2**30)
    thread=threading.Thread(target=monitor,daemon=True);thread.start();started=time.perf_counter();pipe=None
    try:
        pipe=Pipeline(str(BASE),str(LORA),device='cuda');pipe.load_sdxl();working,fitted=Pipeline._prepare_working_image(source,p['repair']['working_long_side']);workmask=Pipeline._mask_to_working(generation,fitted,working.size);workmask.save(OUT/'generation_mask_working.png');working.save(OUT/'working_input.png')
        raw=pipe.stage1_repair(working,workmask,prompt=p['repair']['prompt'],strength=p['repair']['strength'],seed=p['repair']['seed'],guidance_scale=p['repair']['guidance'],num_inference_steps=p['repair']['steps']);raw.save(OUT/'raw_working_output.png')
        projected=Pipeline._to_original(raw,fitted,source.size);final=Image.composite(projected,source,writeback);final.save(OUT/'restored.png')
    finally:
        stop.set();thread.join();
        if pipe is not None:pipe.cleanup()
        gc.collect();torch.cuda.empty_cache()
    src=np.asarray(source);dst=np.asarray(Image.open(OUT/'restored.png').convert('RGB'));mask=np.asarray(writeback)>0;changed=np.any(src!=dst,axis=2);assert not np.any(changed&~mask)
    runtime={'status':'complete','seconds':time.perf_counter()-started,'mask_coverage':float(mask.mean()),'changed_coverage':float(changed.mean()),'outside_mask_changed_pixels':int((changed&~mask).sum()),'peak_gpu_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,'peak_gpu_reserved_GiB':torch.cuda.max_memory_reserved()/2**30,**resource,'downloads':False,'restored_sha256':sha(OUT/'restored.png')}
    write(OUT/'runtime.json',runtime);write(OUT/'status.json',{'status':'restored'});print(json.dumps(runtime,indent=2),flush=True)

def report():
    verify();assert read(OUT/'status.json')['status']=='restored';source=open_rgb(INPUT);overlay=open_rgb(OUT/'mask_overlay.png');result=open_rgb(OUT/'restored.png');font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',24);tw,th,lh=520,400,42;canvas=Image.new('RGB',(tw*3,th+lh),(244,242,234));draw=ImageDraw.Draw(canvas)
    for i,(image,label) in enumerate(((source,'输入原图'),(overlay,'自动破损掩码'),(result,'项目 LoRA 修复结果'))):
        image.thumbnail((tw-14,th-14),Image.Resampling.LANCZOS);x=i*tw+(tw-image.width)//2;y=lh+(th-image.height)//2;canvas.paste(image,(x,y));draw.text((i*tw+10,7),label,font=font,fill=(25,45,39))
    canvas.save(OUT/'comparison.jpg',quality=94)
    record={'status':'passed','input_sha256':sha(INPUT),'mask_sha256':sha(OUT/'mask_0.4.png'),'output_sha256':sha(OUT/'restored.png'),'comparison_sha256':sha(OUT/'comparison.jpg'),'runtime':read(OUT/'runtime.json')};write(OUT/'audit.json',record);write(OUT/'status.json',{'status':'complete'});print(json.dumps(record,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('mask','restore','report'))
    action=parser.parse_args().action
    {'mask':generate_mask,'restore':restore,'report':report}[action]()
