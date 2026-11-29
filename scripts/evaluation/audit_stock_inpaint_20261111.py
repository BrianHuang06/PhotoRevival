"""Fresh FP16 upstream encoder/decoder control and connected-mask diagnostic."""
from pathlib import Path
import time
import numpy as np
import torch
from PIL import Image,ImageDraw
from photo_revival.training.supervision_lora_trainer import read,write,sha
from scripts.evaluation.diagnose_repair_capacity_20261111 import score,rgb,mask

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/inpaint_flow_audit_20261111/stock_control'

def main():
    from diffusers import StableDiffusionXLInpaintPipeline,UNet2DConditionModel
    from types import SimpleNamespace
    from photo_revival.training.method_lock import check_method_lock
    base='D:/PhotoRevivalData/models/sdxl-inpainting-0.1'
    check_method_lock(SimpleNamespace(base_model=base))
    cases=read(OUT.parent/'protocol.json')['cases'];cases=[cases[0],cases[2]]
    protocol=dict(cases=cases,implementation_sha256=sha(__file__),new_training=False,
        precision_exception='FP16 inference only, directly loaded from original fp16 variant; no BF16 roundtrip of weights',
        baseline='Installed upstream pipeline, no VAE encode override, no manual decode, no tiling, watermark disabled for image comparison',
        conditions='Complete diagnostic masks for light and white_loss; additionally bounding rectangle for white_loss',
        resolution=1024,strength=.95,steps=30,guidance=7.5,seed=42,
        caveat='FP16 stock control changes several implementation/precision details together; not a single-variable precision ablation. Rectangle changes area and normal-content exposure.')
    assert not (OUT/'protocol.json').exists();write(OUT/'protocol.json',protocol)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    kwargs=dict(torch_dtype=torch.float16,variant='fp16',local_files_only=True,low_cpu_mem_usage=True,use_safetensors=True)
    unet=UNet2DConditionModel.from_pretrained(base+'/unet',**kwargs)
    pipe=StableDiffusionXLInpaintPipeline.from_pretrained(base,unet=unet,**kwargs)
    with torch.inference_mode():enc=pipe.encode_prompt('restored old photo, clear, sharp, natural colors, high quality',device='cpu',do_classifier_free_guidance=True)
    embeddings={k:v.to('cuda') for k,v in zip(('prompt_embeds','negative_prompt_embeds','pooled_prompt_embeds','negative_pooled_prompt_embeds'),enc)}
    pipe.text_encoder=None;pipe.text_encoder_2=None;pipe.tokenizer=None;pipe.tokenizer_2=None
    pipe.unet.to('cuda').eval();pipe.vae.to('cuda').eval();pipe.watermark=None;pipe.set_progress_bar_config(disable=True)
    assert pipe.vae.config.force_upcast is False
    records=[]
    with torch.inference_mode():
        for r in cases:
            inp=rgb(r['input']);m=mask(r['full_coverage_condition']);conditions=[('full',m)]
            if r['kind']=='white_loss':
                yy,xx=np.where(mask(r['effective_damage']));box=np.zeros_like(m)
                box[max(0,yy.min()-16):min(512,yy.max()+17),max(0,xx.min()-16):min(512,xx.max()+17)]=True
                conditions.append(('connected_box',box))
            dest=OUT/r['id'];dest.mkdir(parents=True,exist_ok=True)
            for label,support in conditions:
                im=Image.fromarray(inp).resize((1024,1024),Image.Resampling.LANCZOS)
                mi=Image.fromarray(support.astype(np.uint8)*255);mi.save(dest/(label+'_mask.png'))
                started=time.monotonic()
                generated=pipe(image=im,mask_image=mi.resize((1024,1024),Image.Resampling.NEAREST),
                    height=1024,width=1024,strength=.95,num_inference_steps=30,guidance_scale=7.5,
                    generator=torch.Generator('cuda').manual_seed(42),output_type='pil',**embeddings).images[0]
                generated.save(dest/(label+'_raw.png'));raw=np.asarray(generated.resize((512,512),Image.Resampling.LANCZOS))
                result=inp.copy();result[support]=raw[support];Image.fromarray(result).save(dest/(label+'_output.png'))
                assert np.array_equal(result[~support],inp[~support])
                rec=dict(id=r['id'],condition=label,metrics=score(result,r),seconds=time.monotonic()-started,
                    output_sha256=sha(dest/(label+'_output.png')),raw_sha256=sha(dest/(label+'_raw.png')))
                records.append(rec);write(dest/(label+'.json'),rec);print(rec,flush=True)
    write(OUT/'results.json',dict(status='completed',records=records,training=False,production_changed=False))

if __name__=='__main__':main()
