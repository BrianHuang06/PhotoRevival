"""Inference pipeline audit, separately frozen from historical experiments."""
from pathlib import Path
import json,time
import numpy as np
import torch
from PIL import Image,ImageDraw
from scripts.evaluation.evaluate_supervision_recipe_20261111_v2 import load_pipeline,rgb,mask
from scripts.evaluation.diagnose_repair_capacity_20261111 import OUT as PRIOR,score
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/inpaint_flow_audit_20261111'
PILOT=ROOT/'artifacts/evaluations/sdxl_supervision_recipe_20261111'


def main():
    assert not (OUT/'protocol.json').exists(),'Use a new audit; do not overwrite frozen results'
    source=read(PRIOR/'protocol.json')
    selected=[source['cases'][i] for i in [0,3,5]]
    # Lock before new outputs. Same seed, prompt, strength, steps, masks and base.
    p=dict(date='2026-11-11',cases=selected,settings={'strength':.95,'steps':30,'guidance':7.5,'seed':42},
        resolutions=[512,1024],arm='base',new_training=False,production_changed=False,
        diagnostic_masks=True,precision='BF16 UNet and embeddings, FP32 VAE',
        implementation_sha256=sha(__file__),prior_protocol_sha256=sha(PRIOR/'protocol.json'),
        loader_sha256=sha(ROOT/'scripts/evaluation/evaluate_supervision_recipe_20261111_v2.py'),
        selection='First training light and validation bright_thin/white_loss from the six-case diagnosis; failure-oriented, not representative sampling',
        resize='PIL LANCZOS input to1024, NEAREST masks; raw output LANCZOS back to512 then original512 mask writeback',
        scope='Resolution changes model spatial grid and size conditioning together; no added source detail')
    write(OUT/'protocol.json',p)
    old=verify_protocol(PILOT/'protocol.json');pipe,embeddings=load_pipeline(old,'base')
    findings=dict(unet_channels=pipe.unet.config.in_channels,vae_scale_factor=pipe.vae_scale_factor,
        vae_scaling_factor=pipe.vae.config.scaling_factor,vae_force_upcast=pipe.vae.config.force_upcast,
        scheduler=dict(pipe.scheduler.config),embedding_shapes={k:list(v.shape) for k,v in embeddings.items()},
        torch=torch.__version__,cuda=torch.version.cuda,checks=[])
    from diffusers import StableDiffusionXLInpaintPipeline
    # For a single generator, our FP32 override follows upstream except keeping VAE FP32.
    with torch.inference_mode():
        for r in selected:
            inp=rgb(r['input']);target=rgb(r['target']);support=mask(r['full_coverage_condition'])
            dest=OUT/r['id'];dest.mkdir(parents=True,exist_ok=True)
            image=Image.fromarray(inp);mask_image=Image.fromarray(support.astype(np.uint8)*255)
            prepared=pipe.image_processor.preprocess(image,height=512,width=512)
            expected=torch.from_numpy(inp.copy()).permute(2,0,1)[None].float()/127.5-1
            assert torch.allclose(prepared,expected,atol=2e-7,rtol=0)
            prepared_mask=pipe.mask_processor.preprocess(mask_image,height=512,width=512)
            assert np.array_equal(prepared_mask.numpy()[0,0]>0,support)
            assert set(np.unique(prepared_mask.numpy())).issubset({0.,1.})
            x=prepared.to('cuda');scaling=pipe.vae.config.scaling_factor
            # Isolate image codec from UNet and masks.
            latent=pipe.vae.encode(x).latent_dist.mode()
            decoded=pipe.vae.decode(latent,return_dict=False)[0]
            recon=np.asarray(pipe.image_processor.postprocess(decoded,output_type='pil')[0])
            Image.fromarray(recon).save(dest/'vae_roundtrip.png')
            # Match upstream encoder with FP32 input and force_upcast=False (no mutation).
            ref=StableDiffusionXLInpaintPipeline._encode_vae_image(pipe,x,torch.Generator('cuda').manual_seed(42))
            custom=pipe._encode_vae_image(x,torch.Generator('cuda').manual_seed(42))
            assert torch.equal(ref,custom)
            write(dest/'preprocessing.json',dict(normalization_max_error=float((prepared-expected).abs().max()),
                image_range=[float(prepared.min()),float(prepared.max())],mask_white_means_repair=True,
                official_vs_custom_fp32_encoder_bitwise_equal=True,
                vae_roundtrip_mae=float(np.abs(recon.astype(float)-inp).mean()),vae_roundtrip_metrics=score(recon,r)))
            for resolution in p['resolutions']:
                image_work=image.resize((resolution,resolution),Image.Resampling.LANCZOS)
                mask_work=mask_image.resize((resolution,resolution),Image.Resampling.NEAREST)
                trace=[]
                def prehook(module,args,kwargs):
                    if not trace:
                        sample=args[0];latent_mask=sample[:,4:5]
                        trace.append(dict(shape=list(sample.shape),finite=bool(torch.isfinite(sample).all()),
                            latent_mask_unique=[float(v) for v in torch.unique(latent_mask)],
                            time_ids=kwargs['added_cond_kwargs']['time_ids'].float().cpu().tolist()))
                hook=pipe.unet.register_forward_pre_hook(prehook,with_kwargs=True)
                started=time.monotonic()
                latent_out=pipe(image=image_work,mask_image=mask_work,height=resolution,width=resolution,
                    strength=.95,num_inference_steps=30,guidance_scale=7.5,
                    generator=torch.Generator('cuda').manual_seed(42),output_type='latent',**embeddings).images
                hook.remove();assert torch.isfinite(latent_out).all()
                raw=pipe.vae.decode(latent_out.float()/scaling,return_dict=False)[0]
                assert torch.isfinite(raw).all()
                generated=pipe.image_processor.postprocess(raw,output_type='pil')[0]
                generated.save(dest/f'raw_{resolution}.png')
                work=np.asarray(generated.resize((512,512),Image.Resampling.LANCZOS));output=inp.copy();output[support]=work[support]
                assert np.array_equal(output[~support],inp[~support]);Image.fromarray(output).save(dest/f'output_{resolution}.png')
                record=dict(resolution=resolution,seconds=time.monotonic()-started,trace=trace,
                    output_sha256=sha(dest/f'output_{resolution}.png'),metrics=score(output,r),outside_mask_unchanged=True)
                if resolution==512:
                    record['reproduces_previous_raw']=sha(dest/'raw_512.png')==sha(PRIOR/r['id']/'base/full_high/raw.png')
                    record['reproduces_previous_output']=sha(dest/'output_512.png')==sha(PRIOR/r['id']/'base/full_high/output.png')
                    assert record['reproduces_previous_raw'] and record['reproduces_previous_output']
                write(dest/f'record_{resolution}.json',record)
                print(r['id'],resolution,record['metrics'],flush=True)
            paths=[('input',r['input']),('reference',r['target']),('VAE roundtrip',dest/'vae_roundtrip.png'),
                   ('base512',dest/'output_512.png'),('base1024 ->512',dest/'output_1024.png')]
            canvas=Image.new('RGB',(1536,1096),'white');draw=ImageDraw.Draw(canvas)
            for i,(label,path) in enumerate(paths):
                xx=i%3*512;yy=i//3*548;canvas.paste(Image.open(path),(xx,yy));draw.text((xx+5,yy+516),label,fill='black')
            canvas.save(dest/'sheet.jpg',quality=97)
            findings['checks'].append(dict(id=r['id'],preprocessing=read(dest/'preprocessing.json'),
                resolutions={str(n):read(dest/f'record_{n}.json') for n in [512,1024]}))
    findings['status']='completed';write(OUT/'audit.json',findings)
    print('Audit complete',flush=True)


if __name__=='__main__':main()
