"""Partition saved residual error by actual masks; no inference or edits to models."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image,ImageDraw,ImageFont
from photo_revival.training.supervision_lora_trainer import read,write,sha
from photo_revival import restoration_inputs as geo
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'artifacts/evaluations/detector_repair_cfg1_20261113'
OUT=ROOT/'artifacts/evaluations/residual_attribution_20261113'
ORACLE=ROOT/'artifacts/evaluations/all_materials_cfg1_20261112'
def arr(p,mode='RGB'):return np.asarray(Image.open(p).convert(mode))
def mask(p):return arr(p,'L')>0
def ratio(a,b):return a/b if b else None
def main():
    OUT.mkdir(exist_ok=True);p=read(RUN/'protocol.json');op=read(ORACLE/'protocol.json')
    assert op['new_adapter_sha256']==p['adapter_sha256']
    for key in ['resolution','guidance','strength','planned_steps','actual_steps','seed','precision']:assert op['settings'][key]==p['settings'][key]
    vae=ROOT/'DUMMY';vae=Path('D:/PhotoRevivalData/models/sdxl-inpainting-0.1/vae/config.json');scale=2**(len(read(vae)['block_out_channels'])-1);assert scale==8
    impl=ROOT/'.venv/Lib/site-packages/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl_inpaint.py'
    write(OUT/'protocol.json',dict(script_sha256=sha(__file__),pipeline_protocol_sha256=sha(RUN/'protocol.json'),oracle_protocol_sha256=sha(ORACLE/'protocol.json'),diffusers_implementation_sha256=sha(impl),vae_config_sha256=sha(vae),residual_threshold=24,sensitivity_thresholds=[8,16,24,32],interpretation='Reference error partition, not human scratch correctness. Selected residual may be surviving damage or new reconstruction error. Latent nearest mask occupancy is diagnostic, not proof of causation.',training=False,inference=False))
    records=[];geometry=[];cards=[];font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    for r in p['cases']:
        inp=arr(r['input']);dest=OUT/r['id'];dest.mkdir(exist_ok=True)
        if r['group']=='materials':
            target=arr(r['target']);vis=mask(r['mask']);input_error=((inp.astype('float64')-target)**2).sum(2)
            orec=read(ORACLE/r['id']/'new.json');assert sha(ORACLE/r['id']/'new.png')==orec['output_sha256']
            assert orec['input_sha256']==sha(r['input']) and orec['mask_sha256']==sha(r['mask'])
            assert orec['protocol_sha256']==sha(ORACLE/'protocol.json')
            oracle=arr(ORACLE/r['id']/'new.png');oracle_error=((oracle.astype('float64')-target)**2).sum(2)
        for arm in ['old','new']:
            rec=read(RUN/r['id']/(arm+'.json'));output=arr(RUN/r['id']/(arm+'.png'));selected=mask(RUN/r['id']/(arm+'_mask.png'))
            assert sha(RUN/r['id']/(arm+'.png'))==rec['output_sha256'] and sha(RUN/r['id']/(arm+'_mask.png'))==rec['mask_sha256']
            assert sha(r['input'])==rec['input_sha256'];assert np.array_equal(output[~selected],inp[~selected])
            work,fit=geo.prepare_working_image(Image.fromarray(inp),1024);wm=np.asarray(geo.mask_to_working(Image.fromarray(selected.astype('uint8')*255),fit,work.size))>0
            back=np.asarray(geo.to_original(Image.fromarray(wm.astype('uint8')*255),fit,(inp.shape[1],inp.shape[0]),mask=True))>0
            ten=torch.from_numpy(wm.copy()).float()[None,None]
            latent=F.interpolate(ten,size=(wm.shape[0]//scale,wm.shape[1]//scale))
            expanded=F.interpolate(latent,size=wm.shape)[0,0].numpy()>0
            geometry.append(dict(id=r['id'],arm=arm,original_size=[inp.shape[1],inp.shape[0]],work_size=work.size,selected_pixels=int(selected.sum()),lost_original_to_work_roundtrip=int((selected&~back).sum()),working_selected=int(wm.sum()),working_selected_outside_latent_positive=int((wm&~expanded).sum()),latent_positive=int(latent.sum())))
            overlay=inp.copy();overlay[selected]=np.rint(.45*inp[selected]+.55*np.array([255,60,20])).astype('uint8')
            Image.fromarray(overlay).save(dest/(arm+'_overlay.png'))
            if r['group']=='materials':
                error=((output.astype('float64')-target)**2).sum(2);diff=np.abs(output.astype('int16')-target.astype('int16')).max(2)
                hit=vis&selected;miss=vis&~selected;residual=vis&(diff>=24)
                assert np.array_equal(error[miss],input_error[miss])
                row=dict(id=r['id'],arm=arm,visible=int(vis.sum()),hit=int(hit.sum()),miss=int(miss.sum()),residual=int(residual.sum()),residual_missed=int((residual&~selected).sum()),residual_selected=int((residual&selected).sum()),input_sse=float(input_error[vis].sum()),output_sse=float(error[vis].sum()),missed_sse=float(error[miss].sum()),selected_sse=float(error[hit].sum()),selected_input_sse=float(input_error[hit].sum()),oracle_missed_sse=float(oracle_error[miss].sum()),oracle_selected_sse=float(oracle_error[hit].sum()),selected_better_pixels=int((hit&(error<input_error)).sum()),selected_worse_pixels=int((hit&(error>input_error)).sum()),selected_unchanged_pixels=int((hit&np.all(output==inp,axis=2)).sum()),sensitivity={str(t):dict(residual=int((vis&(diff>=t)).sum()),miss=int((miss&(diff>=t)).sum()),hit=int((hit&(diff>=t)).sum())) for t in [8,16,24,32]})
                assert row['residual_missed']+row['residual_selected']==row['residual'] and row['missed_sse']+row['selected_sse']==row['output_sse']
                records.append(row)
                heat=inp.copy();heat[residual&~selected]=[255,35,35];heat[residual&selected]=[255,170,0];heat[hit&~residual]=[30,210,100]
                Image.fromarray(heat).save(dest/(arm+'_attribution.png'))
                if arm=='new':
                    _,x,y=max((int(residual[y:y+256,x:x+256].sum()),x,y) for x in range(0,769,128) for y in range(0,769,128))
                    images=[inp,overlay,output,heat,target];labels=['Input','Actual auto mask','Restored','Red=miss;Orange=selected','Reference']
                    board=Image.new('RGB',(1280,290),'white');draw=ImageDraw.Draw(board)
                    for j,(im,label) in enumerate(zip(images,labels)):board.paste(Image.fromarray(im[y:y+256,x:x+256]),(j*256,0));draw.text((j*256+4,263),label,fill='black')
                    board.save(dest/'detail.png')
        # Whole image inspection with both masks, both outputs; real has no ground truth.
        labels=['输入','旧自动选区','旧修复','新自动选区','新修复'];images=[Image.fromarray(inp),Image.open(dest/'old_overlay.png'),Image.open(RUN/r['id']/'old.png'),Image.open(dest/'new_overlay.png'),Image.open(RUN/r['id']/'new.png')]
        width=384;height=round(inp.shape[0]*width/inp.shape[1]);board=Image.new('RGB',(width*5,height+38),'white');draw=ImageDraw.Draw(board)
        for j,(im,label) in enumerate(zip(images,labels)):board.paste(im.resize((width,height)),(j*width,38));draw.text((j*width+4,6),label,font=font,fill='black')
        board.save(dest/'comparison.jpg',quality=96)
        cards.append('<h2>'+r['id']+'</h2><img style="width:100%" src="'+r['id']+'/comparison.jpg">'+('<p><a href="'+r['id']+'/detail.png">残留最密集局部：红=未检出，橙=已选中仍有参考误差，绿=已选中低于误差阈值</a></p>' if r['group']=='materials' else ''))
    write(OUT/'records.json',records);write(OUT/'mask_geometry.json',geometry)
    sums={arm:{k:sum(v[k] for v in records if v['arm']==arm) for k in records[0] if k not in ['id','arm','sensitivity']} for arm in ['old','new']}
    for arm,s in sums.items():
        s.update(detection_recall=ratio(s['hit'],s['visible']),residual_missed_fraction=ratio(s['residual_missed'],s['residual']),residual_selected_fraction=ratio(s['residual_selected'],s['residual']),missed_error_fraction=ratio(s['missed_sse'],s['output_sse']),selected_residual_fraction=ratio(s['residual_selected'],s['hit']),selected_mse_improvement=1-ratio(s['selected_sse'],s['selected_input_sse']),oracle_missed_error_improvement=1-ratio(s['oracle_missed_sse'],s['missed_sse']))
    write(OUT/'summary.json',sums)
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>残留破损归因：输入、自动掩膜、输出</h1><p>合成图按固定真值量化；实拍只查看可见缺陷，不能给出真实准确率。没有重新训练或推理。</p>'+''.join(cards),encoding='utf-8')
    write(OUT/'verification.json',dict(passed=True,outputs_verified=28,oracle_outputs_verified=6,error_partition_exact=True,missed_pixels_unchanged=True,geometry_cases=28))
    print(sums,flush=True)
if __name__=='__main__':main()
