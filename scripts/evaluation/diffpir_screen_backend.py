"""Thin adapter around the pinned author's original DiffPIR inpainting loop.

No clean reference is accepted. Work at the native 384-pixel evaluation crop;
record this explicitly as transfer of a 256-trained fully convolutional prior.
The original vendor files are read-only. Only model loading and data I/O differ.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
from pathlib import Path
import sys
import time
import types
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT/'third_party/diffpir_official'
WEIGHT = ROOT/'models/base/diffpir/256x256_diffusion_uncond.pt'

def official_functions(torch):
    sys.path.insert(0,str(VENDOR))
    from guided_diffusion.script_util import add_dict_to_argparser
    tree=ast.parse((VENDOR/'utils/utils_model.py').read_text(encoding='utf-8'))
    names={'find_nearest','model_fn','create_argparser'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==3
    ns=dict(np=np,torch=torch,argparse=argparse,add_dict_to_argparser=add_dict_to_argparser)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(VENDOR/'utils/utils_model.py'),'exec'),ns)
    return types.SimpleNamespace(**{name:ns[name] for name in names})

def official_loop():
    source=(VENDOR/'main_ddpir_inpainting.py').read_text(encoding='utf-8')
    tree=ast.parse(source)
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    test=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='test_rho')
    matches=[n for n in ast.walk(test) if isinstance(n,ast.For) and
        ast.unparse(n.target)=='i' and ast.unparse(n.iter)=='range(len(seq))']
    assert len(matches)==1
    node=matches[0]
    fingerprint=hashlib.sha256(ast.dump(node).encode()).hexdigest()
    return compile(ast.Module(body=[node],type_ignores=[]),str(VENDOR/'main_ddpir_inpainting.py'),'exec'),fingerprint

class DiffPIR:
    def __init__(self):
        import torch
        self.torch=torch
        self.utils=official_functions(torch)
        from guided_diffusion.script_util import create_model_and_diffusion,model_and_diffusion_defaults,args_to_dict
        self.args=self.utils.create_argparser(dict(model_path=str(WEIGHT),num_channels=256,
            num_res_blocks=2,attention_resolutions='8,16,32')).parse_args([])
        self.model,self.diffusion=create_model_and_diffusion(
            **args_to_dict(self.args,model_and_diffusion_defaults().keys()))
        state=torch.load(WEIGHT,map_location='cpu',weights_only=True)
        self.model.load_state_dict(state,strict=True)
        del state
        self.model.requires_grad_(False).eval().to('cuda')
        assert next(self.model.parameters()).dtype==torch.float32
        self.loop,self.loop_sha256=official_loop()

    def infer(self,crop:Image.Image,support:Image.Image,seed:int,guard):
        torch=self.torch
        assert crop.size==support.size==(384,384)
        damaged=np.array(crop,dtype=np.uint8)
        keep=np.repeat((np.asarray(support)==0)[...,None],3,axis=2)
        # Match author's noise-free observation preprocessing, using damaged
        # pixels only where known. No target image enters this computation.
        observed=damaged*keep/255.0
        y=torch.from_numpy(np.ascontiguousarray(observed.transpose(2,0,1))).float().unsqueeze(0).cuda()*2-1
        mask=torch.from_numpy(np.ascontiguousarray(keep.transpose(2,0,1))).float().unsqueeze(0).cuda()
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
        started=time.monotonic(); resources=[]; steps=[]; checks=[]
        betas=torch.from_numpy(np.linspace(.0001,.02,1000,dtype=np.float32)).cuda()
        acp=torch.from_numpy(np.cumprod((1-betas).cpu().numpy(),axis=0))
        sqrt_a=torch.sqrt(acp); sqrt_b=torch.sqrt(1-acp)
        reduced=torch.div(sqrt_b,sqrt_a)
        alpha_effective=sqrt_a[999]/sqrt_a[0]
        x=alpha_effective*y+torch.sqrt(sqrt_b[999]**2-alpha_effective**2*sqrt_b[0]**2)*torch.randn_like(y)
        rhos=torch.tensor([1e-6/(sqrt_b[i]/sqrt_a[i])**2 for i in range(1000)]).cuda()
        sigmas=torch.tensor([reduced[999-i] for i in range(1000)]).cuda()
        seq=[int(s) for s in np.sqrt(np.linspace(0,1000**2,20))];seq[-1]-=1

        def checked_fn(*args,**kwargs):
            result=self.utils.model_fn(*args,**kwargs)
            assert torch.isfinite(result).all(),'Nonfinite DiffPIR denoiser output'
            steps.append(len(steps)); resources.append(guard())
            return result
        wrappers=types.SimpleNamespace(find_nearest=self.utils.find_nearest,model_fn=checked_fn)
        ns=dict(np=np,torch=torch,utils_model=wrappers,model=self.model,diffusion=self.diffusion,
            x=x,y=y,mask=mask,seq=seq,sigmas=sigmas,rhos=rhos,betas=betas,alphas=1-betas,
            alphas_cumprod=acp,sqrt_alphas_cumprod=sqrt_a,sqrt_1m_alphas_cumprod=sqrt_b,
            reduced_alpha_cumprod=reduced,t_start=999,iter_num_U=1,
            generate_mode='DiffPIR',model_out_type='pred_xstart',ddim_sample=False,
            sub_1_analytic=True,num_train_timesteps=1000,noise_model_t=0,
            guidance_scale=1.0,eta=0.0,zeta=1.0,
            save_progressive=False,log_process=False,show_img=False)
        # Execute the author's exact main iteration, including random draws and
        # the final x at timestep 0 (their final pred_xstart is not assigned to x).
        # Preserve that convention for this baseline, not an unreported fix.
        with torch.no_grad():
            exec(self.loop,ns)
        assert len(steps)==20 and torch.isfinite(ns['x_0']).all()
        raw_values=ns['x_0'].detach().clamp(0,1).cpu().numpy()[0].transpose(1,2,0)
        raw=Image.fromarray(np.round(raw_values*255).astype(np.uint8))
        return raw,dict(seconds=time.monotonic()-started,steps=len(steps),peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30,
            min_available_ram_GiB=min(v['ram_available_GiB'] for v in resources),
            max_driver_gpu_MiB=max((v.get('driver_gpu_MiB',0) for v in resources),default=0),
            dtype='float32',work_side=384,training_side=256,official_loop_sha256=self.loop_sha256,
            observation_sha256=hashlib.sha256(observed.tobytes()).hexdigest(),
            known_fraction=float(keep.mean()),target_used_for_inference=False,
            final_convention='Author x at timestep 0; final known pixels restored by external original-mask compositor')

    def close(self):
        del self.model,self.diffusion
        self.torch.cuda.empty_cache()

def closed_form_checks():
    # Independent scalar checks of the proximal step executed in vendor loop.
    x0=np.array([-.8,.9],np.float64);y=np.array([.4,-1.],np.float64);m=np.array([1.,0.])
    rho=.002
    result=(m*y+rho*x0)/(m+rho)
    assert np.isclose(result[1],x0[1],rtol=0,atol=1e-15)
    assert abs(result[0]-y[0])<abs(x0[0]-y[0])
    assert np.allclose(result[0],(y[0]+rho*x0[0])/(1+rho))
    _,fingerprint=official_loop()
    return dict(proximal_known_pixel_moves_toward_observation=True,proximal_hole_pixel_unchanged=True,
        official_loop_sha256=fingerprint)
