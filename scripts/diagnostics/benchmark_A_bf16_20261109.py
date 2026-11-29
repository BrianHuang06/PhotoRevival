"""Disposable AMP compatibility/timing check. No checkpoint or production edits."""
from pathlib import Path
import sys,time,gc,statistics
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training.fullflow_A_20261107 import OUT as DATA,read,write,sha,tensor,plane,l1,mse,gradient,HEAD,load_head,np,torch
OUT=ROOT/'artifacts/evaluations/bf16_smoke_20261109';OUT.mkdir(exist_ok=True,parents=True)
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
before=sha(HEAD);rows={r['id']:r for r in read(DATA/'manifest.json')};schedule=read(DATA/'full/schedule.json')[:4];pairs=[]
for ids in schedule:
    pair=[]
    for key in ids:
        r=rows[key];assert r['split']=='train' and sha(r['path'])==r['sha256']
        with np.load(r['path']) as a:
            x,y=tensor(a['x']),tensor(a['y']);m,t=plane(a['full_mask']),tensor(a['full_telea']);v,d=plane(a['valid']),plane(a['damage'])
        inp=torch.cat([2*x-1,2*t-1,m,torch.zeros((1,7,512,512),device='cuda')],1);pair.append((x,y,m,v,d,inp))
    pairs.append(pair)

def run(mode):
    torch.manual_seed(20261107);model=load_head(HEAD,'cuda').train().requires_grad_(True);opt=torch.optim.Adam(model.parameters(),lr=2e-5)
    # Keep tanh, bounded residual composition and clamp FP32; convolution remains autocast.
    hook=model.output.register_forward_hook(lambda module,args,result:result.float())
    losses=[]
    def step(i):
        opt.zero_grad(set_to_none=True)
        for x,y,m,v,d,inp in pairs[i%len(pairs)]:
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=mode=='bf16'):
                pred=model(inp)
            assert pred.dtype==torch.float32
            out=x+m*(pred-x);loss=mse(out,y,m*v*d)+l1(out,y,m*v*(1-d))+.1*gradient(y+v*(out-y),y,v)
            assert torch.isfinite(loss);(loss/2).backward();losses.append(float(loss.detach()))
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
    for i in range(6):step(i)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    for i in range(20):step(i+6)
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    r=dict(mode=mode,measured_updates=20,microbatches_per_update=2,seconds_per_update=seconds/20,peak_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2,peak_reserved_MiB=torch.cuda.max_memory_reserved()/1024**2,finite_loss_and_gradient=True,parameter_dtypes=sorted({str(p.dtype) for p in model.parameters()}),last_loss=losses[-1])
    hook.remove();del model,opt;gc.collect();torch.cuda.empty_cache();return r

results=[]
for mode in ['fp32','bf16','bf16','fp32']:
    r=run(mode);results.append(r);print(r,flush=True)
assert sha(HEAD)==before
means={mode:{k:statistics.mean(r[k] for r in results if r['mode']==mode) for k in ['seconds_per_update','peak_allocated_MiB']} for mode in ['fp32','bf16']}
record=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),bf16_supported=torch.cuda.is_bf16_supported(),results=results,mean=means,speedup=means['fp32']['seconds_per_update']/means['bf16']['seconds_per_update'],allocated_memory_reduction=1-means['bf16']['peak_allocated_MiB']/means['fp32']['peak_allocated_MiB'],default_checkpoint_unchanged=True,checkpoint_sha256=before,training_weights_saved=False,limitations='Short preloaded512 batch1 two-microbatch benchmark on8 training patches; excludes input preparation/detector/I/O. Not a restoration-quality or long-run convergence test. Parameters/Adam states, loss reductions and final residual activation/composition FP32; convolution autocast BF16; no GradScaler.')
write(OUT/'result.json',record);print('RESULT',means,'SPEEDUP',record['speedup'],flush=True)
