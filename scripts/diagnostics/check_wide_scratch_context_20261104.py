"""No training: compare cached native512 LaMa with native1024 context, fixed masks."""
from pathlib import Path
import sys, time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
import torch
from PIL import Image
from photo_revival.lama_preserve_research import BASE,BASE_SHA,OUT as PREV,read,write,sha,tensor
from scripts.evaluation.evaluate_artefact_current import board
OUT=ROOT/'artifacts/evaluations/wide_scratch_context_20261104'
BAL=ROOT/'artifacts/evaluations/repair_balance_20261104'
IDS=['D038','D021','D071','D072']

def rgb(p):return np.array(Image.open(p).convert('RGB'))

def larger_context(model,a,m):
    h,w=m.shape;core=768;halo=128
    pad=((halo,((h+core-1)//core)*core-h+halo),(halo,((w+core-1)//core)*core-w+halo))
    x=np.pad(a,(*pad,(0,0)),mode='reflect');mask=np.pad(m,pad,mode='reflect');out=a.copy()
    with torch.inference_mode():
        for y in range(0,h,core):
            for z in range(0,w,core):
                rh,rw=min(core,h-y),min(core,w-z);support=m[y:y+rh,z:z+rw]>0
                if not support.any():continue
                xx=tensor(x[y:y+1024,z:z+1024]);mm=torch.from_numpy((mask[y:y+1024,z:z+1024]>0).astype(np.float32))[None,None].cuda()
                pred=model(xx,mm);assert torch.isfinite(pred).all()
                p=np.clip(np.rint(pred[0,:,halo:halo+rh,halo:halo+rw].permute(1,2,0).cpu().numpy()*255),0,255).astype(np.uint8)
                out[y:y+rh,z:z+rw][support]=p[support]
    assert np.array_equal(out[m==0],a[m==0]);return out

def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(parents=True,exist_ok=True);assert sha(BASE)==BASE_SHA
    model=torch.jit.load(str(BASE),map_location='cuda').eval();records=[];cards=[]
    for rid in IDS:
        start=time.time();old=PREV/'images'/rid/'recent';r=read(old/'record.json')
        assert sha(r['source'])==r['source_sha256'];assert sha(old/'mask.png')==r['mask_sha256']
        assert sha(old/'pretrained.png')==r['outputs']['pretrained']['sha256']
        a=rgb(r['source']);mask=np.array(Image.open(old/'mask.png'));folder=OUT/rid;folder.mkdir(exist_ok=True)
        out=larger_context(model,a,mask);Image.fromarray(out).save(folder/'lama1024.png')
        cached=rgb(old/'pretrained.png');current=rgb(BAL/'images'/rid/'recent/balanced.png')
        board([a,current,cached,out],['原图','上一轮平衡方案','纯LaMa · 512上下文','纯LaMa · 1024上下文'],folder/'comparison.jpg')
        board([a,cached,out],['原图','纯LaMa · 512上下文','纯LaMa · 1024上下文'],folder/'context.jpg')
        overlay=a.copy();overlay[mask>0]=(a[mask>0]*.55+np.array([255,0,0])*.45).astype(np.uint8)
        board([a,overlay],['原图','固定自动检测范围'],folder/'mask.jpg')
        records.append(dict(id=rid,source=r['source'],source_sha256=sha(r['source']),mask_sha256=sha(old/'mask.png'),output_sha256=sha(folder/'lama1024.png'),outside_mask_changes=0,seconds=time.time()-start))
        cards.append(f'<article><h2>{rid}</h2><a href="{rid}/comparison.jpg"><img src="{rid}/comparison.jpg"></a><details><summary>自动检测范围</summary><img src="{rid}/mask.jpg"></details><a href="{rid}/lama1024.png">原尺寸结果</a></article>')
        print(rid,round(time.time()-start,1),flush=True)
    write(OUT/'record.json',dict(base_sha256=BASE_SHA,cases=records,training=False,telea_in_new_path=False,mask_modified=False,default_changed=False,policy='native1024/core768/halo128 versus cached native512/core384/halo64; no resize; pretrained same checkpoint; context and stitching geometry both change'))
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>粗划痕：不使用Telea的上下文对照</title><style>body{font:18px/1.6 system-ui;background:#f5f3ed;margin:24px}img{width:100%}article{background:white;padding:16px;margin:24px 0}</style><h1>粗划痕：直接LaMa与更大上下文</h1><p>固定原有自动遮罩，未训练、未人工补画、未增强。纯LaMa两列使用同一预训练权重，改变原尺寸处理范围及拼接位置；这不是新训练模型，也不能证明所有变化只来自上下文。遮罩外像素保持原样。没有干净真值，需检查残留、纹理与正常区域误改。</p>'+''.join(cards),encoding='utf-8')
    print('DONE',flush=True)
if __name__=='__main__':main()
