"""Binary 32-pixel local selector. Feature extraction and inference have no reference input."""
import sys
from pathlib import Path
import numpy as np
import cv2
import torch
from torch import nn
from observation_trial_20261118 import ROOT, estimate, im, read, write, sha, u8
from build_selector_pairs_20261118 import OUT, CACHE
sys.path.insert(0,str(ROOT/'src'))
from photo_revival.training.precision import training_autocast

SIDE=32
ENDPOINT=CACHE/'selector.pt'


def strength(image):
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,scale=1/8)
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1,scale=1/8)
    return np.hypot(gx,gy)


def blocks(image,mask,sdxl):
    """Return the inverse expert, pooled features and index from each mask pixel to its block."""
    assert image.shape==sdxl.shape and mask.shape==image.shape[:2]
    inv=image.copy()
    if not mask.any():
        return inv,None,None
    obs,color,alpha,support,bg=estimate(image,mask)
    inv[mask]=u8((obs-alpha*color)/(1-alpha))
    a=inv[mask].astype('float32');b=sdxl[mask].astype('float32')
    py,px=np.nonzero(mask)
    ids=(py//SIDE)*((mask.shape[1]+SIDE-1)//SIDE)+px//SIDE
    units,index,count=np.unique(ids,return_inverse=True,return_counts=True)
    columns=[np.log1p(count),count/(SIDE*SIDE)]
    def pool(x):
        mean=np.bincount(index,weights=x,minlength=len(count))/count
        second=np.bincount(index,weights=np.square(x),minlength=len(count))/count
        columns.extend([mean,np.sqrt(np.maximum(0,second-mean**2))])
    for values in (alpha[:,0],support[:,0],(obs-bg).mean(1),bg.mean(1),obs.mean(1),
                   (obs-bg).mean(1)>0,np.abs(a-b).mean(1),(a-b).mean(1),
                   np.abs(a-bg).mean(1),np.abs(b-bg).mean(1),np.abs(a-obs).mean(1),
                   np.abs(b-obs).mean(1),((a<=2)|(a>=253)).mean(1),
                   np.abs(obs-((1-alpha)*b+alpha*color)).mean(1),
                   (a.max(1)-a.min(1)),(b.max(1)-b.min(1))):
        pool(values.astype('float32'))
    gi,gs,gy=(strength(rgb)[mask] for rgb in (inv,sdxl,image))
    for v in (gi,gs,gy,gi-gs):
        pool(v)
    return inv,np.column_stack(columns).astype('float32'),(index,units,count)


def model(n):
    return nn.Sequential(nn.Linear(n,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))


def training_data(r):
    base_path=CACHE/(r['id']+'.png')
    rec=read(base_path.with_suffix('.json'))
    assert rec['protocol']==sha(OUT/'protocol.json') and sha(base_path)==rec['sha256']
    mask=im(r['mask'],'L')>0
    y=im(r['input']);base=im(base_path)
    assert np.array_equal(y[~mask],base[~mask])
    inverse,features,layout=blocks(y,mask,base)
    if features is None:
        return None
    target=im(r['target'])
    trusted=im(r['trusted_reference'],'L')>0
    visible=im(r['full_coverage_condition'],'L')>0
    good=(trusted&(visible|(im(r['alpha'],'L')==0)))[mask]
    if not good.any():
        return None
    index=layout[0][good]
    gt=target[mask][good].astype('float32')
    benefit=((inverse[mask][good]-gt)**2-(base[mask][good]-gt)**2).mean(1)
    delta=np.bincount(index,weights=benefit,minlength=len(features))
    valid=delta!=0
    if not valid.any():
        return None
    return features[valid],(delta[valid]>0).astype('float32'),np.abs(delta[valid])/good.sum(),int(good.sum())


def train():
    protocol=read(OUT/'protocol.json')
    cv2.setNumThreads(2);torch.manual_seed(protocol['seed'])
    chunks=[];coverage=[]
    for row in protocol['cases']:
        batch=training_data(row)
        if batch is not None:
            chunks.append(batch)
            coverage.append(dict(id=row['id'],source=row['source'],mask=row['mask_kind'],tone=row['tone'],
                                 tiles=len(batch[0]),supervised_pixels=batch[3],sdxl_wins=int(batch[1].sum())))
    arrays=[np.concatenate([chunk[i] for chunk in chunks]).astype('float32') for i in range(3)]
    mean=arrays[0].mean(0);scale=arrays[0].std(0).clip(.001)
    tx=torch.from_numpy(np.clip((arrays[0]-mean)/scale,-8,8)).cuda()
    labels=torch.from_numpy(arrays[1]).cuda()
    weights=torch.from_numpy(arrays[2]/arrays[2].mean()).cuda()
    net=model(tx.shape[1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=protocol['lr'],weight_decay=.01)
    history=[]
    for epoch in range(protocol['epochs']):
        loss_sum=0.
        for idx in torch.randperm(len(tx),device='cuda').split(protocol['batch']):
            opt.zero_grad(set_to_none=True)
            with training_autocast():
                logits=net(tx[idx]).flatten()
            assert logits.dtype==torch.bfloat16
            loss=nn.functional.binary_cross_entropy_with_logits(logits.float(),labels[idx],weight=weights[idx])
            assert torch.isfinite(loss)
            loss.backward();opt.step()
            loss_sum+=loss.item()*len(idx)
        history.append(loss_sum/len(tx))
    assert all(p.dtype==torch.float32 for p in net.parameters())
    ckpt=dict(state=net.cpu().state_dict(),mean=torch.from_numpy(mean),scale=torch.from_numpy(scale),
              protocol=sha(OUT/'protocol.json'),side=SIDE)
    tmp=ENDPOINT.with_suffix('.tmp')
    torch.save(ckpt,tmp);tmp.replace(ENDPOINT)
    write(OUT/'training.json',dict(weights=str(ENDPOINT),sha256=sha(ENDPOINT),implementation=sha(__file__),
                                  parameters=sum(p.numel() for p in net.parameters()),epochs=history,
                                  tiles=len(tx),sources=coverage,precision='cuda BF16, FP32 loss and master weights'))


class Selector:
    def __init__(self):
        rec=read(OUT/'training.json')
        assert sha(ENDPOINT)==rec['sha256'] and sha(__file__)==rec['implementation']
        ckpt=torch.load(ENDPOINT,map_location='cpu',weights_only=True)
        assert ckpt['protocol']==sha(OUT/'protocol.json') and ckpt['side']==SIDE
        self.mean=ckpt['mean'];self.scale=ckpt['scale']
        self.net=model(len(self.mean)).eval()
        self.net.load_state_dict(ckpt['state'])

    @torch.inference_mode()
    def apply(self,image,mask,base):
        inverse,features,layout=blocks(image,mask,base)
        routed=np.zeros(mask.shape,bool)
        decisions=np.array([],dtype=bool)
        if features is not None:
            x=((torch.from_numpy(features)-self.mean)/self.scale).clamp(-8,8)
            decisions=(self.net(x).flatten()>0).numpy()
            routed[mask]=decisions[layout[0]]
        result=inverse.copy()
        result[routed]=base[routed]
        return result,routed,inverse,layout,decisions


if __name__=='__main__':
    import argparse
    from PIL import Image
    parser=argparse.ArgumentParser(description='Train the local selector or apply its frozen research checkpoint.')
    sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('train')
    apply=sub.add_parser('apply')
    for key in ('input','mask','sdxl','output','route'):
        apply.add_argument('--'+key,required=True,type=Path)
    args=parser.parse_args()
    if args.action=='train':
        train()
    else:
        y=im(args.input);mask=im(args.mask,'L')>0;base=im(args.sdxl)
        if base.shape!=y.shape or mask.shape!=y.shape[:2] or not np.array_equal(y[~mask],base[~mask]):
            parser.error('Use a native-size SDXL repair created with the supplied input and mask, with mask-only writeback.')
        paths=[p.resolve() for p in (args.input,args.mask,args.sdxl,args.output,args.route)]
        if len(set(paths))!=len(paths) or any(p.suffix.lower()!='.png' for p in paths[-2:]):
            parser.error('Use distinct files and lossless PNG outputs.')
        output,routing,*_=Selector().apply(y,mask,base)
        Image.fromarray(output).save(args.output)
        Image.fromarray(routing.astype('uint8')*255).save(args.route)
