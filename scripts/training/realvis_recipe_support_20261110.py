"""Explicit mask roles and separately normalized losses for this experiment."""
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

def roles(config,name,damage,flip):
 if config.recipe_arm=='control':return damage,damage
 row=config.recipe_rows[name]
 # Define regions BEFORE resizing so mixed cells retain their area fractions.
 detector=np.asarray(Image.open(row['automatic']).convert('L'))>0
 truth=np.asarray(Image.open(row['damage']).convert('L'))>0
 a=torch.from_numpy(detector.astype('float32'))[None,None].to(damage.device)
 d=torch.from_numpy(truth.astype('float32'))[None,None].to(damage.device)
 repair=a*d;protect=a*(1-d)
 ring=(F.max_pool2d(a,9,1,4)-a).clamp_min(0)*(1-d)
 weights=torch.cat([repair,protect,ring],dim=1)
 weights=F.interpolate(weights,size=damage.shape[-2:],mode='area')
 a=F.interpolate(a,size=damage.shape[-2:],mode='nearest')
 if flip:a=torch.flip(a,[-1]);weights=torch.flip(weights,[-1])
 return a,weights

def recipe_loss(prediction,target,weights,timesteps,scheduler,config):
 from photo_revival.training.common import min_snr_weight
 error=(prediction.float()-target.float()).square().mean(1,keepdim=True)
 weights=F.interpolate(weights.float(),size=error.shape[-2:],mode='area')
 snr=min_snr_weight(scheduler,timesteps,config.snr_gamma)
 terms=[];stats={}
 for i,label in enumerate(('repair','protect','context')):
  w=weights[:,i:i+1];area=w.sum((1,2,3));active=area>0
  per=(error*w).sum((1,2,3))/area.clamp_min(1e-8)
  value=(per*snr*active).sum()/active.sum().clamp_min(1)
  terms.append(value);stats[label]=float(value.detach());stats[label+'_active']=int(active.sum())
 # Empty automatic selections carry no repair/protection gradient; no invented mask.
 return terms[0]+terms[1]+config.mask_context_weight*terms[2],stats

def install_copy(destination,source):
 text=source.read_text(encoding='utf-8')
 text='from realvis_recipe_support_20261110 import roles, recipe_loss\n'+text.replace('from __future__ import annotations','')
 def replace(old,new):
  nonlocal text
  assert text.count(old)==1,old
  text=text.replace(old,new)
 replace('    pixel_mse = F.mse_loss(prediction.float(), target.float(), reduction="none").mean(dim=1)',
 '''    if getattr(config, 'recipe_arm', None) == 'improved':
        return recipe_loss(prediction,target,latent_mask,timesteps,noise_scheduler,config)
    pixel_mse = F.mse_loss(prediction.float(), target.float(), reduction="none").mean(dim=1)''')
 replace('    if config.mask_normalized_loss:\n        if latent_mask is None:',
         '    if config.mask_normalized_loss and bool(latent_mask.sum() > 0):\n        if latent_mask is None:')
 replace('                generation_support = mask_tensor\n                loss_support = mask_tensor',
         '                generation_support, loss_support = roles(config,name,mask_tensor,flip)')
 replace('                    unet_mask = supervision_mask\n                    gate_mask = supervision_mask',
 '''                    unet_mask = resize_binary_mask(generation_support, clean_latent.shape[-2:]).to(clean_latent.dtype)
                    gate_mask = unet_mask
                    if config.recipe_arm == 'improved':
                        supervision_mask = F.interpolate(loss_support.float(),size=clean_latent.shape[-2:],mode='area')''')
 destination.write_text(text,encoding='utf-8')
