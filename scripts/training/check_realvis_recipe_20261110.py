import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import torch
from types import SimpleNamespace
from realvis_recipe_support_20261110 import recipe_loss

def main():
 config=SimpleNamespace(snr_gamma=0,mask_context_weight=.05)
 scheduler=SimpleNamespace(alphas_cumprod=torch.tensor([.5]))
 for channel in (0,1):
  prediction=torch.ones(1,4,4,4,requires_grad=True);weights=torch.zeros(1,3,4,4)
  weights[:,channel,1,2]=1
  loss,stats=recipe_loss(prediction,torch.zeros_like(prediction),weights,torch.tensor([0]),scheduler,config)
  loss.backward();gradient=prediction.grad.abs().sum(1)
  assert gradient[0,1,2]>0 and torch.count_nonzero(gradient)==1
  assert stats[('repair' if channel==0 else 'protect')+'_active']==1
 prediction=torch.ones(1,4,4,4,requires_grad=True)
 loss,_=recipe_loss(prediction,torch.zeros_like(prediction),torch.zeros(1,3,4,4),torch.tensor([0]),scheduler,config)
 loss.backward();assert torch.isfinite(loss) and prediction.grad.count_nonzero()==0
 print('PASS: damage and protection each propagate localized gradients; empty selection is finite and contributes zero')

if __name__=='__main__':main()
