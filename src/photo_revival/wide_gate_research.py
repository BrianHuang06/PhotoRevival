"""Correct overly conservative fusion; keep the trained no-Telea decoder frozen."""
from pathlib import Path
from photo_revival.wide_repair_research import OUT as PARENT,ROOT,load as load_parent,read,write,sha,tensor,tiled
import torch
OUT=ROOT/'artifacts/evaluations/wide_gate_20261104'

def make():
    model=load_parent('preserve')
    for p in model.lama.parameters():p.requires_grad_(False)
    return model

def load(arm='gate'):
    saved=torch.load(OUT/arm/'endpoint.pt',map_location='cpu',weights_only=True)
    assert saved['parent_sha256']==sha(PARENT/'preserve/endpoint.pt')
    model=make();model.fusion.load_state_dict(saved['fusion']);return model.eval()
