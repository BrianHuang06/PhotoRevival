"""Training-only semantic supervision for the unchanged retained A head."""
from pathlib import Path
import json,hashlib
import cv2,numpy as np,torch
from torch.nn import functional as F
from facexlib.detection.align_trans import get_reference_facial_points
from facexlib.detection.matlab_cp2tform import get_similarity_transform_for_cv2
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/face_loss_20261104'
WEIGHTS=Path('D:/PhotoRevivalData/models/face_loss_20261104')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tensor(a):return torch.from_numpy(a.astype(np.float32)/255).permute(2,0,1)[None].cuda()
def plane(a):return torch.from_numpy(a.astype(np.float32))[None,None].cuda()
def face_grid(pts,shape=(512,512)):
    ref=get_reference_facial_points(default_square=True)
    mat=get_similarity_transform_for_cv2(np.array(pts,np.float32),ref)
    inv=cv2.invertAffineTransform(mat);yy,xx=np.mgrid[:112,:112]
    coords=np.stack([xx,yy,np.ones_like(xx)],-1)@inv.T
    h,w=shape;coords=(coords+.5)/np.array([w,h])*2-1
    return coords.astype(np.float32),mat
def align(x,grid):return F.grid_sample(x,grid,mode='bilinear',padding_mode='border',align_corners=False)
def recognition():
    from facexlib.recognition.arcface_arch import Backbone
    m=Backbone(num_layers=50,drop_ratio=.6,mode='ir_se')
    m.load_state_dict(torch.load(WEIGHTS/'recognition_arcface_ir_se50.pth',map_location='cpu',weights_only=True),strict=True)
    return m.cuda().eval().requires_grad_(False)
def l1(a,b,m):return ((a-b).abs()*m).sum()/(m.sum()*3).clamp_min(1)
def mse(a,b,m):return ((a-b).square()*m).sum()/(m.sum()*3).clamp_min(1)
def gradient(a,b,m):
    return l1(a[:,:,:,1:]-a[:,:,:,:-1],b[:,:,:,1:]-b[:,:,:,:-1],m[:,:,:,1:]*m[:,:,:,:-1])+l1(a[:,:,1:]-a[:,:,:-1],b[:,:,1:]-b[:,:,:-1],m[:,:,1:]*m[:,:,:-1])
def load_pair(row):
    with np.load(row['path']) as z:a={k:z[k] for k in z.files}
    x=tensor(a['x']);y=tensor(a['y']);t=tensor(a['telea']);m=plane(a['mask']);v=plane(a['valid']);d=plane(a['damage'])
    inp=torch.cat([2*x-1,2*t-1,m,torch.zeros((1,7,512,512),device='cuda')],1)
    return a,x,y,t,m,v,d,inp
