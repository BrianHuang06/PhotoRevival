"""Explicit research adapter for frozen native512 detail-branch experiments."""
from functools import lru_cache
import json
from pathlib import Path
import threading
import numpy as np
import torch
from photo_revival import snake_detail_models as models
from photo_revival.scratch_detection import ScratchDetection

_LOCK=threading.RLock()


@lru_cache(maxsize=2)
def _load(path,device):
    c=json.loads(Path(path).read_text(encoding="utf8"));sha=models.lines.sha
    assert c["schema"]=="native512_detail_branch_v1"
    for path_key,hash_key in (("checkpoint","checkpoint_sha256"),("protocol","protocol_sha256")):
        assert sha(c[path_key])==c[hash_key]
    assert sha(models.__file__)==c["model_sha256"] and sha(models.lines.__file__)==c["line_models_sha256"]
    saved=torch.load(c["checkpoint"],map_location="cpu",weights_only=True)
    assert saved["run"]["arm"]==c["arm"] and saved["protocol_sha256"]==c["protocol_sha256"]
    return models.load(c["checkpoint"],device).eval().requires_grad_(False),c


class NativeDetailScratchDetector:
    def __init__(self,config_path,device="cpu"):
        if device not in ("cpu","cuda"):raise ValueError(device)
        self.path,self.device=str(Path(config_path).resolve()),device

    @staticmethod
    def positions(length):return [0] if length<=512 else sorted({*range(0,length-512+1,384),length-512})

    def detect(self,image):return self.detect_with_details(image).mask

    def detect_with_details(self,image):
        a=np.asarray(image)
        if a.dtype!=np.uint8 or a.ndim not in (2,3) or 0 in a.shape:raise ValueError("Expected nonempty uint8 image")
        if a.ndim==2:a=np.repeat(a[...,None],3,2)
        elif a.shape[2] not in (3,4):raise ValueError("Expected RGB or RGBA")
        a=a[...,:3];h,w=a.shape[:2]
        padded=np.pad(a,((0,max(0,512-h)),(0,max(0,512-w)),(0,0)),mode="reflect" if min(h,w)>1 else "edge")
        with _LOCK,torch.inference_mode():
            model,c=_load(self.path,self.device)
            if padded.shape[:2]==(512,512):
                score=model(models.lines.tensor(padded,self.device)).sigmoid()[0,0].cpu().numpy()[:h,:w];tiles=[[0,0,w,h]]
            else:
                ph,pw=padded.shape[:2];total=np.zeros((ph,pw),np.float32);weights=np.zeros_like(total);tiles=[]
                window=np.maximum(np.outer(np.hanning(512),np.hanning(512)),.05).astype(np.float32)
                for y in self.positions(ph):
                    for x in self.positions(pw):
                        value=model(models.lines.tensor(padded[y:y+512,x:x+512],self.device)).sigmoid()[0,0].cpu().numpy()
                        total[y:y+512,x:x+512]+=value*window;weights[y:y+512,x:x+512]+=window
                        tiles.append([x,y,min(w,x+512),min(h,y+512)])
                assert np.all(weights>0);score=(total/weights)[:h,:w]
        assert score.shape==(h,w) and np.isfinite(score).all()
        mask=(score>=c["threshold"]).astype(np.uint8)*255
        return ScratchDetection(mask,score,dict(algorithm="native512-detail-"+c["arm"],mask_origin="automatic_algorithm",uses_annotations=False,
            score_is_probability=False,threshold=c["threshold"],native_tile_size=512,tile_stride=384,tiles=tiles,resize=False,
            device=self.device,research_only=True,checkpoint_sha256=c["checkpoint_sha256"],protocol_sha256=c["protocol_sha256"]))
