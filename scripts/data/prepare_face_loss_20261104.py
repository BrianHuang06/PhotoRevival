"""Mine target face crops; human visual acceptance is a separate frozen step."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import cv2,numpy as np,torch
from PIL import Image,ImageOps,ImageDraw
from facexlib.detection.retinaface import RetinaFace
from scripts.training.train_artefact_real import fingerprints
OUT=ROOT/'artifacts/evaluations/face_loss_20261104'
WEIGHTS=Path('D:/PhotoRevivalData/models/face_loss_20261104')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rgb(p):
    with Image.open(p) as im:return np.array(ImageOps.exif_transpose(im).convert('RGB'))
def detector():
    m=RetinaFace(network_name='mobile0.25',half=False,device='cuda')
    w=torch.load(WEIGHTS/'detection_mobilenet0.25_Final.pth',map_location='cpu',weights_only=True)
    m.load_state_dict({k.removeprefix('module.'):v for k,v in w.items()},strict=True)
    return m.eval().requires_grad_(False)
def mine():
    torch.set_num_threads(4);cv2.setNumThreads(1);OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'candidates').mkdir(exist_ok=True)
    known=read(ROOT/'artifacts/evaluations/lama_preserve_20261104/protocol.json')['normal_sources']
    pool=[dict(id=r['id'],path=r['path'],split=r['split'],origin='reviewed_normal') for r in known]
    pool += [dict(id=r['id'],path=r['path'],split=r['split'],origin='background_only') for r in read(ROOT/'artifacts/evaluations/scope_expansion_20261104/backgrounds.json') if r['content_type'] in ('single_portrait','group_portrait')]
    held=read(ROOT/'artifacts/evaluations/existing_case_review_20261104/records.json')
    fps=[fingerprints({'image':r['source']}) for r in held]
    model=detector();records=[];seen=[]
    for i,r in enumerate(pool):
        fp=fingerprints({'image':r['path']})
        if any(min((a^b).bit_count() for a in fp for b in f)<=10 for f in fps+seen):continue
        a=rgb(r['path']);h,w=a.shape[:2];scale=min(1,1400/max(h,w));small=cv2.resize(a,(round(w*scale),round(h*scale)))
        with torch.no_grad():faces=model.detect_faces(small[:,:,::-1].copy(),conf_threshold=.95)
        faces=sorted(faces,key=lambda f:(f[2]-f[0])*(f[3]-f[1]),reverse=True)
        chosen=None
        for f in faces:
            f=f.copy();f[:4]/=scale;f[5:]/=scale
            if min(f[2]-f[0],f[3]-f[1])<70:continue
            pts=f[5:].reshape(5,2)
            if np.linalg.norm(pts[0]-pts[1])<25:continue
            chosen=f;break
        if chosen is None:continue
        f=chosen;resize=min(1.5,210/(f[3]-f[1]));cx=(f[0]+f[2])/2;cy=(f[1]+f[3])/2
        mat=np.array([[resize,0,256-cx*resize],[0,resize,240-cy*resize]],np.float32)
        crop=cv2.warpAffine(a,mat,(512,512),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REFLECT_101)
        pts=f[5:].reshape(5,2)*resize+mat[:,2];box=f[:4]*resize+np.tile(mat[:,2],2)
        key=f'F{len(records):03d}';path=OUT/'candidates'/f'{key}.png';Image.fromarray(crop).save(path)
        records.append(dict(**r,key=key,source_sha256=sha(r['path']),crop=str(path),crop_sha256=sha(path),box=box.tolist(),landmarks=pts.tolist(),confidence=float(f[4]),fingerprints=fp))
        seen.append(fp)
        if i%20==0:print('MINED',i,len(records),flush=True)
    write(OUT/'candidates.json',records)
    for page in range((len(records)+39)//40):
        group=records[page*40:(page+1)*40];sheet=Image.new('RGB',(8*180,5*205),'white');d=ImageDraw.Draw(sheet)
        for k,r in enumerate(group):
            a=Image.open(r['crop']);b=np.array(r['box']);cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2;side=max(b[2]-b[0],b[3]-b[1])*1.45
            im=a.crop((cx-side/2,cy-side/2,cx+side/2,cy+side/2));im.thumbnail((178,178));x=k%8*180;y=k//8*205;sheet.paste(im,(x,y));d.text((x,y+180),r['key']+' '+r['id'],fill='black')
        sheet.save(OUT/f'face_candidates_{page}.jpg',quality=93)
    print('CANDIDATES',len(records),flush=True)
if __name__=='__main__':mine()
