"""Run the author's pinned EoMT model in an isolated Transformers overlay."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np  # Preserve project NumPy ABI before adding the isolated overlay.
import sys,json,time,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
RUNTIME=Path('D:/PhotoRevivalData/runtimes/eomt_transformers562')
sys.path.insert(0,str(RUNTIME))
import torch,transformers
from PIL import Image,ImageOps
from transformers import AutoImageProcessor,AutoModelForUniversalSegmentation
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/author_eomt_originals_20261103'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x)),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def semantic_scores(outputs):
    masks=torch.nn.functional.interpolate(outputs.masks_queries_logits,size=(512,512),mode='bilinear')
    classes=outputs.class_queries_logits.softmax(dim=-1)[...,:-1]
    return torch.einsum('bqc,bqhw->bchw',classes,masks.sigmoid())
def geometry_check(processor):
    checks=[]
    for h,w in [(300,600),(600,300),(512,512)]:
        im=Image.new('RGB',(w,h),'white')
        unpadded=processor(images=im,do_pad=False,return_tensors='pt')['pixel_values']
        rh,rw=unpadded.shape[-2:]
        scores=torch.zeros(1,2,512,512);scores[:,0]=1
        scores[:,0,:rh//2,:rw//2]=0;scores[:,1,:rh//2,:rw//2]=1
        fixed=processor.unpad_image(scores,[(h,w)],processor.size)[0].argmax(0).numpy()
        demo=torch.nn.functional.interpolate(scores,size=(h,w),mode='bilinear',align_corners=False)[0].argmax(0).numpy()
        yy,xx=np.where(fixed==1);assert abs((xx.max()+1)-w/2)<=2 and abs((yy.max()+1)-h/2)<=2
        error=float((fixed!=demo).mean());assert error>0 if h!=w else error==0
        checks.append(dict(original=[w,h],resized=[rw,rh],demo_vs_aligned_difference=error,aligned_half_rectangle_correct=True))
    write(OUT/'geometry_verification.json',dict(passed=True,checks=checks,issue='Official demo semantic postprocess resizes padded square without undoing bottom/right padding; use processor.unpad_image before argmax.'))
def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=read(OUT/'protocol.json');assert sha(__file__)==p['author_runner_sha256']
    source=read(OUT/'download_complete.json');modelpath=Path(source['path'])
    for name,expected in source['sha256'].items():assert sha(modelpath/name)==expected
    processor=AutoImageProcessor.from_pretrained(modelpath,local_files_only=True)
    geometry_check(processor)
    model,loading=AutoModelForUniversalSegmentation.from_pretrained(modelpath,local_files_only=True,output_loading_info=True)
    assert not loading.get('missing_keys') and not loading.get('unexpected_keys') and not loading.get('mismatched_keys'),loading
    model=model.to('cuda').float().eval().requires_grad_(False)
    assert model.config.id2label[16]=='Background'
    write(OUT/'author_runtime.json',dict(transformers=transformers.__version__,torch=torch.__version__,numpy=np.__version__,dtype='float32',processor=processor.to_dict(),model_class=type(model).__name__,loading_info=loading,model_revision=source['revision'],runtime=str(RUNTIME)))
    for index,row in enumerate(p['items']):
        folder=OUT/'images'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'author_detection.json').exists():continue
        start=time.monotonic();assert sha(row['path'])==row['sha256']
        with Image.open(row['path']) as im:im=ImageOps.exif_transpose(im).convert('RGB')
        inputs=processor(images=im,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            outputs=model(**inputs)
            scores=semantic_scores(outputs)
            pred=processor.unpad_image(scores,[(im.height,im.width)],processor.size)[0].argmax(0).cpu().numpy().astype(np.uint8)
            demo=processor.post_process_semantic_segmentation(outputs,target_sizes=[(im.height,im.width)])[0].cpu().numpy().astype(np.uint8)
        assert pred.shape==(im.height,im.width) and pred.max()<=16
        mask=np.isin(pred,p['repair_class_ids']).astype(np.uint8)*255
        Image.fromarray(pred).save(folder/'author_classes.png');Image.fromarray(mask).save(folder/'author_mask.png');Image.fromarray(demo).save(folder/'author_demo_unaligned_classes.png')
        record=dict(seconds=time.monotonic()-start,processed_shape=list(inputs['pixel_values'].shape),class_pixels={model.config.id2label[i]:int((pred==i).sum()) for i in range(17)},selected_fraction=float((mask>0).mean()),demo_vs_aligned_difference=float((pred!=demo).mean()),mask_sha256=sha(folder/'author_mask.png'),classes_sha256=sha(folder/'author_classes.png'))
        write(folder/'author_detection.json',record)
        print('AUTHOR',index+1,'/',len(p['items']),row['id'],'mask',round(record['selected_fraction']*100,2),'%',round(record['seconds'],2),'s',flush=True)
        del outputs,inputs,scores
    print('AUTHOR DETECTION COMPLETE',flush=True)
if __name__=='__main__':main()
