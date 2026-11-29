"""Same automatic masks: retained A, unadapted LaMa, adapted preservation model."""
from pathlib import Path
import sys,os,argparse,time,html,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch,cv2
from PIL import Image,ImageOps
from photo_revival.lama_preserve_research import OUT,OLD,BASE,BASE_SHA,PreserveLaMa,tiled,tensor,read,write,sha
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from photo_revival.current_restoration import CurrentRestorationPipeline,CONFIG,HEAD
from scripts.evaluation.evaluate_artefact_current import board

def rgb(path):
    with Image.open(path) as im:return np.array(ImageOps.exif_transpose(im).convert('RGB'))
def overlay(a,m):
    z=a.copy();q=m>0;z[q]=np.rint(.45*z[q]+.55*np.array([245,45,30])).astype(np.uint8);return z
def qsave(path,z): Image.fromarray(z).save(path)
def metrics(output,target,valid,damage,mask):
    v=valid>0;d=(damage>0)&v;n=(damage==0)&v;m=mask>0
    delta=output.astype(np.float32)-target.astype(np.float32)
    mse=np.square(delta).mean(2);mae=np.abs(delta).mean(2)
    # Compare gradients to target, not sharpness alone (which can reward remaining scratches).
    dx=np.abs(np.diff(output.astype(np.float32),axis=1)-np.diff(target.astype(np.float32),axis=1)).mean(2)
    dy=np.abs(np.diff(output.astype(np.float32),axis=0)-np.diff(target.astype(np.float32),axis=0)).mean(2)
    vx=v[:,1:]&v[:,:-1];vy=v[1:,:]&v[:-1,:]
    return dict(damage_pixels=int(d.sum()),damage_squared_error=float(mse[d].sum()),
                selected_damage_pixels=int((d&m).sum()),selected_damage_squared_error=float(mse[d&m].sum()),
                normal_pixels=int(n.sum()),normal_absolute_error=float(mae[n].sum()),normal_change_gt8=int((np.max(np.abs(delta),2)[n]>8).sum()),
                selected_normal_pixels=int((n&m).sum()),selected_normal_absolute_error=float(mae[n&m].sum()),
                edge_pixels=int(vx.sum()+vy.sum()),edge_absolute_error=float(dx[vx].sum()+dy[vy].sum()))

def development(p,base,model):
    path=OUT/'development_results.json';records=read(path) if path.exists() else []
    done={(r['id'],r['detector']) for r in records};pipeline=CurrentRestorationPipeline()
    for i,row in enumerate(r for r in read(OUT/'manifest.json') if r['split']=='development'):
        with np.load(row['path']) as z:
            a,y,v,d=z['x'],z['y'],z['valid'],z['damage'];scores=[z['score0'],z['score1']]
        for di,score in enumerate(scores):
            if (row['id'],di) in done:continue
            mask=(score>=.1).astype(np.uint8)*255
            aa,telea=pipeline.repair(a,mask)
            pre=tiled(base,a,mask,score,False);new=tiled(model,a,mask,score)
            outputs=dict(input=a,telea=telea,A=aa,pretrained=pre,adapted=new)
            records.append(dict(id=row['id'],source=row['source'],kind=row['kind'],detector=di,
                arms={name:metrics(z,y,v,d,mask) for name,z in outputs.items()}))
        write(path,records)
        if (i+1)%12==0:print('DEVELOPMENT',i+1,flush=True)
    pipeline.cleanup()
    summary=[]
    for di in [0,1]:
        for arm in ['input','telea','A','pretrained','adapted']:
            sums=collections.Counter()
            for r in records:
                if r['detector']==di:sums.update(r['arms'][arm])
            summary.append(dict(detector=di,arm=arm,damage_mse=sums['damage_squared_error']/max(sums['damage_pixels'],1),
                normal_mae=sums['normal_absolute_error']/max(sums['normal_pixels'],1),
                selected_normal_mae=sums['selected_normal_absolute_error']/max(sums['selected_normal_pixels'],1),
                edge_mae=sums['edge_absolute_error']/max(sums['edge_pixels'],1),counts=dict(sums)))
    write(OUT/'development_summary.json',summary)

def real_photos(p,base,model):
    detectors=[NativeZooScratchDetector(x['config'],'cuda') for x in p['detectors']]
    tasks=[('images',r,r['id'],r['path'],r['sha256']) for r in p['comparison']]
    priority=['D070','D021','D005','D071','D072']
    tasks.sort(key=lambda t:priority.index(t[2]) if t[2] in priority else len(priority))
    tasks += [('validation',r,r['review_id'],str(ROOT/r['image']),r['image_sha256']) for r in p['validation']]
    pipeline=CurrentRestorationPipeline()
    for i,(split,row,rid,source,digest) in enumerate(tasks):
        assert sha(source)==digest
        a=rgb(source);prior=OLD/split/rid;oldrecord=read(prior/'record.json')
        for di,oldname,label in ([(1,'new010','recent'),(0,'baseline','retained')] if split=='images' else [(1,'new010','recent')]):
            folder=OUT/split/rid/label;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'record.json').exists():continue
            details=detectors[di].detect_with_details(a);score=details.score
            assert sha(prior/(oldname+'_mask.png'))==oldrecord['arms'][oldname]['mask_sha256']
            # Replay the exact historical automatic mask, including threshold-boundary
            # pixels; scores are conditioning only and never replace the fixed support.
            mask=np.array(Image.open(prior/(oldname+'_mask.png')))
            replay_difference=int((mask!=details.mask).sum())
            assert sha(prior/(oldname+'_A.png'))==oldrecord['arms'][oldname]['repair_sha256']
            aa=rgb(prior/(oldname+'_A.png'))
            # Telea attribution baseline uses the exact current A preprocessing.
            work=Image.fromarray(a);work.thumbnail((1024,1024),Image.Resampling.LANCZOS)
            sm=np.array(Image.fromarray(mask).resize(work.size,Image.Resampling.NEAREST))
            filled=cv2.inpaint(np.array(work),sm,3,cv2.INPAINT_TELEA)
            projected=np.array(Image.fromarray(filled).resize((a.shape[1],a.shape[0]),Image.Resampling.BICUBIC))
            telea=a.copy();telea[mask>0]=projected[mask>0]
            pre=tiled(base,a,mask,score,False);new=tiled(model,a,mask,score)
            outputs=dict(telea=telea,A=aa,pretrained=pre,adapted=new)
            info={}
            for name,z in outputs.items():
                assert z.shape==a.shape and not np.any(z[mask==0]!=a[mask==0])
                qsave(folder/(name+'.png'),z)
                info[name]=dict(sha256=sha(folder/(name+'.png')),changed_pixels=int(np.any(z!=a,2).sum()),outside_mask_changes=0)
            qsave(folder/'mask.png',mask)
            board([a,aa,new],['原图','现有 A · 相同自动选区','LaMa 保真微调 · 相同自动选区'],folder/'comparison.jpg')
            board([a,pre,new],['原图','未微调 LaMa','LaMa 保真微调'],folder/'adaptation.jpg')
            board([a,overlay(a,mask),telea,aa,pre,new],['原图','固定自动检测 0.1','Telea','现有 A','未微调 LaMa','保真微调'],folder/'all.jpg')
            record=dict(id=rid,source=source,source_sha256=digest,detector=di,mask_sha256=sha(folder/'mask.png'),
                mask_fraction=float((mask>0).mean()),outputs=info,
                automatic_mask_origin='Exact cached automatic mask used by the displayed A output',
                recomputed_threshold_boundary_differences=replay_difference)
            if split=='validation':
                g=np.array(Image.open(ROOT/row['annotation']));v=(g==0).astype(np.uint8)
                record['labelled_normal']={name:metrics(z,a,v,np.zeros_like(v),mask) for name,z in outputs.items()}
            write(folder/'record.json',record)
        print('FULL PHOTOS',i+1,'/',len(tasks),rid,flush=True)
    pipeline.cleanup()

def report(p):
    for split,rows,title in [('images',p['comparison'],'36张历史照片'),('validation',p['validation'],'33张标注验证照片')]:
        cards=[]
        for r in rows:
            rid=r['id'] if split=='images' else r['review_id'];sections=[]
            for label,title2 in ([('recent','近期定向检测器 0.1'),('retained','当前保留检测器 0.1')] if split=='images' else [('recent','近期定向检测器 0.1')]):
                f=OUT/split/rid/label
                if not (f/'record.json').exists():continue
                rel=f.relative_to(OUT).as_posix()
                sections.append(f'<h3>{title2}：各修复器选区完全相同</h3><a href="{rel}/comparison.jpg"><img src="{rel}/comparison.jpg" loading="lazy"></a><details><summary>未微调 LaMa 对照、检测和全部方法</summary><img src="{rel}/adaptation.jpg" loading="lazy"><a href="{rel}/all.jpg"><img src="{rel}/all.jpg" loading="lazy"></a></details><p><a href="{rel}/A.png">A 原尺寸</a> · <a href="{rel}/adapted.png">新模型原尺寸</a> · <a href="{rel}/pretrained.png">未微调 LaMa 原尺寸</a></p>')
            cards.append('<article><h2>'+html.escape(rid+' / '+', '.join(r.get('aliases',[])))+'</h2>'+''.join(sections)+'</article>')
        page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>修复模型保真微调对照</title><style>body{font:17px/1.7 system-ui;background:#f5f3ed;color:#24332e;margin:24px}article{background:white;margin:24px 0;padding:18px}img{width:100%;height:auto}a{color:#176954}summary{cursor:pointer}</style><h1>'+title+'：检测固定，只比较修复</h1><p><a href="reviewed.html">结论与重点案例</a> · <a href="index.html">历史照片</a> · <a href="validation.html">标注验证照片</a></p><p>LaMa 预训练模型仅微调解码卷积和新增保真融合层；原图参与融合，使用像素、边缘和冻结 VGG16 感知约束。没有全量重训 LaMa。原 A 与未微调 LaMa 分别保留作对照，关闭温和增强。所有方法只写回同一自动遮罩，图片均为整图。</p><p>旧照片是回归案例，不是新盲测。正常区少改动必须与实际去除破损一起判断。默认方案未更换。</p>'+''.join(cards)+'</html>'
        (OUT/('index.html' if split=='images' else 'validation.html')).write_text(page,encoding='utf-8')
    write(OUT/'completion.json',dict(training_complete=True,historical=36,validation=33,mask_cases=105,default_changed=False,visual_review='pending',verification='pending'))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['all','development','real','report']);args=ap.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1)
    p=read(OUT/'protocol.json')
    frozen=dict(runner_sha256=sha(__file__),implementation_sha256=sha(ROOT/'src/photo_revival/lama_preserve_research.py'),
        protocol_sha256=sha(OUT/'protocol.json'),checkpoint_sha256=sha(OUT/'trained/endpoint.pt'),A_sha256=sha(HEAD))
    if (OUT/'evaluation_protocol.json').exists():assert read(OUT/'evaluation_protocol.json')==frozen
    else:write(OUT/'evaluation_protocol.json',frozen)
    if args.stage!='report':
        base=torch.jit.load(str(BASE),map_location='cuda').eval()
        for parameter in base.parameters():parameter.requires_grad_(False)
        model=PreserveLaMa().load_adapted(OUT/'trained/endpoint.pt').eval().requires_grad_(False)
        if args.stage in ['all','development']:development(p,base,model)
        if args.stage in ['all','real']:real_photos(p,base,model)
    report(p);print('EVALUATION COMPLETE',flush=True)
