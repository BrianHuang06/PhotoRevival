"""Output-independent morphology inventory and reference review for expanded evaluation."""
import sys,json,hashlib,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from PIL import Image,ImageDraw,ImageOps
OUT=ROOT/'artifacts/evaluations/thin_expansion_20261116'
DATA=Path('D:/PhotoRevivalData/datasets/thin_expansion_20261116')
DET=ROOT/'artifacts/evaluations/detector_fusion_20261116'
REP=ROOT/'artifacts/evaluations/fusion_repair_cfg1_20261116'
ARMS=('current','eomt','fusion')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def arr(p,mode='RGB'):return np.asarray(Image.open(p).convert(mode)).copy()
def mask(p):return arr(p,'L')>0
def save(p,a):Path(p).parent.mkdir(parents=True,exist_ok=True);Image.fromarray(a).save(p);return str(p)
def thin_regions(binary):
    # Strict elongated components; broad/network damage remains OTHER, never negative.
    labels,n=ndi.label(binary,np.ones((3,3),bool));result=np.zeros(binary.shape,bool);stats=[]
    for i,sl in enumerate(ndi.find_objects(labels),1):
        if sl is None:continue
        region=labels[sl]==i;area=int(region.sum())
        if area<20:continue
        yy,xx=np.nonzero(region)
        eig=np.linalg.eigvalsh(np.cov(np.stack([xx,yy])))
        elong=float(np.sqrt((eig[1]+.25)/(eig[0]+.25)))
        if elong<4:continue
        sk=skeletonize(region);length=int(sk.sum())
        if length<20:continue
        width=area/length
        if width>6:continue
        # Reject thick patches with thin appendages, not merely area/length.
        radius=ndi.distance_transform_edt(np.pad(region,1))[1:-1,1:-1][sk]
        p90=float(np.quantile(2*radius-1,.9))
        if p90>8:continue
        result[sl]|=region
        stats.append(dict(component=i,area=area,length=length,width=width,width_p90=p90,elongation=elong,box=[sl[1].start,sl[0].start,sl[1].stop,sl[0].stop]))
    return result,stats
def sheets(rows,pathkey,prefix,columns=4,side=256):
    for start in range(0,len(rows),columns*3):
        part=rows[start:start+columns*3];board=Image.new('RGB',(columns*side,3*(side+32)),'white');draw=ImageDraw.Draw(board)
        for j,r in enumerate(part):
            im=ImageOps.contain(Image.open(r[pathkey]).convert('RGB'),(side,side));x=(j%columns)*side;y=(j//columns)*(side+32);board.paste(im,(x,y));draw.text((x+3,y+side+3),r['id'],fill='black')
        board.save(OUT/f'{prefix}_{start//(columns*3):02}.jpg',quality=96)
def inventory():
    OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    plan=dict(scope='User requests expanded thin-scratch detection AND repair evaluation. No training/tuning/promotion.',
        morphology='8-connected components of visible maxRGB>=24, area>=20, skeleton>=20 pixels, covariance elongation>=4, area/skeleton<=6px, skeleton local width p90<=8px at1024. Other visible damage remains positive in normal-FPR evaluation. Operational shape labels, not human semantic ground truth.',
        polarity='Per-pixel signed luminance input-reference, not donor intended tone; maxRGB24-47 vs48+ contrast; component mean width<=3 vs>3-6.',
        additional='24 source/content-separated reviewed references from historical61reserve;24 distinct user texture donors, native elongated components, light/dark x low/high alpha strength=96 cases +24 identity. Known donors, new recent-evaluation photo sources, historical exposure disclosed. No procedural drawn lines.',
        frozen_models='Existing calibrated current SegFormer/full EoMT/fusion; same SDXL+LoRA CFG1/1024/.95/28steps/seed42; all new cases three arms.',
        selection='Reference content-balanced stable SHA order, independent of predictions. Donors stable SHA among at least100 candidate pixels, at least20-length components; review before inference. Visual exclusions based only on reference/donor quality. Record all candidates and exclusions.',
        statistics='250 existing cases stratified, new cases separately; pixel pooled AND per-image mean, source bootstrap10000; normal FPR and MAE, residual missed vs selected, normal changed>=24. Six historical controls remain separate.',
        visual_plan='Review all24 references and donors before inference; after inference first stable-hash case each source plus top3 damage regressions and normal harm per comparator; native crops selected by truth density independent of outputs. Review controls at maximal automatic-mask density.')
    if (OUT/'plan.json').exists():assert read(OUT/'plan.json')==plan
    else:write(OUT/'plan.json',plan)
    parent=read(REP/'protocol.json');inventory=[];donors=[]
    for c in parent['cases']:
        if c['group']!='materials':continue
        m,stats=thin_regions(mask(c['mask']));d=DATA/'existing'/c['id'];save(d/'thin.png',m.astype('uint8')*255)
        # Donor shape independent of target visibility, retain original alpha values inside component.
        alpha=arr(c['alpha'],'L');dm,ds=thin_regions(alpha>=32);fa=np.where(dm,alpha,0).astype('uint8');save(d/'donor_alpha.png',fa)
        preview=np.full((1024,1024,3),64,np.uint8);preview[dm]=np.stack([fa[dm]]*3,1)
        save(d/'donor.png',preview)
        inventory.append(dict(id=c['id'],source=c['source'],thin=str(d/'thin.png'),thin_sha256=sha(d/'thin.png'),thin_pixels=int(m.sum()),components=stats,donor_alpha=str(d/'donor_alpha.png'),donor_pixels=int(dm.sum()),donor_components=ds,donor_preview=str(d/'donor.png'),original_alpha=c['alpha'],original_alpha_sha256=sha(c['alpha'])))
        if dm.sum()>=100:donors.append(inventory[-1])
    write(OUT/'morphology_inventory.json',inventory)
    donors=sorted(donors,key=lambda r:hashlib.sha256(('thin20261116:'+r['id']).encode()).hexdigest())
    write(OUT/'donor_candidates.json',donors);sheets([dict(r,preview=r['donor_preview']) for r in donors[:36]],'preview','donors',3,340)
    rows=list(csv.DictReader(open(ROOT/'data/work/markedimages_v1/manifest.csv',encoding='utf-8-sig')));byid={r['dataset_id']:r for r in rows}
    reserve=read(ROOT/'artifacts/data/sdxl_supervision_20261110/test_reserve.json');tp=read(DET/'protocol_v2.json');used=set(tp['training_sources']+tp['calibration_sources']+tp['assessment_sources'])
    train=read('D:/PhotoRevivalData/datasets/sdxl_supervision_1024_20261111/train.json');used|={r['source'] for r in train};groups={r['content_group'] for r in train}
    candidates=[]
    for r in reserve:
        if r['source'] in used or r['content_group'] in groups:continue
        row=byid[r['id']];meta=json.loads(row['original_index_json']);path=ROOT/'MarkedImages'/row['export_path']
        assert path.exists() and sha(path)==meta['export_sha256']
        candidates.append(dict(r,original=str(path),original_sha256=sha(path),content_type=meta.get('content_type','unknown')))
    ordered=[];counts={}
    while candidates:
        c=min(candidates,key=lambda r:(counts.get(r['content_type'],0),hashlib.sha256(('thin20261116:'+r['id']).encode()).hexdigest()));candidates.remove(c);counts[c['content_type']]=counts.get(c['content_type'],0)+1
        from scripts.data.generate_restoration_pairs import fit_target
        with Image.open(c['original']) as im:target,geometry=fit_target(ImageOps.exif_transpose(im),1024,'crop')
        c['target']=save(DATA/'references'/c['id']/'target.png',np.asarray(target));c['geometry']=geometry;c['target_sha256']=sha(c['target']);ordered.append(c)
    write(OUT/'reference_candidates.json',ordered);sheets(ordered[:36],'target','references',4,256)
    print(json.dumps(dict(material_cases=len(inventory),thin_cases=sum(r['thin_pixels']>0 for r in inventory),thin_pixels=sum(r['thin_pixels'] for r in inventory),eligible_donors=len(donors),reference_candidates=len(ordered)),ensure_ascii=False))
if __name__=='__main__':inventory()
