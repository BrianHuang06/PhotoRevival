"""Freeze extra reference-only regions in the historical ARTeFACT validation partition."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/data'))
from build_wide_hard_cases_20261118 import PROTOCOL,region,make_mask,WHITE,CRACK,NORMAL
from mine_wide_failures_20261118 import read,write,sha,np,Image,cv2
OUT=ROOT/'artifacts/evaluations/hard22_fusion_20261119/heldout_review'
REGIONS=[
    region('AF074_crack',WHITE,'横穿背景的宽白破带','0,112 51,104 105,99 146,82 186,75 182,84 154,96 116,109 94,119 51,121 0,126',161),
    region('AF078_crack',WHITE,'人物衣服裂口的露白部分','138,105 144,106 149,145 157,176 173,223 154,223 142,182 134,157',163),
    region('AF113_white',WHITE,'撕破照片边缘露出的纤维带','131,3 161,3 145,58 143,110 128,165 127,213 103,213 110,149 119,115 123,60',150),
    region('AF073_crack',CRACK,'额头上方斜裂变宽的右段','148,64 170,69 181,86 220,99 223,111 180,103 162,86 150,75'),
    region('AF049_crack',CRACK,'草地背景中的斜向亮裂','79,219 103,187 127,142 162,89 133,148 107,195 90,222',140),
    region('AF123_crack',CRACK,'背景右上角的斜裂','183,39 207,10 222,0 219,9 202,25 188,48 182,52'),
    region('AF049_crack',NORMAL,'草地连续印刷网纹','12,14 95,14 95,97 12,97'),
    region('AF074_crack',NORMAL,'深浅过渡的背景颗粒','76,17 132,17 132,59 76,59'),
    region('AF078_crack',NORMAL,'暗衣服上的自然明暗','20,39 70,42 72,102 19,97'),
    region('AF113_white',NORMAL,'水平家具表面纹理','15,57 83,58 82,115 16,113'),
]
def main():
    props={p['key']:p for p in read(OUT/'af_proposals.json')};prior=read(PROTOCOL)
    refs={r['review_id']:r for r in prior['validation']};rows=[]
    for j,d in enumerate(REGIONS):
        p=props[d['key']];r=refs[p['id']];k=p['side'];x,y=p['x'],p['y'];box=(x,y,x+k,y+k)
        assert sha(r['image'])==r['image_sha256'] and sha(r['annotation'])==r['annotation_sha256']
        a=np.array(Image.open(r['image']).convert('RGB').crop(box))
        lab=np.array(Image.open(r['annotation']).crop(box));lum=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
        n=d['kind']==NORMAL
        m=make_mask(lab.shape,d['polygon'])&(lum>=d['lo'])&(lum<=d['hi'])
        m&=(lab==0 if n else np.isin(lab,[1,2,7,9]))
        m=cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        if m.sum()<8:continue
        key=d['key']+str(j);path=OUT/(key+'.png');l=np.full(lab.shape,255,'uint8');l[m]=int(not n);Image.fromarray(l).save(path)
        rows.append(dict(key=key,id=p['id'],source_id=r['id'],source=str(ROOT/r['image']),source_sha256=r['image_sha256'],role='artefact_prior_validation',kind=d['kind'],feature=d['feature'],bbox_xyxy=list(box),label=str(path),label_sha256=sha(path),labeled_pixels=int(m.sum())))
    write(OUT/'validation.json',rows)
if __name__=='__main__':main()
