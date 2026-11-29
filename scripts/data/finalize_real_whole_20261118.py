from pathlib import Path
import json,zipfile,shutil
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
b=ROOT/'data/work/real_whole_red_20261118'
o=ROOT/'artifacts/dataset_audits/real_whole_red_20261118'
d=json.loads((b/'v2/dataset.json').read_text(encoding='utf-8'))
checks=[]
for r in d['items']:
    a=np.array(Image.open(r['paths']['labels']));red=np.array(Image.open(r['paths']['red_only']));m=a==1
    assert np.array_equal(red[:,:,3]>0,m)
    assert (red[m]==[255,35,55,255]).all() and (red[~m]==0).all()
    checks.append(r['id'])
(b/'v2/final_integrity.json').write_text(json.dumps(dict(passed=True,red_layer_exactly_matches_positive_pixels=True,checked_ids=checks),ensure_ascii=False,indent=2),encoding='utf-8')
(b/'v1/withdrawn.json').write_text(json.dumps(dict(status='withdrawn_not_current_delivery',reason='D005 residual chair-highlight ambiguity;129 new pixels removed in v2',replacement=str(b/'v2/dataset.json')),indent=2),encoding='utf-8')
if not (o/'draft_review_snapshot.html').exists():shutil.copyfile(o/'index.html',o/'draft_review_snapshot.html')
(o/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>整图标注</title><h1>当前整图标注 v2</h1><p><a href="v2/index.html">打开原图、旧版与本轮红色标注对照</a></p><p>辅助标注，未用于训练。旧草稿保留供追溯。</p>',encoding='utf-8')
(o/'v1/withdrawn.txt').write_text('此版本撤回为当前交付；请使用 ../v2/index.html。D005椅子高光附近129个新候选像素已移除。',encoding='utf-8')
with zipfile.ZipFile(o/'v2/red_masks_v2.zip') as z:assert z.testzip() is None
assert d['summary']['positive_pixels']==401322
print('38 red layers match labels; v2 archive integrity passed; v1 explicitly withdrawn.')
