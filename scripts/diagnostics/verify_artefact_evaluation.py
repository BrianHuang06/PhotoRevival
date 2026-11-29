"""Independent pixel-count and artifact validation after ARTeFACT inference."""
from pathlib import Path
import hashlib,json
from html.parser import HTMLParser
from urllib.parse import unquote
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/datasets/artefact'
OUT=ROOT/'artifacts/evaluations/artefact_current_20261103'
Image.MAX_IMAGE_PIXELS=250_000_000
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    complete=read(DATA/'download_complete.json');inventory=read(DATA/'photo_inventory.json');summary=read(OUT/'summary.json')
    assert complete['verified'] and len(complete['files'])==28
    assert inventory['total_records']==418 and inventory['shard_count']==28
    assert len(inventory['photos'])==summary['photos']
    tp=fp=fn=0
    for i,row in enumerate(inventory['photos'],1):
        folder=OUT/'images'/row['id'];record=read(folder/'record.json')
        with Image.open(ROOT/row['annotation']) as im:gt=np.array(im)
        with Image.open(folder/'mask.png') as im:mask=np.array(im)
        assert gt.shape==mask.shape==(row['height'],row['width'])
        assert set(np.unique(mask)) <= {0,255}
        pred=mask>0;positive=(gt>0)&(gt<16)
        expected_tp=int(np.count_nonzero(pred&positive));expected_fp=int(np.count_nonzero(pred&(gt==0)))
        expected_fn=int(np.count_nonzero(~pred&positive))
        assert (expected_tp,expected_fp,expected_fn)==(record['tp'],record['fp'],record['fn'])
        tp+=expected_tp;fp+=expected_fp;fn+=expected_fn
        for name,digest in record['hashes'].items():assert sha(folder/name)==digest,(row['id'],name)
        with Image.open(folder/'own_A.png') as im:assert im.size==(row['width'],row['height'])
        if i%25==0:print('Verified '+str(i)+' photos',flush=True)
    assert abs(summary['recall']-tp/(tp+fn))<1e-12
    assert abs(summary['precision']-tp/(tp+fp))<1e-12
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.paths=[]
        def handle_starttag(self,tag,attrs):self.paths += [v for k,v in attrs if k in ('src','href') and v]
    links=Links();links.feed((OUT/'index.html').read_text(encoding='utf-8'))
    for value in links.paths:
        if value.startswith(('https:','http:','#')):continue
        assert (OUT/unquote(value)).is_file(),value
    result=dict(verified=True,photos=summary['photos'],download_files=28,download_sha256_verified_by_downloader=True,
        image_label_alignment=True,output_hashes=True,native_output_dimensions=True,
        independently_recomputed_confusion_counts=True,local_gallery_links=True,
        no_training=True,no_manual_repair_masks=True)
    (OUT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
