"""Conservative image-reviewed background patches beside training dark scratches."""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.training import refine_segformer_paired_dark as reference

read, write, sha, rgb, gray = reference.read, reference.write, reference.sha, reference.rgb, reference.gray
OUT = ROOT/'artifacts/evaluations/segformer_boundary_guard_20261025'
DATA = ROOT/'data/work/segformer_boundary_guard_20261025'
BOXES = {
 'R04': [[340,259,355,267], [356,240,370,247], [373,284,383,290],
         [388,263,399,270], [401,318,411,328], [421,300,432,307],
         [421,349,431,357], [449,330,459,338], [452,385,461,393],
         [477,365,486,372], [490,262,498,268], [494,289,505,294]],
 'R13': []
}


def make_guard(row):
    mask = np.zeros((512,512), bool)
    for l,t,r,b in BOXES[row['id']]: mask[t:b,l:r] = True
    label = gray(row['label'])
    # Explicit hand boxes only. A buffer protects all existing positive cores;
    # it never creates a negative ring around sparse labels.
    distance = cv2.distanceTransform((label != 1).astype(np.uint8), cv2.DIST_L2, 5)
    return mask & (label == 255) & (distance >= 6.)


def prepare():
    assert not (OUT/'protocol.json').exists()
    reference.check()
    dataset = read(reference.OUT/'dataset.json')
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    items = []
    for row in dataset['items']:
        image, label = rgb(row['image']), gray(row['label'])
        assert sha(row['image']) == row['image_sha256'] and sha(row['label']) == row['label_sha256']
        guard = make_guard(row)
        folder = DATA/row['id']; folder.mkdir(parents=True,exist_ok=True)
        Image.fromarray(guard.astype(np.uint8)*255).save(folder/'guard.png')
        combined = label.copy(); combined[guard] = 0
        Image.fromarray(combined).save(folder/'review_labels.png')
        display = image.copy(); display[label==1] = [255,40,55]
        display[guard] = np.rint(.35*display[guard] + .65*np.array([0,225,220])).astype(np.uint8)
        box = (328,230,512,424) if row['id']=='R04' else tuple(row['detail_box'])
        parts = [Image.fromarray(image).crop(box),Image.fromarray(display).crop(box)]
        w,h = parts[0].width*3,parts[0].height*3
        board = Image.new('RGB',(2*w,h+34),(22,29,38)); d = ImageDraw.Draw(board)
        for i,part in enumerate(parts):
            board.paste(part.resize((w,h),Image.Resampling.NEAREST),(i*w,34))
            d.text((i*w+4,4),'原像素3倍；红=旧划痕核心，青=新正常背景' if i else row['id']+' 原图',font=font,fill='white')
        (OUT/'review').mkdir(parents=True,exist_ok=True);board.save(OUT/'review'/f'{row["id"]}_labels.png')
        items.append(row | {'guard':str(folder/'guard.png'),'guard_sha256':sha(folder/'guard.png'),
                           'guard_pixels':int(guard.sum()),'guard_boxes':BOXES[row['id']],
                           'review_label':str(folder/'review_labels.png'),'review_label_sha256':sha(folder/'review_labels.png'),
                           'note':'Only manually selected background patches, >=6px from existing core. Bright rims and crossing lines remain unknown.' if guard.any() else 'Nearby texture and other damage ambiguous; no new normal label accepted.'})
    write(OUT/'dataset.json',{'schema':'segformer_boundary_guard_v1','script_sha256':sha(__file__),
          'reference_dataset_sha256':sha(reference.OUT/'dataset.json'),'items':items,
          'positive_labels_unchanged':True,'guard_pixels':sum(r['guard_pixels'] for r in items),
          'independent_ground_truth':False,'uses_detector_predictions_for_labels':False,
          'semantics':'Sparse assistant-reviewed local background guards, not complete scratch boundaries. Base loss labels unchanged; guards have separate mean BCE loss.'})
    print([(r['id'],r['guard_pixels']) for r in items],flush=True)


if __name__=='__main__': prepare()
