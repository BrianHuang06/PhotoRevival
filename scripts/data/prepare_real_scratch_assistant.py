"""Create a traceable, partial real-scratch annotation set from existing photos.

No detector predictions are used to author annotations. All labels are assistant
visual annotations, not independently verified human ground truth. Source photos
are unchanged; unreviewed pixels are ignored, never silently labeled negative.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/work/real_scratch_assistant_v1_20261022"
REPORT = ROOT / "artifacts/dataset_audits/real_scratch_assistant_v1_20261022"
INDEX = ROOT / "MarkedImages/indexes/dataset_index.csv"
SEED = 20261022


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def opened(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def font(size=16):
    return ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)


def candidates():
    if OUT.exists():
        raise FileExistsError("Preserve existing candidate/annotation package")
    all_rows = rows(INDEX)
    eligible = [r for r in all_rows if r["split"] != "test" and r["dataset_class"] == "damaged_obvious"]
    selected = []
    known = ["damaged_obvious_000197", "damaged_obvious_000803", "damaged_obvious_000759"]
    for sid in known:
        selected.append(next(r for r in eligible if r["dataset_id"] == sid))
    quotas = [("Library of Congress", 32), ("DigitaltMuseum", 16),
              ("The Metropolitan Museum of Art", 12), ("Wikimedia Commons", 12),
              ("赫达·莫里逊中国相册（Hedda Morrison）", 8),
              ("托马斯·查尔德中国摄影集（Lothar Lehmann 藏）", 8),
              ("Smithsonian Open Access", 5)]
    for provider, count in quotas:
        pool = [r for r in eligible if r["provider"] == provider and r not in selected]
        random.Random(f"{SEED}:{provider}").shuffle(pool)
        selected.extend(pool[:count])
    seen = set()
    items = []
    for r in selected:
        if r["export_sha256"] in seen:
            continue
        seen.add(r["export_sha256"])
        path = ROOT / "MarkedImages" / r["export_path"]
        if sha(path) != r["export_sha256"]:
            raise ValueError(f"Source hash mismatch: {path}")
        im = opened(path)
        item = dict(r)
        item.update(candidate_id=f"C{len(items)+1:03d}", image_path=relative(path),
                    native_width=im.width, native_height=im.height,
                    known_historical_diagnostic=r["dataset_id"] in known)
        items.append(item)
    write(OUT / "candidates.json", {"seed": SEED, "index_sha256": sha(INDEX),
          "test_excluded": True, "selection": "provider-stratified input-only visual screening; metadata is not a pixel label",
          "items": items})
    REPORT.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(items), 12):
        sheet = Image.new("RGB", (1600, 1320), "#eeede7")
        draw = ImageDraw.Draw(sheet)
        for n, item in enumerate(items[start:start+12]):
            x, y = n % 4 * 400, n // 4 * 440
            im = ImageOps.contain(opened(ROOT / item["image_path"]), (386, 380), Image.Resampling.LANCZOS)
            sheet.paste(im, (x+(400-im.width)//2, y+48+(380-im.height)//2))
            draw.text((x+8, y+4), f"{item['candidate_id']} | {item['dataset_id'].split('_')[-1]} | {item['native_width']}x{item['native_height']}", font=font(16), fill="black")
            draw.text((x+8, y+25), item["source_id"][:40], font=font(14), fill="black")
        sheet.save(REPORT / f"candidates_{start//12+1:02d}.jpg", quality=94)
    print(json.dumps({"candidates": len(items), "sheets": (len(items)+11)//12, "report": str(REPORT)}), flush=True)


def crops():
    """Extract manually selected native-pixel ROIs, retaining full-image context."""
    candidate_map = {r["candidate_id"]: r for r in read(OUT / "candidates.json")["items"]}
    selection = read(OUT / "selection.json")
    for n, spec in enumerate(selection["items"], 1):
        item = candidate_map[spec["candidate_id"]]
        im = opened(ROOT / item["image_path"])
        x, y, w, h = spec["roi"]
        if not (x >= 0 and y >= 0 and w > 0 and h > 0 and x+w <= im.width and y+h <= im.height):
            raise ValueError(f"Out-of-bounds crop: {spec}")
        sid = spec["sample_id"]
        folder = REPORT / "inspection"
        folder.mkdir(exist_ok=True)
        crop = im.crop((x,y,x+w,y+h))
        crop.save(folder / f"{sid}_native.png")
        grid = crop.copy()
        d = ImageDraw.Draw(grid)
        for gx in range(0,w,64):
            d.line((gx,0,gx,h-1), fill="#28b2c8", width=1)
            d.text((gx+2,2), str(gx), font=font(12), fill="#ff5733", stroke_width=1, stroke_fill="white")
        for gy in range(0,h,64):
            d.line((0,gy,w-1,gy), fill="#28b2c8", width=1)
            d.text((2,gy+2), str(gy), font=font(12), fill="#ff5733", stroke_width=1, stroke_fill="white")
        grid.save(folder / f"{sid}_grid.png")
        scale = min(800/im.width, 800/im.height, 1.0)
        context = im.resize((round(im.width*scale),round(im.height*scale)), Image.Resampling.LANCZOS)
        ImageDraw.Draw(context).rectangle((round(x*scale),round(y*scale),round((x+w)*scale),round((y+h)*scale)), outline="#ec3355",width=3)
        context.save(folder / f"{sid}_context.jpg",quality=95)
    print(f"Extracted {len(selection['items'])} native crops; no labels generated.",flush=True)


def draw_region(canvas, region, value=255):
    d = ImageDraw.Draw(canvas)
    points = [tuple(p) for p in region["points"]]
    if region["type"] == "rectangle":
        d.rectangle((points[0], points[1]), fill=value)
    elif region["type"] == "polygon":
        d.polygon(points, fill=value)
    else:
        raise ValueError(f"Unsupported region {region}")


def rasterize(rgb, annotation):
    import cv2
    height, width = rgb.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32),(0,0),.55)
    positive = np.zeros((height,width),bool)
    corridor = np.zeros_like(positive)
    stroke_stats = []
    for i, stroke in enumerate(annotation["positive_strokes"],1):
        shape = Image.new("L", (width,height),0)
        points = [tuple(p) for p in stroke["points"]]
        if any(not (0 <= x < width and 0 <= y < height) for x,y in points):
            raise ValueError(f"Stroke outside crop: {annotation['sample_id']} {i}")
        d = ImageDraw.Draw(shape)
        d.line(points,fill=255,width=stroke["corridor_width"],joint="curve")
        region = np.asarray(shape)>0
        core = trace_core(gray,stroke) & region
        # Remove isolated one-pixel responses; never fill gaps automatically.
        count, components, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8),8)
        keep = np.zeros(count,bool)
        if count > 1:
            keep[1:] = stats[1:,cv2.CC_STAT_AREA] >= 2
        core = keep[components]
        positive |= core
        corridor |= region
        stroke_stats.append({"stroke":i,"corridor_pixels":int(region.sum()),"core_pixels":int(core.sum()),
                             "polarity":stroke["polarity"],
                             "core_min_transverse_contrast":float(stroke.get("core_min_contrast",max(1.2,stroke["min_contrast"]*.3)))})
    normal_img = Image.new("L",(width,height),0)
    for region in annotation["negative_regions"]:
        for x,y in region["points"]:
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"Normal region outside crop: {annotation['sample_id']}")
        draw_region(normal_img,region)
    normal = np.asarray(normal_img)>0
    guard = cv2.dilate(positive.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))>0
    normal &= ~(corridor | guard)
    labels = np.full((height,width),255,np.uint8)
    labels[normal]=0
    labels[positive]=1
    return labels, corridor, stroke_stats


def trace_core(gray, stroke):
    """Snap a visually authored corridor to a narrow local contrast ridge.

    The output is deliberately a partial core, not a complete scratch boundary.
    Search cannot leave the authored corridor. Smooth offsets reduce grain picks;
    low-contrast portions remain ignored rather than being hallucinated as a line.
    """
    import cv2
    pts=np.asarray(stroke["points"],np.float32)
    lengths=np.linalg.norm(np.diff(pts,axis=0),axis=1)
    cumulative=np.r_[0,np.cumsum(lengths)]
    positions=np.linspace(0,cumulative[-1],max(2,int(cumulative[-1]*1.5)+1))
    center=np.stack([np.interp(positions,cumulative,pts[:,axis]) for axis in (0,1)],axis=1)
    tangent=np.gradient(center,axis=0)
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-6)
    normal=np.stack([-tangent[:,1],tangent[:,0]],axis=1)
    radius=max(1,stroke["corridor_width"]//2)
    offsets=np.arange(-radius,radius+1,dtype=np.float32)
    xy=center[:,None,:]+normal[:,None,:]*offsets[None,:,None]
    side_distance=float(stroke.get("profile_side_distance",3.5))
    def sample(coords):
        return cv2.remap(gray,coords[:,:,0].astype(np.float32),coords[:,:,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    middle=sample(xy)
    sides=(sample(xy+normal[:,None,:]*side_distance)+sample(xy-normal[:,None,:]*side_distance))*.5
    contrast=(middle-sides)*(1 if stroke["polarity"]=="bright" else -1)
    # Emission scale is per stroke, bounded so one grain spike cannot dominate.
    scale=max(2.,float(np.percentile(np.maximum(contrast,0),90)))
    emission=np.clip(contrast/scale,-2,2)-.035*np.abs(offsets)[None,:]
    transition=.55*(offsets[:,None]-offsets[None,:])**2
    dp=emission[0].copy();back=np.zeros(emission.shape,np.int16)
    for t in range(1,len(center)):
        choices=dp[:,None]-transition
        back[t]=np.argmax(choices,axis=0)
        dp=emission[t]+np.max(choices,axis=0)
    state=int(np.argmax(dp));best=np.empty(len(center),np.int16)
    for t in range(len(center)-1,-1,-1):
        best[t]=state
        if t:state=int(back[t,state])
    selected=xy[np.arange(len(center)),best]
    response=contrast[np.arange(len(center)),best]
    minimum=float(stroke.get("core_min_contrast",max(1.2,stroke["min_contrast"]*.3)))
    valid=response>=minimum
    output=np.zeros(gray.shape,np.uint8)
    # Single-pixel center cores. Wider surface-loss examples can explicitly use 2.
    core_width=int(stroke.get("core_width",1))
    for t in range(1,len(selected)):
        if valid[t-1] and valid[t]:
            a=tuple(np.rint(selected[t-1]).astype(int));b=tuple(np.rint(selected[t]).astype(int))
            if np.linalg.norm(np.subtract(a,b))<=3:
                cv2.line(output,a,b,1,core_width,lineType=cv2.LINE_8)
    return output>0


def render_overlay(rgb, labels, positive_only=False):
    import cv2
    out = rgb.copy().astype(np.float32)
    p = labels==1
    n = labels==0
    out[p]=out[p]*.22+np.array([255,36,50])*.78
    if not positive_only:
        out[n]=out[n]*.70+np.array([0,196,211])*.30
        border = n & (cv2.erode(n.astype(np.uint8),np.ones((3,3),np.uint8))==0)
        out[border]=[0,224,231]
    return Image.fromarray(out.clip(0,255).astype(np.uint8))


def history_audit(selected):
    import cv2
    # Separate actual paired-training membership from generic historical mentions.
    paired = rows(ROOT / "data/work/combined_damage_v1/paired_manifest.csv")
    train_sources = {r.get("source_id") for r in paired if r.get("split")=="train"}
    real = {r["source_id"]:r for r in rows(ROOT / "data/work/combined_damage_v1/real_manifest.csv")}
    documents = []
    for parent in (ROOT / "artifacts/evaluations", ROOT / "artifacts/experiments"):
        for name in ("protocol.json","dataset.json","candidates.json"):
            for path in parent.glob(f"*/{name}"):
                if path.stat().st_size < 20_000_000:
                    documents.append((relative(path),path.read_text(encoding="utf-8-sig")))
    details, hashes = [], []
    for item in selected:
        source = item["source_id"]
        mentions = [path for path,txt in documents if f'"{source}"' in txt or f'"{item["dataset_id"]}"' in txt]
        im = opened(ROOT / item["image_path"])
        coeff = cv2.dct(np.asarray(im.convert("L").resize((32,32),Image.Resampling.LANCZOS),np.float32))[:8,:8]
        bits=coeff > np.median(coeff.ravel()[1:]); bits[0,0]=False
        hashes.append(bits.ravel())
        details.append({"sample_id":item["sample_id"],"source_id":source,
            "content_group":real.get(source,{}).get("content_group",source),
            "paired_train_source_membership":source in train_sources,
            "historical_document_mentions":mentions,
            "history_interpretation":"A document mention is exposure evidence, not proof this photo was used for gradient updates; upstream pretraining overlap is unknown."})
    pairs=[]
    for i in range(len(selected)):
        for j in range(i+1,len(selected)):
            distance=int(np.count_nonzero(hashes[i]!=hashes[j]))
            pairs.append({"a":selected[i]["sample_id"],"b":selected[j]["sample_id"],"phash_distance":distance,
                          "cross_partition":selected[i]["partition"]!=selected[j]["partition"]})
    return {"sources":details,"minimum_pair_phash_distance":min(p["phash_distance"] for p in pairs),
            "near_duplicate_flags":[p for p in pairs if p["phash_distance"]<=8],
            "all_pair_distances":pairs,"catalog_test_excluded":True,
            "partition_scope":"Held out only for the next controlled fine-tune. Not claimed to be historically unseen or independent of upstream pretraining.",
            "limitations":["pHash is a screening heuristic, not proof of semantic independence.","Historical audit covers named protocol/dataset/candidate files and the combined paired manifest, not every possible cache or external pretrained corpus."]}


def export():
    import cv2
    import PIL
    import platform
    if (OUT/"release.json").exists():
        raise FileExistsError("Released annotations are immutable; make a new version for edits")
    candidate_map = {r["candidate_id"]:r for r in read(OUT / "candidates.json")["items"]}
    selection = read(OUT / "selection.json")["items"]
    annotations = read(OUT / "annotations.json")
    annotation_map = {a["sample_id"]:a for a in annotations["items"]}
    train = {"R01","R02","R03","R04","R06","R08","R09","R13","R15","R16","R11","R19","R20","R21","R22","R25","R27","R28"}
    calibration = {"R05","R10","R17","R23","R29","R18"}
    records = []
    for spec in selection:
        item = candidate_map[spec["candidate_id"]]
        ann = annotation_map[spec["sample_id"]]
        sid = spec["sample_id"]
        im = opened(ROOT/item["image_path"])
        x,y,w,h = spec["roi"]
        rgb = np.asarray(im.crop((x,y,x+w,y+h)))
        labels,corridor,stroke_stats = rasterize(rgb,ann)
        paths={}
        masks = {"labels":labels,"scratch":((labels==1)*255).astype(np.uint8),
                 "normal":((labels==0)*255).astype(np.uint8),
                 "valid":((labels!=255)*255).astype(np.uint8),
                 "ignore":((labels==255)*255).astype(np.uint8)}
        for key,array in masks.items():
            path=OUT/"crops"/key/f"{sid}.png";path.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(array).save(path);paths[key+"_path"]=relative(path)
        input_path=OUT/"crops/images"/f"{sid}.png";input_path.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(rgb).save(input_path);paths["crop_image_path"]=relative(input_path)
        full=np.full((im.height,im.width),255,np.uint8);full[y:y+h,x:x+w]=labels
        fullpath=OUT/"full_resolution_labels"/f"{sid}.png";fullpath.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(full).save(fullpath);paths["full_resolution_labels_path"]=relative(fullpath)
        for key,array in masks.items():
            if key=="labels":
                continue
            native=np.zeros((im.height,im.width),np.uint8)
            if key=="ignore":
                native.fill(255)
            native[y:y+h,x:x+w]=array
            path=OUT/"full_resolution_masks"/key/f"{sid}.png";path.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(native).save(path);paths["full_"+key+"_path"]=relative(path)
        overlay=render_overlay(rgb,labels)
        positive_overlay=render_overlay(rgb,labels,True)
        view_dir=REPORT/"overlays";view_dir.mkdir(exist_ok=True)
        overlay.save(view_dir/f"{sid}_all.png")
        positive_overlay.save(view_dir/f"{sid}_scratch.png")
        classmap=np.zeros_like(rgb);classmap[:]=[78,82,90]
        classmap[labels==0]=[0,196,211];classmap[labels==1]=[255,36,50]
        Image.fromarray(classmap).save(view_dir/f"{sid}_classes.png")
        # Native-pixel two-column review panel, no resizing of either crop.
        panel=Image.new("RGB",(w*2+24,h+52),"#f3f1e9")
        d=ImageDraw.Draw(panel)
        d.text((8,8),f"{sid} | Original, native pixels",font=font(18),fill="#202a32")
        d.text((w+16,8),"Red: scratch core | cyan: preserve",font=font(17),fill="#202a32")
        panel.paste(Image.fromarray(rgb),(4,44));panel.paste(overlay,(w+20,44))
        panel.save(view_dir/f"{sid}_review.png")
        record={**spec,**{k:item[k] for k in ("source_id","dataset_id","image_path","export_sha256","provider","native_width","native_height","split","source_url","license")},
            **paths,"partition":"train" if sid in train else "calibration" if sid in calibration else "heldout_current_round",
            "positive_pixels":int((labels==1).sum()),"normal_pixels":int((labels==0).sum()),"ignore_pixels":int((labels==255).sum()),
            "total_crop_pixels":w*h,"stroke_stats":stroke_stats,"annotation_origin":ann["annotation_origin"],
            "review_status":ann["review_status"],"tags":ann["tags"],"notes":ann["notes"],
            "hashes":{key:sha(ROOT/value) for key,value in paths.items()}}
        records.append(record)
    if len(records)!=30 or len({r["source_id"] for r in records})!=30 or len({r["export_sha256"] for r in records})!=30:
        raise ValueError("Expected exactly 30 unique sources and image hashes")
    audit=history_audit(records)
    groups={r["source_id"]:r["content_group"] for r in audit["sources"]}
    for r in records:
        r["content_group"]=groups[r["source_id"]]
    if len(set(groups.values()))!=30:
        raise ValueError("Content group collision; resolve partitions before export")
    if any(p["cross_partition"] for p in audit["near_duplicate_flags"]):
        raise ValueError("Cross-partition near-duplicate needs explicit review")
    write(OUT/"source_audit.json",audit)
    totals={k:sum(r[k] for r in records) for k in ("positive_pixels","normal_pixels","ignore_pixels","total_crop_pixels")}
    protocol={"schema":annotations["schema"],"created_date":"2026-10-22","status":"assistant_annotations_reviewed_pending_integrity_verification",
        "source_count":30,"crop_count":30,"native_pixel_crops":True,"source_images_unchanged":True,
        "annotation_origin":"assistant_visual_not_human_ground_truth","no_detector_predictions_used":True,
        "no_model_training_started":True,"pipeline":"image -> automatic scratch detector -> predicted mask -> repair",
        "runtime":{"python":platform.python_version(),"numpy":np.__version__,"pillow":PIL.__version__,"opencv":cv2.__version__},
        "source_index_sha256":sha(INDEX),"selection_sha256":sha(OUT/"selection.json"),"annotations_sha256":sha(OUT/"annotations.json"),
        "builder_sha256":sha(Path(__file__)),"supervision_policy":annotations["supervision_policy"],
        "positive_photo_count":sum(r["positive_pixels"]>0 for r in records),"counts":totals,
        "partition_counts":{p:sum(r["partition"]==p for r in records) for p in ("train","calibration","heldout_current_round")},
        "heldout_scope":audit["partition_scope"],"items":records}
    write(OUT/"dataset.json",protocol)
    write(OUT/"partitions.json",{p:[r["sample_id"] for r in records if r["partition"]==p] for p in protocol["partition_counts"]})
    print(json.dumps({"sources":30,"positive_photos":protocol["positive_photo_count"],"counts":totals,
                     "partitions":protocol["partition_counts"],"minimum_phash_distance":audit["minimum_pair_phash_distance"],
                     "paired_training_overlap":sum(r["paired_train_source_membership"] for r in audit["sources"])},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["candidates", "crops", "export"])
    args = parser.parse_args()
    globals()[args.command]()
