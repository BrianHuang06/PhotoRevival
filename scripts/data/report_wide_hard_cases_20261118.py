"""Re-open every delivered patch; verify source alignment, support and paired errors."""
from collections import defaultdict
from html import escape
import os
from build_wide_hard_cases_20261118 import *

def image_hashes(path):
    img=Image.open(path).convert('L')
    inset=img.crop((img.width//16,img.height//16,img.width-img.width//16,img.height-img.height//16))
    signatures=[]
    for a in [img,inset,ImageOps.mirror(img),ImageOps.mirror(inset)]:
        b=cv2.dct(np.asarray(a.resize((32,32),Image.Resampling.LANCZOS),np.float32))[:8,:8].flatten()[1:]
        signatures.append(int(''.join('1' if v else '0' for v in b>np.median(b)),2))
    return signatures

def stats(rows):
    return dict(crops=len(rows),photos=len({r['id'] for r in rows}),**{k:sum(r[k] for r in rows) for k in ['labeled_pixels','old_error','new_error','both_error']})

def run():
    items=read(DATA/'dataset.json')['items']
    roles={k:[r for r in items if r['role']==k] for k in sorted({r['role'] for r in items})}
    for k,rr in roles.items():assert rr==[json.loads(line) for line in (DATA/(k+'.jsonl')).read_text(encoding='utf8').splitlines()]
    assert len(items)==len({r['key'] for r in items})
    assert {p.name for p in (DATA/'patches').iterdir() if p.is_dir()}=={r['key'] for r in items}
    for cid in sorted({r['id'] for r in items}):
        rows=[r for r in items if r['id']==cid];assert len({r['role'] for r in rows})==1
        src=np.array(Image.open(rows[0]['source']).convert('RGB'));used=np.zeros(src.shape[:2],bool)
        for r in rows:
            x,y,X,Y=r['bbox_xyxy'];paths={k:DATA/v for k,v in r['paths'].items()}
            assert all(sha(v)==r['hashes'][k] for k,v in paths.items())
            assert np.array_equal(np.asarray(Image.open(paths['input'])),src[y:Y,x:X])
            l=np.array(Image.open(paths['labels']));v=l!=255;n=r['kind']==NORMAL
            assert np.all(l[v]==int(not n)) and int(v.sum())==r['labeled_pixels'] and v.any()
            assert not (used[y:Y,x:X]&v).any();used[y:Y,x:X]|=v
            errors=[]
            for arm in ['old','new']:
                m=mask(paths[arm]);assert m.shape==v.shape
                err=v&(m if n else ~m);assert int(err.sum())==r[arm+'_error'];errors.append(err)
            assert int((errors[0]&errors[1]).sum())==r['both_error']
    real=read(ORIG)['items'];af=read(PROTOCOL)
    train_ids={r['id'] for r in roles['train']}
    # Cross-collection perceptual screening supplements the two historical role ledgers.
    train=[(r['review_id'],r['image']) for r in af['train'] if r['review_id'] in train_ids]+[(r['id'],r['source_path']) for r in real if r['id'] in train_ids]
    other=[(r['review_id'],r['image']) for r in af['validation']]+[(r['id'],r['source_path']) for r in real if r['role']!='train']
    trainprints={k:image_hashes(p) for k,p in train};evalprints={k:image_hashes(p) for k,p in other}
    nearest=sorted((min((i^j).bit_count() for i in a for j in b),k,l) for k,a in trainprints.items() for l,b in evalprints.items())
    assert nearest[0][0]>10,nearest[:5]
    groups={label:stats([r for r in items if r['kind']==label]) for label in (WHITE,CRACK,NORMAL)}
    result=dict(all=stats(items),groups=groups,roles={k:stats(v) for k,v in roles.items()},train_groups={label:stats([r for r in roles['train'] if r['kind']==label]) for label in groups},D038=stats([r for r in items if r['id']=='D038']),nearest_role_phash=nearest[:5],perceptual_checked_pairs=len(nearest),patches_and_lineage_verified=True)
    write(DATA/'verification.json',result)
    names={WHITE:'宽白带',CRACK:'宽裂缝',NORMAL:'正常纹理和结构'}
    role_names={'train':'训练','calibration':'校准','heldout_current_round':'历史留出','existing_real_diagnostic_only':'真实诊断'}
    page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>真实照片检测难例</title><style>body{max-width:1100px;margin:32px auto;padding:0 18px;font:16px/1.6 system-ui;color:#283534}article{border-top:1px solid #ccc;margin:20px 0}img{width:auto;max-width:100%;height:auto}small{color:#536971}nav a{margin-right:1em}a{color:#00645d}</style><h1>真实照片检测难例</h1>']
    page.append(f'<p>{len(items)} 个局部，来自 {result["all"]["photos"]} 张照片。每行从左到右依次为原图、确认区域、原融合检测器、真实标注微调版。红色是明确破损，绿色是应保留的正常内容，青色是该检测器的实际输出。点击样图可放大。</p><p>误差计数仅覆盖已审核像素。破损数漏检，正常内容数误选。同一来源的相邻裁块已按像素去重。</p>')
    page.append('<nav>'+''.join(f'<a href="#{label}">{name}</a>' for label,name in names.items())+'</nav>')
    for label,name in names.items():
        page.append(f'<h2 id="{label}">{name}</h2>')
        for r in sorted([r for r in items if r['kind']==label],key=lambda r:(r['role']!='train',r['role'],r['id'],r['key'])):
            key=r['key'];url=f'cases/{key}.jpg';assert (AUD/url).is_file()
            page.append(f'<article><h3>{r["id"]} · {escape(r["feature"])}</h3><small>{role_names[r["role"]]} · {r["provenance"]} · {key}</small><p>确认 {r["labeled_pixels"]:,} 像素。原版错误 {r["old_error"]:,}，微调版错误 {r["new_error"]:,}，两版共同错误 {r["both_error"]:,}。</p><a href="{url}"><img src="{url}" loading="lazy"></a></article>')
    (AUD/'index.html').write_text(''.join(page)+'</html>',encoding='utf8')
    print(json.dumps(result,ensure_ascii=True))

if __name__=='__main__':run()
