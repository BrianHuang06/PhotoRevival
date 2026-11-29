"""Verify comparison artifacts and record bounded visual conclusions."""
from pathlib import Path
import json,hashlib,re
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/heavy_detector_comparison_20261103'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
p=read(OUT/'protocol.json');records=read(OUT/'records.json');assert len(records)==16
assert sha(ROOT/'scripts/evaluation/compare_heavy_detectors.py')==p['runner_sha256']
assert sha(p['current_config'])==p['current_config_sha256'];assert sha(read(p['current_config'])['checkpoint'])==p['current_checkpoint_sha256']
for row,r in zip(p['items'],records):
    assert row['id']==r['id'];assert sha(row['path'])==row['sha256'];f=OUT/'images'/row['id']
    own=np.array(Image.open(f/'current_mask.png'))>0;author=np.array(Image.open(f/'author_mask.png'))>0
    classes=np.array(Image.open(Path(p['author_source'])/'images'/row['id']/'classes.png'))
    assert np.array_equal(author,np.isin(classes,p['author_classes']))
    assert own.shape==author.shape
    assert r['current_fraction']==float(own.mean()) and r['author_fraction']==float(author.mean())
    assert r['intersection_pixels']==int((own&author).sum())
    assert sha(f/'current_mask.png')==r['current_mask_sha256'] and sha(f/'author_mask.png')==r['author_mask_sha256']
page=OUT/'index.html';s=page.read_text(encoding='utf-8')
for link in re.findall(r'(?:href|src)="([^"]+)"',s):assert (OUT/link).is_file()
observations={
 'D001':'P154：我们沿背景、衣服和边缘找出更多细线，作者主要标少量边缘剥落；但密集划痕仍大量遗漏。细线检测有相对优势，不等于覆盖充分。',
 'D005':'N052：我们覆盖额头附近和背景上的一些线痕，作者遗漏；但我们的手部、发丝附近也有可疑标记。不能把多标直接当成正确。',
 'D006':'N025：我们在右侧细线和边缘覆盖更多，但领口等正常结构被选中；作者覆盖更少。',
 'D033':'R14：我们偏向面部和背景的细线，作者覆盖更多左侧大块剥落；二者都没有完整覆盖。这张不能称我们的整体检测更好。',
 'D002':'P048：作者覆盖顶部、右上的厚白斑与条状剥落明显更多，我们只标零散线段。',
 'D003':'E034：我们有更多细线候选，但发际线、领口和肩部正常边缘存在误检；作者检出顶部白斑，左侧磨损二者都不完整。'
}
review=dict(full_boards_reviewed=list(observations),observations=observations,conclusion='Current native-resolution detector finds more fine-line candidates in several heavy portraits; author model covers thick peels and broad cracks better in some cases. Neither establishes overall superiority or reliable complete coverage.',accuracy_claim=False,default_changed=False,limits=p['limits'])
write(OUT/'visual_review.json',review)
intro='<section style="padding:18px;background:#fff"><h2>已核看的结论</h2><p>细线划伤：我们当前方案在部分重度肖像上能找出更多真实线段，但覆盖仍不充分，也有手部、衣领、发际线误检。厚白斑、大片剥落：作者在部分案例更完整。不能据此称我们整体更强，也不应直接把两个掩膜合并。</p><p>本页当前核看六张重度肖像整图（P154、N052、N025、R14、P048、E034），不是16张的准确率统计。下方保留所有预选对照，不按结果剔除。</p></section>'
if '<section' not in s:
    s=s.replace('<article>',intro+'<article>',1)
    for rid,note in observations.items():
        row=next(r for r in p['items'] if r['id']==rid);heading=f'<h2>{rid} / {" / ".join(row["aliases"])}</h2>'
        s=s.replace(heading,heading+'<p><strong>观察：</strong>'+note+'</p>')
    page.write_text(s,encoding='utf-8')
write(OUT/'verification.json',dict(passed=True,photos=16,source_hashes=True,model_hashes=True,mask_class_mapping=True,mask_hashes=True,coverage_counts=True,local_links=True))
complete=read(OUT/'completion.json');complete.update(visual_review='six heavy whole-photo comparisons',verification='passed');write(OUT/'completion.json',complete)
print('Verified 16 comparisons; recorded six visual reviews.')
