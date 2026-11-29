"""Inspect legacy clean targets, then move reviewed color pairs out of release."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
from collections import Counter
import shutil
import numpy as np
from PIL import Image,ImageDraw,ImageOps

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from scripts.data import clean_legacy_synthetic_dataset as cleaner

RELEASE=ROOT/'data/work/legacy_synthetic_clean_v1'
EXCLUDED=ROOT/'data/work/legacy_synthetic_color_excluded_20260915'
AUDIT=ROOT/'artifacts/dataset_audits/legacy_synthetic_color_20260915'
def sha(path):return cleaner.sha256(Path(path))

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def csv_rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);return list(reader),reader.fieldnames
def checked(root,relative):
    root=root.resolve();path=(root/relative).resolve()
    assert path.is_relative_to(root) and path!=root,(root,path)
    return path

def inspect():
    assert not (AUDIT/'inspection.json').exists(),'Preserve existing inspection'
    AUDIT.mkdir(parents=True,exist_ok=True)
    rows,fields=csv_rows(RELEASE/'manifest.csv');hashes=read(RELEASE/'files_sha256.json')
    for relative,digest in hashes.items():assert sha(checked(RELEASE,relative))==digest,relative
    report=read(RELEASE/'cleaning_report.json');source=Path(report['source_root']).resolve()
    records=[]
    for row in rows:
        cp=checked(RELEASE,row['clean_path']);dp=checked(RELEASE,row['degraded_path'])
        a,_=cleaner.decoded_image(cp);b,_=cleaner.decoded_image(dp)
        assert a.shape==b.shape and sha(cp)==row['clean_file_sha256'] and sha(dp)==row['degraded_file_sha256']
        assert sha(checked(source,row['source_clean_path']))==sha(cp)
        assert sha(checked(source,row['source_degraded_path']))==sha(dp)
        chroma=a.max(axis=2).astype(float)-a.min(axis=2)
        records.append(dict(**row,mean_chroma=float(chroma.mean()),chroma_gt10_fraction=float((chroma>10).mean()),
                            exact_neutral=bool(np.all(chroma==0)),channel_mean=a.mean(axis=(0,1)).tolist()))
    for start in range(0,len(records),24):
        canvas=Image.new('RGB',(1440,1120),'#f3f3f3');draw=ImageDraw.Draw(canvas)
        for i,row in enumerate(records[start:start+24]):
            x=i%6*240;y=i//6*280
            with Image.open(RELEASE/row['clean_path']) as im:thumb=ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'),(230,225))
            canvas.paste(thumb,(x+(240-thumb.width)//2,y+35))
            draw.text((x+5,y+4),row['sample_id']+' '+row['split'],fill='black')
            draw.text((x+5,y+20),f'chroma={row["mean_chroma"]:.2f} >10={row["chroma_gt10_fraction"]:.1%}',fill='black')
        canvas.save(AUDIT/f'targets_{start//24+1:02d}.jpg',quality=95)
    write(AUDIT/'inspection.json',dict(release=str(RELEASE),source=str(source),count=len(records),
          manifest_sha256=sha(RELEASE/'manifest.csv'),release_hashes_sha256=sha(RELEASE/'files_sha256.json'),
          source_hashes={str(checked(source,r[k])):sha(checked(source,r[k])) for r in rows for k in ('source_clean_path','source_degraded_path')},
          rows=records))
    print(json.dumps(dict(pairs=len(records),strictly_neutral_targets=sum(r['exact_neutral'] for r in records),
          high_chroma_targets=[dict(id=r['sample_id'],mean_chroma=round(r['mean_chroma'],2),fraction=round(r['chroma_gt10_fraction'],3)) for r in records if r['mean_chroma']>3]),ensure_ascii=False),flush=True)


def apply():
    inspection=read(AUDIT/'inspection.json');selection=read(AUDIT/'selection.json')
    assert selection['inspection_sha256']==sha(AUDIT/'inspection.json')
    assert selection['action']=='move_pairs_out_without_conversion'
    assert not EXCLUDED.exists(),'Do not overwrite excluded files'
    assert RELEASE.resolve()==(ROOT/'data/work/legacy_synthetic_clean_v1').resolve()
    assert EXCLUDED.resolve().is_relative_to((ROOT/'data/work').resolve()) and EXCLUDED.resolve()!=RELEASE.resolve()
    assert sha(RELEASE/'manifest.csv')==inspection['manifest_sha256']
    assert sha(RELEASE/'files_sha256.json')==inspection['release_hashes_sha256']
    original_hashes=read(RELEASE/'files_sha256.json')
    for relative,digest in original_hashes.items():assert sha(checked(RELEASE,relative))==digest
    rows,fields=csv_rows(RELEASE/'manifest.csv');selected={r['sample_id'] for r in selection['excluded']}
    assert selected and selected<={r['sample_id'] for r in rows}
    removed=[r for r in rows if r['sample_id'] in selected];kept=[r for r in rows if r['sample_id'] not in selected]
    assert kept and all(any(r['split']==s for r in kept) for s in ('train','validation','test'))
    report=read(RELEASE/'cleaning_report.json')
    EXCLUDED.mkdir(parents=True)
    (EXCLUDED/'original_release_metadata').mkdir()
    for filename in ('manifest.csv','cleaning_report.json','DATASET_CARD.md','files_sha256.json','rejected.csv'):
        shutil.copy2(RELEASE/filename,EXCLUDED/'original_release_metadata'/filename)
    shutil.copy2(AUDIT/'selection.json',EXCLUDED/'selection.json')
    # Validate every absolute source/destination before any move.
    moves=[]
    for r in removed:
        for key in ('clean_path','degraded_path'):
            moves.append((checked(RELEASE,r[key]),checked(EXCLUDED,r[key]),r[key]))
    # Review contact sheets also contain the excluded color targets. Preserve
    # historical sheets outside the active release, rebuild accepted sheets only.
    for file in sorted((RELEASE/'review').glob('*')):
        if file.is_file():moves.append((checked(RELEASE,file.relative_to(RELEASE)),checked(EXCLUDED,Path('original_release_review')/file.name),file.relative_to(RELEASE).as_posix()))
    for source,dest,relative in moves:
        assert source.is_file() and not dest.exists()
        dest.parent.mkdir(parents=True,exist_ok=True)
        source.replace(dest)
        assert sha(dest)==original_hashes[relative]
    finalize(inspection,selection,rows,removed,kept,fields,report)


def finalize(inspection,selection,rows,removed,kept,fields,report):
    cleaner.write_csv(RELEASE/'manifest.csv',kept,fields)
    cleaner.write_csv(EXCLUDED/'manifest.csv',removed,fields)
    pairs=[]
    for r in kept:
        pairs.append(cleaner.PairRecord(filename=Path(r['clean_path']).name,clean_path=RELEASE/r['clean_path'],
                    degraded_path=RELEASE/r['degraded_path'],width=int(r['width']),height=int(r['height']),split=r['split']))
    sheets=cleaner.save_review_sheets(pairs,RELEASE,'accepted_pairs')
    report['accepted_count']=len(kept)
    report['split_counts']=dict(Counter(r['split'] for r in kept))
    report['accepted_flag_counts']=dict(sorted(Counter(flag for r in kept for flag in r['quality_flags'].split(';') if flag).items()))
    report['color_excluded_count']=len(removed)
    report['total_excluded_count']=report['rejected_count']+len(removed)
    report['review_sheets']={'accepted':sheets,'rejected':[]}
    report['color_policy']=dict(action='Move color clean-target photos and their degraded pairs out; no grayscale conversion.',
                               decision_file=str(AUDIT/'selection.json'),excluded_root=str(EXCLUDED),
                               original_split_counts=dict(Counter(r['split'] for r in rows)),
                               exclusion_split_counts=dict(Counter(r['split'] for r in removed)),
                               degradation_color_noise='Preserved as originally supplied; not interpreted as a color-photo target.',
                               historical_rejected_sheets=str(EXCLUDED/'original_release_review'))
    report['verification']['color_exclusions_pair_complete']=True
    report['verification']['retained_file_bytes_unchanged']=True
    report['verification']['original_split_assignments_preserved']=True
    for r in kept:
        for key,digest in (('clean_path','clean_file_sha256'),('degraded_path','degraded_file_sha256')):
            assert sha(checked(RELEASE,r[key]))==r[digest]
    for r in removed:
        for key,digest in (('clean_path','clean_file_sha256'),('degraded_path','degraded_file_sha256')):
            assert not checked(RELEASE,r[key]).exists() and sha(checked(EXCLUDED,r[key]))==r[digest]
    for source,digest in inspection['source_hashes'].items():assert sha(source)==digest,source
    actual={f.relative_to(RELEASE).as_posix() for split in ('train','validation','test') for f in (RELEASE/split).rglob('*') if f.is_file()}
    expected={r[k] for r in kept for k in ('clean_path','degraded_path')};assert actual==expected
    write(RELEASE/'cleaning_report.json',report)
    card=(EXCLUDED/'original_release_metadata/DATASET_CARD.md').read_text(encoding='utf-8')
    card=card.replace('- 接受：90 对（train 72 / validation 9 / test 9）',f'- 当前接受：{len(kept)} 对（train {report["split_counts"]["train"]} / validation {report["split_counts"]["validation"]} / test {report["split_counts"]["test"]}）')
    card+=f'\n## 彩色样本移出（2026-09-15）\n\n按用户要求，将 {len(removed)} 张彩色目标图及其配对移到 `{EXCLUDED.relative_to(ROOT).as_posix()}`，没有转灰度、没有删除原始文件。保留样本的像素、配对和原 train/validation/test 划分均不变。\n\n按干净目标照片的内容判断颜色。保留黑白以及整体褐色、蓝色等单色调老照片，未声称所有保留文件在数值上都是中性灰度。退化输入中的彩色噪声和偏色保持原样；这不是把所有 RGB 文件或存在色差的退化输入都判作彩色照片。旧审查拼图移到排除目录，当前拼图仅展示保留配对。`rejected.csv` 继续记录最初 56 对清洗剔除项；本次移出清单在排除目录的 `manifest.csv` 与 `selection.json`。\n'
    (RELEASE/'DATASET_CARD.md').write_text(card,encoding='utf-8')
    for directory in (RELEASE,EXCLUDED):
        hashes={f.relative_to(directory).as_posix():sha(f) for f in sorted(directory.rglob('*')) if f.is_file() and f!=directory/'files_sha256.json'}
        write(directory/'files_sha256.json',hashes)
        for relative,digest in hashes.items():assert sha(checked(directory,relative))==digest
    write(AUDIT/'result.json',dict(status='complete',excluded_pairs=len(removed),retained_pairs=len(kept),
          original_source_unchanged=True,retained_pairs_bytes_unchanged=True,moved_pairs_bytes_unchanged=True,
          split_counts=report['split_counts'],excluded_split_counts=report['color_policy']['exclusion_split_counts'],
          release=str(RELEASE),excluded_root=str(EXCLUDED),manifest_sha256=sha(RELEASE/'manifest.csv'),
          files_sha256=sha(RELEASE/'files_sha256.json'),selection_sha256=sha(AUDIT/'selection.json')))
    print(json.dumps(read(AUDIT/'result.json'),ensure_ascii=False,indent=2),flush=True)


def resume_metadata():
    """Resume only the observed post-move, pre-metadata state; never move twice."""
    assert EXCLUDED.is_dir() and not (AUDIT/'result.json').exists()
    inspection=read(AUDIT/'inspection.json');selection=read(AUDIT/'selection.json')
    original=EXCLUDED/'original_release_metadata'
    assert sha(original/'manifest.csv')==inspection['manifest_sha256']
    assert sha(original/'files_sha256.json')==inspection['release_hashes_sha256']
    assert selection['inspection_sha256']==sha(AUDIT/'inspection.json')
    rows,fields=csv_rows(original/'manifest.csv');selected={r['sample_id'] for r in selection['excluded']}
    kept=[r for r in rows if r['sample_id'] not in selected];removed=[r for r in rows if r['sample_id'] in selected]
    assert csv_rows(RELEASE/'manifest.csv')[0]==kept
    assert csv_rows(EXCLUDED/'manifest.csv')[0]==removed
    for row in rows:
        for key,digest in (('clean_path','clean_file_sha256'),('degraded_path','degraded_file_sha256')):
            root=EXCLUDED if row['sample_id'] in selected else RELEASE
            assert sha(checked(root,row[key]))==row[digest]
            if root==EXCLUDED:assert not checked(RELEASE,row[key]).exists()
    for relative,digest in read(original/'files_sha256.json').items():
        if relative.startswith('review/'):
            assert sha(checked(EXCLUDED,Path('original_release_review')/Path(relative).name))==digest
    for path,digest in inspection['source_hashes'].items():assert sha(path)==digest
    write(AUDIT/'recovery.json',dict(reason='Post-move verification passed a string to a Path-only hash helper; fixed path normalization.',
          pairs_already_moved=True,retained_and_moved_bytes_verified=True,original_sources_verified=True,
          action='Resume metadata and review generation only; no repeated moves.'))
    finalize(inspection,selection,rows,removed,kept,fields,read(original/'cleaning_report.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('inspect','apply','resume_metadata'))
    globals()[p.parse_args().action]()
