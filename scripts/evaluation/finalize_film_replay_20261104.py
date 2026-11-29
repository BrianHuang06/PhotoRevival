from pathlib import Path
import sys,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image
from photo_revival.lama_preserve_research import read,write,sha,BASE,BASE_SHA
from photo_revival.current_restoration import CONFIG,HEAD,HEAD_SHA
from scripts.evaluation.evaluate_lama_preserve_20261104 import rgb
OUT=ROOT/'artifacts/evaluations/film_replay_20261104'
NOTES={
'F01':'作者公布的LaMa结果确实去掉了大部分天空毛发痕迹。本地使用其公开遮罩重算后仍有浅色残痕，不能声称逐像素复现。网页遮罩已缩小并带灰度边缘，模型版本、预处理也未完全对齐。',
'F02':'相机照片中我们的检测范围约4.46%，作者公布范围约0.44%。检测叠加显示我们的范围包含相机结构、反光边缘等，存在误选风险；范围比例本身不是误检率。',
'F03':'使用作者自动遮罩后部分细痕减轻；我们的自动检测仍漏掉若干细痕。整图文字总体可辨，不代表所有文字都逐像素保真。',
'F04':'胶片盒背景中的细竖痕仍有明显残留，尤其是我们自己的自动检测路径。没有完整达到专家参考。',
'D038':'全图上下文减轻了粗白痕中段，但左侧白色缺损和顶部黑线仍在，天空有不均匀填补。黑线属于待去除损伤，不将保留算优点。',
'D071':'失败：白衣袖较上一轮平衡方案更完整，但眉眼和衣领被明显改坏。全图上下文不能解决自动遮罩的误选，不采用。',
'D072':'失败：部分裂痕减少，但女性脸部出现明显变形、涂抹。不能把裂痕消失单独计为成功。',
'D021':'长裂痕减少，但中央人物手部结构受到明显改动，说明强修补也会破坏正常内容。',
'D070':'右侧主白划痕减轻，仍有细划痕和边缘缺损；面部、手指整图尺度可辨，不作为完全修好案例。',
'D073':'建筑道路对照，三种修复的整图差别较小，未看到足以支持升级的收益。',
'D074':'建筑植被对照，整图改动较小，不属于明显成功案例。'}
def main():
    p=read(OUT/'protocol.json');rows=read(OUT/'records.json');assert len(rows)==12
    assert sha(ROOT/'scripts/evaluation/evaluate_film_replay_20261104.py')==p['script_sha256']
    assert sha(BASE)==BASE_SHA
    assert sha(HEAD)==HEAD_SHA and sha(read(CONFIG)['checkpoint'])=='df7d8c152969399ebdfd5b23843ddbedd0ad02412f50d603a1fe9ef03cf8ec84'
    outputs=0
    for r in rows:
        folder=OUT/r['id']
        if r['group']=='public':
            assert sha(r['input'])==r['input_sha256'] and sha(r['mask_source'])==r['mask_source_sha256'] and sha(r['reference_source'])==r['reference_sha256']
            a=rgb(r['input'])
            for name,digest in r['output_sha256'].items():
                f=folder/(name+'.png');assert sha(f)==digest;z=rgb(f);m=np.array(Image.open(folder/('author_mask.png' if name.startswith('author') else 'own_mask.png')))
                assert z.shape==a.shape and np.array_equal(z[m==0],a[m==0]);outputs+=1
        else:
            assert sha(r['source'])==r['source_sha256'] and sha(r['mask_path'])==r['mask_sha256']
            a=rgb(r['source']);z=rgb(folder/'global1024.png');m=np.array(Image.open(r['mask_path']))
            assert sha(folder/'global1024.png')==r['output_sha256'] and np.array_equal(z[m==0],a[m==0]);outputs+=1
    page=(OUT/'index.html').read_text(encoding='utf8')
    for rid,note in NOTES.items():page=page.replace(f'<h2>{rid}</h2>',f'<h2>{rid}</h2><p>{note}</p>')
    intro='<p><strong>结论：有局部改善，但无法支持替换现有流程。全图LaMa在D071/D072出现脸部误修，在D021出现手部误修。</strong> 本次未训练检测器、未测试MAT；作者检测权重未找到，完整数据API及页面返回403，因此只用作者公开的4个展示案例复核。所有历史对照均清楚标记为已有结果。</p>'
    page=page.replace('<h1>公开胶片案例复核与我们的粗划痕对照</h1>','<h1>公开胶片案例复核与我们的粗划痕对照</h1>'+intro)
    (OUT/'reviewed.html').write_text(page,encoding='utf8')
    for f in [OUT/'index.html',OUT/'reviewed.html']:
        for link in re.findall(r'(?:href|src)="([^"]+)"',f.read_text(encoding='utf8')):
            if not link.startswith('http'):assert (OUT/link).is_file(),link
    write(OUT/'visual_review.json',dict(cases=NOTES,severe_regression=['D071','D072','D021'],limitations='11 of12 full-photo cases reviewed; D005 only retained as historical regression.'))
    write(OUT/'decision.json',dict(status='completed_limited_public_mask_replay_not_full_replication',promote=False,default_changed=False,public_cases=4,own_cases=8,training=False,mat_tested=False,download_root='D:/PhotoRevivalData/datasets/film_replay_20261104',blocking_full_replication=['No detector checkpoint found in author repository tree','FILM-R data endpoints returned403','Public website assets are reduced-resolution images/masks'],conclusion='Published author results demonstrate thin artefact removal, but our replay is not exact. Whole-image LaMa reduces some damage and introduces face/hand regressions on own photos. No deployment.'))
    write(OUT/'verification.json',dict(passed=True,outputs_checked=outputs,photo_cases=12,outside_masks_exact=True,frozen_script_and_weights_checked=True,default_weights_unchanged=True,html_links_checked=True,quality_passed=False))
    print('VERIFIED',outputs,'outputs; no quality promotion')
if __name__=='__main__':main()
