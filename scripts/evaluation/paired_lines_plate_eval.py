"""Lock original-only plate observations and run supplementary inference with existing cutoffs."""
import sys,secrets
from paired_lines_protocol import ROOT,OUT,RED,read,write,sha,Image,np,ARMS

FOCUS={'2016817733':('other',[492,544,160],'白色纸边下方裂痕，图像内部延伸不确定'),
       '2016808483':('scratch',[8,156,160],'左侧天空到暗边的浅裂线'),
       '2016815159':('scratch',[105,55,160],'天空白裂线接近树冠，外侧缺角忽略'),
       '2016818060':('scratch',[208,590,160],'炉旁下方细裂穿过底部文字')}


def lock():
    rows=read(OUT/'loc_cases.json')
    assert rows
    write(OUT/'plate_lock.json',dict(cases=rows,focus={r['id']:dict(zip(('kind','box','feature'),FOCUS[r['source']])) for r in rows},main=sha(OUT/'eval_protocol.json'),method='Preselected by museum record of cracked negative; source-only localizations before any plate inference. Apply locked three cutoffs.'))
    key=read(OUT/'blind_key.json')
    for r in rows:
        if r['id'] not in key:
            a=['candidate','fusion'];secrets.SystemRandom().shuffle(a);key[r['id']]=a
    write(OUT/'blind_key.json',key)


def detect_cases(cases):
    sys.path[:0]=[str(ROOT),str(ROOT/'src')]
    from scripts.evaluation import evaluate_real_red_fusion_20261118 as det
    from scripts.evaluation.evaluate_hard22_detector import load_model
    from transformers import AutoImageProcessor
    p=read(RED/'protocol_v2.json');t=det.t;t.old.base.setup();seg,e=t.old.load_teachers(p)
    proc=AutoImageProcessor.from_pretrained(p['source']['path'],local_files_only=True)
    ctl=read(OUT/'training_protocol.json')['control'];ep=read(OUT/'trained.json')
    models=dict(fusion=load_model(p['initialization'],p['initialization_sha256']),control=load_model(ctl['path'],ctl['sha256']),candidate=load_model(ep['endpoint'],ep['sha256']))
    cut=read(OUT/'cutoffs.json')
    for c in cases:
        assert sha(c['input'])==c['sha256']
        sc=det.scores(t.arr(c['input']),seg,e,models,proc);d=OUT/'masks'/c['id'];d.mkdir(parents=True,exist_ok=True)
        for k in (*ARMS,'candidate_fixed'):
            a='candidate' if k=='candidate_fixed' else k;v=cut['fusion' if k=='candidate_fixed' else k]
            Image.fromarray((sc[a]>=v).astype('uint8')*255).save(d/(k+'.png'))
        write(d/'record.json',dict(input=c['sha256'],endpoint=ep['sha256'],hashes={k:sha(d/(k+'.png')) for k in (*ARMS,'candidate_fixed')}))


def main():
    detect_cases(read(OUT/'plate_lock.json')['cases'])
    write(OUT/'plates_detected.json',dict(lock=sha(OUT/'plate_lock.json'),cutoffs=sha(OUT/'cutoffs.json')))


if __name__=='__main__':(lock if 'lock' in sys.argv else main)()
