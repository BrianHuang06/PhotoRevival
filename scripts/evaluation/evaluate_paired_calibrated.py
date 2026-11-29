"""Prespecified calibrated pipeline supplement, frozen before confirmation opens."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image
from scripts.evaluation import evaluate_segformer_paired_dark as ev
exp=ev.exp
OUT=exp.OUT/'calibrated_pipeline'


def prepare():
    p=exp.check();assert not (exp.OUT/'confirmation_opening.json').exists() and not (OUT/'protocol.json').exists()
    frozen=exp.read(exp.OUT/'frozen_selections.json');configs={}
    for arm,f in frozen.items():
        protocol=Path(p['initialization']['source_protocol']) if arm=='frozen' else exp.OUT/'protocol.json'
        value={'schema':'native512_detector_zoo_research_v1','arm':'segformer_b0','threshold':f['calibrated_supplement_threshold'],'checkpoint':f['checkpoint'],
               'checkpoint_sha256':f['checkpoint_sha256'],'protocol':str(protocol),'protocol_sha256':exp.sha(protocol),'model_implementation_sha256':p['model_implementation_sha256'],
               'line_models_sha256':p['line_models_sha256'],'research_only':True,'resize':False}
        path=OUT/f'{arm}_research_detector.json';exp.write(path,value);configs[arm]={'path':str(path),'sha256':exp.sha(path),'threshold':value['threshold'],'checkpoint_sha256':f['checkpoint_sha256']}
    supplement={'schema':'paired_dark_calibrated_pipeline_v1','script_sha256':exp.sha(__file__),'main_protocol_sha256':exp.sha(exp.OUT/'protocol.json'),
                'frozen_selections_sha256':exp.sha(exp.OUT/'frozen_selections.json'),'configs':configs,'prepared_before_first_main_confirmation':True,
                'reason':'Training calibration threshold moved to0.6 after positive addition. Complete both fixed0.02 and already-selected calibration operating-point pipelines; no confirmation-dependent retuning.',
                'images':'same6realconfirmation,54source702synthetic,7historicalreal originals; rawscores from same frozen checkpoints',
                'repair':'predicted score>=separately frozen calibration threshold -> Telea radius3; no supervision used for mask/repair',
                'limitations':'Same historical sources and sparse assistant labels; not a new blind test. Supplement does not overwrite fixed0.02 experiment.'}
    exp.write(OUT/'protocol.json',supplement);(OUT/'protocol.sha256').write_text(exp.sha(OUT/'protocol.json'),encoding='utf-8')
    print('Calibrated pipeline frozen before confirmation',{a:r['threshold'] for a,r in configs.items()},flush=True)


def check():
    p=exp.read(OUT/'protocol.json');assert exp.sha(__file__)==p['script_sha256'] and exp.sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    assert exp.sha(exp.OUT/'protocol.json')==p['main_protocol_sha256'] and exp.sha(exp.OUT/'frozen_selections.json')==p['frozen_selections_sha256']
    for r in p['configs'].values():assert exp.sha(r['path'])==r['sha256']
    return p


def run():
    p=exp.check();s=check();main=exp.read(exp.OUT/'confirmation.json');real7=exp.read(exp.OUT/'real7/records.json');assert not (OUT/'results.json').exists()
    results={}
    for arm in exp.ARMS:
        threshold=s['configs'][arm]['threshold'];cases=[]
        for i,row in enumerate(p['synthetic_confirmation'],1):
            with np.load(ev.score_path(arm,row['id'])) as z:score=z['score']
            image,clean=exp.rgb(row['files']['input']['path']),exp.rgb(row['clean_path']);mask=(score>=threshold).astype(np.uint8)*255;restored=ev.repair(image,mask)
            folder=OUT/arm/'synthetic'/row['id'];folder.mkdir(parents=True,exist_ok=True);Image.fromarray(mask).save(folder/'mask.png');Image.fromarray(restored).save(folder/'repair.png')
            case={k:row[k] for k in ('id','source_id','control','group')};case.update(whole_mse=ev.mse(restored,clean),input_mse=ev.mse(image,clean),mask_sha256=exp.sha(folder/'mask.png'),repair_sha256=exp.sha(folder/'repair.png'))
            if not row['control']:
                truth,ignore=exp.gray(row['files']['truth']['path'])>0,exp.gray(row['files']['ignore']['path'])>0
                case.update(normal_mse=ev.mse(restored,clean,~truth&~ignore),scratch_mse=ev.mse(restored,clean,truth))
            assert np.array_equal(restored[mask==0],image[mask==0]);cases.append(case)
            if i%300==0:print('Calibrated Telea',arm,i,'/702',flush=True)
        damaged=[r for r in cases if not r['control']]
        repairs={'cases':cases,'all':{k:float(np.mean([r[k] for r in damaged])) for k in ('whole_mse','input_mse','normal_mse','scratch_mse')},'control_mse':float(np.mean([r['whole_mse'] for r in cases if r['control']]))}
        for row in p['evaluation']['confirmation']:
            with np.load(exp.OUT/arm/'real_confirmation/scores'/f'{row["id"]}.npz') as z:mask=(z['score']>=threshold).astype(np.uint8)*255
            restored=ev.repair(exp.rgb(row['image']),mask);folder=OUT/arm/'real_confirmation'/row['id'];folder.mkdir(parents=True,exist_ok=True)
            Image.fromarray(mask).save(folder/'mask.png');Image.fromarray(restored).save(folder/'repair.png')
        for row in real7:
            with np.load(exp.OUT/'real7'/row['id']/f'{arm}_score.npz') as z:mask=(z['score']>=threshold).astype(np.uint8)*255
            restored=ev.repair(exp.rgb(row['path']),mask);folder=OUT/'real7'/row['id'];folder.mkdir(parents=True,exist_ok=True)
            Image.fromarray(mask).save(folder/f'{arm}_mask.png');Image.fromarray(restored).save(folder/f'{arm}_repair.png')
        results[arm]={'threshold':threshold,'checkpoint_sha256':s['configs'][arm]['checkpoint_sha256'],
                      'real':{'metrics':main['arms'][arm]['real']['calibrated_supplement']},'synthetic':{'metrics':main['arms'][arm]['synthetic']['calibrated_supplement'],'repairs':repairs}}
    for row in p['evaluation']['confirmation']:
        image=exp.rgb(row['image']);arrays={}
        for arm in exp.ARMS:
            folder=OUT/arm/'real_confirmation'/row['id'];arrays[arm]={'overlay':ev.overlay(image,exp.gray(folder/'mask.png')),'repair':exp.rgb(folder/'repair.png')}
        folder=OUT/'real_confirmation'/row['id'];folder.mkdir(parents=True,exist_ok=True);ev.board(folder,'contact.png',image,arrays,(0,0,512,512),True)
        ys,xs=np.where(exp.gray(row['label'])==1);cx,cy=(round((xs.min()+xs.max())/2),round((ys.min()+ys.max())/2)) if len(xs) else (256,256)
        l,t=max(0,min(256,cx-128)),max(0,min(256,cy-128));ev.board(folder,'native_detail.png',image,arrays,(l,t,l+256,t+256))
    for row in real7:
        image=exp.rgb(row['path']);folder=OUT/'real7'/row['id'];arrays={a:{'overlay':ev.overlay(image,exp.gray(folder/f'{a}_mask.png')),'repair':exp.rgb(folder/f'{a}_repair.png')} for a in exp.ARMS}
        h,w=image.shape[:2];ev.board(folder,'contact.png',image,arrays,(0,0,w,h),True)
        if row['id'] in ('damaged_obvious_000759','damaged_obvious_000803'):
            box=(260,190,600,710) if row['id'].endswith('759') else (235,140,650,750);ev.board(folder,'native_detail.png',image,arrays,box)
    exp.write(OUT/'results.json',{'arms':results,'comparison':ev.comparison(results),'supplement_protocol_sha256':exp.sha(OUT/'protocol.json'),'fixed_primary_unchanged':True})
    print('Calibrated pipeline completed',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('prepare','run'));args=ap.parse_args();{'prepare':prepare,'run':run}[args.stage]()
