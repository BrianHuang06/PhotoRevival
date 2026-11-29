"""All-case paired assessment, source-cluster uncertainty, and predefined failure review."""
from pathlib import Path
from collections import Counter
import hashlib,json
import numpy as np
from PIL import Image,ImageDraw
from photo_revival.training.supervision_lora_trainer import read,write,sha
from scripts.evaluation.compare_all250_detector_repair_cfg1_20261114 import OUT,ROOT,rgb,mask,measure,IDS

def bootstrap(rows,key):
    sources=sorted({r['source'] for r in rows});n=len(sources)
    vals=np.array([[sum(r['metrics']['old'][key] for r in rows if r['source']==s),sum(r['metrics']['new'][key] for r in rows if r['source']==s),sum(r['source']==s for r in rows)] for s in sources])
    draws=np.random.default_rng(20261114).integers(0,n,(10000,n));v=vals[draws].sum(1)
    delta=(v[:,1]-v[:,0])/v[:,2];pct=100*(v[:,1]/v[:,0]-1)
    return dict(sources=n,resamples=10000,mean_difference_95pct=np.quantile(delta,[.025,.975]).tolist(),relative_change_pct_95pct=np.quantile(pct,[.025,.975]).tolist(),scope='Exploratory source-cluster bootstrap; fixed repeatedly used development data, not independent generalization')

def main():
    p=read(OUT/'protocol.json');scores=read(OUT/'scorecard.json');cases={r['id']:r for r in p['cases']}
    assert len(scores)==len(cases)==250
    assert sha(ROOT/'scripts/evaluation/compare_all250_detector_repair_cfg1_20261114.py')==p['script_sha256']
    assert sha(p['adapter_path'])==p['adapter_sha256']
    for path,h in p['assets'].items():assert sha(path)==h
    parents={'old':ROOT/'artifacts/evaluations/detector_interleave_20261114','new':ROOT/'artifacts/evaluations/detector_mixed_windows_20261114'}
    calibration=set(read(parents['new']/'protocol.json')['calibration_sources'])
    for arm,path in p['detector_configs'].items():
        assert sha(path)==p['detector_hashes'][arm];cfg=read(path);assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
    reused=fresh=passthrough=0;aug=[]
    for i,r in enumerate(scores):
        case=cases[r['id']];dest=OUT/r['id'];inp=rgb(case['input'])
        for arm in ['old','new']:
            rec=read(dest/(arm+'.json'));det=read(dest/(arm+'_detection.json'));a=rgb(dest/(arm+'.png'));support=mask(dest/(arm+'_mask.png'))
            assert rec['output_sha256']==sha(dest/(arm+'.png')) and rec['input_sha256']==sha(case['input'])
            assert rec['protocol_sha256']==det['protocol_sha256']==sha(OUT/'protocol.json')
            assert rec['mask_sha256']==det['mask_sha256']==sha(dest/(arm+'_mask.png'))
            assert np.array_equal(support,mask(parents[arm]/r['id']/'new_calibrated.png'))
            assert np.array_equal(a[~support],inp[~support]) and rec['metrics']==r['metrics'][arm]
            assert max(rec['working_size'])==1024 and rec['actual_steps'] in [0,28]
            if rec.get('reused'):
                reused+=1;source=Path(rec['reused_source']);assert sha(source)==rec['output_sha256'];assert sha(source.with_suffix('.json'))==rec['reused_record_sha256']
            else:fresh+=int(rec['actual_steps']==28);passthrough+=int(rec['actual_steps']==0)
            if i%25==0:
                assert measure(a,case)==r['metrics'][arm]
                # Independently compute primary visible MSE and trusted-normal MAE.
                target=rgb(case['target']).astype('float64');delta=a.astype('float64')-target
                visible=mask(case['mask']);normal=~mask(case['alpha_support'])&mask(case['trusted_reference'])
                assert abs(float((delta[visible]**2).mean())-r['metrics'][arm]['visible_damage_mse'])<1e-9
                assert abs(float(np.abs(delta[normal]).mean())-r['metrics'][arm]['normal_mae'])<1e-9
        aug.append(dict(r,tone=case['tone'],split='calibration' if r['source'] in calibration else 'assessment'))
    assert reused==12 and fresh+passthrough==488
    groups={};keys=['visible_damage_mse','all_damage_mse','normal_mae']
    for name,rows in [('all',aug),('assessment',[r for r in aug if r['split']=='assessment']),('calibration',[r for r in aug if r['split']=='calibration']),('light',[r for r in aug if r['tone']=='light']),('dark',[r for r in aug if r['tone']=='dark']),('assessment_light',[r for r in aug if r['split']=='assessment' and r['tone']=='light']),('assessment_dark',[r for r in aug if r['split']=='assessment' and r['tone']=='dark'])]:
        means={arm:{k:float(np.mean([r['metrics'][arm][k] for r in rows])) for k in keys} for arm in ['input','old','new']}
        counts=Counter()
        for r in rows:
            dm=r['metrics']['new']['visible_damage_mse']-r['metrics']['old']['visible_damage_mse'];nm=r['metrics']['new']['normal_mae']-r['metrics']['old']['normal_mae']
            counts['damage_better' if dm<0 else 'damage_worse' if dm>0 else 'damage_equal']+=1
            counts['normal_better' if nm<0 else 'normal_worse' if nm>0 else 'normal_equal']+=1
            counts['both_no_worse']+=int(dm<=0 and nm<=0)
            counts['damage_gain_normal_harm']+=int(dm<0 and nm>0)
            counts['new_better_than_input']+=int(r['metrics']['new']['visible_damage_mse']<r['metrics']['input']['visible_damage_mse'])
        changes={k:100*(means['new'][k]/means['old'][k]-1) for k in keys}
        groups[name]=dict(cases=len(rows),sources=len({r['source'] for r in rows}),means=means,changes_pct=changes,counts=dict(counts),bootstrap={k:bootstrap(rows,k) for k in ['visible_damage_mse','normal_mae']})
    sources=[]
    for source in sorted({r['source'] for r in aug}):
        rr=[r for r in aug if r['source']==source]
        sources.append(dict(source=source,cases=len(rr),split=rr[0]['split'],means={arm:{k:float(np.mean([r['metrics'][arm][k] for r in rr])) for k in keys} for arm in ['old','new']}))
    source_macro={arm:{k:float(np.mean([r['means'][arm][k] for r in sources])) for k in keys} for arm in ['old','new']}
    for arm in ['input','old','new']:
        for k in keys:assert abs(groups['all']['means'][arm][k]-read(OUT/'summary.json')['means'][arm][k])<1e-9
    selections={'fixed_diagnostics':list(IDS)}
    selections['tone_stratified']=[r['id'] for tone in ['light','dark'] for r in sorted([r for r in aug if r['tone']==tone],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:4]]
    selections['damage_regressions']=[r['id'] for r in sorted(aug,key=lambda r:r['metrics']['new']['visible_damage_mse']/r['metrics']['old']['visible_damage_mse']-1,reverse=True)[:5]]
    selections['normal_harm']=[r['id'] for r in sorted(aug,key=lambda r:r['metrics']['new']['normal_mae']-r['metrics']['old']['normal_mae'],reverse=True)[:5]]
    selections['damage_gains']=[r['id'] for r in sorted(aug,key=lambda r:r['metrics']['old']['visible_damage_mse']-r['metrics']['new']['visible_damage_mse'],reverse=True)[:5]]
    selections['largest_remaining_error']=[r['id'] for r in sorted(aug,key=lambda r:r['metrics']['new']['visible_damage_mse'],reverse=True)[:5]]
    selection=list(dict.fromkeys(x for v in selections.values() for x in v))
    write(OUT/'review_selection.json',dict(rules=selections,unique=selection,count=len(selection),selection_frozen_in_protocol=True))
    write(OUT/'analysis.json',dict(groups=groups,source_macro=source_macro,per_source=sources,cases=aug))
    html='<meta charset="utf-8"><h1>预定规则选出的失败及代表案例</h1><p>不是随机总体质量估计；完整250例见主页面。</p>'
    for cid in selection:
        case=cases[cid];dest=OUT/cid;union=mask(dest/'old_mask.png')|mask(dest/'new_mask.png');h,w=union.shape;side=min(256,h,w)
        ys=list(range(0,h-side+1,max(1,side//2)))+[h-side];xs=list(range(0,w-side+1,max(1,side//2)))+[w-side]
        _,x,y=max((int(union[y:y+side,x:x+side].sum()),x,y) for x in xs for y in ys)
        board=Image.new('RGB',(side*4,side+36),'white');draw=ImageDraw.Draw(board)
        for j,(label,path) in enumerate([('Reference',case['target']),('Input',case['input']),('Interleave',dest/'old.png'),('Mixed',dest/'new.png')]):
            board.paste(Image.open(path).convert('RGB').crop((x,y,x+side,y+side)),(j*side,0));draw.text((j*side+4,side+6),label,fill='black')
        board.save(dest/'review_reference.png')
        html+=f'<h2>{cid}</h2><img style="max-width:100%" src="{cid}/comparison.jpg"><br><img style="max-width:100%" src="{cid}/review_reference.png">' 
    (OUT/'review.html').write_text(html.replace('<img ', '<img loading="lazy" '),encoding='utf-8')
    gallery=OUT/'index.html'
    gallery.write_text(gallery.read_text(encoding='utf-8').replace('<img ', '<img loading="lazy" '),encoding='utf-8')
    text=['# 全250素材自动修复配对评估（2026-11-14）','','比较上一轮穿插检测器与普通/难例混合检测器，冻结阈值不调参；同一全素材SDXL Inpainting＋LoRA，CFG1/1024/强度0.95/28实际步/seed42。500份输出覆盖全部250素材，已有12份严格核验复用，其余488份新执行（空选区则记录直通）。500次自动检测重新运行，真值只用于评分。没有训练或生产替换。','','这是已知素材、反复使用的29照片来源开发集。10来源曾用于检测阈值校准，另19来源分列；增加素材数量不增加独立照片来源，不是250个独立源，也不是未知素材或真实老照片盲测。此前6例结论保留为诊断历史，本报告用全量结果判断是否可推广。','','## 分组结果','','| 范围 | 例数/来源数 | 明显破损MSE变化 | 全破损MSE变化 | 正常MAE变化 | 破损改善例数 |','|---|---:|---:|---:|---:|---:|']
    for name,g in groups.items():text.append(f"| {name} | {g['cases']}/{g['sources']} | {g['changes_pct']['visible_damage_mse']:+.2f}% | {g['changes_pct']['all_damage_mse']:+.2f}% | {g['changes_pct']['normal_mae']:+.2f}% | {g['counts'].get('damage_better',0)}/{g['cases']} |")
    text+=['','负值代表误差降低，不等同于语义修复准确率提高。按图算术平均；每图使用同一明显破损和可信正常区域，不以各自预测选区作分母。正常MAE以0–255像素尺度计算，可能被大量未改像素稀释。','','## 来源分组不确定性','','对来源做10000次有放回重采样，保留同源全部案例，报告相对均值变化的95%区间。这是开发集描述性不确定性，不能消除重复开发选择偏差。','','| 范围 | 明显破损变化95%区间 | 正常MAE变化95%区间 |','|---|---:|---:|']
    for name in ['all','assessment','light','dark']:
        g=groups[name];a=g['bootstrap']['visible_damage_mse']['relative_change_pct_95pct'];b=g['bootstrap']['normal_mae']['relative_change_pct_95pct'];text.append(f'| {name} | [{a[0]:+.2f}%, {a[1]:+.2f}%] | [{b[0]:+.2f}%, {b[1]:+.2f}%] |')
    text+=['','来源等权均值及逐来源结果见analysis.json；不只看素材总平均。全量逐例结果和所有对照图公开，不删除失败样例。预定视觉抽查包括固定6图、明暗各4张稳定哈希代表图、5个最明显相对破损退步、5个最大正常误差增加、5个最大破损收益及5个最大残留误差案例，去重后逐张查看。视觉结论随后追加。','','[全部250例图像](../artifacts/evaluations/all250_detector_repair_cfg1_20261114/index.html) · [失败及代表案例](../artifacts/evaluations/all250_detector_repair_cfg1_20261114/review.html) · [全量分组与逐例数值](../artifacts/evaluations/all250_detector_repair_cfg1_20261114/analysis.json)','']
    (ROOT/'docs/all250_detector_repair_cfg1_20261114.md').write_text('\n'.join(text),encoding='utf-8')
    write(OUT/'delivery_verification.json',dict(passed=True,outputs=500,material_cases=250,fresh_inferences=fresh,passthrough=passthrough,reused=reused,fresh_detection_masks_verified=500,model_input_output_hashes_verified=True,all_outside_mask_writeback_verified=True,independent_metric_checks=20,all_metrics_recomputed_by_runner=True))
    print(json.dumps(dict(all=groups['all'],assessment=groups['assessment'],review_cases=len(selection)),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
