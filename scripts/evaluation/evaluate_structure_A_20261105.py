"""Frozen-mask evaluation of A training changes, with full historical photos."""
from pathlib import Path
import sys,collections,html,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch,numpy as np,cv2
from PIL import Image
from photo_revival.structure_A_research import *
from photo_revival.current_restoration import CurrentRestorationPipeline,HEAD
from photo_revival.telea_residual_pilot import load_head
from scripts.evaluation.evaluate_face_loss_20261104 import panel,metric,average,rgb
ARMS=['A','data_control','protect'];LABELS=['现有 A','新数据普通训练','正常结构保护训练']
def heads(pipe):return {'A':pipe.head,**{a:load_head(OUT/a/'head.pt','cuda').requires_grad_(False) for a in ARMS[1:]}}
def paired():
    pipe=CurrentRestorationPipeline('cuda').load();models=heads(pipe);rows=[r for r in read(OUT/'manifest.json') if r['split']!='train'];results=[]
    folder=OUT/'paired';folder.mkdir(exist_ok=True)
    for i,r in enumerate(rows):
        assert sha(r['path'])==r['sha256'];a=arrays(r);x,y=a['x'],a['y'];v,d,m,s=[a[k]>0 for k in ['valid','damage','mask','structure']];preds=[]
        for arm,head in models.items():
            pipe.head=head;pred,t=pipe.repair(x,m.astype(np.uint8)*255);preds.append(pred)
            assert np.array_equal(pred[~m],x[~m]) and np.array_equal(t,a['telea'])
            record=dict(id=r['id'],source=r['source'],split=r['split'],pool=r['pool'],kind=r['kind'],face=r['face'],arm=arm,
                normal_mae=metric(pred,y,v*m*~d),structure_normal_mae=metric(pred,y,v*m*~d*s),
                local_normal_mae=metric(pred,y,v*m*~d*(a['local']>0)) if 'local' in a and r['face'] else None,
                damage_mse=metric(pred,y,v*m*d,2),all_damage_mse=metric(pred,y,v*d,2),normal_pixels=int((v*m*~d).sum()),damage_pixels=int((v*m*d).sum()),outside_mask_changed=0)
            results.append(record)
        panel([y,x,*preds],['干净参照','合成破损',*LABELS],folder/(r['id']+'.jpg'),width=330)
        if i%30==0:print('PAIRED',i,len(rows),flush=True)
    write(OUT/'paired_records.json',results);summary={}
    for split in ['development','confirmation']:
        summary[split]={}
        for pool in ['old','hard']:
            summary[split][pool]={}
            for scope in ['face','general']:
                summary[split][pool][scope]={arm:{k:average([r for r in results if r['split']==split and r['pool']==pool and r['face']==(scope=='face') and r['arm']==arm],k) for k in ['normal_mae','structure_normal_mae','local_normal_mae','damage_mse','all_damage_mse']} for arm in ARMS}
    write(OUT/'paired_summary.json',summary)
    types={kind:{arm:average([r for r in results if r['kind']==kind and r['arm']==arm],'damage_mse') for arm in ARMS} for kind in sorted({r['kind'] for r in results})};write(OUT/'damage_types.json',types)
    decisions={};rat=lambda a,b:a/b if a is not None and b else None
    for split in ['development','confirmation']:
        decisions[split]={}
        for pool in ['old','hard']:
            sub=summary[split][pool]['face'];r={}
            for metric_name in ['normal_mae','structure_normal_mae','local_normal_mae','damage_mse','all_damage_mse']:
                for base in ['A','data_control']:r[metric_name+'_ratio_vs_'+base]=rat(sub['protect'][metric_name]['mean'],sub[base][metric_name]['mean'])
            r['normal_gate']=r['normal_mae_ratio_vs_A'] is not None and r['normal_mae_ratio_vs_A']<=.9 and r['normal_mae_ratio_vs_data_control']<=.95
            r['damage_gate']=r['damage_mse_ratio_vs_A'] is not None and r['damage_mse_ratio_vs_A']<=1.05 and r['damage_mse_ratio_vs_data_control']<=1.05
            r['local_gate']=True if pool=='hard' else r['local_normal_mae_ratio_vs_A'] is not None and r['local_normal_mae_ratio_vs_A']<=.9
            decisions[split][pool]=r
    regressions={k:rat(v['protect']['mean'],v['A']['mean']) for k,v in types.items() if v['A']['mean'] is not None}
    decisions['damage_type_ratios_vs_A']=regressions;decisions['per_type_gate']=all(v<=1.05 for v in regressions.values())
    decisions['all_numerical_gates_pass']=all(decisions[s][pool][gate] for s in ['development','confirmation'] for pool in ['old','hard'] for gate in ['normal_gate','damage_gate','local_gate']) and decisions['per_type_gate']
    decisions.update(default_changed=False,status='Awaiting visual regression review; fixed endpoint, no tuning on these results')
    write(OUT/'decision.json',decisions);print('DECISION',decisions,flush=True)
def historical():
    oldrows=read(OLD/'historical_records.json');pipe=CurrentRestorationPipeline('cuda').load();models=heads(pipe);records=[]
    folder=OUT/'historical';folder.mkdir(exist_ok=True);boxes=read(ROOT/'artifacts/evaluations/existing_case_review_20261104/detail_boxes.json')
    for i,r in enumerate(oldrows):
        key=r['id'];dest=folder/key;dest.mkdir(exist_ok=True);assert sha(r['source'])==r['source_sha256']
        mp=OLD/'historical'/key/'mask.png';assert sha(mp)==r['mask_sha256'];mask=np.array(Image.open(mp).convert('L'));a=rgb(r['source'])
        base=Path(r['outputs']['A']['path']);assert sha(base)==r['outputs']['A']['sha256'];outputs={'A':rgb(base)};paths={'A':str(base)}
        for arm in ARMS[1:]:
            path=dest/(arm+'.png')
            if path.exists():out=rgb(path)
            else:pipe.head=models[arm];out,_=pipe.repair(a,mask);Image.fromarray(out).save(path)
            assert np.array_equal(out[mask==0],a[mask==0]);outputs[arm]=out;paths[arm]=str(path)
        panel([a,*outputs.values()],['原图',*LABELS],dest/'comparison.jpg',width=450)
        b=boxes.get(key)
        if b:
            h,w=a.shape[:2];x0,y0,x1,y1=np.rint(np.array(b)*[w,h,w,h]).astype(int)
            panel([z[y0:y1,x0:x1] for z in [a,*outputs.values()]],['原图局部',*LABELS],dest/'detail.jpg',width=420)
        records.append(dict(id=key,source=r['source'],source_sha256=r['source_sha256'],mask=str(mp),mask_sha256=sha(mp),outside_mask_changed=0,outputs={k:dict(path=v,sha256=sha(v)) for k,v in paths.items()},
            selected_change_from_A_mae=float(np.abs(outputs['protect'].astype(float)-outputs['A'].astype(float))[mask>0].mean()) if mask.any() else 0))
        print('HISTORICAL',i+1,len(oldrows),key,flush=True)
    write(OUT/'historical_records.json',records)
def gallery():
    records=read(OUT/'historical_records.json');d=read(OUT/'decision.json');p=read(OUT/'protocol.json');summary=read(OUT/'paired_summary.json')
    priority=['D070','D071','D021','D072','D038','N134','N081','P039','N091'];excluded={'P089','P048','N025','P015','P154','D005','D033'}
    records.sort(key=lambda r:(r['id'] in excluded,priority.index(r['id']) if r['id'] in priority else 99,r['id']))
    main=[]
    for r in records:
        key=r['id'];note='此前排除的困难肖像，仅作诊断回归。' if key in excluded else ''
        details=f'<details><summary>补充局部</summary><img loading="lazy" src="historical/{key}/detail.jpg"></details>' if (OUT/'historical'/key/'detail.jpg').exists() else ''
        main.append(f'<article id="{key}"><h3>{key}</h3><p>{note}</p><img loading="lazy" src="historical/{key}/comparison.jpg"><p><a href="historical/{key}/protect.png">保护版原尺寸</a> · <a href="historical/{key}/data_control.png">普通训练原尺寸</a></p>{details}</article>')
    table='<table><tr><th>旧留出回归（10张人脸）</th><th>现有 A</th><th>新数据普通训练</th><th>正常结构保护训练</th></tr>'
    for k,label in [('normal_mae','正常像素 MAE ↓'),('local_normal_mae','眼口正常像素 MAE ↓'),('damage_mse','选中破损 MSE ↓'),('all_damage_mse','含漏检的全部破损 MSE ↓')]:
        sub=summary['confirmation']['old']['face'];table+='<tr><td>'+label+'</td>'+''.join(f'<td>{sub[a][k]["mean"]:.3f}</td>' for a in ARMS)+'</tr>'
    table+='</table>'
    paired_rows=[r for r in read(OUT/'manifest.json') if r['split']!='train'];pairhtml=''.join(f'<article><h3>{r["id"]} · {r["split"]} · {r["pool"]}</h3><img loading="lazy" src="paired/{r["id"]}.jpg"></article>' for r in paired_rows)
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>固定检测器 · A 正常结构保护训练</title><style>body{background:#f4f3ec;color:#213b33;font:17px system-ui;margin:28px}main{max-width:1950px;margin:auto}p{line-height:1.7}article{background:white;padding:15px;margin:24px 0;border-radius:8px}img{width:100%;height:auto}a{color:#146444}table{border-collapse:collapse;background:white;width:100%}td,th{padding:12px;border-bottom:1px solid #ddd;text-align:left}summary{cursor:pointer}</style><main><h1>固定检测器，只改 A 的训练</h1><p>原图 / 现有 A / 新数据普通训练 / 正常结构保护训练。检测器、阈值、自动掩码、A架构、Telea及输出合成完全一致；未加温和增强。</p><p>新增训练条件来自原有51张训练来源，不把变换和合成版本计作新增独立照片。两组各1200次更新，每次两份样本，使用相同采样序列。去掉身份相似度损失，直接保护正常结构，并对超过原A的破损误差施加惩罚。历史留出照片已在前轮看过，本轮称回归对照，不称全新盲测。</p><p><a href="#real">60张真实整图</a> · <a href="#paired">321组留出配对</a> · <a href="decision.json">判定记录</a> · <a href="paired_summary.json">完整指标</a></p>'''+table+'<p>指标按来源平均，配对照片中破损为合成；真实老照片没有干净真值。默认模型尚未替换。</p><h2 id="real">真实照片完整画面</h2>'+''.join(main)+'<h2 id="paired">留出配对与误伤压力条件</h2><p>五列：干净参照、合成破损、现有A、新数据普通训练、正常结构保护训练。新压力条件按检测器误选较多筛选，不能代表总体发生率。</p>'+pairhtml+'</main></html>'
    (OUT/'index.html').write_text(page,encoding='utf8')
    links=[v for v in re.findall(r'(?:href|src)="([^"]+)"',page) if not v.startswith(('#','http'))]
    for link in links:assert (OUT/link).is_file(),link
    write(OUT/'delivery_verification.json',dict(local_links_checked=len(links),historical_photos=len(records),paired_comparisons=len(paired_rows),all_original_masks_unchanged=True,outside_mask_changed=0,default_changed=False))
    print('GALLERY',len(links),'links checked',flush=True)
if __name__=='__main__':
    torch.set_num_threads(4);cv2.setNumThreads(1);mode=sys.argv[1] if len(sys.argv)>1 else 'all'
    if mode in ('all','paired'):paired()
    if mode in ('all','historical'):historical()
    if mode in ('all','gallery'):gallery()
