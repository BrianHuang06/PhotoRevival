"""Compare BF16-trained A with the fixed FP32 balance using FP32 inference."""
from pathlib import Path
import sys,html,os,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training.fullflow_A_20261107 import read,write,sha,rgb,panel,metric,average,np,torch,cv2,Image,HEAD,CONFIG,CurrentRestorationPipeline,load_head
OUT=ROOT/'artifacts/evaluations/bf16_A_full_20261109'
DATA=ROOT/'artifacts/evaluations/fullflow_A_20261107'
OLD=ROOT/'artifacts/evaluations/tradeoff_A_20261107'
HIST=ROOT/'artifacts/evaluations/face_loss_20261104'
KEYS=['normal_mae','damage_mse','all_damage_mse']

def freeze():
    assert sha(OUT/'schedule.json')==sha(OLD/'schedule.json')
    p=read(OUT/'protocol.json');old=read(OLD/'protocol.json')
    assert p['precision']=='bf16' and p['steps']==old['steps']==1200 and p['lr']==old['lr']
    assert p['initial_sha256']==old['A_sha256']==sha(HEAD)
    assert p['manifest_sha256']==sha(DATA/'manifest.json')
    assert p['weights']==dict(normal=1.,damage=1.,edge=.1)
    files=[OLD/'balance/head.pt',OLD/'paired_records.json',OLD/'historical_records.json',DATA/'held_sources.json',HIST/'historical_records.json',CONFIG,Path(read(CONFIG)['checkpoint'])]
    for r in read(DATA/'held_sources.json'):
        files.extend(Path(r[k]) for k in ['input','target','mask'])
    write(OUT/'evaluation_protocol.json',dict(date='2026-11-09',evaluation='Same frozen detector masks and full production pipeline. All arms infer FP32; only training precision differs.',baseline_files={str(f):sha(f) for f in files},train_protocol_sha256=sha(OUT/'protocol.json'),evaluator_sha256=sha(__file__),notes='6 reused held sources, 24 conditions, 60 real regressions. Not a blind test or new hyperparameter search. No automatic deployment.',default_changed=False))
    print('Matched schedule and training settings verified',flush=True)

def evaluate():
    p=read(OUT/'evaluation_protocol.json')
    assert p['evaluator_sha256']==sha(__file__) and p['train_protocol_sha256']==sha(OUT/'protocol.json')
    for f,h in p['baseline_files'].items():assert sha(f)==h,f
    t=read(OUT/'training.json');assert t['steps']==1200 and t['precision']=='bf16' and sha(OUT/'head.pt')==t['checkpoint_sha256']
    pipe=CurrentRestorationPipeline('cuda').load();pipe.head=load_head(OUT/'head.pt','cuda').requires_grad_(False)
    fp32=load_head(OLD/'balance/head.pt','cuda').requires_grad_(False);candidate=pipe.head;baseline=load_head(HEAD,'cuda').requires_grad_(False)
    records=[]
    for r in read(DATA/'held_sources.json'):
        x,y=rgb(r['input']),rgb(r['target']);m=rgb(r['mask'])[:,:,0]>0;d=np.max(abs(x.astype(int)-y.astype(int)),axis=2)>2;preds=[]
        for a,head in [('A',baseline),('fp32',fp32),('bf16',candidate)]:
            pipe.head=head;z,_=pipe.repair(x,m.astype(np.uint8)*255);assert np.array_equal(z[~m],x[~m]);preds.append(z)
            records.append(dict(id=r['id'],source=r['source'],kind=r['kind'],arm=a,normal_mae=metric(z,y,m*~d),damage_mse=metric(z,y,m*d,2),all_damage_mse=metric(z,y,d,2)))
        dest=OUT/'held';dest.mkdir(exist_ok=True);panel([y,x,*preds],['参照','合成破损','现有A','FP32折中','BF16折中'],dest/(r['id']+'.jpg'),width=350)
    write(OUT/'paired_records.json',records)
    previous={(r['id'],'A' if r['arm']=='A' else 'fp32'):r for r in read(OLD/'paired_records.json') if r['arm'] in ['A','balance']}
    for r in records:
        if r['arm']!='bf16':
            for k in KEYS:assert r[k]==previous[(r['id'],r['arm'])][k]
    groups={}
    for name,group in [('all',records)]+[(k,[r for r in records if r['kind']==k]) for k in ['normal','bright','dark','white_loss']]:
        groups[name]={a:{k:average([r for r in group if r['arm']==a],k) for k in KEYS} for a in ['A','fp32','bf16']}
    write(OUT/'summary.json',groups)
    changes={b:{k:groups['all']['bf16'][k]['mean']/groups['all'][b][k]['mean']-1 for k in KEYS} for b in ['A','fp32']}
    write(OUT/'changes.json',changes);print('CHANGES',changes,flush=True)
    historical=[];oldrows={r['id']:r for r in read(OLD/'historical_records.json')};boxes=read(ROOT/'artifacts/evaluations/existing_case_review_20261104/detail_boxes.json');pipe.head=candidate
    for i,r in enumerate(read(HIST/'historical_records.json')):
        assert sha(r['source'])==r['source_sha256'];x=rgb(r['source']);mp=HIST/'historical'/r['id']/'mask.png';assert sha(mp)==r['mask_sha256'];mask=rgb(mp)[:,:,0];a=r['outputs']['A'];b=oldrows[r['id']]['outputs']['balance'];assert sha(a['path'])==a['sha256'] and sha(b['path'])==b['sha256']
        z,_=pipe.repair(x,mask);assert np.array_equal(z[mask==0],x[mask==0]);dest=OUT/'historical'/r['id'];dest.mkdir(parents=True,exist_ok=True);Image.fromarray(z).save(dest/'bf16.png');imgs=[x,rgb(a['path']),rgb(b['path']),z]
        panel(imgs,['原图','现有A','FP32折中','BF16折中'],dest/'comparison.jpg',width=450)
        if r['id'] in boxes:
            h,w=x.shape[:2];u,v,s,t=np.rint(np.array(boxes[r['id']])*[w,h,w,h]).astype(int);panel([img[v:t,u:s] for img in imgs],['原图','现有A','FP32折中','BF16折中'],dest/'detail.jpg',width=400)
        historical.append(dict(id=r['id'],source=r['source'],source_sha256=r['source_sha256'],mask=str(mp),mask_sha256=sha(mp),A=a,fp32=b,bf16=dict(path=str(dest/'bf16.png'),sha256=sha(dest/'bf16.png')),outside_mask_changed=0));print('REAL',i+1,60,r['id'],flush=True)
    write(OUT/'historical_records.json',historical)

def report():
    g=read(OUT/'summary.json');changes=read(OUT/'changes.json');v=read(OUT/'visual_review.json');t=read(OUT/'training.json');p=read(OUT/'protocol.json')
    table='| 指标（越低越好） | 现有A | FP32折中 | BF16折中 | BF16相对FP32 |\n|---|---:|---:|---:|---:|\n'
    for k,label in zip(KEYS,['正常区域MAE','命中破损MSE','全部破损MSE，含漏检']):table+='| '+label+' | '+' | '.join(f'{g["all"][a][k]["mean"]:.4f}' for a in ['A','fp32','bf16'])+f' | {changes["fp32"][k]*100:+.2f}% |\n'
    types='| 类别 | BF16破损误差相对FP32 |\n|---|---:|\n'
    for k in ['bright','dark','white_loss']:types+=f'| {k} | {(g[k]["bf16"]["damage_mse"]["mean"]/g[k]["fp32"]["damage_mse"]["mean"]-1)*100:+.2f}% |\n'
    notes='\n'.join('- '+r['id']+'：'+r['finding'] for r in v['cases'])
    text=f'''# BF16完整训练（2026-11-09）

{v['conclusion']}

完成1200次参数更新、每次2份样本，共2400份采样。采用1:1正常保护/破损重建和0.1梯度项，学习率2e-5，种子20261107。从原A初始化，训练来源29张、219个有效图块；未扩充数据或延长预算。与FP32折中档的采样序列哈希一致。BF16用于卷积，主参数、优化器状态、损失和最终残差运算保留FP32；不使用GradScaler。

“完整训练”指完成此前固定的1200步预算，不等于遍历所有项目照片或证明已收敛。没有继续微调旧折中权重，也没有根据留出结果选择端点。

## 配对结果

6个反复使用的留出来源，各4个条件，共24张整图。三组统一以FP32推理，检测器与自动掩码固定，无温和增强。先在来源内平均再对来源平均；这些合成误差不能视为真实修复成功率。

{table}

{types}

纯正常条件相对FP32变化：{(g['normal']['bf16']['normal_mae']['mean']/g['normal']['fp32']['normal_mae']['mean']-1)*100:+.2f}%。本轮重算的现有A及FP32折中配对指标与旧记录完全一致。

## 真实照片与结论边界

60张历史照片全部生成完整画面对照并保留BF16训练端点的原尺寸输出。只改变训练精度，推理仍使用FP32。掩码外像素保持原图不变；这不代表掩码内正常结构无误伤。重点审阅{len(v['cases'])}例：

{notes}

{v['decision']}

本轮仅单种子、小规模既有来源，真实难例反复使用，不是独立盲测。没有证明BF16提高模型修复能力；本轮检查的是完整预算下的可用性与结果漂移。

训练循环记录耗时约{t['history'][-1]['seconds']:.1f}秒；此前FP32折中约226.7秒。不同日期的运行条件未控制，时间差只作记录，不能替代严格性能基准。模型保存后按现有FP32加载方式重载误差为0。生产权重与默认推理流程未变。

训练入口：scripts/training/train_A.py；本次输入、配方、精度、采样和哈希见protocol.json、schedule.json。评估协议在evaluation_protocol.json，结果在summary.json、historical_records.json，核验在verification.json。
'''
    (OUT/'report.md').write_text(text+'\n[60张全图对照](index.html)\n',encoding='utf8');(ROOT/'docs/bf16_A_full_20261109.md').write_text(text+'\n[60张全图对照](../artifacts/evaluations/bf16_A_full_20261109/index.html)\n',encoding='utf8')
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BF16完整训练对照</title><style>body{font:18px system-ui;background:#f4f3ed;color:#243c35;margin:24px}header,article{background:white;padding:20px;margin:24px 0;border-radius:10px}img{width:100%;height:auto}p{line-height:1.8}a{color:#00696b;margin-right:15px}td,th{padding:12px;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style><header><h1>BF16完整训练 · 1200次更新</h1><p>'+html.escape(v['conclusion'])+'</p><p>列顺序：原图／现有A／FP32折中／BF16折中。三种输出均采用FP32推理。固定检测器、同一自动掩码、相同采样顺序；不启用温和增强。</p><table><tr><th>误差</th><th>现有A</th><th>FP32折中</th><th>BF16折中</th></tr>'
    for k in KEYS:page+='<tr><td>'+k+'</td>'+''.join(f'<td>{g["all"][a][k]["mean"]:.4f}</td>' for a in ['A','fp32','bf16'])+'</tr>'
    page+='</table><p>6个历史留出来源的合成误差，不是真实修复成功率；60张为历史回归。产品默认未替换。</p><a href="report.md">完整报告</a><a href="summary.json">指标明细</a></header>'
    order=['D070','D071','D021','D038','N134','N081','P039'];rows=read(OUT/'historical_records.json');rows.sort(key=lambda r:(order.index(r['id']) if r['id'] in order else 99,r['id']));notes={r['id']:r['finding'] for r in v['cases']}
    for r in rows:
        k=r['id'];page+=f'<article><h2>{k}</h2><p>'+html.escape(notes.get(k,'已生成完整输出，未作逐例独立评分。'))+f'</p><a href="historical/{k}/comparison.jpg"><img loading="lazy" src="historical/{k}/comparison.jpg"></a><p>'
        for label,path in [('原图',r['source']),('现有A',r['A']['path']),('FP32折中',r['fp32']['path']),('BF16折中',r['bf16']['path'])]:page+='<a href="'+html.escape(Path(os.path.relpath(path,OUT)).as_posix(),quote=True)+'">'+label+'原尺寸</a>'
        page+='</p></article>'
    for r in read(DATA/'held_sources.json'):page+=f'<article><h3>合成留出 {r["id"]}</h3><img loading="lazy" src="held/{r["id"]}.jpg"></article>'
    (OUT/'index.html').write_text(page+'</html>',encoding='utf8');write(OUT/'decision.json',dict(status='completed',conclusion=v['conclusion'],decision=v['decision'],default_changed=False))

def verify():
    p=read(OUT/'protocol.json');t=read(OUT/'training.json');e=read(OUT/'evaluation_protocol.json')
    assert sha(OUT/'head.pt')==t['checkpoint_sha256'];assert sha(OUT/'protocol.json')==e['train_protocol_sha256'];assert sha(OUT/'schedule.json')==sha(OLD/'schedule.json')
    assert sha(HEAD)==p['initial_sha256'];assert sha(ROOT/'scripts/training/train_A.py')==p['implementation_sha256'];assert sha(ROOT/'src/photo_revival/training/precision.py')==p['precision_helper_sha256']
    for f,h in e['baseline_files'].items():assert sha(f)==h
    assert sha(__file__)==e['evaluator_sha256']
    for r in read(DATA/'manifest.json'):assert sha(r['path'])==r['sha256']
    cp=torch.load(OUT/'head.pt',map_location='cpu',weights_only=True);base=torch.load(HEAD,map_location='cpu',weights_only=True)['model_state'];assert cp['model_config']==torch.load(HEAD,map_location='cpu',weights_only=True)['model_config'];assert cp['precision']=='bf16';updated=sum(not torch.equal(v,base[k]) for k,v in cp['model_state'].items());assert updated==22
    rows=read(OUT/'historical_records.json');assert len(rows)==60
    for r in rows:
        assert sha(r['source'])==r['source_sha256'] and sha(r['mask'])==r['mask_sha256'];x=rgb(r['source']);m=rgb(r['mask'])[:,:,0]>0
        for a in ['A','fp32','bf16']:
            assert sha(r[a]['path'])==r[a]['sha256'];z=rgb(r[a]['path']);assert z.shape==x.shape and np.array_equal(z[~m],x[~m])
    links=re.findall(r'(?:src|href)="([^"]+)"',(OUT/'index.html').read_text(encoding='utf8'))
    for link in links:assert (OUT/link).is_file(),link
    assert len(read(OUT/'paired_records.json'))==72
    result=dict(status='passed',steps=t['steps'],precision=t['precision'],identical_schedule=True,updated_tensors=updated,reload_error=t['reload_fp32_max_error'],historical_full_photos=60,outside_mask_unchanged=True,paired_records=72,links=len(links),default_unchanged=True)
    write(OUT/'verification.json',result);write(OUT/'completion.json',dict(status='completed',training='training.json',evaluation='summary.json',report='report.md',gallery='index.html',verification='verification.json',default_changed=False));print(result,flush=True)

if __name__=='__main__':
    torch.set_num_threads(4);cv2.setNumThreads(1)
    {'freeze':freeze,'evaluate':evaluate,'report':report,'verify':verify}[sys.argv[1]]()
