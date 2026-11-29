"""Inspectable background-guard experiment, with fixed and calibrated pipelines."""
from __future__ import annotations
import argparse,html,sys
from pathlib import Path
from urllib.parse import unquote,urlparse
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from scripts.evaluation import evaluate_segformer_boundary_guard as ev
from scripts.evaluation.report_segformer_structures import document,Links
exp,OUT=ev.exp,ev.OUT


def boards():
    rows=[]
    for r in exp.check()['evaluation']['confirmation']:
        image=exp.rgb(r['image']);arrays={};folder=OUT/'real_confirmation'/r['id'];folder.mkdir(parents=True,exist_ok=True)
        for a in exp.ARMS:
            d=OUT/a/'real_confirmation/outputs'/r['id'];arrays[a]={'overlay':ev.overlay(image,exp.gray(d/'mask.png')),'repair':exp.rgb(d/'repair.png')}
        ev.board(folder,'contact.png',image,arrays,(0,0,512,512),True)
        ys,xs=np.where(exp.gray(r['label'])==1);cx,cy=(round((xs.min()+xs.max())/2),round((ys.min()+ys.max())/2)) if len(xs) else (256,256)
        l,t=max(0,min(256,cx-128)),max(0,min(256,cy-128));box=(l,t,l+256,t+256)
        ev.board(folder,'native_detail.png',image,arrays,box)
        rows.append({'id':r['id'],'box':list(box),'selection':'pre-existing label-centered field, normal-only fixed center; same historical field as prior runs, never prediction-selected'})
    exp.write(OUT/'real_confirmation/boards.json',rows)


def plot(arms,directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    names=list(exp.ARMS);fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    for ax,key,title in zip(axes,('core_source_macro_recall','worst_source_normal_fpr','max_crop_coverage'),('Marked cores: 3 positive sources','Worst marked-normal source','Maximum whole-crop selection')):
        ax.bar(['A high recall','B paired control','C local guards'],[arms[a]['real']['metrics'][key] for a in names],color=['#7995ab','#dcaa57','#48a29b'])
        ax.set_title(title);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2);ax.tick_params(axis='x',labelsize=9)
    axes[0].set_ylim(0,1);axes[1].axhline(.005,color='#c84949',linestyle='--',label='Historical 0.5% target');axes[1].legend(fontsize=8)
    axes[2].axhline(.1,color='#c84949',linestyle='--',label='Historical 10% guard');axes[2].legend(fontsize=8)
    fig.savefig(directory/'comparison.png',dpi=145);plt.close(fig)


def tables(arms):
    b='<table><tr><th>方案</th><th>阈值</th><th>已标核心来源平均检出</th><th>已标核心像素检出</th><th>最差来源正常误选</th><th>最大裁块选区</th></tr>'
    for a in exp.ARMS:
        m=arms[a]['real']['metrics'];b+=f'<tr><td>{ev.NAMES[a]}</td><td>{arms[a]["threshold"]}</td><td>{m["core_source_macro_recall"]:.2%}</td><td>{m["core_pixel_recall"]:.2%}</td><td>{m["worst_source_normal_fpr"]:.4%}</td><td>{m["max_crop_coverage"]:.2%}</td></tr>'
    b+='</table><table><tr><th>54来源702张合成对照</th><th>短碎精确率</th><th>短碎来源召回</th><th>Telea整图MSE↓</th><th>弱正常区MSE↓</th></tr>'
    for a in exp.ARMS:
        m=arms[a]['synthetic'];b+=f'<tr><td>{ev.NAMES[a]}</td><td>{m["metrics"]["fragments"]["rates"]["precision"]:.2%}</td><td>{m["metrics"]["fragments"]["source_macro_recall"]:.2%}</td><td>{m["repairs"]["all"]["whole_mse"]:.4f}</td><td>{m["repairs"]["all"]["normal_mse"]:.4f}</td></tr>'
    return b+'</table>'


def gallery(p,obs,prefix='',calibrated=False):
    key='calibrated_by_id' if calibrated else 'by_id';b='<h2>全部6个真实确认来源</h2><p>同样的预定原像素局部。红色为模型预测，Telea只使用预测掩膜。</p>'
    for r in p['evaluation']['confirmation']:
        b+='<h3>'+r['id']+'</h3><p>'+html.escape(obs.get(key,{}).get(r['id'],'待目视复核'))+'</p>'
        for name in ('contact.png','native_detail.png'):b+=f'<img loading="lazy" src="{prefix}real_confirmation/{r["id"]}/{name}" alt="原图、检测及Telea对照">'
    return b


def real_gallery(obs,calibrated=False,standalone=False):
    key='calibrated_real7' if calibrated else 'real7';b='<h2>全部7张历史原尺寸照片</h2><p>真实照片没有干净参考，只作定性比较，选区面积不等于误检率。</p>'
    for r in exp.read(OUT/'real7/records.json'):
        b+='<h3>'+r['id']+'</h3><p>'+html.escape(obs.get(key,{}).get(r['id'],'待目视复核'))+'</p>'
        for name in ('contact.png','native_detail.png'):
            directory=OUT/'calibrated_pipeline' if calibrated else OUT
            if (directory/'real7'/r['id']/name).exists():b+=f'<img loading="lazy" src="{"" if standalone else "real7/"}{r["id"]}/{name}" alt="原图与自动检测修复">'
    return b


def report():
    p=exp.check();obs=exp.read(OUT/'observations.json') if (OUT/'observations.json').exists() else {}
    primary=exp.read(OUT/'confirmation.json');cal=exp.read(OUT/'calibrated_pipeline/results.json')
    plot(primary['arms'],OUT);plot(cal['arms'],OUT/'calibrated_pipeline')
    b='<p><a href="../segformer_paired_dark_20261024/index.html">上一轮暗痕对照</a> · <a href="../../../docs/scratch_detector_iteration.json">保留版本记录</a></p>'
    b+='<p class="note">'+html.escape(obs.get('summary','待目视复核'))+'</p>'
    b+='<p>流程固定：原图→自动检测划痕→预测掩膜→固定Telea半径3。A为原高检出版；B按上轮暗痕配方重新训练；C只增加860个经原图复核的正常背景像素约束。B/C相同初始化、输入、原有标签、种子、增强、学习率和4轮2284次更新，固定末轮，不选中间权重。B与上轮输入和任务逐项一致；参数重训有小幅数值差异，具体差异保留记录。</p>'
    b+='<h2>同一阈值0.02</h2><p>仍为6个历史确认来源，其中只有3个有划痕核心，共723个核心像素。已标正常之外的未知区域不评分；这是稀疏助手标注，不是完整真实准确率，也不是新盲测。</p>'+tables(primary['arms'])+'<img src="comparison.png" alt="统一阈值核心检出、已标正常误选和选区面积">'
    b+='<h2>按原调参规则冻结的工作点</h2><p>另在本轮首次确认前冻结各组工作点，用同一套自动检测和Telea流程生成完整输出；未根据确认结果重选。不同阈值的结果包含工作点影响。<a href="calibrated_pipeline/index.html">查看全部照片对照</a></p><p>'+html.escape(obs.get('calibrated_summary','待目视复核'))+'</p>'+tables(cal['arms'])+'<img src="calibrated_pipeline/comparison.png" alt="冻结调参工作点比较">'
    b+='<h2>只补明确正常背景</h2><p>原1080个划痕核心像素保持不变。R04暗线两侧手选12个背景小块，只接受距已标核心至少6像素、原标签为未知的位置，共860像素。亮边、交叉裂纹和其他疑似破损保持未知；R13纹理和破损交杂，不补负标签。未用检测响应生成标签，也没有把核心线外的一圈当作正常。这些小块提供局部边界约束，并非完整划痕边界。</p>'
    for r in p['guard_train']:b+=f'<h3>{r["id"]}：新增{r["guard_pixels"]}个正常像素</h3><img src="review/{r["id"]}_labels.png" alt="原像素正常背景复核">'
    b+='<p>原有正例损失不变，另加0.10×这组背景像素的平均负例损失，避免把正例分母稀释；这项约束在R04的146次训练任务中生效。其余正常结构约束仍0.05。</p>'
    fit=exp.read(OUT/'training_diagnostic.json')['arms'];b+='<details><summary>训练拟合检查：不能代替泛化</summary><table><tr><th>方案</th><th>原核心检出</th><th>新增暗核心检出</th><th>旧201个难负仍误选</th><th>新860个背景误选</th></tr>'
    for a in exp.ARMS:
        m=fit[a]['fixed'];b+=f'<tr><td>{ev.NAMES[a]}</td><td>{m["original_core_selected"]}/{m["original_core"]}</td><td>{m["added_dark_selected"]}/{m["added_dark_core"]}</td><td>{m["hard_normals_selected"]}/{m["hard_normals"]}</td><td>{m["new_guard_selected"]}/{m["new_guard"]}</td></tr>'
    b+='</table></details>'+gallery(p,obs)
    b+='<h2>原尺寸真实照片与保留决定</h2><p><a href="real7/index.html">查看7张原尺寸真实照片</a>。'+html.escape(obs.get('decision','待决定'))+'</p>'
    b+='<p>训练来源与调参/确认来源隔离，但所有确认素材已在历史实验中看过；单种子、固定预算不代表收敛。合成参考非注入部分可能本有划痕，误差只称弱正常区误差。本轮不改产品默认配置。</p><p>'
    for file,title in (('protocol.json','冻结协议'),('dataset.json','背景标注'),('frozen_selections.json','冻结工作点'),('confirmation.json','完整结果'),('data_verification.json','数据核验'),('output_verification.json','输出核验'),('verification.json','最终核验')):b+=f'<a href="{file}">{title}</a> · '
    b+='</p><details><summary>对照复现差异与检查修正</summary><p>实际输入、标签及任务逐项一致，但参数重训没有逐位复现历史模型；确认核心平均检出72.94%变为73.19%。首次过严的参数完全相同检查在保存权重前停止，记录已归档；本轮首次确认前修正检查并重新训练两组，不据确认结果选权重。当前比较使用本轮B与C，保留这一数值差异的背景。</p><p><a href="control_rerun_comparison.json">历史与重训响应差异</a> · <a href="preconfirmation_parity_attempt/technical_repair.json">首次检查记录</a> · <a href="training_diagnostic.json">训练拟合</a> · <a href="real7/calibrated_coverage.json">原尺寸照片工作点选区面积</a></p></details>'
    b+='<p>下一步：'+html.escape(obs.get('next_step','待决定'))+'</p>'
    (OUT/'index.html').write_text(document('暗线背景约束：检测与固定Telea对照',b),encoding='utf-8')
    b='<p><a href="../index.html">返回实验</a>。三组统一0.02阈值。</p>'+real_gallery(obs,standalone=True)
    (OUT/'real7/index.html').write_text(document('背景约束：7张原图检测和修复',b),encoding='utf-8')
    b='<p><a href="../index.html">返回固定0.02对照</a>。各组阈值只在原调参来源选择，并在本轮首次确认前冻结。</p><p class="note">'+html.escape(obs.get('calibrated_summary','待目视复核'))+'</p>'+tables(cal['arms'])+'<img src="comparison.png" alt="冻结调参点比较">'+gallery(p,obs,calibrated=True)+real_gallery(obs,calibrated=True)
    b+='<p><a href="protocol.json">冻结补充协议</a> · <a href="results.json">结果</a> · <a href="verification.json">输出核验</a></p>'
    (OUT/'calibrated_pipeline/index.html').write_text(document('背景约束：冻结调参工作点的完整修复',b),encoding='utf-8')
    print('Boundary guard report generated',flush=True)


def finalize():
    exp.check()
    for path in ('data_verification.json','output_verification.json','calibrated_pipeline/verification.json'):assert exp.read(OUT/path)['status']=='passed'
    obs=exp.read(OUT/'observations.json')
    assert all(len(obs[k])==n for k,n in (('by_id',6),('calibrated_by_id',6),('real7',7),('calibrated_real7',7)))
    assert obs['both_plots_reviewed'] and obs['all_predefined_native_details_reviewed']
    if not (OUT/'verification.json').exists():exp.write(OUT/'verification.json',{'status':'checking'})
    resources=0;pages={}
    for path in (OUT/'index.html',OUT/'real7/index.html',OUT/'calibrated_pipeline/index.html'):
        parser=Links();parser.feed(path.read_text(encoding='utf-8'))
        for url in parser.urls:
            if url.startswith(('https://','http://','data:','#')):continue
            target=(path.parent/unquote(urlparse(url).path)).resolve();assert target.is_file(),(path,url);resources+=1
        pages[str(path.relative_to(OUT))]=exp.sha(path)
    rerun=exp.read(OUT/'control_rerun_comparison.json')
    primary=exp.read(OUT/'confirmation.json')
    assert rerun['rerun_primary']==primary['arms']['continued']['real']['metrics']
    assert rerun['historical_primary']==exp.read(exp.reference.OUT/'confirmation.json')['arms']['structure']['real']['metrics']
    for row in rerun['checks']:
        with np.load(OUT/'continued/real_confirmation/scores'/f'{row["id"]}.npz') as z:a=z['score']
        with np.load(exp.reference.OUT/'structure/real_confirmation/scores'/f'{row["id"]}.npz') as z:c=z['score']
        assert float(np.abs(a-c).max())==row['max_abs_score_difference'] and float(np.abs(a-c).mean())==row['mean_abs_score_difference']
        assert int(((a>=.02)!=(c>=.02)).sum())==row['fixed002_mask_flips']
    for row in exp.read(OUT/'real7/calibrated_coverage.json'):
        for a,value in row['calibrated_coverage'].items():assert float((exp.gray(OUT/'calibrated_pipeline/real7'/row['id']/f'{a}_mask.png')>0).mean())==value
    files=('protocol.json','data_verification.json','output_verification.json','observations.json','training_diagnostic.json','control_rerun_comparison.json','real7/calibrated_coverage.json','calibrated_pipeline/protocol.json','calibrated_pipeline/verification.json')
    exp.write(OUT/'verification.json',{'status':'passed','files':{f:exp.sha(OUT/f) for f in files},'reports':pages,'local_resources':resources,'browser_render_tested':False,'product_default_changed':False})
    exp.write(OUT/'status.json',{'status':'completed','verification':'passed','decision':obs['decision'],'product_default_changed':False})
    print('Completed and verified',resources,'local resources',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('boards','report','finalize'));a=ap.parse_args();{'boards':boards,'report':report,'finalize':finalize}[a.stage]()
