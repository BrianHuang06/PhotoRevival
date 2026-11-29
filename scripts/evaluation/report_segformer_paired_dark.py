"""Source-backed paired-dark experiment report; quantitative and visual evidence."""
from __future__ import annotations
import argparse,html,sys
from pathlib import Path
from urllib.parse import unquote,urlparse
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from scripts.evaluation import evaluate_segformer_paired_dark as ev
from scripts.evaluation.report_segformer_structures import document,Links
exp,OUT=ev.exp,ev.OUT


def boards(p):
    rows=[]
    for row in p['evaluation']['confirmation']:
        image=exp.rgb(row['image']);arrays={};folder=OUT/'real_confirmation'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        for arm in exp.ARMS:
            d=OUT/arm/'real_confirmation/outputs'/row['id'];arrays[arm]={'overlay':ev.overlay(image,exp.gray(d/'mask.png')),'repair':exp.rgb(d/'repair.png')}
        ev.board(folder,'contact.png',image,arrays,(0,0,512,512),True)
        ys,xs=np.where(exp.gray(row['label'])==1);cx,cy=(round((xs.min()+xs.max())/2),round((ys.min()+ys.max())/2)) if len(xs) else (256,256)
        l,t=max(0,min(256,cx-128)),max(0,min(256,cy-128));box=(l,t,l+256,t+256);ev.board(folder,'native_detail.png',image,arrays,box)
        rows.append({'id':row['id'],'box':list(box),'selection':'same fixed pre-existing label-centered detail; normal sources fixed center; not selected by detector'})
    exp.write(OUT/'real_confirmation/boards.json',rows)


def plot(result,directory=OUT):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    names=list(exp.ARMS);fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True);colors=['#7995ab','#dcaa57','#48a29b']
    axes[0].bar(names,[result[a]['real']['metrics']['core_source_macro_recall'] for a in names],color=colors)
    axes[1].bar(names,[result[a]['real']['metrics']['worst_source_normal_fpr'] for a in names],color=colors)
    axes[0].set(title='Marked scratch cores: only 3 positive sources',ylabel='Source-macro recall',ylim=(0,1))
    axes[1].set(title='Worst marked-normal source',ylabel='Normal false selection rate');axes[1].axhline(.005,color='#c84949',linestyle='--',label='Historical 0.5% target');axes[1].legend(fontsize=9)
    axes[2].bar(names,[result[a]['real']['metrics']['max_crop_coverage'] for a in names],color=colors)
    axes[2].set(title='Maximum selected crop area',ylabel='Whole-crop selection fraction');axes[2].axhline(.1,color='#c84949',linestyle='--',label='Historical 10% guard');axes[2].legend(fontsize=9)
    for ax in axes:ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2)
    fig.savefig(directory/'comparison.png',dpi=145);plt.close(fig)


def real_table_row(name,m):
    return f'<tr><td>{name}</td><td>{m["core_source_macro_recall"]:.2%}</td><td>{m["core_pixel_recall"]:.2%}</td><td>{m["marked_normal_fpr"]:.4%}</td><td>{m["worst_source_normal_fpr"]:.4%}</td><td>{m["max_crop_coverage"]:.2%}</td></tr>'


def calibrated_report(s,obs,p):
    directory=OUT/'calibrated_pipeline';plot(s['arms'],directory)
    b='<p><a href="../index.html">返回统一0.02阈值实验</a>。本完整链路补充在首次确认评分前冻结；A/B/C工作点分别0.02/0.01/0.60，只按调参来源选择，模型分数不当作校准概率。</p><p class="note">'+html.escape(obs.get('calibrated_summary','待目视复核。'))+'</p><table><tr><th>方案</th><th>已标核心来源平均检出</th><th>已标核心像素检出</th><th>正常误选合并值</th><th>最差来源正常误选</th><th>最大裁块选区</th></tr>'
    for a in exp.ARMS:b+=real_table_row(ev.NAMES[a]+f' T={s["arms"][a]["threshold"]}',s['arms'][a]['real']['metrics'])
    b+='</table><img src="comparison.png" alt="冻结的调参工作点比较"><h2>同一工作点的合成与固定Telea</h2><table><tr><th>方案</th><th>短碎精确率</th><th>短碎来源召回</th><th>整图MSE↓</th><th>弱正常MSE↓</th></tr>'
    for a in exp.ARMS:
        m=s['arms'][a]['synthetic'];b+=f'<tr><td>{ev.NAMES[a]}</td><td>{m["metrics"]["fragments"]["rates"]["precision"]:.2%}</td><td>{m["metrics"]["fragments"]["source_macro_recall"]:.2%}</td><td>{m["repairs"]["all"]["whole_mse"]:.4f}</td><td>{m["repairs"]["all"]["normal_mse"]:.4f}</td></tr>'
    b+='</table><h2>全部6个确认来源</h2><p>局部位置与统一阈值实验相同，按既有标记位置预定；红色均为模型预测。</p>'
    for row in p['evaluation']['confirmation']:
        b+=f'<h3>{row["id"]}</h3><p>{html.escape(obs.get("calibrated_by_id",{}).get(row["id"],"待目视复核"))}</p><img loading="lazy" src="real_confirmation/{row["id"]}/contact.png" alt="全裁块对照"><img loading="lazy" src="real_confirmation/{row["id"]}/native_detail.png" alt="原像素局部">'
    b+='<h2>全部7张历史真实原图</h2><p>仍为原始导出尺寸的自动检测结果，选区不等于准确率。真实照片没有干净参考，只作定性检查。</p>'
    for row in exp.read(OUT/'real7/records.json'):
        b+='<h3>'+row['id']+'</h3><p>'+html.escape(obs.get('calibrated_real7',{}).get(row['id'],'待目视复核'))+'</p>'
        for name in ('contact.png','native_detail.png'):
            if (directory/'real7'/row['id']/name).exists():b+=f'<img loading="lazy" src="real7/{row["id"]}/{name}" alt="自动检测与Telea">'
    b+='<p>仍是历史3个正来源的稀疏助手标记，不是独立盲测或完整真实精确率。<a href="protocol.json">确认前冻结的补充协议</a> · <a href="results.json">全部结果</a> · <a href="verification.json">输出核验</a></p>'
    (directory/'index.html').write_text(document('冻结调参工作点：暗痕正负对照完整修复',b),encoding='utf-8')


def report():
    p=exp.check();r=exp.read(OUT/'confirmation.json');frozen=exp.read(OUT/'frozen_selections.json');boards(p);plot(r['arms'])
    obs=exp.read(OUT/'observations.json') if (OUT/'observations.json').exists() else {'summary':'待逐图目视复核。','by_id':{},'real7':{}}
    b='<p><a href="../segformer_real_supervision_20261024/matched_original_loss/index.html">保留的高检出版</a> · <a href="../segformer_structure_negatives_20261024/index.html">上一轮正常结构补强</a> · <a href="../../../docs/scratch_detector_iteration.json">保留版本登记</a></p>'
    b+='<p class="note"><strong>保留高检出版起点，补充暗痕正负对照。</strong>'+html.escape(obs['summary'])+'</p>'
    b+='<p>主结果固定三组阈值0.02，流程始终是原图→自动检测掩膜→固定Telea半径3。A冻结保留高检出版；B沿用上一轮正常结构数据，但难负样本约束由0.25减到0.05；C在B基础上增加805个已复核暗痕核心像素。两组均从A开始、4轮2284次更新、相同学习率/种子/正常任务和增强，固定第4轮终点，不选择中间权重。</p>'
    b+='<h2>相同阈值的真实确认</h2><p>仍为历史6个确认来源，其中仅3个有正核心，共723个正像素。未知区域不评分；助手稀疏标签不能当独立人工真值，本轮不是新盲测，也不能报告完整照片准确率。</p><table><tr><th>方案</th><th>已标核心来源平均检出</th><th>已标核心像素检出</th><th>正常误选合并值</th><th>最差来源正常误选</th><th>最大裁块选区</th></tr>'
    for a in exp.ARMS:b+=real_table_row(ev.NAMES[a],r['arms'][a]['real']['metrics'])
    b+='</table><img src="comparison.png" alt="核心检出与最差正常误选"><details><summary>历史强负约束0.25的同预算参考</summary><p>这是上一轮已看过的结果。B与该组初始化、输入、标签、难负样本掩膜、任务顺序和训练种子保持一致，只降低负约束系数；不把历史复用称为新的独立复现。</p><table><tr><th>方案</th><th>已标核心来源平均检出</th><th>已标核心像素检出</th><th>正常误选合并值</th><th>最差来源正常误选</th><th>最大裁块选区</th></tr>'
    b+=real_table_row('历史强负约束0.25',exp.read(exp.reference.OUT/'confirmation.json')['arms']['structure']['real']['metrics'])+'</table></details>'
    supplement=exp.read(OUT/'calibrated_pipeline/results.json');calibrated_report(supplement,obs,p)
    b+='<h2>确认前冻结的调参工作点：完整链路补充</h2><p>加入暗痕正例后分数分布变化，统一0.02阈值只作同工作点比较。另在首次确认前冻结完整补充协议，分别按相同调参规则选定A/B/C阈值0.02/0.01/0.60；这些工作点全部生成检测、Telea和原图对照。未据确认结果重选阈值。<a href="calibrated_pipeline/index.html">打开完整工作点补充</a></p><p>'+html.escape(obs.get('calibrated_summary','待目视复核。'))+'</p><table><tr><th>方案</th><th>已标核心来源平均检出</th><th>已标核心像素检出</th><th>正常误选合并值</th><th>最差来源正常误选</th><th>最大裁块选区</th></tr>'
    for a in exp.ARMS:b+=real_table_row(ev.NAMES[a]+f' T={supplement["arms"][a]["threshold"]}',supplement['arms'][a]['real']['metrics'])
    b+='</table><img src="calibrated_pipeline/comparison.png" alt="冻结调参工作点比较">'
    b+='<h2>805个新增暗痕核心的复核</h2><p>先查看训练候选原图，排除口袋边、衣褶等有争议片段，只接受R04和R13空白背景上的四段暗线。手选近似路径后用原图局部暗对比校正到细线中心，再逐处查看3倍最近邻叠图；没有使用检测器预测生成正标签。原275个核心保留，C总共1080个正核心像素；这些只是选定暗线核心，尚未补完所有划痕边界，其他像素仍未知。</p>'
    for row in p['paired_train']:
        b+=f'<h3>{row["id"]}：新增{row["new_positive_pixels"]}个暗核心</h3><p>{html.escape(row["definition"]["note"])}</p><img src="review/{row["id"]}_labels.png" alt="原图与新增暗核心"><details open><summary>3倍最近邻原像素局部</summary><img src="review/{row["id"]}_detail.png" alt="暗痕核心对齐复核"></details>'
    b+='<p>R04原146个核心不删除，新增383个背景暗核心；R13加入422个核心和1322个既有明确正常像素。C仅在固定91个原合成正例位置使用R13，保留其他真实正例R04/R09/R16的146/135/150次暴露。两组正常池R19/R11/R21均44/46/40次，用于难负挖掘的池中有80468个已复核正常像素，固定其中201个难负样本。C相对B同时改变正例素材、标签和暴露分布，结论限定为这项具体数据补充。</p>'
    fit=exp.read(OUT/'training_diagnostic.json')['arms'];b+='<details><summary>训练素材拟合诊断</summary><table><tr><th>方案</th><th>初始201个误选中仍选中</th><th>原275个核心检出</th><th>新增805个暗核心检出</th></tr>'
    for a in exp.ARMS:
        f=fit[a];b+=f'<tr><td>{ev.NAMES[a]}</td><td>{f["total_remaining_initial_hard"]}</td><td>{f["core_pixel_recall"]:.2%}</td><td>{f["added_dark_pixel_recall"]:.2%}</td></tr>'
    b+='</table><p>仅是训练拟合，不是来源泛化，也不用于选权重或阈值。<a href="training_diagnostic.json">原始训练诊断</a></p></details>'
    b+='<h2>合成能力保留检查</h2><p>54来源702张历史输入，主阈值统一0.02。参考照片非注入区域可能含原有损伤，只称弱正常区。</p><table><tr><th>方案</th><th>短碎精确率</th><th>短碎来源召回</th><th>长线来源召回</th><th>Telea整图MSE↓</th><th>弱正常区MSE↓</th></tr>'
    for a in exp.ARMS:
        s=r['arms'][a]['synthetic'];b+=f'<tr><td>{ev.NAMES[a]}</td><td>{s["metrics"]["fragments"]["rates"]["precision"]:.2%}</td><td>{s["metrics"]["fragments"]["source_macro_recall"]:.2%}</td><td>{s["metrics"]["legacy"]["source_macro_recall"]:.2%}</td><td>{s["repairs"]["all"]["whole_mse"]:.4f}</td><td>{s["repairs"]["all"]["normal_mse"]:.4f}</td></tr>'
    b+='</table><details><summary>固定0.5及调参阈值的补充结果</summary><p>只在原6个调参来源选阈值并在确认前冻结；0.02图片单列保留，完整调参工作点图片从上方补充入口查看。</p><table><tr><th>方案</th><th>固定0.5核心检出</th><th>固定0.5最差正常误选</th><th>调参阈值</th><th>调参合格</th><th>补充点核心检出</th><th>补充点最差正常误选</th></tr>'
    for a in exp.ARMS:
        x,y=r['arms'][a]['real']['fixed05'],r['arms'][a]['real']['calibrated_supplement'];f=frozen[a]
        b+=f'<tr><td>{ev.NAMES[a]}</td><td>{x["core_source_macro_recall"]:.2%}</td><td>{x["worst_source_normal_fpr"]:.4%}</td><td>{f["calibrated_supplement_threshold"]}</td><td>{f["calibration_eligible"]}</td><td>{y["core_source_macro_recall"]:.2%}</td><td>{y["worst_source_normal_fpr"]:.4%}</td></tr>'
    b+='</table></details><h2>全部6个确认来源</h2>'
    for row in p['evaluation']['confirmation']:
        b+=f'<h3>{row["id"]}</h3><p>{html.escape(obs.get("by_id",{}).get(row["id"],"待目视复核"))}</p><img loading="lazy" src="real_confirmation/{row["id"]}/contact.png" alt="自动检测与固定Telea"><details open><summary>预定256原像素局部</summary><img loading="lazy" src="real_confirmation/{row["id"]}/native_detail.png" alt="原像素局部"></details><details><summary>逐来源已标区统计</summary><table><tr><th>方案</th><th>核心检出</th><th>正常误选</th><th>裁块选区</th></tr>'
        for a in exp.ARMS:
            m=next(x for x in r['arms'][a]['real']['records'] if x['id']==row['id'])['thresholds']['0.02'];b+=f'<tr><td>{ev.NAMES[a]}</td><td>{m["tp"]}/{m["positive_pixels"]}</td><td>{m["fp_on_marked_normal"]}/{m["normal_pixels"]}</td><td>{m["whole_crop_coverage"]:.2%}</td></tr>'
        b+='</table></details>'
    b+='<h2>历史真实照片与保留状态</h2><p><a href="real7/index.html">打开7张原尺寸真实照片及自动检测/Telea对照</a>。没有干净真实参考，只作定性比较。</p><p>观察到局部收益并保留C候选：'+str(r['comparison']['retain_candidate'])+'；按确认前声明的召回损失/误选和合成能力规则，推荐作下一轮主起点：'+str(r['comparison']['recommended_for_next_main_start'])+'。保留旧版和新分支，收益与退步一起记录。</p>'
    b+='<p>只有7个真实训练来源和一个训练种子、固定4轮预算；确认仍只有3个正来源且历史上已观察。标记核心和明确正常区之外的损伤/结构不进入评分，不能由局部数值判定完整修复质量。新增路径来自助手判断和原图对比辅助，仍不是独立人工真值。</p><p><a href="protocol.json">冻结协议</a> · <a href="dataset.json">暗痕标签记录</a> · <a href="frozen_selections.json">冻结选择</a> · <a href="confirmation.json">完整指标</a> · <a href="data_verification.json">数据核验</a> · <a href="output_verification.json">输出核验</a> · <a href="verification.json">最终检查</a></p>'
    (OUT/'index.html').write_text(document('暗划痕正负对照：局部检出回升与选区扩张',b),encoding='utf-8')
    b='<p><a href="../index.html">返回实验</a>。三组同用0.02阈值，只用自动预测掩膜做固定Telea。面积不是准确率。</p>'
    for row in exp.read(OUT/'real7/records.json'):
        b+='<h2>'+row['id']+'</h2><p>'+html.escape(obs.get('real7',{}).get(row['id'],'待目视复核'))+'</p><p>'+'；'.join(f'{ev.NAMES[a]}选区{m["coverage"]:.4%}' for a,m in row['methods'].items())+'</p>'
        for name,title in (('contact.png','全图对照'),('native_center.png','中心原像素局部'),('native_detail.png','重度人像原像素局部')):
            if (OUT/'real7'/row['id']/name).exists():b+=f'<details open><summary>{title}</summary><img loading="lazy" src="{row["id"]}/{name}" alt="{title}"></details>'
    (OUT/'real7/index.html').write_text(document('暗痕正负对照：7张原图检测与修复',b),encoding='utf-8');print('Paired-dark report ready',flush=True)


def finalize():
    exp.check();assert exp.read(OUT/'data_verification.json')['status']==exp.read(OUT/'output_verification.json')['status']=='passed'
    obs=exp.read(OUT/'observations.json');assert len(obs['by_id'])==6 and len(obs['real7'])==7 and len(obs['calibrated_by_id'])==6 and len(obs['calibrated_real7'])==7
    assert exp.read(OUT/'calibrated_pipeline/verification.json')['status']=='passed'
    if not (OUT/'verification.json').exists():exp.write(OUT/'verification.json',{'status':'checking'})
    pages={};resources=0
    for path in (OUT/'index.html',OUT/'real7/index.html',OUT/'calibrated_pipeline/index.html'):
        parser=Links();parser.feed(path.read_text(encoding='utf-8'))
        for url in parser.urls:
            if url.startswith(('https://','http://','data:','#')):continue
            target=(path.parent/unquote(urlparse(url).path)).resolve();assert target.is_file(),(path,url);resources+=1
        pages[str(path.relative_to(OUT))]=exp.sha(path)
    exp.write(OUT/'verification.json',{'status':'passed','protocol_sha256':exp.sha(OUT/'protocol.json'),'data_verification_sha256':exp.sha(OUT/'data_verification.json'),
        'output_verification_sha256':exp.sha(OUT/'output_verification.json'),'observations_sha256':exp.sha(OUT/'observations.json'),'training_diagnostic_sha256':exp.sha(OUT/'training_diagnostic.json'),
        'calibrated_protocol_sha256':exp.sha(OUT/'calibrated_pipeline/protocol.json'),'calibrated_verification_sha256':exp.sha(OUT/'calibrated_pipeline/verification.json'),
        'report_sha256':pages,'local_resources':resources,'browser_render_tested':False,'product_default_changed':False})
    exp.write(OUT/'status.json',{'status':'completed','verification':'passed','retention_decision':exp.read(OUT/'confirmation.json')['comparison'],
                               'calibrated_retention_decision':exp.read(OUT/'calibrated_pipeline/results.json')['comparison'],'product_default_changed':False})
    print('Paired-dark experiment completed and verified',resources,'resources',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('report','finalize'));args=ap.parse_args();{'report':report,'finalize':finalize}[args.stage]()
