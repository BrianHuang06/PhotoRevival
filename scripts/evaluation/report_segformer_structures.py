"""Inspectable report for the retained-checkpoint structure-negative iteration."""
from __future__ import annotations
import argparse
import html
from html.parser import HTMLParser
from pathlib import Path
import sys
from urllib.parse import unquote,urlparse
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image
from scripts.evaluation import evaluate_segformer_structures as ev
exp,OUT=ev.exp,ev.OUT
STYLE="body{font-family:system-ui,'Microsoft Yahei',sans-serif;background:#101821;color:#e6edf4;max-width:1450px;margin:auto;padding:28px;line-height:1.7}a{color:#91ceff}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;margin:15px 0}td,th{padding:9px;border:1px solid #405163;text-align:right}td:first-child,th:first-child{text-align:left}.note{padding:16px;background:#1c2d3d;border-left:4px solid #eeb65c}details{margin:20px 0}small{color:#b9c6d2}@media(max-width:700px){body{padding:12px}td,th{padding:3px;font-size:12px}}"


def document(title,body):
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style><body><h1>'+html.escape(title)+'</h1>'+body+'</body></html>'


def boards(p):
    manifest=[]
    for row in p['evaluation']['confirmation']:
        image=exp.rgb(row['image']);arrays={};folder=OUT/'real_confirmation'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        for arm in exp.ARMS:
            d=OUT/arm/'real_confirmation/outputs'/row['id']
            arrays[arm]={'overlay':ev.overlay(image,exp.gray(d/'mask.png')),'repair':exp.rgb(d/'repair.png')}
        ev.board(folder,'contact.png',image,arrays,(0,0,512,512),True)
        ys,xs=np.where(exp.gray(row['label'])==1)
        cx,cy=(round((xs.min()+xs.max())/2),round((ys.min()+ys.max())/2)) if len(xs) else (256,256)
        l,t=max(0,min(256,cx-128)),max(0,min(256,cy-128));box=(l,t,l+256,t+256)
        ev.board(folder,'native_detail.png',image,arrays,box)
        manifest.append({'id':row['id'],'box':list(box),'selection':'same pre-existing label-centered detail as prior trial; normal-only sources fixed center; never by prediction'})
    exp.write(OUT/'real_confirmation/boards.json',manifest)


def plot(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    names=list(exp.ARMS);fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    axes[0].bar(names,[result[a]['real']['metrics']['core_source_macro_recall'] for a in names],color=['#7995ab','#dcaa57','#48a29b'])
    axes[1].bar(names,[result[a]['real']['metrics']['worst_source_normal_fpr'] for a in names],color=['#7995ab','#dcaa57','#48a29b'])
    axes[0].set(title='Marked scratch cores: only 3 positive sources',ylabel='Source-macro core recall',ylim=(0,1))
    axes[1].set(title='Worst marked-normal source',ylabel='Normal false selection rate')
    axes[1].axhline(.005,color='#c84949',linestyle='--',label='Historical 0.5% target');axes[1].legend(fontsize=9)
    for ax in axes:ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2)
    fig.savefig(OUT/'comparison.png',dpi=145);plt.close(fig)


def report():
    p=exp.check();r=exp.read(OUT/'confirmation.json');frozen=exp.read(OUT/'frozen_selections.json');boards(p);plot(r['arms'])
    obs=exp.read(OUT/'observations.json') if (OUT/'observations.json').exists() else {'summary':'等待逐图目视复核。','by_id':{},'real7':{}}
    c=r['comparison'];b='<p><a href="../segformer_real_supervision_20261024/matched_original_loss/index.html">上一轮保留模型及三组实验</a> · <a href="../../../docs/scratch_detector_iteration.json">保留候选登记</a></p>'
    b+='<p class="note"><strong>从已保留的真实监督模型继续改进。</strong>'+html.escape(obs['summary'])+'</p>'
    b+='<p>流程固定为图像→自动检测掩膜→Telea半径3；主结果三组统一使用0.02阈值。A冻结上轮保留权重，B继续原混合训练配方，C补充正常结构难负样本。两组更新均从同一保留权重开始，4轮各2284次更新，编码器/头学习率5e-6/5e-5，保持571个正常对照任务。原275个划痕核心标签不变，本轮没有新增完整划痕边界。</p>'
    b+='<p>用户要求有明确提升就保留继续改善。局部收益与退步同时记录；历史0.5%正常误选目标用于解释剩余问题，不把未达到全部目标等同于丢弃权重。</p>'
    b+='<h2>相同阈值的来源隔离比较</h2><p>确认仍是历史看过的6个来源，其中仅3个有正核心、共723个正像素；标签来自助手复核，未知区域不计分。这不是新的盲测，也不代表完整照片精确率或完整划痕召回。</p><table><tr><th>方案</th><th>已标核心来源平均检出</th><th>已标核心像素检出</th><th>正常误选合并值</th><th>最差来源正常误选</th><th>最大裁块选区</th></tr>'
    for a in exp.ARMS:
        m=r['arms'][a]['real']['metrics'];b+=f'<tr><td>{ev.NAMES[a]}</td><td>{m["core_source_macro_recall"]:.2%}</td><td>{m["core_pixel_recall"]:.2%}</td><td>{m["marked_normal_fpr"]:.4%}</td><td>{m["worst_source_normal_fpr"]:.4%}</td><td>{m["max_crop_coverage"]:.2%}</td></tr>'
    b+='</table><img src="comparison.png" alt="同阈值核心检出与最差正常误选"><h2>原图裁块合成能力保留检查</h2><p>54来源702张历史输入，保持主阈值0.02。非注入参考区域可能包含原有损伤，只能称弱正常。</p><table><tr><th>方案</th><th>短碎精确率</th><th>短碎来源召回</th><th>长线来源召回</th><th>Telea整图MSE↓</th><th>弱正常区MSE↓</th></tr>'
    for a in exp.ARMS:
        m=r['arms'][a]['synthetic'];b+=f'<tr><td>{ev.NAMES[a]}</td><td>{m["metrics"]["fragments"]["rates"]["precision"]:.2%}</td><td>{m["metrics"]["fragments"]["source_macro_recall"]:.2%}</td><td>{m["metrics"]["legacy"]["source_macro_recall"]:.2%}</td><td>{m["repairs"]["all"]["whole_mse"]:.4f}</td><td>{m["repairs"]["all"]["normal_mse"]:.4f}</td></tr>'
    b+='</table><details><summary>固定0.5及仅用调参来源选择阈值的补充结果</summary><p>补充阈值在确认前冻结，不用于主档修复图片，也不用于确认后挑选更好看的照片。</p><table><tr><th>方案</th><th>固定0.5核心检出</th><th>固定0.5最差正常误选</th><th>调参阈值</th><th>调参合格</th><th>调参阈值下确认核心检出</th><th>确认最差正常误选</th></tr>'
    for a in exp.ARMS:
        real=r['arms'][a]['real'];m,n=real['fixed05'],real['calibrated_supplement'];f=frozen[a]
        b+=f'<tr><td>{ev.NAMES[a]}</td><td>{m["core_source_macro_recall"]:.2%}</td><td>{m["worst_source_normal_fpr"]:.4%}</td><td>{f["calibrated_supplement_threshold"]}</td><td>{f["calibration_eligible"]}</td><td>{n["core_source_macro_recall"]:.2%}</td><td>{n["worst_source_normal_fpr"]:.4%}</td></tr>'
    b+='</table></details><h2>正常结构训练监督</h2><p>只从训练来源复核5张正常标签，共80468个明确正常像素，其中本轮新标1355个。保留模型在其中选中201个正常像素，固定为难负样本；C增加0.25权重的独立正常BCE，避免稀疏正核心被新增正常像素稀释。C的真实正常任务由R19替换为R19/R11/R21池，44/46/40次；正例R04/R09/R16仍与B同样146/135/150次。其余样本、任务、增强、优化器和预算相同。干预同时改变正常内容和监督，不能归因于单个损失项。</p>'
    for row in p['normal_train']:
        b+=f'<details><summary>{row["id"]}：正常{row["normal_pixels"]}，初始误选{row["hard_pixels"]}像素</summary><p>{html.escape(row["definition"]["note"])}</p><img src="review/{row["id"]}.png" alt="原图与正常监督复核"></details>'
    b+='<p>R21旧裁块为384像素，本轮从同一原图扩展到中心512原生像素，旧标签平移64像素，新露出的区域忽略；没有缩放。所有旧图和旧标签未覆盖；来源与调参/确认及真实7图隔离。</p>'
    fit=exp.read(OUT/'training_diagnostic.json')['arms']
    b+='<p>训练素材回看：初始201个正常误选像素，在A/B/C中仍被选中分别为'+ '/'.join(str(fit[a]['total_remaining_initial_hard']) for a in exp.ARMS)+'；三组原275个训练正核心检出均为100%。这是训练拟合表现，不能抵消新来源暗痕漏检，更不能当泛化准确率。<a href="training_diagnostic.json">查看训练拟合诊断</a></p><h2>全部6个真实确认来源</h2>'
    for row in p['evaluation']['confirmation']:
        b+=f'<h3>{row["id"]}</h3><p>{html.escape(obs.get("by_id",{}).get(row["id"],"待目视复核"))}</p><img loading="lazy" src="real_confirmation/{row["id"]}/contact.png" alt="全裁块自动检测与Telea"><details open><summary>256原始像素局部</summary><img loading="lazy" src="real_confirmation/{row["id"]}/native_detail.png" alt="预定局部"></details><details><summary>已标区逐来源计数</summary><table><tr><th>方案</th><th>核心检出</th><th>正常误选</th><th>裁块选区</th></tr>'
        for a in exp.ARMS:
            m=next(x for x in r['arms'][a]['real']['records'] if x['id']==row['id'])['thresholds']['0.02']
            b+=f'<tr><td>{ev.NAMES[a]}</td><td>{m["tp"]}/{m["positive_pixels"]}</td><td>{m["fp_on_marked_normal"]}/{m["normal_pixels"]}</td><td>{m["whole_crop_coverage"]:.2%}</td></tr>'
        b+='</table></details>'
    b+='<h2>7张历史真实原图及固定Telea</h2><p><a href="real7/index.html">打开全部7张完整照片和原像素局部</a>。原始导出尺寸、512滑窗，只作定性展示，没有干净参考真实全图评分。</p>'
    b+='<h2>保留与下一轮起点</h2><p>发现局部提升，保留C候选：'+str(c['retain_candidate'])+'；按确认前声明的保住核心检出、降低误检和保留合成能力的规则，推荐作为下一轮主起点：'+str(c['recommended_for_next_main_start'])+'。这些只是本轮小样本描述，不代表已达到完整修复质量目标。</p>'
    b+='<p>只有单种子、4轮预算和少数真实来源；既有确认样本已被历史观察。正常难负例改善不证明所有未标正常结构都安全。训练过程中未知像素无普通损失，新增已复核难负例才有单独正常监督；推理和修复均不读取标签。</p><p><a href="protocol.json">冻结协议</a> · <a href="mined_training_normals.json">训练难负样本</a> · <a href="frozen_selections.json">冻结权重与阈值</a> · <a href="confirmation.json">全部指标</a> · <a href="data_verification.json">数据核验</a> · <a href="output_verification.json">输出核验</a> · <a href="verification.json">最终核验</a></p>'
    (OUT/'index.html').write_text(document('保留版本继续改进：正常结构难负样本对照',b),encoding='utf-8')
    b='<p><a href="../index.html">返回实验</a>。三组同用0.02阈值，模型预测掩膜后做固定Telea。选区面积不是准确率。</p>'
    for row in exp.read(OUT/'real7/records.json'):
        b+='<h2>'+row['id']+'</h2><p>'+html.escape(obs.get('real7',{}).get(row['id'],'待目视复核'))+'</p><p>'+'；'.join(f'{ev.NAMES[a]}选区{m["coverage"]:.4%}' for a,m in row['methods'].items())+'</p>'
        for name,title in (('contact.png','全图对照'),('native_center.png','中心原像素局部'),('native_detail.png','重度人像原像素局部')):
            if (OUT/'real7'/row['id']/name).exists():b+=f'<details open><summary>{title}</summary><img loading="lazy" src="{row["id"]}/{name}" alt="{title}"></details>'
    (OUT/'real7/index.html').write_text(document('正常结构补强：7张真实原图检测与修复',b),encoding='utf-8')
    print('Report ready',flush=True)


class Links(HTMLParser):
    def __init__(self):super().__init__();self.urls=[]
    def handle_starttag(self,tag,attrs):self.urls.extend(v for k,v in attrs if k in ('src','href') and v)


def finalize():
    exp.check();assert exp.read(OUT/'data_verification.json')['status']==exp.read(OUT/'output_verification.json')['status']=='passed'
    obs=exp.read(OUT/'observations.json');assert len(obs['by_id'])==6 and len(obs['real7'])==7
    if not (OUT/'verification.json').exists():exp.write(OUT/'verification.json',{'status':'checking'})
    pages={};resources=0
    for path in (OUT/'index.html',OUT/'real7/index.html'):
        parser=Links();parser.feed(path.read_text(encoding='utf-8'))
        for url in parser.urls:
            if url.startswith(('https://','http://','data:','#')):continue
            target=(path.parent/unquote(urlparse(url).path)).resolve();assert target.is_file(),(path,url);resources+=1
        pages[str(path.relative_to(OUT))]=exp.sha(path)
    exp.write(OUT/'verification.json',{'status':'passed','protocol_sha256':exp.sha(OUT/'protocol.json'),'data_verification_sha256':exp.sha(OUT/'data_verification.json'),
        'output_verification_sha256':exp.sha(OUT/'output_verification.json'),'observations_sha256':exp.sha(OUT/'observations.json'),'training_diagnostic_sha256':exp.sha(OUT/'training_diagnostic.json'),'report_sha256':pages,
        'local_resources':resources,'browser_render_tested':False,'product_default_changed':False})
    exp.write(OUT/'status.json',{'status':'completed','verification':'passed','retention_decision':exp.read(OUT/'confirmation.json')['comparison'],'product_default_changed':False})
    print('Completed and verified',resources,'local resources',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('report','finalize'));args=ap.parse_args();{'report':report,'finalize':finalize}[args.stage]()
