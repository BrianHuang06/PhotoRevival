"""Source-backed coverage audit report; research plot and local HTML only."""
from __future__ import annotations
import html
import io
from pathlib import Path
import sys
from html.parser import HTMLParser
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from scripts.diagnostics import audit_scratch_coverage as e


def table(head,rows):
    cells=lambda tag,row:''.join(f'<{tag}>{html.escape(str(v))}</{tag}>' for v in row)
    return '<div class="scroll"><table><thead><tr>'+cells('th',head)+'</tr></thead><tbody>'+''.join('<tr>'+cells('td',r)+'</tr>' for r in rows)+'</tbody></table></div>'


def label(c):
    i=c['id'];return ['≤2','(2,4]','>4'][i//12]+' px / Δ'+['3–7','8–15','16–31','≥32'][(i%12)//3]+' / '+['低纹理','中纹理','高纹理'][i%3]


def marginal(cells,key):
    fn={'width':lambda i:i//12,'contrast':lambda i:(i%12)//3,'texture':lambda i:i%3}[key]
    values=[]
    for v in range(4 if key=='contrast' else 3):
        rows=[c for c in cells if fn(c['id'])==v];dev=sum(c['dev_share'] for c in rows)
        values.append(dict(train=sum(c['train_share'] for c in rows),dev=dev,
            recall={a:sum(c['dev_share']*(c['recall'][a] or 0) for c in rows)/dev if dev else None for a in e.ARMS},
            shared_miss_fraction=sum(c['shared_miss_fraction'] for c in rows)))
    return values


def main():
    e.frozen(False);a=e.read(e.OUT/'analysis.json');r=a['scopes']['r2_main'];cells=r['cells'];gaps=[c for c in cells if c['undercovered_and_missed']]
    assert e.read(e.OUT/'verification.json')['status']=='passed'
    assert e.read(e.OUT/'decision.json')['outcome']=='priority_coverage_gap'
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc',size=11)
    plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':11})
    fig,(left,right)=plt.subplots(1,2,figsize=(15,6.4),gridspec_kw={'width_ratios':[1.45,1]})
    y=np.arange(len(gaps));left.barh(y-.16,[100*c['train_share'] for c in gaps],.3,label='近期训练',color='#2c7968')
    left.barh(y+.16,[100*c['dev_share'] for c in gaps],.3,label='R2主带开发探针',color='#bc6a39')
    left.set_yticks(y,[label(c) for c in gaps],fontproperties=font);left.invert_yaxis()
    left.set_xlabel('各来源先归一化后的正样本像素占比（%）',fontproperties=font);left.set_title('六种相对覆盖偏少的组合',fontproperties=font)
    left.legend(prop=font,frameon=False);left.grid(axis='x',alpha=.18);left.set_axisbelow(True)
    tex=marginal(cells,'texture');x=np.arange(3)
    for j,(arm,name,color) in enumerate([('control','对照','#2c7968'),('paired','候选','#bc6a39')]):
        bars=right.bar(x+(j-.5)*.32,[100*t['recall'][arm] for t in tex],.3,label=name,color=color)
        right.bar_label(bars,fmt='%.1f',padding=3,fontsize=10)
    right.set_xticks(x,['低纹理','中纹理','高纹理'],fontproperties=font)
    right.set_ylabel('R2主带像素召回（%）',fontproperties=font);right.set_ylim(0,75)
    right.set_title('复杂纹理下仍有大量共有漏检',fontproperties=font);right.legend(prop=font,frameon=False)
    right.grid(axis='y',alpha=.18);right.set_axisbelow(True)
    fig.suptitle('覆盖不足与误差相关；尚不能证明加样本会提高检测',fontproperties=FontProperties(fname='C:/Windows/Fonts/msyh.ttc',size=15),y=.98)
    fig.text(.02,.015,'范围：最近4轮、571训练来源；12个重复开发来源。宽度是可见标签厚度代理；R2不是现实频率分布。',fontproperties=font,color='#52606b')
    fig.tight_layout(rect=[0,.06,1,.94]);data=io.BytesIO();fig.savefig(data,format='png',dpi=140);plt.close(fig)
    e.store('coverage_summary.png',data.getvalue())
    # Candidate slot availability is a post-audit planning check, not another experiment result.
    tr=e.read(e.OUT/'training_records.json')
    with np.load(e.OUT/'training_counts.npz') as z:h=z['cells'];controls=z['controls_texture']
    feasibility=[]
    for name,wb,tb in [('细主带 / 高纹理',0,[2]),('(2,4]主带 / 低纹理',1,[0]),('(2,4]主带 / 中纹理',1,[1]),('(2,4]主带 / 高纹理',1,[2])]:
        ids=[i for i,v in enumerate(tr) if v['group']=='legacy_lines' and h[i,[wb*12+c*3+t for c in (2,3) for t in tb]].sum()>=100]
        feasibility.append(dict(group=name,eligible_existing_legacy_jobs=len(ids),sources=len({tr[i]['source_id'] for i in ids}),
            definition='existing strong Δ>=16 pixels in requested visible-width/texture combination >=100; weakening can alter labels, so this is source availability only'))
    e.write('training_slot_feasibility.json',dict(status='posthoc_planning_only',rows=feasibility,
        duplicates='One job can appear in multiple rows; counts are not additive.',
        no_new_inputs_generated=True,coverage_after_augmentation_not_yet_verified=True))
    pct=lambda x:f'{100*x:.2f}%'
    scope_rows=[]
    for scope,name in [('r2_main','R2同号主带（事前主分析）'),('r2_full','R2全部注入标签'),('r0_faint','R0细弱组'),('r1_faint','R1细弱组'),('r0','R0全部'),('r1_matched','R1全部')]:
        q=a['scopes'][scope];scope_rows.append([name,len(q['gap_cells']),pct(q['gap_shared_miss_fraction']),
            pct(q['gap_residual_error_fraction']['control']),pct(q['gap_residual_error_fraction']['paired']),'满足' if q['priority_gap'] else '未满足'])
    header='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>划痕训练覆盖核查</title>
<style>body{margin:0;background:#f4f6f8;color:#192b34;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1240px;margin:auto;padding:32px 24px 64px}h1{font-size:31px}h2{font-size:23px;margin-top:34px}.lead{background:#e4f0ea;border-left:5px solid #2c7968;padding:20px;border-radius:7px}.meta{color:#596b76}img{width:100%;height:auto}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:white;font-size:14px}td,th{padding:10px;border:1px solid #d8e2e7;text-align:left;white-space:nowrap}th{background:#e7edf0}a{color:#176454}li{margin:7px 0}details{margin:20px 0}</style><main>
<p class="meta">2026-10-26 · 原生512像素 · 2284个近期训练条目 · 444个已有开发样本 · 0训练 / 0推理 / 0下载</p><h1>训练里究竟少了哪些划痕？</h1>'''
    text=header+'<p class="lead">近期训练有细弱类别，但六种低对比度与宽度、纹理的组合相对覆盖偏少：训练正样本像素占比约6.0%，R2主带占比约33.7%，对应44.9%的共有漏检、约24.1%的主带修复残差。满足事前约定的“值得设计一次数据对照”条件；不是模型效果已经提升。</p>'
    text+='<p>这些组合在训练中并非从未出现，各组合已有149–309个训练来源贡献至少20个正像素。这里的“偏少”是相对于合成R2开发探针的比例，并非真实照片的发生频率，更不意味着应把训练配比直接调到33.7%。</p>'
    text+='<img src="coverage_summary.png" alt="六种组合的训练与开发占比，以及不同纹理下两版主带召回"><h2>六个具体组合</h2><p>所有占比先在每个来源内汇总并归一化，再对来源等权平均。宽度是二值可见标签的骨架厚度代理，不是生成器名义宽度或真实物理划痕宽度。Δ是输入与注入前底图的最大RGB差值。</p>'
    text+=table(['宽度 / 注入强度 / 底图纹理','训练占比','R2主带占比','训练/开发','对照召回','候选召回','训练来源数','开发来源数'],
        [[label(c),pct(c['train_share']),pct(c['dev_share']),f'{c["train_dev_ratio"]:.2f}',pct(c['recall']['control']),pct(c['recall']['paired']),c['train_sources_with_20_pixels'],c['dev_sources_with_20_pixels']] for c in gaps])
    text+='<h2>为什么不是简单增加所有弱样本？</h2><p>现有四轮有310次细弱、269次短划痕、281次断裂划痕、853次长线和571次控制样本更新。过去增加弱样本时挤占了短/断配额，出现短亮痕退步；这次若做训练，应从部分长线预算调整，同时保留原来的短、断、控制和细弱配额。</p>'
    for key,title,names in [('contrast','注入强度边际分布',['Δ3–7','Δ8–15','Δ16–31','Δ≥32']),('width','可见标签宽度边际分布',['≤2 px','(2,4] px','>4 px']),('texture','背景纹理边际分布',['低：RMS<2','中：2≤RMS<6','高：RMS≥6'])]:
        vals=marginal(cells,key)
        text+='<details><summary>'+title+'</summary>'+table(['组','训练正像素占比','R2主带占比','对照召回','候选召回','共有漏检占比'],
            [[name,pct(v['train']),pct(v['dev']),pct(v['recall']['control']) if v['recall']['control'] is not None else '—',pct(v['recall']['paired']) if v['recall']['paired'] is not None else '—',pct(v['shared_miss_fraction'])] for name,v in zip(names,vals)])+'</details>'
    text+='<p>高纹理背景在训练和R2中的占比分别约18.7%和22.1%，并非整体缺失；但R2高纹理主带的两版召回均不到4%。相关难点仍有一部分发生在已覆盖区域，补数据不会自动解决全部问题。</p>'
    text+='<h2>覆盖缺口是否值得处理？</h2><p>事前规则：开发占比≥1%、至少4个开发来源各含20像素、训练占比≤2%且不超过开发的1/4、两模型该格召回均≤50%；符合格的并集还须覆盖≥20%共有漏检及两版各≥20%主带残差。规则与分箱均未根据结果修改。</p>'
    text+=table(['范围','符合格数','共有漏检占比','对照残差占比','候选残差占比','优先条件'],scope_rows)
    text+='<p>R2全部标签与同号主带结果不同，说明宽度度量确实受净反号旁带影响。因此采用事前指定的R2主带分析，不把旁带漏检混入主体覆盖决策。R0/R1细弱组只有部分相同缺口，未单独达到残差占比门槛；不宣传全面通用结论。</p>'
    text+='<h2>无需新标注的下一步</h2><p>现有长线缓存有足够的独立训练来源供构造对照。下表只核对“原来有这些宽度与背景组合的较强像素”，不代表降低强度后标签和覆盖仍一定正确。</p>'
    text+=table(['可用组合','长线训练条目','训练来源'],[[x['group'],x['eligible_existing_legacy_jobs'],x['sources']] for x in feasibility])
    text+='<p>建议先在最多170个现有长线条目内验证低对比变换，实际重算标签与覆盖，避免使用R2开发图或复制R2路径。输入检查通过后，另行冻结一组同预算训练对照：短划痕、断裂、原细弱及正常样本份额不动，模型结构不动，继续由预测mask驱动固定Telea。现阶段仅完成审计，未生成这些新输入、未启动训练。</p>'
    text+='<h2>方法、核验与限制</h2><ul><li>宽度：可见标签骨架处2×内部欧氏距离−1，最小1；各正像素取最近骨架宽度。交叉、端点与离散采样可能有偏差，所有数据采用相同定义。</li><li>纹理：底图RGB均值减7×7、σ=1的高斯平滑，再取7×7局部RMS；不从损坏图估计纹理。有效信号比为Δ/max(3,RMS)，只作描述，不当成物理信噪比。</li><li>残差占比使用每来源按主带像素数归一化的平方误差贡献；不是整图修复收益，也不能用来改写准确划痕标签。</li><li>全部计数行检查通过；另用SciPy卷积与OpenCV距离变换独立核验64个预定输入、96组修复分区，六个范围的来源归一化及判据均独立重算。</li><li>纹理RMS在纯平区出现约7.7e−8的实现舍入差异；平方能量一致且全部抽查分箱逐像素一致，不影响统计结论。</li><li>仅覆盖最近四轮及一个训练顺序，不能代表全部预训练经历。重复开发来源不是新盲测，合成分布不是现实频率。分布关联尚未证明补训练能改善检测。</li><li>保持检测→修复，不更换产品默认，不新增真实标注，不重新评估历史54来源。0推理/0训练/0下载，不存新照片、分数缓存或权重。</li></ul>'
    text+='<p>'+ ' · '.join(f'<a href="{file}">{label}</a>' for file,label in [('plan.json','事前计划'),('analysis.json','完整统计'),('verification.json','独立核验'),('decision.json','判定'),('training_slot_feasibility.json','训练素材可用性'),('execution.json','执行记录')])+'</p></main></html>'
    e.store('index.html',text.encode('utf-8'))
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.links=[]
        def handle_starttag(self,tag,attrs):
            for key,value in attrs:
                if key in ('src','href'):self.links.append(value)
    parser=Links();parser.feed(text)
    for link in parser.links:assert (e.OUT/link).is_file()
    e.write('report_verification.json',dict(status='passed',script_sha256=e.sha(__file__),links_checked=len(parser.links),browser_layout_verified=False,plot_visually_reviewed=False))
    print('REPORT READY',e.size(),'bytes',flush=True)


if __name__=='__main__':main()
