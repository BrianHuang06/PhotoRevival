"""Native-pixel inspection report for the fixed170-slot low-contrast pilot."""
from __future__ import annotations
import copy
import html
from html.parser import HTMLParser
import io
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scripts.diagnostics import evaluate_targeted_weak_longlines as e


def store(name,payload):
    p=e.OUT/name;assert not p.exists();e.train.disk_check(len(payload));p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(payload)


def table(head,rows):
    cells=lambda tag,row:''.join(f'<{tag}>{html.escape(str(v))}</{tag}>' for v in row)
    return '<div class="scroll"><table><thead><tr>'+cells('th',head)+'</tr></thead><tbody>'+''.join('<tr>'+cells('td',r)+'</tr>' for r in rows)+'</tbody></table></div>'


def main():
    p=e.train.frozen();d=e.read(e.OUT/'decision.json');a=e.read(e.OUT/'analysis.json');rows=e.read(e.OUT/'records.json');choices=e.read(e.OUT/'frozen_selections.json')
    assert e.read(e.OUT/'verification.json')['status']=='passed'
    pct=lambda x:f'{100*x:.2f}%'
    pp=lambda x:f'{100*x:+.2f} pp'
    pair=lambda x,y:f'{pct(x)} → {pct(y)}'
    mse=lambda x,y:f'{x:.6f} → {y:.6f} ({100*(y/x-1):+.2f}%)' if x else f'{x:.6f} → {y:.6f}'
    main=a['r2_main']['selected'];c,v=[main[arm] for arm in e.ARMS]
    all_pass=d['status']=='pass'
    headline='小试通过全部冻结条件，仍需重复验证' if all_pass else ('主带召回达到目标，但保护条件未全部通过' if d['primary_pass'] else '输入覆盖增加，主带召回尚未达到冻结目标')
    failed=[x for x in d['guardrails'] if not x['passed']]
    # Save independently usable research configs, without changing product defaults.
    for arm in e.ARMS:
        cfg=copy.deepcopy(e.read(e.audit.PARENT/'control_research_detector.json'))
        cfg.update(threshold=choices[arm]['threshold'],checkpoint=str(e.OUT/arm/'endpoint.pt'),checkpoint_sha256=choices[arm]['checkpoint_sha256'],
                   protocol=str(e.OUT/'protocol.json'),protocol_sha256=e.sha(e.OUT/'protocol.json'))
        e.write(arm+'_research_detector.json',cfg)
    # Explicit post-outcome illustrative selection, always accompanied by all-case metrics.
    r2=[r for r in rows if r['case']['dataset']=='r2_withheld']
    def delta(r):
        c,v=[r['variants'][arm]['selected']['main'] for arm in e.ARMS]
        return v['tp']/v['truth_pixels']-c['tp']/c['truth_pixels']
    maxgain=max(r2,key=lambda r:(delta(r),r['case']['id']))
    maxoutside=max(rows,key=lambda r:(r['variants']['weak']['selected']['repair']['outside_contribution']-r['variants']['control']['selected']['repair']['outside_contribution'],r['case']['id']))
    first=sorted(p['sources'])[0]
    choices_images=[(maxgain['case']['id'],'R2主带召回变化最大'),(maxoutside['case']['id'],'支持外修复误差变化最大'),
                    (f'r2_withheld__{first}_w2_d12_bright','固定首来源宽2亮痕'),(f'r1_matched__{first}_faint_dark','固定首来源R1细弱暗痕')]
    merged={}
    for cid,reason in choices_images:merged.setdefault(cid,[]).append(reason)
    byid={r['case']['id']:r for r in rows};font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20);examples=[]
    for k,(cid,reasons) in enumerate(merged.items(),1):
        r=byid[cid];case=r['case'];x,clean,y,ignore,regions=e.previous.inputs(case,p)
        with np.load(e.OUT/'masks'/(cid+'.npz')) as z:mc,mw=z['control_selected'],z['weak_selected']
        diff=e.base.overlay(x,mw&~mc,(30,220,130));diff=e.base.overlay(diff,mc&~mw,(250,160,25))
        panels=[('注入前底图',clean),('固定开发输入',x),('可见真值（绿）',e.base.overlay(x,y,(30,220,130))),('新增预测绿 / 消失预测橙',diff),
            ('同预算对照预测（红）',e.base.overlay(x,mc,(235,60,90))),('低对比数据候选预测（红）',e.base.overlay(x,mw,(235,60,90))),
            ('对照预测mask → Telea',e.base.repair(x,mc)),('候选预测mask → Telea',e.base.repair(x,mw))]
        board=Image.new('RGB',(2048,1180),'#13222b');draw=ImageDraw.Draw(board)
        draw.text((12,10),cid+' | '+'；'.join(reasons),font=font,fill='white')
        for j,(label,im) in enumerate(panels):
            xx=(j%4)*512;yy=60+(j//4)*560;draw.text((xx+8,yy+4),label,font=font,fill='white');board.paste(Image.fromarray(im),(xx,yy+36))
        f=f'examples/{k:02d}.png';data=io.BytesIO();board.save(data,format='PNG');store(f,data.getvalue());examples.append(dict(id=cid,reasons=reasons,path=f))
    e.write('examples.json',examples)
    runtime={arm:e.read(e.OUT/arm/'runtime.json') for arm in e.ARMS}
    text='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>170条低对比长线训练对照</title>
<style>body{margin:0;background:#f4f6f8;color:#172a35;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1240px;margin:auto;padding:32px 24px 70px}h1{font-size:30px}h2{font-size:23px;margin-top:32px}.lead{background:#e6eef0;border-left:5px solid #356e79;padding:20px;border-radius:8px}.meta{color:#596c77}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white;font-size:14px}td,th{border:1px solid #d9e3e8;padding:10px;white-space:nowrap;text-align:left}th{background:#e7eef1}figure{margin:24px 0}img{width:100%;height:auto}a{color:#176956}details{margin-top:18px}</style><main>
<p class="meta">2026-10-26 · 两臂同预算 · 各4轮 / 2284更新 · 170个训练输入改变 · 原生512 · 固定Telea半径3</p>'''
    text+=f'<h1>{headline}</h1><p class="lead">R2主带像素召回：{pair(c["source_macro_recall"],v["source_macro_recall"])}，变化 {pp(d["primary_effect"])}；{d["improving_sources"]}/12 来源改善。事前要求至少 +3 pp、至少8来源改善，并通过全部检测与修复保护。最终判定：{d["status"].upper()}。</p>'
    text+='<p>前置核查将六个目标组合的训练占比从5.99%提高到10.98%；170条增强在整数像素重放与独立纹理/宽度统计上均通过，原标签、背景和其余2114条不变。本轮检验这种覆盖增加是否转化成检测收益，未把开发图或R2路径加入训练。</p>'
    text+=table(['指标','对照 → 候选'],[['R2主带像素召回',pair(c['source_macro_recall'],v['source_macro_recall'])],
        ['R2中心轴1像素覆盖',pair(c['source_macro_axis_recall'],v['source_macro_axis_recall'])],['六格主带召回',pair(c['source_macro_gap_recall'],v['source_macro_gap_recall'])],
        ['R2主带区域修复MSE',mse(c['main_mse'],v['main_mse'])],['选择阈值',f'{choices["control"]["threshold"]} → {choices["weak"]["threshold"]}'],
        ['参数量',f'{runtime["control"]["parameters"]:,} → {runtime["weak"]["parameters"]:,}'],['模型新增参数','0'],['训练更新','2284 / 2284']])
    text+='<h2>整套数据的收益与代价</h2><p>召回按来源等权，精确率按全部注入标签像素汇总。底图可含未知旧伤，“支持外”是固定合成评价边界的误改代理，不能直接等同于真实照片误检率。</p>'
    whole=[]
    for ds,name in [('r0','R0原绘制'),('r1_matched','R1匹配绘制'),('r2_withheld','R2全部标签')]:
        x,y=[a[ds]['selected'][arm] for arm in e.ARMS]
        whole.append([name,pair(x['source_macro_recall'],y['source_macro_recall']),pair(x['pixel_precision'],y['pixel_precision']),
            mse(x['repair']['whole_mse'],y['repair']['whole_mse']),mse(x['repair']['outside_mse'],y['repair']['outside_mse']),
            f'{x["worse_than_input_cases"]} → {y["worse_than_input_cases"]}'])
    text+=table(['范围','召回','精确率','整图修复MSE','支持外MSE','修复比输入差的病例'],whole)
    x,y=[a['r0_controls']['selected'][arm] for arm in e.ARMS]
    text+=f'<p>12张未注入控制底图的修复MSE：{mse(x["repair"]["whole_mse"],y["repair"]["whole_mse"])}；绝对增量保护为0.0001。</p>'
    text+='<h2>冻结保护条件</h2>'
    text+=table(['检查','范围','退步值','允许上限','判定'],[[g['name'],g['scope'],f'{g["regression"]:.6f}',g['max_regression'],'通过' if g['passed'] else '未通过'] for g in d['guardrails']])
    text+='<details><summary>统一0.77阈值的描述性对照</summary><p>这不是重新搜索阈值，用于区分分数尺度与选点影响。冻结主判定仍使用各自按原R0规则选择的工作点。</p>'
    text+=table(['范围','对照 → 候选召回'],[[ds,pair(a[ds]['common077']['control']['source_macro_recall'],a[ds]['common077']['weak']['source_macro_recall'])] for ds in ['r0','r1_matched','r2_withheld']]+[['R2主带',pair(a['r2_main']['common077']['control']['source_macro_recall'],a['r2_main']['common077']['weak']['source_macro_recall'])]])+'</details>'
    text+='<details><summary>各来源R2主带变化</summary>'+table(['来源','对照','候选','变化'],[[sid,pct(v['control']),pct(v['weak']),pp(v['weak']-v['control'])] for sid,v in d['per_source'].items()])+'</details>'
    text+='<h2>原生像素结果</h2><p>包含结果变化最大的两例和两个固定病例；后验极值只用于解释，全量结果见上表。每个子图512×512原像素，检测→预测mask→Telea流程固定。点击查看原尺寸。</p>'
    for item in examples:
        label=item['id']+' · '+'；'.join(item['reasons']);text+=f'<figure><a href="{item["path"]}"><img src="{item["path"]}" loading="lazy" alt="{html.escape(label)}"></a><figcaption>{html.escape(label)}</figcaption></figure>'
    text+='<h2>后续边界</h2><p>'+('全部小试门槛通过，保留候选；是否增加另外两个训练顺序仍须先核查收益价值和资源，不直接替换默认。' if all_pass else '保留有信息价值的局部收益和两组权重；当前固定数据配方未全面通过，不自动扩大样本比例、追加训练或改阈值。下一步先判断失败项目的实际代价，不能因为覆盖提高就继续加量。')+'</p>'
    text+='<p>这是一个训练顺序、12个反复观察的开发来源；不是新盲测，也未证明真实照片泛化。不新增真实标注、不重评历史54来源、不改产品默认。训练增强的对比度下限3使用了训练真值，推理没有此变换或真值输入。</p>'
    text+='<p>核验：1776组mask/Telea重放、2284对训练更新核对；恰好170输入变化，其余输入一致，冻结BN不变、无AMP跳步。没有新权重下载，不保存浮点分数和完整增强图像缓存。HTML做静态链接和图片完整性检查，未作浏览器布局验证。</p>'
    text+='<p>'+ ' · '.join(f'<a href="{f}">{label}</a>' for f,label in [('plan.json','训练前计划'),('analysis.json','完整统计'),('decision.json','冻结判定'),('verification.json','核验'),('control_research_detector.json','对照配置'),('weak_research_detector.json','候选配置'),('../segformer_weak_longline_inputs_20261026/analysis.json','输入覆盖核查')])+'</p></main></html>'
    store('index.html',text.encode('utf-8'))
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.links=[]
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('href','src'):self.links.append(v)
    parser=Links();parser.feed(text)
    for link in parser.links:assert (e.OUT/link).is_file(),link
    for item in examples:
        with Image.open(e.OUT/item['path']) as im:im.verify()
    e.write('report_verification.json',dict(status='passed',script_sha256=e.sha(__file__),links_checked=len(parser.links),examples=len(examples),browser_layout_verified=False))
    print('REPORT READY',e.train.size(),'bytes',flush=True)


if __name__=='__main__':main()
