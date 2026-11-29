"""Independent verification and report for the native-tile EoMT trial."""
from pathlib import Path
import json,re,hashlib
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/eomt_tiles_20261115';PREV=ROOT/'artifacts/evaluations/eomt_all250_20261115'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mask(p):return np.asarray(Image.open(p).convert('L'))>0
def main():
    p=read(OUT/'protocol.json');s=read(OUT/'summary.json');rows=read(OUT/'records.json');review=read(OUT/'visual_review.json')
    assert sha(ROOT/'scripts/evaluation/try_eomt_tiles_20261115.py')==p['script_sha256']
    assert sha(PREV/'protocol.json')==p['parent_protocol_sha256']
    assert set(review['notes'])==set(read(OUT/'visual_selection.json'))
    byid={r['id']:r for r in rows};tiles=0
    for c in p['cases']:
        d=OUT/c['id'];rec=read(d/'record.json');cl=np.asarray(Image.open(d/'classes.png'));m=mask(d/'mask.png')
        assert sha(d/'classes.png')==rec['classes_sha256'] and sha(d/'mask.png')==rec['mask_sha256']
        assert sha(c['input'])==rec['input_sha256'] and rec['protocol_sha256']==sha(OUT/'protocol.json')
        assert np.array_equal(np.isin(cl,p['primary_class_ids']),m)
        h,w=m.shape;cover=np.zeros((max(h,512),max(w,512)),bool)
        for x,y in rec['tiles']:cover[y:y+512,x:x+512]=True
        assert cover.all() and rec['minimum_fusion_weight']>0;tiles+=len(rec['tiles'])
        if c['group']!='real':
            v=mask(c['mask']);n=mask(c['normal']) if c['group']=='line' else ~mask(c['alpha_support'])&mask(c['trusted_reference']);r=byid[c['id']]['tile']
            assert int(m[v].sum())==r['tp'] and int(m[n].sum())==r['fp']
        if c['group']=='line':assert np.array_equal(cl,np.asarray(Image.open(PREV/c['id']/'classes.png')))
    material=[r for r in rows if r['group']=='materials'];sources={}
    for source in sorted({r['source'] for r in material}):
        rr=[r for r in material if r['source']==source];sources[source]={a:{k:sum(r[a][k] for r in rr) for k in ('tp','positive','fp','normal')} for a in ('current','whole','tile')}
    write(OUT/'per_source.json',sources)
    counts=np.sum([r['class_visible_pixels'] for r in material],axis=0).tolist();den=s['all']['tile']['positive']
    macro={a:{key:float(np.mean([r[a][num]/max(1,r[a][dem]) for r in material])) for key,num,dem in [('recall','tp','positive'),('normal_fpr','fp','normal')]} for a in ('current','whole','tile')}
    write(OUT/'supplement.json',dict(visible_class_counts=counts,visible_clean_pct=100*counts[0]/den,macro=macro,tiles=tiles))
    text=['# EoMT原生512分块试验（2026-11-15）','','固定同一作者权重、FP32精度与9类相关破损类别，比较原生512重叠分块、上一轮整图最长边512，以及当前混合窗口SegFormer。264次新检测：250素材、6细划痕控制、8真实照片。无训练、修复推理、阈值搜索或生产替换。','','## 分块设置与实现核验','','原图不缩小，512窗口、384步长、末块贴齐边缘；重叠区按带0.05下限的二维Hann窗加权平均17类别语义分数，最后argmax。小于512的维度在右/下反射补边，单像素维度用边缘补齐。单块直接使用原分数，避免融合引入数值扰动。源1024素材通常9块；真实照片沿原尺寸铺块。','','这是空间推理策略的整体变化，同时改变局部尺度、上下文与融合方式；不能将差异全部归因于“缩小丢细节”。D071等小图不再放大，改用补边，亦属于本轮设置。6张512控制图与整图版本类别图逐像素一致，验证了单块路径。所有图完整覆盖无空洞。','','## 检测召回与正常误选','','召回分母为已知注入的明显破损像素；正常误选分母为可信、无注入区域。忽略淡纹理及不可信区域，不是修复成功率。','','| 范围 | 当前召回 | EoMT整图召回 | EoMT分块召回 | 当前正常误选率 | 整图正常误选率 | 分块正常误选率 |','|---|---:|---:|---:|---:|---:|---:|']
    for name in ('all','light','dark','assessment','assessment_light','assessment_dark','line'):
        g=s[name];text.append('| '+name+' | '+' | '.join(f"{g[a][k]*100:.3f}%" for k in ('recall','normal_fpr') for a in ('current','whole','tile'))+' |')
    g=s['all'];text+=['',f"全250例：分块比整图命中更多的案例为{g['more_hits_than_whole']}/250，比当前检测器命中更多为{g['more_hits_than_current']}/250。这些只比较命中数，不代表正常保护或修复净收益。分块后仍有{100*counts[0]/den:.2f}%明显破损像素被判为Clean。逐来源计数及逐图等权均值另存per_source.json、supplement.json。",'','## 视觉核查','',f"按预定规则核看{len(review['notes'])}张全图对照：8真实、固定6素材及明暗新增命中/误选最多案例去重。属于缩略全图的定性检查，不是250例盲审；实拍没有人工真值，不报告实拍准确率。",'']
    for cid,note in review['notes'].items():text.append(f'- {cid}：{note}')
    text+=['','## 判断','',review['conclusion'],'','## 核验与范围','',f'冻结协议、原图、作者权重与新旧类别图哈希已核验；共{tiles}个原生块。264份掩膜由类别图重建一致，256份有标签输入独立重算TP/FP一致，6个单块类别图与上一轮逐像素相同，264图覆盖断言通过。所有264张对照图已生成。','','250素材来自29个重复开发来源，亮暗各125例；19来源167例未参与当前阈值校准，但不是新盲测。作者训练数据暴露未知。所有结论限定本次冻结设置，不推断其他分块尺寸或微调效果。','','[全部检测对照](../artifacts/evaluations/eomt_tiles_20261115/index.html) · [分组统计](../artifacts/evaluations/eomt_tiles_20261115/summary.json) · [逐例记录](../artifacts/evaluations/eomt_tiles_20261115/records.json)','']
    report=ROOT/'docs/eomt_tiles_20261115.md';report.write_text('\n'.join(text),encoding='utf-8')
    for url in re.findall(r'src="([^"]+)"',(OUT/'index.html').read_text(encoding='utf-8')):assert (OUT/url).exists()
    completion=dict(status='completed_not_promoted',fresh_outputs=264,tiles=tiles,reviewed=len(review['notes']),independent_count_checks=256,report_sha256=sha(report),training=False,repair_inference=False,production_changed=False)
    write(OUT/'completion.json',completion);write(OUT/'progress.json',dict(completed=264,total=264,status='completed'))
    mainline=ROOT/'docs/research_mainline.json';d=read(mainline);d['eomt_native_tiles_trial']=dict(completion,report='docs/eomt_tiles_20261115.md',all=s['all'],assessment=s['assessment']);write(mainline,d)
    agents=ROOT/'AGENTS.md';a=agents.read_text(encoding='utf-8');entry=f"- EoMT native512 overlap trial complete (2026-11-15): `docs/eomt_tiles_20261115.md`;same author weights/FP32/9 classes,512tile384stride,Hann semantic score fusion,264 fresh outputs/{tiles}tiles. All250 recall current/whole/tile {100*g['current']['recall']:.2f}/{100*g['whole']['recall']:.2f}/{100*g['tile']['recall']:.2f}%,normalFPR {100*g['current']['normal_fpr']:.4f}/{100*g['whole']['normal_fpr']:.4f}/{100*g['tile']['normal_fpr']:.4f}%. Six512controls exactly reproduce prior;264 hash/coverage and256 TP/FP checks pass;{len(review['notes'])}boards reviewed. No training/repair/promotion or automatic extension. Spatial strategy changes scale/context/fusion together;not isolated downsampling causality. See report for visual decision.\n\n"
    if entry not in a:agents.write_text(a.replace('# Project training conventions\n\n','# Project training conventions\n\n'+entry,1),encoding='utf-8')
    print(json.dumps(completion))
if __name__=='__main__':main()
