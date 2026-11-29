"""Presentation and verified delivery after CFG1 inference."""
from pathlib import Path
import json,html
from html.parser import HTMLParser
from urllib.parse import urlparse,unquote
from PIL import Image,ImageDraw
import numpy as np
from photo_revival.training.supervision_lora_trainer import read,write,sha
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/all_materials_cfg1_20261112'
p=read(OUT/'protocol.json');s=read(OUT/'scorecard.json');m=read(OUT/'summary.json');assert read(OUT/'verification.json')['passed']
assert sha(ROOT/'scripts/evaluation/evaluate_all_materials_cfg1_20261112.py')==p['script_sha256']
mm=m['material_macro_means'];dold=(mm['new']['visible_damage_mse']/mm['current']['visible_damage_mse']-1)*100;din=(mm['new']['visible_damage_mse']/mm['input']['visible_damage_mse']-1)*100
headline=f"同CFG=1下，新模型明显破损区域MSE比旧模型降低{-dold:.2f}%，比输入降低{-din:.2f}%；215/250素材优于旧模型，35份退步；245/250优于输入，214/250同时优于输入且不劣于旧模型。"
decision='全量数值对照支持新模型在本开发集上总体改善，但尚未全部修好。细碎磨损多数减轻，宽磨损网纹、局部残留和复杂结构错误仍存在。数值通过不是视觉修复成功率。'
notes={'056/059/173/205':'磨损和白点减轻，人物背景和衣物仍有残留；新模型整体比旧模型更接近参考。','152/244':'脸部背景及马腿周围的细小暗点进一步减轻。','163/203/150':'稀疏选区肉眼差异小，不将数值变化解释为大幅视觉改善。','105/140/216':'复杂树叶局部变化细小，仍有不正确碎点；全图选区指标显示这些案例新模型比输入更差。','174':'新旧均留下网纹；新模型网纹较轻，但未恢复干净天空。','213':'亮色划痕仍有可见残留。','234':'棋盘和棋子局部生成不自然的白点和断续边缘，新模型未解决结构错误。'}
write(OUT/'visual_review.json',dict(completed=True,quality_accepted=False,decision=decision,scope='已人工查看review_cases.json所列15例原尺寸局部，含最佳/最差/输入退步案例和先前探针素材；未宣称人工查看全部250例。另生成173和234整图对比供交付检查。',cases=notes))
probe={'056.jpg','173.jpg','174.jpg','203.jpg'};remaining=[r for r in s if r['texture'] not in probe]
sub_delta=(sum(r['metrics']['new']['visible_damage_mse'] for r in remaining)/sum(r['metrics']['current']['visible_damage_mse'] for r in remaining)-1)*100
write(OUT/'outside_probe_analysis.json',dict(cases=246,new_better_than_old=sum(r['new_vs_old_pct']<0 for r in remaining),visible_mse_change_pct=sub_delta,interpretation='Excluding4 overlapping probe materials; same development photo sources, not independent validation'))
lines=['# 250份素材CFG=1新旧模型评测（2026-11-12）','',headline,'',decision,'','新旧模型均重新推理250次，共500份新输出，无缓存结果复用。8份与先前4个素材探针的结果逐像素一致；全部图片重新计算指标并核对哈希、28步及选区外不变。','','固定条件：相同250个素材合成案例、相同29个未参与训练的照片来源、1024、CFG=1、strength=0.95、计划30/实际28步、seed42、BF16 UNet和FP32 VAE。沿用差值>=24的明显变化选区，无膨胀。旧模型为2026-11-11的1024 LoRA，新模型为2026-11-12全素材两遍训练的最终LoRA。没有新训练或部署。','','| 素材等权指标 | 输入 | 旧模型CFG1 | 新模型CFG1 |','|---|---:|---:|---:|']
for k,label in [('visible_damage_mse','明显破损MSE'),('all_damage_mse','全部有效破损MSE'),('faint_damage_mse','选区外淡纹MSE')]:lines.append('| '+label+' | '+' | '.join(f'{mm[a][k]:.4f}' for a in ['input','current','new'])+' |')
t=m['new_vs_old_source']['visible_damage_mse']
lines+=['',f"按29个照片来源等权，新/旧明显区MSE变化{t['percent_change']:.2f}%；差值的来源配对bootstrap95%区间为{t['paired_source_bootstrap95']}，29/29来源平均误差改善。",'',f'剔除与先前6例探针重合的4份素材后，剩余246例中211例优于旧模型，平均明显区误差降低{-sub_delta:.2f}%。CFG经过探针选择，且仍使用相同开发照片来源，因此这不是独立盲测。','','5例新模型误差高于输入：']
for r in s:
    if r['new_vs_input_pct']>=0:lines.append(f"- {r['texture']}：相对输入{r['new_vs_input_pct']:+.2f}%，相对旧模型{r['new_vs_old_pct']:+.2f}%。")
lines+=['','视觉抽查15个局部：']+[f'- {k}：{v}' for k,v in notes.items()]
lines+=['','本轮只验证已知素材在新照片上的配对修复能力，每素材一个案例；不代表所有尺度、局部或明暗都通过。未重跑真实照片检测流程。选区外零变化由硬写回保证，淡纹按要求保留；不能据此声称模型学会正常区域保护。之前CFG7.5的失败结果保持有效，本轮结论仅针对CFG1。','','[全部250份对比](../artifacts/evaluations/all_materials_cfg1_20261112/index.html)']
rp=ROOT/'docs/all_materials_cfg1_20261112.md';rp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
for texture in ['173.jpg','234.jpg']:
    r=next(r for r in p['cases'] if r['texture']==texture);panel=Image.new('RGB',(1536,414),'white');d=ImageDraw.Draw(panel)
    for i,(label,path) in enumerate([('Reference',r['target']),('Input',r['input']),('Old CFG1',OUT/r['id']/'current.png'),('New CFG1',OUT/r['id']/'new.png')]):
        panel.paste(Image.open(path).convert('RGB').resize((384,384)),(i*384,0));d.text((i*384+5,391),label,fill='black')
    panel.save(OUT/('example_'+Path(texture).stem+'.jpg'),quality=97)
page=OUT/'index.html';text=page.read_text(encoding='utf-8');text=text.replace('<h1>250素材：新旧模型CFG1对照</h1>','<h1>250素材：新旧模型CFG1对照</h1><p>'+html.escape(headline)+'</p><p>'+decision+'</p><a href="'+rp.as_uri()+'">完整报告</a>');page.write_text(text,encoding='utf-8')
class Check(HTMLParser):
    def __init__(self):super().__init__();self.images=0
    def handle_starttag(self,tag,attrs):
        if tag=='img':self.images+=1
        for k,v in attrs:
            if k in ['href','src']:
                u=urlparse(v);path=Path(unquote(u.path).lstrip('/')) if u.scheme=='file' else OUT/unquote(v)
                assert path.is_file(),v
c=Check();c.feed(text);assert c.images==1000
m['visual_review_pending']=False;write(OUT/'summary.json',m)
write(OUT/'completion.json',dict(status='completed',quality_accepted=False,improvement_supported=True,outputs=500,visual_review_cases=15,all_gallery_links_verified=True,images=1000,report_sha256=sha(rp),gallery_sha256=sha(page)))
write(OUT/'execution.json',dict(status='completed',stage='done',outputs=500));write(OUT/'agent_handoff.json',dict(status='completed',remaining=[],report=str(rp)))
a=ROOT/'AGENTS.md';text=a.read_text(encoding='utf-8');text=text.replace('# Project training conventions\n','# Project training conventions\n\n- Full CFG1 material evaluation complete (2026-11-12): `docs/all_materials_cfg1_20261112.md`;500 fresh matched outputs verified,8 probe reproductions exact. New/old visible MSE-20.98%, all-damage-12.01%;215/250 better than old,245/250 better than input,214 numeric passes.15 local visual checks show residual wear/grid artifacts/structure errors; not full quality acceptance or real-pipeline validation. No training/promotion. Frozen CFG7.5 failure preserved.\n',1);a.write_text(text,encoding='utf-8')
state=ROOT/'docs/research_mainline.json';d=read(state);d['all_materials_cfg1_evaluation']=dict(status='completed',report='docs/all_materials_cfg1_20261112.md',quality_accepted=False,improvement_supported=True,outputs=500,new_better_than_old=215);write(state,d)
print(headline)
