"""Publish the observed scope and findings without quality-rate claims."""
from scripts.evaluation.repair_expanded150_own import ROOT,OUT,read,write
import re
review=dict(scope='Selected comparisons/details E002,E012,E034,E047,E068,E102,E122,E135; E047 display-only hand crop; E031-E040 overview. Not all150 visually inspected this run.',findings={
 'E047':'A/Telea leave a shallower right dark crack than LaMa in the inspected crop, but remnants remain. A is visually close to Telea; this does not isolate an incremental gain from the learned head. Hand support also includes normal bright details; selected texture is smoothed, so no hand-safety claim.',
 'E034':'Broad abrasion/thick white spot omitted by fixed detector remain in own-model output.',
 'E002_E012':'Normal seams/writing still altered; A does not reverse detector errors.',
 'E068_E102':'Bright clothing folds and collar/lapel boundaries still changed.',
 'E122_E135':'Normal scene structures/branches still selected and altered.'},conclusion='Own model successfully executed on all150; no blanket superiority or quality pass. Important detection and repair failures remain.',manual_masks=False,default_changed=False)
write(OUT/'visual_review.json',review)
done=read(OUT/'completion.json');done['visual_review']=review['scope'];done['verification']='passed; verification.json';write(OUT/'completion.json',done)
html=(OUT/'index.html').read_text(encoding='utf-8')
intro='<section><h2>重点对照</h2><p>150张均已用A模型修复并通过文件和选区外不变性检查；视觉仅抽查，不代表全部质量合格。A与Telea在抽查中较接近，不能把组合效果全部归因于A网络。</p><p><a href="E047/detail.jpg">合照暗裂痕</a> · <a href="E047/hand_review.jpg">同照片手部</a> · <a href="E034/comparison.jpg">大片磨损残留</a> · <a href="E012/detail.jpg">文字误修</a></p><p>'+ ' · '.join(f'<a href="overview_{i:03d}.jpg">{i}–{i+9}总览</a>' for i in range(1,151,10))+'</p></section>'
html=html.replace('<article>',intro+'<article>',1);(OUT/'index.html').write_text(html,encoding='utf-8')
refs=re.findall(r'(?:src|href)="([^"]+)"',html);assert all((OUT/x).is_file() for x in refs)
v=read(OUT/'verification.json');v['local_html_links_verified']=len(refs);write(OUT/'verification.json',v)
doc=ROOT/'docs/scratch_detector_iteration.json';state=read(doc);state['latest_own_model_full_pipeline']=dict(directory=OUT.relative_to(ROOT).as_posix(),**done);write(doc,state)
with (ROOT/'docs/scratch_detection.md').open('a',encoding='utf-8') as f:
 f.write('\n\n## 2026-11-02 同150张使用自己的A修复模型\n\n用户指定用自己的模型修复，执行原seed42的Telea residual A（1500步权重，SHA cf6dd160a33ca1232304a12d13c2fa110a0c2971319a21a1942e2350b0d596d0），150张全部完成。结果：artifacts/evaluations/expanded_real150_own_A_20261102/index.html。复用上轮自动掩码和Telea输入，原尺寸512块、64上下文、384核心，只写回原掩码。这里的Telea是上一轮最长边1024后映回原尺寸的缓存，与旧A原尺寸Telea实验的输入尺度不同，不能混算历史指标。没有训练、手工掩码或默认切换。\n\n150结果文件/源/权重哈希及选区外不变性通过；E034用旧CPU适配器重放与GPU保存结果逐像素一致。抽查8例及E031–E040总览、E047手部，非全150视觉质量认证。E047暗裂痕比LaMa浅但仍残留，A视觉上接近Telea，不能将全部改善归因于A；手部选区仍改变纹理。E034大片磨损漏检、E012文字误修、E068/E102衣纹衣领误修仍存在。详细范围见visual_review.json。\n')
print('Published own-model150 gallery and review; all links verified')
