"""Publish the additional200 and a shared entry point for the three A batches."""
from scripts.evaluation.more200_own import *
import re
def main():
 assert read(OUT/'verification.json')['photos']==200
 review=dict(input_scope='All240 input thumbnails reviewed before inference;200 fixed. No pixel annotations.',output_scope='Full comparisons P015,P027,P033,P048,P095,P101 and P048 detail. Selected output review only; no full200 visual certification.',findings={
 'P015':'Large dark discoloration and broad peripheral wear remain; partial thin-line selection only.',
 'P027':'Fading and broad left wear remain; garment folds and photograph boundary selected.',
 'P033':'Fading and speckled stains remain; selection includes hair and paper boundary.',
 'P048':'Thick white upper-right flake and broad wear remain. Fine selected scratches change locally, A visually close to Telea.',
 'P095':'Mostly outer oval edge selected; little visible improvement in interior marks.',
 'P101':'Some selected lines reduced but central face-crossing line and bottom broad peeling remain; normal clothing edges also selected.'},conclusion='All200 processed with own A; omission and false-edit risks persist. No success-rate claim.',manual_masks=False,default_changed=False)
 write(OUT/'visual_review.json',review)
 html=(OUT/'index.html').read_text(encoding='utf-8')
 nav='<section><h2>快速查看</h2><p><a href="P048/comparison.jpg">厚白斑人像</a> · <a href="P101/comparison.jpg">暗裂痕与剥落</a> · <a href="P027/comparison.jpg">褪色磨损</a> · <a href="../own_A_batches_20261102.html">三批500张目录</a></p><p>每组10张总览：'+ ' · '.join(f'<a href="overview_{i:03d}.jpg">第{i}–{i+9}张</a>' for i in range(1,201,10))+'</p><p>全部200张经过文件和选区检查，视觉仅抽查；不代表质量合格。数据为弱标签，近重复筛查不是完全独立性保证。</p></section>'
 html=html.replace('<article>',nav+'<article>',1);(OUT/'index.html').write_text(html,encoding='utf-8')
 batches=[('more200_own_A_20261102',200,'本次新增200张'),('more150_own_A_20261102',150,'第二批150张'),('expanded_real150_own_A_20261102',150,'第一批150张')]
 cards=[]
 for folder,n,label in batches:
  f=OUT.parent/folder;assert len(read(f/'results.json'))==n;assert (f/'index.html').is_file()
  cards.append(f'<article><h2><a href="{folder}/index.html">{label}</a></h2><p>原图、自动选区、修复对比、局部和原尺寸结果</p><a href="{folder}/overview_001.jpg"><img src="{folder}/overview_001.jpg" alt="前10张总览" style="width:220px;height:260px;object-fit:cover;object-position:top"></a></article>')
 catalog=OUT.parent/'own_A_batches_20261102.html'
 catalog.write_text('<!doctype html><meta charset="utf-8"><title>我们模型A · 500张修复目录</title><style>body{max-width:1100px;margin:auto;padding:30px;font:17px/1.7 system-ui;background:#f5f4ef}main{display:flex;gap:24px;flex-wrap:wrap}article{background:white;padding:22px;flex:1;min-width:230px}a{color:#17614b}</style><h1>我们模型A · 三批500张</h1><p>自动检测选区 → Telea初填 → 项目训练的A模型修正。无人工补画。500是处理文件数量，不是完全独立的场景数，也不是修复成功数。视觉输出仅抽查，完整检查范围见各批visual_review.json。</p><main>'+''.join(cards)+'</main>',encoding='utf-8')
 refs=re.findall(r'(?:src|href)="([^"]+)"',html);assert all((OUT/x).is_file() for x in refs)
 catalog_refs=re.findall(r'(?:src|href)="([^"]+)"',catalog.read_text(encoding='utf-8'));assert all((OUT.parent/x).is_file() for x in catalog_refs)
 v=read(OUT/'verification.json');v.update(html_local_references=len(refs),catalog_local_references=len(catalog_refs));write(OUT/'verification.json',v)
 done=read(OUT/'completion.json');done.update(directory=OUT.relative_to(ROOT).as_posix(),visual_review=review['output_scope'],content_counts=read(OUT/'selection.json')['content_counts'],verification='passed',cumulative_own_A_photos_this_expansion=500,independent_blind_test=False);write(OUT/'completion.json',done)
 doc=ROOT/'docs/scratch_detector_iteration.json';state=read(doc);state['latest_additional_own_model_batch']=done;write(doc,state)
 with (ROOT/'docs/scratch_detection.md').open('a',encoding='utf-8') as f:
  f.write('\n\n## 2026-11-02 再补200张，A模型累计三批500张\n\n用户再次要求扩样。从240候选原图缩略图中固定200，剔除疑似重复版本、绘画/负片/空白与部分重复工业题材。48建筑、59单人像、22合照、71户外（弱标签）。排除旧50、第一批150、第二批180候选的来源ID及文件哈希，pHash筛查另拦截2例；不能宣称无近重复或独立盲测。未使用test划分。\n\n冻结同一normal_texture_pilot/hard阈值0.1、Telea最长1024输入与seed42 A网络，200张自动检测和A修复完成，无人工掩码/训练/默认变更。结果artifacts/evaluations/more200_own_A_20261102/index.html；三批500目录artifacts/evaluations/own_A_batches_20261102.html。全批阈值掩码、分块覆盖、源/输出哈希、选区外不变性通过；P048旧CPU适配器重放通过。\n\n视觉仅抽查P015/P027/P033/P048/P095/P101全图及P048局部。厚白斑、成片磨损、褪色及面部穿过的长裂痕仍残留，正常衣纹/纸边也会选中。没有成功率或整体优越性结论，500是处理文件数而非完全独立场景数。\n')
 print(json.dumps(done,ensure_ascii=False))
if __name__=='__main__':main()
