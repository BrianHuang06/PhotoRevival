"""Record actual input screening and output-review scope for additional150."""
from scripts.evaluation.more150_own import *
import re
def main():
 assert read(OUT/'verification.json')['photos']==150
 review=dict(input_review='All180 input thumbnails inspected before outputs;150 retained. This is source screening only, no mask annotation.',output_review='Selected full comparisons N009,N024,N025,N052,N063,N089,N100; details N024,N025. Not exhaustive visual QA of all150.',findings={
 'N009':'Little selection and little visible change; do not label this a successful repair.',
 'N024':'Face/cheek and lip-adjacent points selected and smoothed; requires scrutiny, no normal-skin ground truth or face-safety claim.',
 'N025':'Some right-side fine scratches reduced but lower-right line has broken residuals; broad wear remains.',
 'N052':'Some dark line across forehead reduced, long background lines remain; hand is also selected, not certified safe.',
 'N063':'Changes limited; spots/discoloration remain.',
 'N089':'Large bright degraded area on left remains; local scratch route does not correct it.',
 'N100':'Fine scratches partly reduced, broad edge wear remains; clothing boundary selected.'},conclusion='Own-model batch complete; mixed partial improvements and substantial residual defects. No success-rate claim or promotion.',manual_masks=False,default_changed=False)
 write(OUT/'visual_review.json',review)
 html=(OUT/'index.html').read_text(encoding='utf-8')
 nav='<section><h2>快速查看</h2><p><a href="N025/comparison.jpg">磨损人像</a> · <a href="N052/comparison.jpg">暗裂痕人像</a> · <a href="N024/detail.jpg">面部局部检查</a> · <a href="N089/comparison.jpg">成片发白残留</a></p><p>每组10张总览：'+ ' · '.join(f'<a href="overview_{i:03d}.jpg">第{i}–{i+9}张</a>' for i in range(1,151,10))+'</p><p>全部150张已处理并经过文件/选区检查；视觉输出仅抽查，未给出修复成功率。感知哈希筛查没有额外拦截候选，输入目视仍发现疑似同照片版本并剔除；不能宣称彻底去重。</p></section>'
 html=html.replace('<article>',nav+'<article>',1);(OUT/'index.html').write_text(html,encoding='utf-8')
 refs=re.findall(r'(?:src|href)="([^"]+)"',html);assert all((OUT/x).is_file() for x in refs)
 v=read(OUT/'verification.json');v['html_local_references']=len(refs);write(OUT/'verification.json',v)
 done=read(OUT/'completion.json');s=read(OUT/'selection.json');done.update(visual_review=review['output_review'],content_counts=s['content_counts'],verification='passed',directory=OUT.relative_to(ROOT).as_posix(),cumulative_own_A_photos_this_expansion=300,independent_blind_test=False);write(OUT/'completion.json',done)
 doc=ROOT/'docs/scratch_detector_iteration.json';state=read(doc);state['latest_additional_own_model_batch']=done;write(doc,state)
 with (ROOT/'docs/scratch_detection.md').open('a',encoding='utf-8') as f:
  f.write('\n\n## 2026-11-02 再补150张，继续自己的A模型\n\n用户要求再多选照片：从180张非test破损弱标签候选，先查看全部原图缩略图，排除绘画、空白、疑似旧照片版本及部分重复题材后，固定150张。39建筑、36单人像、27合照、37户外、11室内。已排除旧50+150的来源ID和文件哈希；pHash全图/中心裁剪/镜像阈值6未新增拦截，目视仍找到疑似近重复，故不能声称完全独立。\n\nnormal_texture_pilot/hard阈值0.1原图分块检测，Telea最长1024初填后接原seed42 A修复网络，150张全部完成；不使用人工掩码，不训练，不切换默认。完整结果在artifacts/evaluations/more150_own_A_20261102/index.html，N编号沿用候选所以有空缺。原图/选区/Telea/A全图与局部、原尺寸PNG均保留。全批文件哈希、掩码阈值、原图覆盖、选区外不变性与A修正边界验证，N025旧CPU适配器重放验证通过。\n\n视觉输出只抽查N009/N024/N025/N052/N063/N089/N100及两例细节，非150张质量认证。细划痕局部改善但断续残留、大片磨损和成片发白未解决；N024面部细点和N052手部也有选择，不能证明正常细节安全。无真值、不报告成功率。此次扩样两批共完成300张A修复，仍保留历史暴露和近重复局限。\n')
 print(json.dumps(done,ensure_ascii=False))
if __name__=='__main__':main()
