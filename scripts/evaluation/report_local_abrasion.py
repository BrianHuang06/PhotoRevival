"""Publish inspected repair outcomes, preserving all earlier decisions and defaults."""
from pathlib import Path
import json,shutil,html,os
from scripts.evaluation import evaluate_local_abrasion as ev

ROOT,OUT,exp=ev.ROOT,ev.OUT,ev.exp
read,write,sha=ev.read,ev.write,ev.sha


def main():
    assert not (OUT/'completion.json').exists()
    v=read(OUT/'verification.json');assert v['status']=='passed'
    visual=read(OUT/'visual_review.json');num=read(OUT/'numeric_decision.json');summary=read(OUT/'summary.json');p=exp.frozen()
    q=num['decisions']['0.95'];qualified=q['all_numeric_checks_pass'] and visual['real_gain_qualified']
    decision=dict(status='qualified_small_pilot_pending_independent_confirmation' if qualified else 'completed_not_qualified_for_promotion',
        primary_threshold=.95,primary_numeric=q,secondary_numeric=num['decisions']['0.8'],visual_review=visual,
        matched_budget=dict(initialization=p['init']['checkpoint'],updates_per_arm=1280,control='immutable prior expanded endpoint, reused',new_arm='320texture substitutions+960identical old jobs',failed_attempt_updates=320,successful_new_updates=1280),
        data_geometry='Photo backgrounds stay native512. Texture JPEGs are draft-decoded and reduced to longest1024, then locally cropped without shrinking the whole material into a small patch. This is working-scale texture detail, not originalJPEGpixel scale.',
        control_scope='Same initialization, optimizer, seed, update budget and jobs. Replacement changes both damage appearance and point exposure; not an isolated density/shape/opacity causal attribution.',
        caveats=['One training order;12previously observed development backgrounds and3historicalreal portraits, not a new blind test.','Shared250texture pool between train/development; photo sources disjoint, not an unseen-texture test.','Partial background uncertainty retained; scores and no-injection labels are not real human ground truth.','Known visible-mask Telea on pure wear was worse on average than input before training; identifying all visible damage is not sufficient for repair quality.','Fixed .95 primary and .8 secondary; no post-view threshold selection.','Original/current/new model evaluated synthetically. Real photos reuse current control outputs and add new endpoint only.'],
        training_updates=1280,extra_failed_attempt_updates=320,product_default_changed=False,automatic_followup=False,
        next_action=visual['next_action'])
    write(OUT/'decision.json',decision)
    sections=[]
    for t in ['0.95','0.8']:
        table='<table><tr><th>检查项</th><th>原配方</th><th>新增局部磨损</th><th>不修复</th></tr>'
        for name,label in [('wear_only','纯磨损'),('wear_with_line','磨损＋长划痕'),('point_mixed','原碎斑/混合样本'),('line','原线状样本'),('clean','未加损伤底图')]:
            c=summary['control'][t][name]['macro'];a=summary['abrasion'][t][name]['macro']
            table+=f'<tr><td>{label}</td><td>{c["full_mse"]:.4f}</td><td>{a["full_mse"]:.4f}</td><td>{a["full_input_mse"]:.4f}</td></tr>'
        sections.append(f'<section><h2>阈值 {t}：来源等权整图误差（越低越好）</h2>'+table+'</table><p>纯磨损改善来源：'+str(num['decisions'][t]['improving_sources'])+'/12。每项先按来源汇总，再取均值；区域误差和检测解释量保存在 summary.json。</p></section>')
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>局部纹理磨损训练对照</title><style>body{max-width:1320px;margin:32px auto;padding:0 20px;background:#faf9f6;color:#253443;font:17px/1.7 system-ui}section{background:white;padding:22px;margin:24px 0}img{max-width:100%}td,th{padding:8px 18px;text-align:left;border-bottom:1px solid #ddd}h1{font-size:30px}a{color:#175c7e}</style><h1>局部纹理磨损：同起点、同预算训练对照</h1>'
    page+='<p><strong>'+html.escape(visual['conclusion'])+'</strong></p><p>原配方与新增组均从同一原生512模型开始，各1280步。原配方复用核验过的终点；新增组替换320个损伤位置，其余960个输入与标签保持逐项一致。主阈值0.95，0.8只作预定次要比较。</p>'
    page+='<p>'+html.escape(decision['data_geometry'])+'</p><p>第一次训练在320步后因进度文件重复创建中止，未保存终点；修正记录方式后从同一起点完整重跑。下列结果只使用成功的1280步终点。</p>'+''.join(sections)
    page+='<section><h2>真实照片：整体效果与保真</h2><p>三张照片均无干净参考，以下是助手非盲目视意见；不计算真实修复率或准确率。</p>'
    for entry in p['real']:
        key=entry['key'];page+='<h3>'+key+'</h3><p>'+html.escape(visual['real'][key])+'</p>'
        page+=f'<img loading="lazy" src="real/{key}/full_0.95.png">'
        if key=='damaged_obvious_000803':
            page+=f'<img loading="lazy" src="real/{key}/left_0.95.png"><img loading="lazy" src="real/{key}/face_0.95.png">'
        page+=f'<p><a href="real/{key}/full_0.8.png">预定0.8整图对照</a> · <a href="real/{key}/abrasion_0.95.png">新配方原尺寸结果</a></p>'
    page+='</section><section><h2>固定合成样本对照</h2><p>'+html.escape(visual['synthetic_summary'])+'</p>'
    for key in read(OUT/'evaluation_complete.json')['example_keys']:
        page+=f'<details><summary>{key}</summary><img loading="lazy" src="examples/{key}/comparison.png">'
        if (OUT/'examples'/key/'detail.png').exists():
            page+=f'<p>放大训练前冻结的第一个纹理放置区域。</p><img loading="lazy" src="examples/{key}/detail.png">'
        page+='</details>'
    page+='</section><p>'+html.escape(visual['next_action'])+'</p><ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in decision['caveats'])+'</ul></html>'
    (OUT/'index.html').write_text(page,encoding='utf8')
    from html.parser import HTMLParser
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for name,value in attrs:
                if name in ('src','href'):assert (OUT/value).is_file(),value
    Links().feed(page)
    statepath=ROOT/'docs/scratch_detector_iteration.json';timeline=ROOT/'docs/scratch_detection.md'
    for source in [statepath,timeline]:shutil.copy2(source,OUT/('before_delivery_'+source.name))
    state=read(statepath);rel=exp.base.rel(OUT)
    record=dict(id=OUT.name,status=decision['status'],completed_date='2026-10-29',report=rel+'/index.html',decision_record=rel+'/decision.json',verification=rel+'/verification.json',training_updates=1280,extra_failed_attempt_updates=320,reused_control_updates=1280,product_default_changed=False,
        retained_checkpoint=rel+'/abrasion/endpoint.pt',checkpoint_sha256=sha(OUT/'abrasion/endpoint.pt'))
    state['latest_repair_first_pilot']=record
    state['last_completed_diagnostic']=record
    state['repair_first_priority'].update(status=decision['status'],evidence=rel+'/decision.json',reason=visual['conclusion'],next_action=visual['next_action'])
    statepath.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    with timeline.open('a',encoding='utf8') as f:
        f.write('\n\n## 2026-10-29：局部纹理磨损同预算训练小试\n\n'+visual['conclusion']+'\n\n同一original512起点、同一优化器/种子/1280步；对照复用此前expanded终点。新组替换320个损伤槽位，960个输入/标签与原对照逐项完全相同。素材全250池随机2–3个，保留RGB；工作最长1024的纹理局部裁块放入80–192像素区域，12像素空间边缘衰减。缩小整张素材的初稿只审计，未训练。\n\n')
        for t in ['0.95','0.8']:
            z=num['decisions'][t];f.write(f'阈值{t}：纯磨损整图MSE原配方{z["control_full_mse"]:.6f}→新配方{z["candidate_full_mse"]:.6f}，不修复{z["no_repair_mse"]:.6f}，改善来源{z["improving_sources"]}/12；数值门槛通过={z["all_numeric_checks_pass"]}。\n\n')
        f.write('三张历史真实照片观察：'+json.dumps(visual['real'],ensure_ascii=False)+'\n\n'+visual['next_action']+'\n\n训练首次因进度日志create-only重复写入在320步中止，未存模型；失败目录保留。新目录修正日志路径后完整1280步、零跳过更新。720条合成输出与6张真实输出回放核验；96条旧点/混合输出与历史记录完全一致。无新真实标注，无生产默认变更。证据：`'+rel+'/index.html`、`decision.json`、`verification.json`。\n')
    bytes_used=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file());assert bytes_used<p['resources']['max_new_bytes']
    write(OUT/'completion.json',dict(status='completed_verified',decision_sha256=sha(OUT/'decision.json'),visual_review_sha256=sha(OUT/'visual_review.json'),verification_sha256=sha(OUT/'verification.json'),report_sha256=sha(OUT/'index.html'),reporter_sha256=sha(Path(__file__)),artifact_bytes_before_completion=bytes_used,html_local_resources_valid=True,product_default_changed=False))
    print(json.dumps(record,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
