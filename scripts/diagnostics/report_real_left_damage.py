"""Verify cached single-photo diagnostic and record its limited conclusions."""
from pathlib import Path
import hashlib
import html
import json
import shutil
import cv2
import numpy as np
from PIL import Image
from scripts.diagnostics.inspect_real_left_damage import ROOT, OUT, PRIOR, REGIONS, THRESHOLDS


def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def main():
    assert not (OUT/'completion.json').exists()
    p=read(OUT/'protocol.json'); r=read(OUT/'results.json')
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text()
    assert sha(ROOT/'scripts/diagnostics/inspect_real_left_damage.py')==p['script_sha256']
    x=np.array(Image.open(PRIOR/'damaged_obvious_000803/input.png'))
    assert sha(PRIOR/'damaged_obvious_000803/input.png')==p['input_sha256']
    checked=0
    for arm in ['expanded','original']:
        score=np.load(OUT/f'{arm}_scores.npz')['score']
        assert score.shape==x.shape[:2] and score.dtype==np.float32 and np.isfinite(score).all()
        row=next(a for a in r['records'] if a['arm']==arm)
        for t in THRESHOLDS:
            mask=np.array(Image.open(OUT/f'{arm}_mask_{t}.png'))
            restored=np.array(Image.open(OUT/f'{arm}_restored_{t}.png'))
            assert np.array_equal(mask,(score>=t).astype(np.uint8)*255)
            assert np.array_equal(restored,cv2.inpaint(x,mask,3,cv2.INPAINT_TELEA))
            assert np.array_equal(restored[mask==0],x[mask==0])
            stats=next(a for a in row['thresholds'] if a['threshold']==t)
            assert stats['full_mask_pixels']==int((mask>0).sum())
            for name,(a,b,c,d) in REGIONS.items():
                area=mask[b:d,a:c]>0
                assert stats['regions'][name]['mask_pixels']==int(area.sum())
                assert stats['regions'][name]['mask_fraction']==float(area.mean())
            checked+=1
    findings = {
        'conclusion':'主要瓶颈是对左侧密集磨损的响应不足。降低全局阈值未解决左侧破损，反而使脸部与右侧出现明显填补色块。',
        'established':[
            '整张816×1024图按6个512块覆盖，每个像素至少被一个块处理；未裁掉左侧。',
            '当前模型左侧观察窗在0.8只选中54/199680像素；0.01也只选中3188像素（1.60%），大片可见亮磨损仍在。',
            '0.01下，拼接前任一分块选中的左窗像素占1.80%，拼接后1.60%；拼接无法解释主要漏检。',
            '0.01下脸部观察窗有36.55%被选中，实际Telea出现明显色块；0.05已可见局部涂抹。',
            '共同起点original512对左侧也响应很弱，0.01仅选中左窗0.65%；扩充模型未解决原有失败。'],
        'visual_review':{
            'expanded_left':'0.8、0.39几乎不改变主要磨损；0.05、0.01多处理少量边缘/碎痕，但大块白色磨损仍在。',
            'expanded_face':'0.05已在脸颊和鼻嘴附近生成局部平滑块，0.01形成明显大块伪影；不能作为可用修复。',
            'expanded_full':'左侧主要破损保留，右侧人像/背景填补范围大幅扩大；整图效果退步。',
            'original_left_face':'原始模型在低阈值下更少改动脸部，左侧磨损同样基本保留，不能作为修好此图的替代。'},
        'mechanism_hypothesis':'当前训练明确正例以合成细线、小尺寸锯齿碎斑/颗粒斑为主；未注入背景保持原模型软响应。与真实密集磨损的外观差异和原模型低响应可能限制迁移，但本次没有消融实验，不能断定某个损失项或数据因素是唯一原因。',
        'code_evidence':['scripts/data/build_native_point_mixed_v2.py:98','scripts/data/build_native_point_mixed_v2.py:264','scripts/training/pilot_native_point_coverage.py:152'],
        'unresolved':'没有准确的真实磨损掩码与干净目标，尚不能判断正确定位后的修复上限，也不能把低阈值色块全归因于修复器本身。',
        'next_action':'停止对此图继续全局降阈值。后续优先检验针对密集真实磨损的检测改进，并同时检查脸部保真与整体修复；新实验需先核对已有相关失败，不自动训练。',
        'scope':'单张历史照片、两套冻结模型、固定6档诊断响应；非盲测试，不选择产品阈值。区域面积不是破损召回率，分数未经概率校准。没有新增像素标注。',
        'product_default_changed':False,'training_updates':0,
        'execution_note':'第一次回放未设置与前次一致的数值选项，0.8掩码相差1像素后立即停止；失败脚本/输出保留。新目录按原确定性/TF32配置重跑，0.8/0.95掩码和修复输出完全一致。',
        'model_tile_calls':{'failed_attempt':6,'verified_attempt':12,'total_this_task':18}}
    write(OUT/'findings.json',findings)
    row=r['records'][0]
    table=''
    for item in row['thresholds']:
        regs=item['regions']
        table+=f'<tr><td>{item["threshold"]}</td><td>{regs["left"]["mask_fraction"]:.2%}</td><td>{regs["face"]["mask_fraction"]:.2%}</td><td>{regs["left"]["raw_any_tile_fraction"]:.2%}</td></tr>'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>左侧磨损漏修诊断</title><style>body{max-width:1240px;margin:32px auto;padding:0 20px;font:17px/1.7 system-ui;color:#263342;background:#faf9f6}img{max-width:100%}section{padding:20px;background:white;margin:20px 0}td,th{padding:8px 16px;border-bottom:1px solid #ccc;text-align:left}h1{font-size:28px}</style><h1>左侧磨损为什么没修掉</h1>'''
    page+='<p><strong>'+html.escape(findings['conclusion'])+'</strong></p><p>'+html.escape(findings['scope'])+'</p>'
    page+='<ul>'+''.join('<li>'+html.escape(a)+'</li>' for a in findings['established'])+'</ul>'
    page+='<table><tr><th>诊断阈值</th><th>左侧观察窗选中比例</th><th>脸部观察窗选中比例</th><th>左窗分块拼接前任一块选中比例</th></tr>'+table+'</table><p>观察窗包含破损与背景，上表不是准确率或召回率。分块前任一块响应是拼接影响的诊断，不是新推理方案。</p>'
    for title,file in [('左侧实际修复：破损主体仍保留','expanded_left_repairs.png'),('脸部实际修复：低阈值产生明显色块','expanded_face_repairs.png'),('整图修复对照','expanded_full.png'),('左侧检测区域（红色）','expanded_left_overlays.png'),('原始模型左侧对照','original_left_repairs.png'),('原始模型脸部对照','original_face_repairs.png')]:
        page+=f'<section><h2>{title}</h2><img src="{file}" alt="{title}"></section>'
    page+='<p>'+html.escape(findings['mechanism_hypothesis'])+'</p><p>'+html.escape(findings['unresolved'])+'</p><p>'+html.escape(findings['next_action'])+'</p><details><summary>复现检查</summary>'+html.escape(findings['execution_note'])+'</details></html>'
    (OUT/'index.html').write_text(page,encoding='utf8')
    from html.parser import HTMLParser
    class CheckLinks(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for name,value in attrs:
                if name in ('src','href'): assert (OUT/value).is_file()
    CheckLinks().feed(page)
    statepath=ROOT/'docs/scratch_detector_iteration.json'; timeline=ROOT/'docs/scratch_detection.md'
    for source in [statepath,timeline]: shutil.copy2(source,OUT/('before_'+source.name))
    state=read(statepath); rel=OUT.relative_to(ROOT).as_posix()
    state['last_completed_diagnostic']=dict(id=OUT.name,status='completed_verified_real_response_failure',completed_date='2026-10-29',
        report=rel+'/index.html',decision_record=rel+'/findings.json',verification=rel+'/verification.json',
        real_photos=1,model_inference_calls=18,successful_model_inference_calls=12,training_updates=0,product_default_changed=False)
    state['repair_first_priority'].update(status='real_dense_abrasion_response_failure_prioritized',evidence=rel+'/findings.json',
        reason=findings['conclusion'],preferred_research_comparator_scope='expanded@0.95 retained only as low-edit comparator; not a solution to real dense abrasion.',next_action=findings['next_action'])
    write(statepath,state)
    with timeline.open('a',encoding='utf8') as f:
        f.write('\n\n## 2026-10-29：用户指出左侧大片磨损后的响应诊断\n\n'+findings['conclusion']+'\n\n'+''.join(a+' ' for a in findings['established'])+'\n\n'+findings['mechanism_hypothesis']+'\n\n'+findings['unresolved']+' '+findings['scope']+'\n\n'+findings['execution_note']+' 本次共18次分块推理（失败6、成功12），无训练、无默认替换。证据：`'+rel+'/index.html`、`findings.json`、`verification.json`。\n')
    write(OUT/'verification.json',dict(status='passed',cached_mask_and_repair_replays=checked,prior_expanded_08_095_exact=True,
        region_counts_recomputed=True,all_pixels_tile_covered=True,html_local_resources_exist=True,
        inspected_boards=['expanded_left_repairs.png','expanded_face_repairs.png','expanded_left_overlays.png','expanded_full.png','original_left_repairs.png','original_face_repairs.png'],
        scope='Assistant nonblind visual inspection. No image-based accuracy claim.',
        png_sha256={f.name:sha(f) for f in OUT.glob('*.png')}))
    assert sum(f.stat().st_size for f in OUT.iterdir())<50000000
    write(OUT/'completion.json',dict(status='completed',findings_sha256=sha(OUT/'findings.json'),verification_sha256=sha(OUT/'verification.json'),report='index.html',finalizer_sha256=sha(Path(__file__))))
    print('Verified 12 exact cached repair replays; report and project state updated.')


if __name__=='__main__': main()
