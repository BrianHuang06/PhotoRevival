"""Post-hoc localization only: do not change masks, thresholds or pilot gates."""
from __future__ import annotations
import io
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scripts.diagnostics import evaluate_paired_outside_pilot as e


def main():
    p=e.train.frozen(); records=e.read(e.OUT/'records.json'); controls=[]; overlaps=[]
    for r in records:
        c=r['case']
        with np.load(e.OUT/'masks'/(c['id']+'.npz')) as z:
            a,b,y=z['control_selected'],z['paired_selected'],z['truth']
            if c['dataset']=='r0_controls':
                controls.append(dict(source_id=c['source_id'],control_pixels=int(a.sum()),paired_pixels=int(b.sum()),
                    added_pixels=int((b & ~a).sum()),removed_pixels=int((a & ~b).sum()),
                    control_mse=r['variants']['control']['selected']['repair']['whole_mse'],
                    paired_mse=r['variants']['paired']['selected']['repair']['whole_mse']))
            elif c['dataset']=='r2_withheld':
                overlaps.append(dict(id=c['id'],source_id=c['source_id'],width=c['width'],delta=c['delta'],polarity=c['polarity'],
                    truth_pixels=int(y.sum()),lost_tp=int((a & ~b & y).sum()),gained_tp=int((b & ~a & y).sum())))
    r2=[r for r in records if r['case']['dataset']=='r2_withheld']
    by_width={str(w):{arm:e.aggregate([r for r in r2 if r['case']['width']==w],arm,'selected') for arm in e.ARMS} for w in (1,2)}
    increments={r['source_id']:r['paired_mse']-r['control_mse'] for r in controls}
    total_increment=sum(increments.values()); largest=max(increments,key=increments.get)
    note=dict(status='posthoc_diagnostic_not_a_new_pass',created_utc=e.base.now(),script_sha256=e.sha(__file__),
        main_decision_unchanged=e.read(e.OUT/'decision.json')['status'],controls=controls,
        control_total_pixels=12*512*512,control_selected=sum(r['control_pixels'] for r in controls),paired_selected=sum(r['paired_pixels'] for r in controls),
        largest_control_increment_source=largest,largest_share_of_control_error_increment=increments[largest]/total_increment,
        r2_by_width=by_width,r2_overlaps=overlaps,
        interpretation=['支持外约束得到实际细弱修复收益；统一高阈值同时牺牲召回，不能只看其低误改。',
            '未注入底图仅少数选中像素导致保护失败，绝对全图误差很小；这些像素未有人证正常标签。保留原门槛不事后放宽。',
            'R2退步必须按宽度/对比度与丢失的原正确检出核查；区域外损失也会通过共享权重改变区域内预测。',
            '本轮只有一个训练顺序。改善值得保留，但还没有同时满足检出与底图改动约束。'],
        next_experiment_brief=dict(status='diagnostic_required_before_more_training',
            question='冻结旧检测器作保留参照，能否保护其已检出的可见合成划痕和未注入底图响应，同时保留本轮修复收益？',
            next_step='先在训练来源上核查旧模型对可见注入的可保留TP，以及底图响应参照；比较新损失与保留项的梯度/区域影响，再冻结单项同预算小试。',
            constraints='旧模型预测仅作行为参照，不是新增真实真值；不把R2开发病例移入训练；不直接改本轮阈值/权重追过线。',
            training_started=False))
    e.write('posthoc_tradeoffs.json',note)
    # Largest control increment selected after results; crop is explicitly diagnostic.
    r=next(r for r in records if r['case']['dataset']=='r0_controls' and r['case']['source_id']==largest)
    x,clean,y,ig,regions=e.inputs(r['case'],p)
    with np.load(e.OUT/'masks'/(r['case']['id']+'.npz')) as z: a,b=z['control_selected'],z['paired_selected']
    ys,xs=np.nonzero(b & ~a); cx,cy=int(xs[0]),int(ys[0]); left=max(0,min(448,cx-32)); top=max(0,min(448,cy-32))
    result=e.base.repair(x,b)
    panels=[('底图64×64局部（放大）',x),('新增选区（红）',e.base.overlay(x,b & ~a,(255,30,30))),('候选Telea结果',result)]
    canvas=Image.new('RGB',(1152,420),(24,29,28)); draw=ImageDraw.Draw(canvas); font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    for i,(label,im) in enumerate(panels):
        draw.text((i*384+6,5),label,font=font,fill='white')
        canvas.paste(Image.fromarray(im[top:top+64,left:left+64]).resize((384,384),Image.Resampling.NEAREST),(i*384,36))
    stream=io.BytesIO(); canvas.save(stream,format='PNG'); e.save_bytes('posthoc_control_crop.png',stream.getvalue())
    print('WIDTH RECALL', {w:{a:v[a]['source_macro_recall'] for a in e.ARMS} for w,v in by_width.items()})
    print('CONTROL',note['control_selected'],note['paired_selected'],largest,note['largest_share_of_control_error_increment'])


if __name__=='__main__': main()
