"""Joint, non-cherry-picked conclusion for both no-Telea training phases."""
from pathlib import Path
import sys,html
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from photo_revival.wide_gate_research import OUT,PARENT,read,write
from photo_revival.wide_repair_research import PREV,BAL
from scripts.evaluation.evaluate_lama_preserve_20261104 import rgb
from scripts.evaluation.evaluate_artefact_current import board
from scripts.evaluation.report_wide_repair_20261104 import page

def main():
    first=read(PARENT/'summary.json');second=read(OUT/'summary.json');a=read(PARENT/'selection.json');b=read(OUT/'selection.json');review=read(OUT/'visual_review.json')
    rows=''
    entries=[('上一轮平衡方案',first['real_normal_mae']['balance'],a['groups']['all']['original']['balance'],a['groups']['all']['wide']['balance']),('无Telea首轮保守档',first['real_normal_mae']['new'],a['groups']['all']['original']['preserve'],a['groups']['all']['wide']['preserve']),('追加融合修正档',second['real_normal_mae']['new'],b['groups']['all']['original']['gate'],b['groups']['all']['wide']['gate'])]
    for label,n,o,w in entries:rows+=f'<tr><td>{label}</td><td>{n:.4f}</td><td>{o["damage_mse"]:.1f}</td><td>{w["selected_core_mse"]:.1f}</td></tr>'
    body=f'''<h1>粗划痕无Telea训练：本轮没有达到替换条件</h1><p><strong>完成三档各1200步训练。两阶段展示版本都守住了一部分少涂抹优势，但没有改善粗划痕去除，继续保留上一轮方案。</strong></p>
<p>第一阶段训练两档，按预设规则选保守档作完整对照；发现保真融合混回破损后，再追加一档融合控制训练。两个展示版本各完成同一69张照片、105组自动遮罩的原尺寸修复，未人工补画遮罩，未加温和增强。每阶段核看相同6张重点整图，其余提供图库。</p>
<div class="table"><table><tr><th>版本</th><th>33张真实照片正常区MAE ↓</th><th>原112配对样本破损MSE ↓</th><th>38粗痕配对样本已检出中心MSE ↓</th></tr>{rows}</table></div>
<p>两类检查来自不同数据，不能合成修复成功率。配对来源与本轮训练分离，但此前已检查，追加训练还利用了第一阶段诊断，因此不是盲测。粗痕中心仅约28.4%被自动遮罩覆盖，全部中心和已检出中心指标均在详细报告中保留。</p>
<p>首轮相对上一轮平衡：原破损误差高{-first['original_damage_improvement_vs_balance']:.1%}，已检出粗痕中心误差高{-first['selected_wide_core_improvement_vs_balance']:.1%}。追加档分别高{-second['original_damage_improvement_vs_balance']:.1%}和{-second['selected_wide_core_improvement_vs_balance']:.1%}。不能因为正常区域平均改动变少，就认定修复更好。</p>
<p>原因诊断中，完整合成遮罩下修补网络直接输出的中心MSE约402，而融合原图后约15860；这支持保真融合混回破损是一个限制。追加训练仍未改善实际自动遮罩结果，说明修正尚未成功。男孩衣袖还出现结构损失，因此不升级默认方案。</p>
<p><a href="../wide_repair_20261104/reviewed.html">首轮完整结论</a> · <a href="reviewed.html">融合修正版结论</a> · <a href="index.html">修正版36张历史整图</a> · <a href="validation.html">修正版33张标注照片</a></p>
<p>以下四列：原图 / 上一轮平衡 / 无Telea首轮 / 融合修正版。可以点击查看整张对照。</p>'''
    folder=OUT/'combined';folder.mkdir(exist_ok=True)
    for rid,note in review['cases'].items():
        old=PREV/'images'/rid/'recent';r=read(old/'record.json')
        board([rgb(r['source']),rgb(BAL/'images'/rid/'recent/balanced.png'),rgb(PARENT/'images'/rid/'recent/trained.png'),rgb(OUT/'images'/rid/'recent/trained.png')],['原图','上一轮平衡方案','无Telea首轮','融合控制修正版'],folder/(rid+'.jpg'))
        body+=f'<article><h2>{rid}</h2><p>{html.escape(note)}</p><a href="combined/{rid}.jpg"><img src="combined/{rid}.jpg" loading="lazy"></a></article>'
    (OUT/'overview.html').write_text(page('粗划痕无Telea训练总对照',body),encoding='utf-8')
    write(OUT/'overall_decision.json',dict(status='not_promoted',trained_variants=3,steps_each=1200,unique_historical_photos=69,phases_with_full_photo_comparisons=2,default_changed=False,reason='Both phases failed actual automatic-mask repair guards. Fusion follow-up also visibly alters boy sleeve. Synthetic oracle-mask reconstruction does not establish end-to-end success.',first=first,followup=second))
    print('OVERVIEW READY',flush=True)
if __name__=='__main__':main()
