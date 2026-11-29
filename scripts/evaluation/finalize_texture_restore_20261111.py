"""Package observed texture-inference results without altering frozen computation."""
from pathlib import Path
import json,zipfile
from scripts.evaluation.restore_texture_validation_20261111 import OUT,DATA,ROOT,gallery
from photo_revival.training.supervision_lora_trainer import read,write,sha

def main():
    assert read(OUT/'execution.json')['status']=='computed_visual_review_pending'
    v=read(OUT/'verification.json');assert v['passed'] and v['outputs']==116
    m=read(OUT/'metrics_summary.json');rows=read(DATA/'validation.json')
    review=dict(reviewer='assistant visual review',scope='First source all3 texture kinds; girl fine texture; diagnostic high selected-normal error identity crop and high selected-damage error edge-wear image',
        examples={
            'clean_near_000012_fine_texture':'大量散点残留，整体接近输入。',
            'clean_near_000012_surface_wear':'大片磨损残留，局部结构有改动。',
            'clean_near_000012_edge_wear':'大面积浅色磨损未清除，仍明显遮挡机器。',
            'clean_near_000022_fine_texture':'弯曲细痕和散点残留，部分位置变成更显眼的白痕／黑色伪影。',
            'clean_near_000110_identity':'没有添加破损的输入也出现门框附近黑色短线误改；示例为高误差像素附近裁切。'},
        visual_acceptance=False,limitations='Sample-based unblinded qualitative review, not all116 images individually reviewed; all116 machine-verified.',
        inference_complete=True,production_changed=False)
    write(OUT/'visual_review.json',review)
    delta=m['comparison']['all_damage_mse']['percent_change'];selected=m['comparison']['damage_mse']['percent_change']
    coverage=m['automatic_damage_coverage']
    text=(f"全部116份修复输出及指标重算已完成。合成破损覆盖率：自动选区合计命中{coverage['pooled']*100:.2f}%，"
        f"每例覆盖中位数{coverage['median']*100:.2f}%。相对修复前，全部破损MSE变化{delta:+.2f}%，命中破损MSE变化{selected:+.2f}%。"
        "大量破损没有进入修复；抽查还发现选区内残痕、新增白痕及正常内容误改，不能称为已经修好。")
    table='| 区域指标（越低越好） | 输入 | 修复后 |\n|---|---:|---:|\n'
    labels={'all_damage_mse':'全部破损MSE','damage_mse':'检测命中破损MSE','normal_mae':'选中正常MAE','all_normal_mae':'全部正常MAE','boundary_normal_mae':'正常边界MAE'}
    for key,label in labels.items():table+=f"| {label} | {m['means']['input'][key]:.4f} | {m['means']['restored'][key]:.4f} |\n"
    report='# 原素材合成输入重新修复\n\n'+text+'\n\n'+table
    report+='\n用户要求对刚生成的原素材验证输入重新修复。本轮使用29个来源的87组纹理合成输入和29组原样保护，共116份结果。固定hard010自动检测掩膜来自同一新输入的数据准备阶段，未手绘或使用已知合成区域代替自动选区。使用已有1024训练LoRA最终端点，无新训练、无生产替换。\n\n'
    report+='输入与推理均1024×1024；原版SDXL Inpainting＋rank8 LoRA，BF16 UNet／FP32 VAE，强度0.95、30计划步／28实际步、CFG7.5、种子42。所有保存结果重新检查哈希、尺寸、自动选区外零变化及像素指标重算。均值按来源等权，空区域忽略；MSE/MAE的RGB范围为0–255。\n\n'
    report+='覆盖率分母为这套合成数据中相对参考变化大于2级的可信有效破损像素；合计覆盖按像素汇总，不等于来源等权指标。约97.43%的有效破损像素不在自动选区中，按当前写回规则不会修复它们。不能把本轮效果差全部归因于LoRA，也不能只凭命中区域指标说明整张照片修好了。\n\n'
    report+='视觉抽查：\n\n'+'\n'.join('- '+k+'：'+note for k,note in review['examples'].items())+'\n\n'
    report+='本次只运行当前1024 LoRA，没有重跑基础SDXL／旧LoRA，不能据此给出新旧模型排名。参考照片来自已使用的开发集，纹理素材可能与训练共享；这是素材合成测试，不是实拍破损配对或盲测。旧规则折线验证的24.94%等结果不可套用到本轮。原冻结实验未改。\n\n'
    report+='[完整116组对照](../artifacts/evaluations/texture_restore1024_20261111/index.html) · [结果包](../artifacts/evaluations/texture_restore1024_20261111/restored_results.zip) · [指标](../artifacts/evaluations/texture_restore1024_20261111/metrics_summary.json)。\n'
    report_path=ROOT/'docs/texture_restore1024_20261111.md';report_path.write_text(report,encoding='utf-8')
    completion=dict(status='completed',outputs=116,training=False,production_changed=False,quality_accepted=False,
        acceptance_basis='Observed incomplete repair and false edits; inference task completed, not a new preregistered model comparison',
        protocol_sha256=sha(OUT/'protocol.json'),report=str(report_path))
    write(OUT/'completion.json',completion)
    def page(portable=False):
        content=gallery(rows,portable)
        return content.replace('</header>','<p><strong>'+text+'</strong></p>'+( '' if portable else '<p><a href="restored_results.zip">下载全部修复结果</a></p>')+'</header>',1)
    (OUT/'index.html').write_text(page(),encoding='utf-8')
    with zipfile.ZipFile(OUT/'restored_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('index.html',page(True))
        for r in rows:
            for key in ['target','input','automatic','restored']:
                path=OUT/'cases'/r['id']/'restored.png' if key=='restored' else Path(r[key])
                z.write(path,'cases/'+r['id']+'/'+key+'.png')
        for name in ['protocol.json','metrics_summary.json','verification.json','visual_review.json','completion.json']:z.write(OUT/name,name)
        z.write(report_path,'report.md')
    with zipfile.ZipFile(OUT/'restored_results.zip') as z:assert z.testzip() is None
    write(OUT/'delivery.json',dict(passed=True,zip_sha256=sha(OUT/'restored_results.zip'),gallery_sha256=sha(OUT/'index.html'),report_sha256=sha(report_path)))
    state=read(ROOT/'docs/research_mainline.json');state['texture_development_validation']['repair_run'].update(status='completed',outputs=116,quality_accepted=False,report='docs/texture_restore1024_20261111.md',gallery='artifacts/evaluations/texture_restore1024_20261111/index.html');write(ROOT/'docs/research_mainline.json',state)
    path=ROOT/'AGENTS.md';s=path.read_text(encoding='utf-8');s=s.replace('# Project training conventions\n\n',f"# Project training conventions\n\n- Texture-input rerun completed (2026-11-11): `docs/texture_restore1024_20261111.md`;116 current1024 LoRA outputs verified, no training or model comparison. Fixed hard010 covers only{coverage['pooled']*100:.2f}% of effective synthetic damage (median{coverage['median']*100:.2f}%). All-damage MSE vs input{delta:+.2f}%, selected damage{selected:+.2f}%. Persistent wear, new artifacts and normal false edits; quality not accepted, production unchanged. Do not transfer old geometric-probe scores to this dataset.\n\n",1);path.write_text(s,encoding='utf-8')
    path=ROOT/'README.md';s=path.read_text(encoding='utf-8');s=s.replace('# 尘拂光回（PhotoRevival）\n\n','# 尘拂光回（PhotoRevival）\n\n**原素材输入重新修复完成：** '+text+' [全部结果](artifacts/evaluations/texture_restore1024_20261111/index.html) · [报告](docs/texture_restore1024_20261111.md)。\n\n',1);path.write_text(s,encoding='utf-8')
    write(OUT/'execution.json',dict(status='completed',completed=116,total=116,quality_accepted=False))
    write(OUT/'agent_handoff.json',dict(status='completed',remaining=[],report=str(report_path)))
    print(text)

if __name__=='__main__':main()
