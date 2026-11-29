"""Source-backed full-photo report with independent test and preservation guards."""
from pathlib import Path
import sys,collections,html
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from photo_revival.scope_refiner_research import OUT,read,write
STYLE='body{font:17px/1.7 system-ui;background:#f5f3ed;color:#24332e;margin:24px}article{background:white;padding:18px;margin:24px 0}img{width:100%;height:auto}table{border-collapse:collapse;background:white}td,th{padding:8px 14px;text-align:left}.table{overflow:auto}a{color:#176954}summary{cursor:pointer}'
def page(title,body):return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+STYLE+'</style>'+body+'</html>'
def main():
    p=read(OUT/'protocol.json');choice=read(OUT/'selection.json');test=read(OUT/'test_detection.json')['summary'];paired=read(OUT/'test_repair.json')['summary'];review=read(OUT/'visual_review.json');threshold=str(choice['threshold'])
    totals=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    for f in (OUT/'validation').glob('*/record.json'):
        r=read(f)
        for phase in [r['evaluation_group'],'all']:
            for name,v in r['normal_metrics'].items():totals[phase][name].update(v)
    normal={phase:{name:v['normal_absolute_error']/max(v['normal_pixels'],1) for name,v in models.items()} for phase,models in totals.items()}
    core_gain=1-paired['fixed_lama_new_mask']['core_mse']/paired['balance']['core_mse'];scope_gain=1-paired['fixed_lama_new_mask']['core_mse']/paired['fixed_lama_old_mask']['core_mse'];ng=normal['test']['new']<=normal['test']['balance'];passed=choice['passed'] and core_gain>=.10 and ng and not review['structural_regression_found']
    summary=dict(threshold=choice['threshold'],selection_passed=choice['passed'],test_core_error_improvement_vs_balance=core_gain,test_core_error_improvement_same_repair=scope_gain,test_normal_mae=normal['test'],all_real_normal_mae=normal['all'],normal_guard=ng,repair_guard=core_gain>=.10,visual_structure_guard=not review['structural_regression_found'],overall_passed=passed,default_changed=False,training_sources=p['source_counts']['train'],new_background_train_sources=p['background_train_used'],new_test_background_sources=50)
    write(OUT/'summary.json',summary)
    nav='<p><a href="reviewed.html">结论与重点整图</a> · <a href="historical.html">36张历史照片</a> · <a href="validation.html">33张标注照片</a> · <a href="fresh.html">12张新来源整图</a></p>'
    for split,name in [('images','historical.html'),('validation','validation.html'),('fresh','fresh.html')]:
        cards=[]
        for f in sorted((OUT/split).glob('*/record.json')):
            r=read(f);rel=f'{split}/{r["id"]}';cards.append(f'<article><h2>{r["id"]}</h2><a href="{rel}/comparison.jpg"><img src="{rel}/comparison.jpg" loading="lazy"></a><details><summary>原检测与范围修正</summary><img src="{rel}/detection.jpg" loading="lazy"></details><a href="{rel}/restored.png">原尺寸修复</a></article>')
        (OUT/name).write_text(page('完整检测范围与修复对照',nav+'<h1>整图修复对照</h1><p>原图 / 上一轮平衡方案 / 范围修正＋固定LaMa。未手画推理遮罩，未加温和增强。新遮罩可以增减旧遮罩，输出仅在新遮罩内变化。</p>'+''.join(cards)),encoding='utf-8')
    dt=''
    for key,label in [('old','原检测0.1'),(threshold,'训练后范围修正')]:
        sy=test['synthetic'][key];re=test['real'][key];dt+=f'<tr><td>{label}</td><td>{sy["core_recall"]:.1%}</td><td>{sy["recall"]:.1%}</td><td>{re["recall"]:.1%}</td><td>{re["normal_fpr"]:.2%}</td></tr>'
    rt=''.join(f'<tr><td>{label}</td><td>{paired[key]["damage_mse"]:.1f}</td><td>{paired[key]["core_mse"]:.1f}</td></tr>' for key,label in [('balance','上一轮平衡方案'),('fixed_lama_old_mask','原遮罩＋同一固定LaMa'),('fixed_lama_new_mask','新遮罩＋同一固定LaMa')])
    bykind=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    for r in read(OUT/'test_repair.json')['records']:
        for arm,v in r['arms'].items():bykind[r['kind']][arm].update(v)
    breakdown={kind:{arm:v['core_se']/max(v['core'],1) for arm,v in arms.items()} for kind,arms in bykind.items()}
    write(OUT/'type_breakdown.json',breakdown)
    kt=''.join(f'<tr><td>{label}</td><td>{breakdown[k]["balance"]:.1f}</td><td>{breakdown[k]["fixed_lama_old_mask"]:.1f}</td><td>{breakdown[k]["fixed_lama_new_mask"]:.1f}</td></tr>' for k,label in [('wide_white','合成粗白痕'),('wide_dark','合成粗黑痕'),('peel_wear','合成剥落磨损')])
    dev=read(OUT/'development_detection.json')['summary'];vt=''
    for k in ['old']+[str(t) for t in p['thresholds']]:
        label='原检测0.1' if k=='old' else '新分支 '+k
        vt+=f'<tr><td>{label}</td><td>{dev["synthetic"][k]["core_recall"]:.1%}</td><td>{dev["real"][k]["recall"]:.1%}</td><td>{dev["real"][k]["normal_fpr"]:.2%}</td></tr>'
    body=f'''<h1>扩大来源、学习完整破损范围：本轮结果</h1>{nav}<p><strong>{html.escape(review['decision'])}</strong></p><p>{html.escape(review['conclusion'])}</p>
<p>训练覆盖{p['source_counts']['train']}个来源标识：新增294个经过去重和接触表筛选的档案背景，97个原有ARTeFACT真实标注来源，加上已有正常对照来源。训练样本数为{sum(v for k,v in p['counts'].items() if k.startswith('train_'))}，不把裁剪、合成及重复采样当成独立照片。</p>
<p>近似干净背景不是全图干净真值：只把新注入破损作为准确正标签，其他未知区域用低权重的原检测分数一致性约束。这个分数是教师信号，不是可靠标签。正常监督来自原ART标注、已有审核ROI及12个新增训练正常ROI；后者经过局部视觉筛查，也不是独立专家金标准。</p>
<p>单个范围修正分支训练3600步，输入原图和原检测分数。新修补路径不用Telea：固定预训练LaMa，只在遮罩内边界2像素混合原图，缺损中心完全采用生成结果。没有同时重新训练修补主干。</p>
<h2>固定划分与选择</h2><p>40个新背景来源＋16张真实标注开发照片用于选择预设阈值；50个分离背景来源（150个合成对）＋17张标注测试照片用于最终检查。阈值固定为{choice['threshold']}，开发检测门槛{'通过' if choice['passed'] else '未全部通过'}。这批新来源没有进入本轮训练，并筛查了近期实验重复；不能保证所有更早实验或预训练从未接触。旧69张属于回归集，其中16张参与阈值选择，不作为额外盲测。</p>
<details><summary>为什么选择这个阈值：开发集四个预设阈值的取舍</summary><table><tr><th>开发方案</th><th>合成中心覆盖</th><th>真实目标召回</th><th>正常区域误选率</th></tr>{vt}</table><p>低阈值提高覆盖，但误检增多；高阈值减少误检，同时丢失破损。本轮没有阈值通过全部门槛，按预设的保守评分选0.7只为完成探索性对照，并非认定0.7已达标。未根据测试照片重新挑阈值。</p></details>
<h2>测试检测：50个新来源与17张真实标注照片</h2><div class="table"><table><tr><th>方案</th><th>合成粗痕中心覆盖</th><th>合成破损覆盖</th><th>真实目标召回</th><th>真实正常区域误选率</th></tr>{dt}</table></div><p>新背景原有损伤不确定，因此不计算它们的全图检测精确率。真实正常误选只使用原标注0区域。</p>
<h2>测试修补：全部注入破损，包括漏检</h2><div class="table"><table><tr><th>方案</th><th>注入破损MSE ↓</th><th>粗痕中心MSE ↓</th></tr>{rt}</table></div><p>目标是注入前参考图，不宣称原照片本身无损。相同修补器的两行用于判断范围修正是否带来收益；与上一轮平衡相比则同时改变了检测范围和修补方式。</p>
<h2>分破损类型：测试中心误差</h2><div class="table"><table><tr><th>合成类型</th><th>上一轮平衡 ↓</th><th>旧遮罩＋固定LaMa ↓</th><th>新遮罩＋固定LaMa ↓</th></tr>{kt}</table></div><p>每种类型50对，来源相同。这里比较的是新增合成损伤，不能直接当成真实破损各类型成功率。</p>
<p>17张标注测试照片正常区域MAE：上一轮平衡{normal['test']['balance']:.4f}，本轮{normal['test']['new']:.4f}。整体33张（含开发集）的对应值为{normal['all']['balance']:.4f}和{normal['all']['new']:.4f}，不能混称独立测试结果。</p>
<p>综合门槛：粗痕中心误差至少降10%、测试正常区误改不增加、没有明显结构退步；本轮{'通过，仍为研究候选' if passed else '未全部通过，不升级现有方案'}。当前默认模型未修改。</p>
<p>完成36张历史、33张标注以及预先按内容类型固定的12张新来源整图，共81张。下面仅是实际人工核看的重点图，其余均有完整图库，未声称逐张视觉评级。</p>'''
    for key,note in review['cases'].items():
        split,rid=key.split('/');rel=f'{split}/{rid}';body+=f'<article><h2>{rid}</h2><p>{html.escape(note)}</p><a href="{rel}/comparison.jpg"><img src="{rel}/comparison.jpg" loading="lazy"></a><details><summary>查看检测范围</summary><img src="{rel}/detection.jpg" loading="lazy"></details></article>'
    (OUT/'reviewed.html').write_text(page('范围修正训练结论',body),encoding='utf-8')
    write(OUT/'decision.json',dict(summary=summary,decision=review['decision'],conclusion=review['conclusion'],default_changed=False));write(OUT/'completion.json',dict(training_steps=3600,whole_photos=81,new_background_test_sources=50,paired_test_samples=150,visual_review_cases=len(review['cases']),verification='pending',default_changed=False));print(summary,flush=True)
if __name__=='__main__':main()
