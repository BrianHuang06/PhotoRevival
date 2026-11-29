"""Evidence-backed retrospective only: no training, inference, or parameter search."""
from pathlib import Path
import json,hashlib,html

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'artifacts/evaluations'
OUT=BASE/'restoration_history_audit_20261103'
OUT.mkdir(exist_ok=True)

def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
rows=[]
def add(topic,done,finding,decision,evidence):
    paths=['artifacts/evaluations/'+p for p in evidence]
    for p in paths:assert (ROOT/p).is_file(),p
    rows.append(dict(topic=topic,already_done=done,finding=finding,decision=decision,evidence=paths))

add('阈值调整','50张0.3/0.5/0.7/0.8/0.9/0.95比较，随后0.1。','0.1仍漏掉大片磨损/白斑，同时出现头发、领结与建筑纹理误修。选区面积不是召回率。','关闭同权重同照片上无新理由的阈值扫描；0.1仅保留为近期研究工作点。',['auto_real50_thresholds_20261030/protocol.json','auto_real50_threshold01_20261102/targeted_review.json'])
add('翻转、反相与分块','R02水平翻转/明暗反相；分块起点平移192，步长384降到256；审计近期暗线样本。','训练并非没有暗线；分块改变响应但没有恢复连续右裂痕。外观/上下文泛化不足是较合理假设，尚非完整因果证明。','不把重复翻转或换分块当作下一轮主要方案。',['R02_flip_invert_20261102/visual_review.json','R02_tiling_audit_20261102/interpretation.json'])
add('暗线与正常纹理','control/hard各128步，检测对照后继续做R02实际修复。','两组改善R02右裂痕；hard实际修复去线更多但仍残留。正常纹理负样本本身未证明胜过control；hard的干净误选更高。','保留hard作近期复现基线、control作误修对照；不是全局最优或产品安全认证。',['normal_texture_pilot_20261102/completion.json','normal_texture_pilot_20261102/retention_decision.json','R02_candidate_repair_20261102/visual_review.json'])
add('磨损/剥落合成','mixed试验、organic试验；各组256步。','mixed补检R19白色撕裂，有修复收益和残缝；organic同生成器验证改善，但真实磨损漏检、人脸误选加重，用户已拒绝。','mixed只保留特定破损研究候选；organic不得再作训练起点。',['large_damage_mixed_pilot_20261102/completion.json','organic_wear_pilot_20261102/completion.json'])
add('厚白斑','4个训练背景、32个白片样本，各组256步。','原模型已能检出同生成器白片98.65%，真实R14/R21仍漏。增加这类合成白片未解决真实问题。','停止同配方加量；需要先改变数据条件，而不是又做256步。',['thick_white_flake_pilot_20261102/completion.json'])
add('手部与正常结构约束','最高5%困难正常像素加权；两组128步。','部分误选减少，但手指与手部纹理仍被改变。','不采用该轮；不再把同类负样本/损失加权当作未试过的新方案。',['normal_constraint_pilot_20261102/completion.json'])
add('更换检测器','微软官方流程真实50张；项目训练U-Net++/DeepLabv3+/HRNet真实50张。','没有可提升为安全默认的版本；失败模式不同，不等于架构均无效。','保留比较证据，暂停同合成数据、仅换架构的循环。',['official_bopbtl_real50_20261102/visual_review.json','other_detectors_real50_20261102/visual_review.json'])
add('修复模型A','历史54来源162对：已知合成选区确认，以及自动选区评测。','已知选区A破损区MSE较Telea下降24.77%；自动选区seed42反而增加约0.60%，三seed均未保持此优势。不能跨尺度外推最近真实照片。','保留A按用户要求复现，同时必须保留Telea参照；不能宣称A已普遍优于传统填补。',['telea_residual_a_confirmation_20261019/protocol.json','telea_residual_a_confirmation_20261019/evaluation_summary.json','telea_residual_a_auto_masks_20261019/evaluation_summary.json','telea_residual_a_auto_masks_20261019/visual_review.json'])
add('温和增强','24对照、500张扩展，另有新50和划痕3例。','部分泛灰/低反差照片层次更清楚，但会压暗和放大污点；这是固定Lab/CLAHE处理，不是训练出的去雾能力。','作为独立可选后处理保留；划痕修复判断须先看未增强结果。',['global_enhancement24_20261102/visual_review.json','broad_mild500_20261102/visual_review.json','new_real50_own_A_20261103/visual_review.json','scratch_examples3_own_A_20261103/visual_review.json'])
add('选区膨胀与尺度','历史SDXL有生成用膨胀后按原选区写回；近期A真实批次明确不膨胀，Telea先最长1024再回贴。','没有在本次核查中找到当前hard+A统一小幅膨胀的已完成直接对照；不能声称同一个实验已做过。历史已有缩放细线支持丢失证据，但并未隔离全部残缝原因。','列为证据缺口而非立刻重开实验；如未来重开必须说明对决策新增什么信息。',['auto_real50_20261029/protocol.json','auto_real50_20261029/results.json','expanded_real150_own_A_20261102/protocol.json'])

history=read('docs/scratch_detector_iteration.json')
detector='artifacts/evaluations/normal_texture_pilot_20261102/hard/detector.json'
cfg=read(detector)
cp=read('artifacts/evaluations/new_real50_own_A_20261103/protocol.json')['checkpoint']
assert sha(cp['path'])==cp['sha256']
checkpoint=Path(cfg['checkpoint']).relative_to(ROOT).as_posix()
assert sha(checkpoint)==cfg['checkpoint_sha256']
known=read('artifacts/evaluations/telea_residual_a_confirmation_20261019/evaluation_summary.json')
auto=read('artifacts/evaluations/telea_residual_a_auto_masks_20261019/evaluation_summary.json')
decisions={
 'date':'2026-11-03','scope':'Historical evidence audit only; no new training, inference, threshold sweep, or default change.',
 'current_reproduction_baseline':{'detector_config':detector,'detector_checkpoint':checkpoint,'detector_sha256':cfg['checkpoint_sha256'],'threshold':cfg['threshold'],'repair_checkpoint':cp,'telea':'maxside1024 radius3 -> native mask-only composition','A':'native512 halo64 core384 -> same automatic mask writeback','status':'Reproduce recent galleries, not globally selected optimum'},
 'historical_training_reference':history['current_iteration_candidate'],
 'retain':['normal_texture hard: recent repair reference','normal_texture control: false-edit comparator','original512: historical common-start checkpoint','large_damage_mixed: local R19 research gain only','Telea: mandatory attribution reference','A seed42: user-requested own-model reference','mild enhancement: optional and separately evaluated'],
 'do_not_restart_without_new_evidence':['same-weight threshold sweeps','R02 flips/inversion or tile-grid repeats','4-background wear/white-flake synthesis continuation','simple local/background loss coefficient repeats','architecture-only swaps under same synthetic regime','repeating model inference only because gallery images changed'],
 'next_priority':'Consolidate trustworthy scratch/crack supervision and source roles before any new training. Preserve full visible width, branch/junction and contrast variation, and distinguish real normal structures from unknown original damage. Audit available labels first; do not create assistant repair masks or infer clean ground truth from detector outputs.',
 'data_requirements':['Existing real public labels may be reused only after verifying image/mask alignment, semantics and provenance; availability not assumed.','Clean training backgrounds require review; ruined buildings, paintings and medical imagery are not photo-damage ground truth.','Augmentation cannot turn uncertain real damage into a guaranteed negative label.','Showcase photos and repeatedly inspected examples stay regression/exploration, not new blind tests.','No whole-face or hand exclusion: genuine damage can cross these structures.'],
 'training_objective_requirements':['Correct visible scratch width and connected branches; uncertain boundaries ignored rather than guessed normal.','Normal structure preservation on genuinely reliable negatives, including difficult eyes/hair/clothes/building edges.','Repair benefit and false edits jointly assessed; neither synthetic recall nor contrast alone passes a candidate.','A must be assessed with actual predicted masks and Telea inputs matching intended inference scale; gold-mask gains cannot establish automatic-pipeline gains.'],
 'evidence_gaps':['No source-independent full real scratch-mask supervision verified by this audit.','Current hard+A mask expansion and scale-loss causes not isolated.','A incremental benefit on latest real pipeline remains unquantified without clean targets.'],
 'execution_gate':'Do not launch training on the unchanged tiny synthetic recipe. A new proposal must identify changed data/labels and the specific prior failure it addresses, fixed budget/comparator and rollback criteria. No new run is authorized or launched by this audit record.',
 'historical_A_numbers':{'known_mask_reduction_pct':known['contrasts']['A_vs_telea']['reduction_percent'],'auto_mask_seed42_reduction_pct':auto['contrasts']['A_seed42_vs_telea']['reduction_percent'],'sources':54,'pairs':162,'limits':'Historical synthetic conditions only; original known-support and automatic-mask protocols differ; latest true-photo pipeline also has different Telea scale.'},
 'experiments':rows
}
evidence=set(p for r in rows for p in r['evidence'])
evidence.update(['docs/experiment_retrospective_20261025.json','scripts/diagnostics/experiment_preflight.py','scripts/evaluation/pilot_global_enhancement.py','scripts/evaluation/restore_context_holdout.py','scripts/evaluation/repair_auto_real50.py'])
manifest={p:sha(p) for p in sorted(evidence)}
(OUT/'decision.json').write_text(json.dumps(decisions,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'evidence_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
def link(p):return '<a href="'+(ROOT/p).as_uri()+'">'+html.escape(p)+'</a>'
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>修复实验复盘 · 2026-11-03</title><style>body{max-width:1250px;margin:auto;padding:28px;background:#f7f5ef;color:#24382d;font:18px/1.75 sans-serif}article{background:white;padding:24px;margin:22px 0}a{color:#17664a;overflow-wrap:anywhere}li{margin:8px 0}table{border-collapse:collapse;width:100%}td,th{padding:12px;border:1px solid #ccc;text-align:left}</style><h1>修复实验复盘：停止重复小试验，先解决训练数据与实际流程错配</h1><p>本轮仅核对历史证据，没有训练、重跑修复或修改默认模型。近期基线可继续复现，但不存在已验证能普遍修好的默认方案。</p><h2>一个必须纠正的结论</h2><p>A在历史已知合成破损选区下，破损区MSE比Telea下降24.77%；换成自动选区后，seed42反而增加约0.60%。三seed均未保持已知选区优势。这是历史合成评测，不能外推真实照片；但足以说明不能把所有问题归给检测器，也不能把增强收益归给A。</p><h2>版本怎么保留</h2><p>近期展示复现基线：normal_texture/hard（0.1）+ Telea + A seed42。control保留作误修对照，original512保留作历史共同起点，mixed仅保留R19局部研究收益。organic明确不再作为候选或训练起点。保留不等于推荐产品默认。</p><h2>已有实验与决策</h2>'''
for r in rows:
    page+='<article><h3>'+html.escape(r['topic'])+'</h3><p><b>已做：</b>'+html.escape(r['already_done'])+'</p><p><b>证据：</b>'+html.escape(r['finding'])+'</p><p><b>现在的决定：</b>'+html.escape(r['decision'])+'</p><details><summary>原始记录</summary><ul>'+''.join('<li>'+link(p)+'</li>' for p in r['evidence'])+'</ul></details></article>'
page+='<h2>下一步只推进这一条主线</h2><p>'+html.escape(decisions['next_priority'])+'</p><ol>'+''.join('<li>'+html.escape(x)+'</li>' for x in ['先核对现有训练数据与标签：是否真是照片划痕、是否完整覆盖、是否把未知破损当正常背景。','建立一致的数据清单和来源隔离；真实长裂痕、分叉、宽度变化与容易误检的正常纹理都需可靠覆盖。','只有数据条件或监督语义确实改变后，才制定一次有明确去留标准的训练方案；不再在相同四背景合成样本上反复追加训练。','推理仍然全自动，不用助手手工补画修复选区；历史展示图只作回归，不冒充新盲测。'])+'</ol><p>尚未证实当前选区扩展是否有效，也未取得足够真实完整标签；这些列为缺口，不冒充已解决。本次不启动任何新训练。</p></html>'
(OUT/'index.html').write_text(page,encoding='utf-8')
assert all((ROOT/p).is_file() and sha(p)==h for p,h in manifest.items())
verification=dict(evidence_files=len(manifest),all_evidence_exists=True,evidence_hashes_unchanged=True,current_detector_checkpoint_hash_verified=True,A_checkpoint_hash_verified=True,new_training=False,new_inference=False,default_changed=False,browser_tested=False)
(OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
# Add explicit current pointers; preserve historical claims/statuses and checkpoint identities.
history['latest_history_audit']={'date':'2026-11-03','decision':'artifacts/evaluations/restoration_history_audit_20261103/decision.json','report':'artifacts/evaluations/restoration_history_audit_20261103/index.html','status':'completed_no_new_experiment','next_priority':decisions['next_priority'],'historical_fields_preserved':True}
(ROOT/'docs/scratch_detector_iteration.json').write_text(json.dumps(history,ensure_ascii=False,indent=2),encoding='utf-8')
focus=read('docs/restoration_current_focus.json')
focus['latest_research_decision']=history['latest_history_audit']
focus['next_comparison']='Superseded: do not automatically run mask expansion or another small training comparison. Follow 2026-11-03 history audit; data and label prerequisites first.'
(ROOT/'docs/restoration_current_focus.json').write_text(json.dumps(focus,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(verification))

if __name__=='__main__':pass
