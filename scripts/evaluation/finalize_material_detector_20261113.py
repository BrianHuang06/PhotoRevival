from pathlib import Path
import json
from photo_revival.training.supervision_lora_trainer import read,write,sha
from scripts.training.improve_material_detector_20261113_v2 import OUT,ROOT,CASES,total

def main():
    p=read(OUT/'protocol.json');s=read(OUT/'summary.json');reg=read(OUT/'line_regression.json');records=read(OUT/'records.json')
    assert read(OUT/'verification.json')['passed']
    assert sha(ROOT/'scripts/training/improve_material_detector_20261113_v2.py')==p['script_sha256']
    assert len(records)==750 and len(read(OUT/'training.json')['logs'])==750
    for split in ['all','calibration','assessment']:
        for arm in ['old','new_fixed','new_calibrated']:
            assert total([r for r in records if r['arm']==arm and (split=='all' or r['split']==split)])==s['metrics'][split][arm]
    rows=[r for r in read(CASES) if r['group']=='materials'];assess=[r for r in rows if r['source'] in p['assessment_sources']]
    cfg=read(OUT/'detector.json');cfg['threshold']=s['calibrated_threshold'];write(OUT/'detector_calibrated.json',cfg)
    lines=['# 素材监督检测器改进（2026-11-13）','','本轮按用户要求更新检测器候选，保留同一SegFormer架构及原hard010基线；SDXL＋LoRA修复模型未改动。结果只用于研究对照，未替换生产或研究默认检测器。','','此前好、现在差的解释：旧权重在250例上重现一致，测试从规则细线等历史样式转向用户素材磨损后暴露不足。旧式细线六例99.49%覆盖率不能代表素材或真实照片总体准确率；之前的局部有效证据仍成立，泛化解释需要收窄。素材LoRA训练不会自动更新检测器。','','本轮方案：从250素材各选择一个完整视图和一个原生细节视图，从1024工作图取512原生窗口，匹配现有滑窗检测方式；500次素材监督＋250次近干净负样本，共750次更新、一遍，最终端点。不是全1866损伤对或全部划痕遍历。每素材两次正样本贡献；正样本选择预定网格中明显损伤最多窗口。近干净裁块选择可信像素最多窗口。没有新增绘制细线训练数据，旧细线仅用于回归评测。','','从hard010初始化，编码器学习率1e-5、其他参数1e-4；BF16前向，主参数、优化器状态及损失FP32，有限梯度与非零更新检查通过。标签为maxRGB变化>=24且alpha支持及参考可信；可信未注入区域为负例，淡纹及参考不确定区域忽略。正常样本来自现有可信参考，没有声称额外完成人工困难负样本分类审查。','',f"按照片来源划分阈值校准10个来源、评估19个来源（{len(assess)}例）。训练与这29个照片来源隔离；素材已知，且开发图过去已反复查看，因此不是盲测。校准阈值{s['calibrated_threshold']:.8f}仅用10来源正常像素选择，使其误选预算匹配旧模型在该校准集的{s['calibration_normal_budget']:.4%}；评估集误选率仍可能偏移，应按实测值判断。",'']
    for split,title in [('assessment','未用于本轮阈值选择的19来源'),('all','全部250开发例，含校准集')]:
        lines += ['## '+title,'','| 模型 | 明显损伤覆盖率 | 严格精确率 | 正常区域误选率 |','|---|---:|---:|---:|']
        for arm,label in [('old','旧 hard010'),('new_fixed','新候选，同阈值0.1'),('new_calibrated','新候选，校准阈值')]:
            m=s['metrics'][split][arm];lines.append(f"| {label} | {m['recall']:.2%} | {m['precision']:.2%} | {m['normal_fpr']:.3%} |")
        lines.append('')
    lines+=['## 旧细线能力回归','','六例历史同背景细线控制，独立于本次训练，诊断子集；正常区域分母与素材组不同。','','| 模型 | 细线覆盖率 | 严格精确率 | 正常区域误选率 |','|---|---:|---:|---:|']
    for arm,label in [('old','旧 hard010'),('new_fixed','新候选0.1'),('new_calibrated','新候选校准')]:
        m=reg[arm];lines.append(f"| {label} | {m['recall']:.2%} | {m['precision']:.2%} | {m['normal_fpr']:.3%} |")
    lines+=['','## 执行与解释边界','','初版在一个可信像素为空的固定左上角干净裁块处停止，没有保存权重。原脚本、协议、进度和失败记录保留于material_detector_20261113。v2改为预先检查并选择可信区域非空的窗口，从原hard010重新开始相同750更新预算，未延长训练。','','覆盖率按明显破损像素汇总；精确率的非目标包含注入淡纹，不能全部叫正常误检。正常误选率仅针对可信未注入区域，近干净参考可能仍含微小真实旧痕。没有实拍人工真值。八张现有实拍仅输出新旧自动选区比较，不给实拍准确率；本轮未跑后续修复。','','[14张新旧选区对照](../artifacts/evaluations/material_detector_20261113_v2/index.html) · [完整指标](../artifacts/evaluations/material_detector_20261113_v2/summary.json) · [旧细线回归](../artifacts/evaluations/material_detector_20261113_v2/line_regression.json)','']
    report=ROOT/'docs/material_detector_20261113.md';report.write_text('\n'.join(lines),encoding='utf-8')
    write(OUT/'numeric_verification.json',dict(passed=True,reaggregated_records=750,training_updates=750,script_hash_verified=True,report_sha256=sha(report)))
    print(json.dumps({'assessment':s['metrics']['assessment'],'line_regression':reg},ensure_ascii=False))
if __name__=='__main__':main()
