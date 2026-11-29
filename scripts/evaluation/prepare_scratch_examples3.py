from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/scratch_examples3_own_A_20261103'
OUT.mkdir(exist_ok=True)
items=[]
for i,name in enumerate(['a','b','d'],1):
    p=ROOT/'third_party/Bringing-Old-Photos-Back-to-Life/test_images/old_w_scratch'/f'{name}.png'
    items.append(dict(review_id=f'SC{i:02d}',source_id=f'bopbtl_local_old_w_scratch_{name}',export_path=str(p),export_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),provider='项目本地保存的 Bringing Old Photos Back to Life 示例图片',content_type='group_portrait' if name=='d' else 'single_portrait',dataset_class='visually_reviewed_scratch_example',split='external_demo_not_blind_test'))
(OUT/'selection.json').write_text(json.dumps(dict(items=items,selection='Viewed a,b,c,d originals; selected a,b,d for visible scratches or crossing cracks. Excluded c because it lacks comparable scratch damage.',no_manual_masks=True,limits='Local external demonstration examples; not claimed historically unseen or independent benchmark. Our detector and A repair only.'),ensure_ascii=False,indent=2),encoding='utf-8')
source=(ROOT/'scripts/evaluation/more200_own.py').read_text(encoding='utf-8-sig')
run=source.split('def run():',1)[1].split("if __name__=='__main__':",1)[0].replace('200','3')
run=run.replace('原图筛查，排除此前350张及上一批未采用候选相同来源/文件并进行感知相似筛查；仍不能保证完全独立。全部自动选区，无人工补画、无训练。P编号沿用240张候选，因此不连续。','来自本地示例集的3张可见划伤与裂痕照片。使用我们的自动检测器与A模型，无人工补标。并非独立盲测，也不宣称历史上从未处理。')
runner='import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parents[2]))\nfrom scripts.evaluation.more200_own import *\nOUT=ROOT/"artifacts/evaluations/scratch_examples3_own_A_20261103"\ndef run():'+run+'\nif __name__=="__main__":run()\n'
(ROOT/'scripts/evaluation/run_scratch_examples3.py').write_text(runner,encoding='utf-8')
report=(ROOT/'scripts/evaluation/report_new_real50_20261103.py').read_text(encoding='utf-8')
report=report.replace("new_real50_own_A_20261103","scratch_examples3_own_A_20261103").replace('==50','==3').replace('count=50','count=3')
start=report.index("    page='''")
end=report.index("    (OUT/'enhanced.html')",start)
report=report[:start]+'''    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>划伤与交叉裂痕：3张自有模型对比</title><style>body{max-width:1600px;margin:auto;padding:24px;background:#f7f5ef;font:18px/1.7 sans-serif}img{width:100%}article{background:white;padding:18px;margin:24px 0}</style><h1>划伤与交叉裂痕：3张完整对比</h1><p>来自项目本地保存的外部老照片示例，使用我们的自动检测器和A修复模型重新运行，无人工补标、无新训练。排除先前满幅细碎磨损老肖像类型。并非历史未见或独立盲测数据。</p><p>左原图，中A修复，右温和增强。每张可打开自动检测对照，区分漏检与填补效果；增强不等于划痕去除。</p>' + ''.join(cards) + '</html>'
''' +report[end:]
report=report.replace('Verified50','Verified3')
(ROOT/'scripts/evaluation/report_scratch_examples3.py').write_text(report,encoding='utf-8')
print('Prepared3 scratch examples')
