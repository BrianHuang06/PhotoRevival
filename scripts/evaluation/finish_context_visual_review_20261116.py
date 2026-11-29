"""Seal observed native reviews only after every predeclared panel has notes."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p
OUT=ROOT/'artifacts/evaluations/context_fusion_20261116'
def main():
    sel=p.read(OUT/'visual_selection.json');observed=p.read(OUT/'visual_notes_in_progress.json');g=p.read(OUT/'repair_analysis.json')['groups']
    required={r['id'] for r in sel['records']};assert required<=set(observed['notes']),sorted(required-set(observed['notes']))
    for r in sel['records']:assert p.sha(r['path'])==r['sha256']==observed['hashes'][r['path']]
    changes=[g[k]['regions']['visible']['comparisons']['fusion']['change_pct'] for k in ('original250','assessment','expanded96')]
    normal=[g[k]['normal_comparisons']['fusion']['change_pct'] for k in ('original250','assessment','expanded96')]
    conclusion=f'这版显式局部背景统计未达到预定联合要求，不替换原融合版。相对原融合，可见区域修复MSE在原250例、原19来源和扩展96例分别变化{changes[0]:+.3f}%、{changes[1]:+.3f}%、{changes[2]:+.3f}%；正常MAE分别变化{normal[0]:+.3f}%、{normal[1]:+.3f}%、{normal[2]:+.3f}%。结合来源区间与原生视觉检查，没有支持整体稳定提升的证据。'
    detail='六个固定素材案例仍见残余磨损、衣服条纹/网格、额头暗块、手部/桌沿结构改动及机器暗痕。八张真实照片的原生裁片与整图缩览显示，新旧融合多数接近，跨脸长裂痕、暗背景残痕与大片白色缺失未明显解决。真实照片没有干净真值，不报告真实修复准确率。\n\n'
    detail+='扩展每来源代表图中，部分短亮痕/暗痕明显减弱，但原融合通常已有相近表现，短残段、纹理混淆仍存在。极稀疏案例和装裱边缘案例的改善不能代表所有真实细痕。原样照片裁片多保持原有纹理和轮廓，部分裁片主要为空白外缘、信息有限；正常保护必须同时看全图可信正常指标。允许轻微原有痕迹的参考不等于绝对无损照片。\n\n'
    detail+='按预定规则检查了原250与扩展96各最差3个破损变化、最差3个正常变化，并补充正常密集位置裁片。原素材正常回退前三项来自同一机器照片来源，不能当作三个独立照片证据；其数值回退往往是细小纹理/边缘变化，破损回退案例则可有明显的部件、棋盘或面部结构错误。逐例观察保留在本记录中。\n\n'
    detail+='这是一轮固定初始化、固定2500步和固定开发集的实验，只评价这次显式局部统计实现；不证明所有背景建模都无效，也不将点估计的小幅变化称作统计等效。保留研究权重及全部输出，不自动继续训练或替换生产模型。'
    p.write(OUT/'visual_review.json',dict(visual_pass=False,conclusion=conclusion,detail=detail,notes={cid:observed['notes'][cid] for cid in sorted(required)},hashes={r['path']:r['sha256'] for r in sel['records']},selection_sha256=p.sha(OUT/'visual_selection.json'),no_real_ground_truth=True))
    print('VISUAL_REVIEW_SEALED',len(required),flush=True)
if __name__=='__main__':main()
