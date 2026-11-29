"""Display all damage classes without changing any saved model predictions."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.evaluation import author_detection_expanded as base

base.TARGET=list(range(1,16))
base.COLORS.update({8:[155,100,0],10:[185,105,70],11:[0,95,70],12:[245,145,200],14:[110,115,125],15:[245,230,55]})
base.NAMES.update({8:'文字',10:'污渍',11:'印章',12:'贴纸',14:'烧灼',15:'漏光'})
base.write(base.OUT/'display_protocol.json',dict(scratch_only=[4],full_damage_classes=base.TARGET,excluded_from_overlay=[0,16],class_names=base.NAMES,colors=base.COLORS,opacity=.55,only_visualization=True,reason='Include Staining and other semantic predictions to distinguish damage-class confusion from missed regions. This is detection-only; no removal mask is created from the full overlay.',record_related_damage_fraction='Historical record field retains nine repair-target classes; full overlay and per-class listing include all fifteen damage classes.'))
base.report()
p=base.OUT/'index.html';s=p.read_text(encoding='utf-8').replace('相关破损','全部破损类别')
note='<p id="all-classes-note"><strong>棕色表示模型判为污渍，紫色表示剥落，青色表示材料缺失。</strong>第三列展示所有 15 类破损预测，包括文字等，并不意味着这些区域都应该擦除。没有着色的区域可能被判为正常或背景，不代表确实完好。模型有类别混淆，红色之外的标记也需要核看。</p>'
s=s.replace('<div class="controls">',note+'<div class="controls">')
p.write_text(s,encoding='utf-8')
print('ALL 15 CLASSES DISPLAYED; saved predictions unchanged',flush=True)
