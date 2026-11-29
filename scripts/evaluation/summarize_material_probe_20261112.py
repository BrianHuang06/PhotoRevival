from pathlib import Path
import json
from PIL import Image,ImageDraw
from html.parser import HTMLParser
from urllib.parse import urlparse,unquote
from photo_revival.training.supervision_lora_trainer import read,write
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/material_repair_probe_20261112'
s=read(OUT/'summary.json');p=read(OUT/'protocol.json')
decision='降低引导强度至1明显抑制本次LoRA的黑白和彩色伪影；6例中5例由新LoRA/g1取得最低明显破损MSE，但仍有磨损残留和局部结构错误，尚未达到全部修好。此为六例诊断子集，不能外推250素材或真实检测流程。'
notes={'056':'暗磨损显著减轻，新模型g1消除了g7.5强烈橙白黑点，但仍见浅痕。','173':'人物背景和衣服磨损明显减轻，仍有灰白纹理和细小斑点。','174':'宽磨损下旧模型g7.5更好；新模型g1仍有局部网纹，不支持统一设置能处理所有素材。','203':'极稀疏点状素材，局部肉眼差异很小；数值改善不代表复杂划痕也能修复。','000022':'新模型g1明显削弱细碎划痕并消除强亮白伪影，但衣服和背景仍有细小残留。','000365':'新模型g1降低黑块和彩色伪影，但裤腿、马身和下方横线仍不自然。'}
write(OUT/'visual_review.json',dict(completed=True,quality_accepted=False,decision=decision,scope='全部6例8列原尺寸局部对照；不是全部素材视觉验收',notes=notes))
lines=['# 用户素材合成图修复能力诊断（2026-11-12）','',decision,'','使用原始素材合成的现有开发图，1024、精确明显变化选区（差值>=24）、无膨胀，strength0.95、28实际步、seed42；仅对比CFG1与7.5。原版SDXL是消融对照；研究主线保持SDXL+LoRA。24次新推理、12份显式复用；36份输出指标重算、哈希和选区外不变检查通过。无新训练。','','| 案例 | 新LoRA CFG1 相对输入MSE | 数值最优 |','|---|---:|---|']
for r in s:
    scores=r['scores'];change=(scores['new_g1']['visible_damage_mse']/scores['input']['visible_damage_mse']-1)*100
    lines.append(f"| {r['id']} | {change:+.2f}% | {r['best_numeric_arm']} |")
lines+=['','这里的改善只针对固定明显选区；选区外淡纹按要求保留。降低CFG与改善在这些固定案例中有直接对照证据，尚未验证普遍有效，也不能归因于单独的数据覆盖或训练时长变化。此前250案例CFG7.5失败结论保留。','','人工检查：']+[f'- {k}：{v}' for k,v in notes.items()]
lines+=['','[全部对比](../artifacts/evaluations/material_repair_probe_20261112/index.html)']
(ROOT/'docs/material_repair_probe_20261112.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
row=next(r for r in p['cases'] if r['id']=='regression_clean_near_000022_fine_texture')
panel=Image.new('RGB',(1536,550),'white');d=ImageDraw.Draw(panel)
for i,(label,path) in enumerate([('Reference',row['target']),('Damaged input',row['input']),('New LoRA / CFG 1',OUT/row['id']/'new_g1.png')]):
    panel.paste(Image.open(path).convert('RGB').resize((512,512)),(i*512,0));d.text((i*512+10,524),label,fill='black')
panel.save(OUT/'example.jpg',quality=97)
page=OUT/'index.html';t=page.read_text(encoding='utf-8');t=t.replace('<h1>素材合成图：固定选区修复检查</h1>','<h1>素材合成图：固定选区修复检查</h1><p>'+decision+'</p>');page.write_text(t,encoding='utf-8')
class Check(HTMLParser):
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ['href','src']:
                u=urlparse(v);path=Path(unquote(u.path).lstrip('/')) if u.scheme=='file' else OUT/v
                assert path.is_file(),v
c=Check();c.feed(t)
write(OUT/'completion.json',dict(completed=True,quality_accepted=False,decision=decision,links_verified=True,report='docs/material_repair_probe_20261112.md'))
agents=ROOT/'AGENTS.md';t=agents.read_text(encoding='utf-8');t=t.replace('# Project training conventions\n','# Project training conventions\n\n- Material inference probe (2026-11-12): `docs/material_repair_probe_20261112.md`; six fixed texture-composited cases, base/previous/new LoRA x CFG1/7.5, 24 fresh+12 reused outputs verified. New LoRA CFG1 best visible MSE in5/6, substantially suppresses prior artifacts; residual wear/structure issues persist. Diagnostic selected subset, not250-case validation or real automatic pipeline acceptance. Prior CFG7.5 failure remains valid. No training/promotion.\n',1);agents.write_text(t,encoding='utf-8')
print('\n'.join(lines[:16]))
