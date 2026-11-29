"""Local browsable three-model comparison, from audited results only."""
import json,html
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'artifacts/evaluations';OUT=BASE/'fusion_repair_cfg1_20261116';DET=BASE/'detector_fusion_20261116'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def main():
    a=read(OUT/'analysis.json');d=read(DET/'summary.json');assert read(OUT/'verification.json')['passed']
    names=dict(current='当前检测器',eomt='全量 EoMT',fusion='融合模块');groups=dict(all='全部250例',light='亮色125例',dark='暗色125例',assessment='19来源167例')
    table=[]
    for group,label in groups.items():
        for arm,name in names.items():
            m=a['groups'][group]['means'][arm];s=d[group][arm]
            table.append(f'<tr><td>{label}</td><td>{name}</td><td>{s["recall"]*100:.2f}%</td><td>{s["normal_fpr"]*100:.4f}%</td><td>{m["visible_damage_mse"]:.3f}</td><td>{m["all_damage_mse"]:.3f}</td><td>{m["normal_mae"]:.5f}</td></tr>')
    controls='；'.join(f'{name}：检出率{d["line"][arm]["recall"]*100:.2f}%，正常误检{d["line"][arm]["normal_fpr"]*100:.4f}%' for arm,name in names.items())
    cards=[]
    for r in a['cases']:
        cid=html.escape(r['id']);m=r['metrics'];dc=100*(m['fusion']['visible_damage_mse']/m['current']['visible_damage_mse']-1);de=100*(m['fusion']['visible_damage_mse']/m['eomt']['visible_damage_mse']-1)
        nc=m['fusion']['normal_mae']-m['current']['normal_mae'];ne=m['fusion']['normal_mae']-m['eomt']['normal_mae']
        tone='亮色' if r['tone']=='light' else '暗色';split='19来源评估' if r['split']=='assessment' else '10来源校准'
        rows=''.join(f'<tr><td>{name}</td><td>{m[arm]["visible_damage_mse"]:.3f}</td><td>{m[arm]["all_damage_mse"]:.3f}</td><td>{m[arm]["normal_mae"]:.5f}</td></tr>' for arm,name in names.items())
        links=' · '.join(f'<a href="{cid}/{arm}.png">{name}原尺寸</a>' for arm,name in names.items())
        cards.append(f'<article data-tone="{r["tone"]}" data-split="{r["split"]}" data-dc="{dc}" data-de="{de}" data-nc="{nc}" data-ne="{ne}" data-id="{cid}"><h2>{cid}</h2><p>{tone} · {split} · 照片来源：{html.escape(r["source"])}</p><p>融合明显破损误差：相对当前 <b>{dc:+.2f}%</b>，相对 EoMT <b>{de:+.2f}%</b>（负值更好）</p><img loading="lazy" src="{cid}/comparison.jpg" alt="输入、当前检测器修复、EoMT修复、融合修复"><p>{links}</p><table><thead><tr><th>模型</th><th>明显破损 MSE ↓</th><th>全破损 MSE ↓</th><th>正常 MAE ↓</th></tr></thead><tbody>{rows}</tbody></table></article>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>冻结双检测器融合｜完整修复对照</title>
<style>body{max-width:1400px;margin:32px auto;padding:0 20px;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#202932;background:#f4f6f8}h1{font-size:28px}h2{font-size:19px;overflow-wrap:anywhere}section,article{background:white;padding:20px;margin:18px 0;border:1px solid #dae0e6;border-radius:10px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #e1e6eb;text-align:right}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}th{background:#f1f4f7}img{max-width:100%;height:auto}a{color:#15549b}select,input{padding:8px;margin:4px;border:1px solid #bbc6d1;border-radius:5px;font:inherit}label{display:inline-block;margin-right:12px}.muted{color:#536170}.scroll{overflow-x:auto}#filters{position:sticky;top:0;z-index:2;background:#f4f6f8;padding:10px 0;border-bottom:1px solid #ccd4dc}article[hidden]{display:none}</style>
<h1>冻结双检测器融合：完整检测与修复对照</h1><p>两个原检测器保持冻结，只训练融合模块2500步。修复统一使用原始 SDXL Inpainting＋同一 LoRA，CFG=1、长边1024、strength=0.95、实际28步、seed=42。</p>
<p class="muted">250例为29个重复使用的照片来源与已知破损素材，属于开发评测；不代表250张独立照片或真实老照片盲测。检测率是像素召回；修复误差越低越好，但不等同于语义修复成功。正常区域仅指可信未修改区域，浅纹理与不确定标签另行处理。</p>
<p><a href="../../../docs/fusion_repair_cfg1_20261116.md">完整修复报告</a> · <a href="../../../docs/detector_fusion_20261116.md">检测报告</a> · <a href="review.html">预定代表与失败裁片</a> · <a href="index.html">含8张真实图的全部对照</a></p>
<section><h2>全量结果</h2><div class="scroll"><table><thead><tr><th>范围</th><th>模型</th><th>破损检出率 ↑</th><th>正常误检率 ↓</th><th>修复明显破损 MSE ↓</th><th>修复全破损 MSE ↓</th><th>修复正常 MAE ↓</th></tr></thead><tbody>TABLE</tbody></table></div><p>6组细划痕控制（仅检测）：CONTROLS</p></section>
<div id="filters"><label>破损<select id="tone"><option value="">全部</option><option value="light">亮色</option><option value="dark">暗色</option></select></label><label>来源组<select id="split"><option value="">全部</option><option value="assessment">19来源评估</option><option value="calibration">10来源校准</option></select></label><label>排序<select id="sort"><option value="id">素材编号</option><option value="dc">相对当前：破损退步最多</option><option value="de">相对EoMT：破损退步最多</option><option value="nc">相对当前：正常误修增加最多</option><option value="ne">相对EoMT：正常误修增加最多</option><option value="gain">相对当前：破损改善最多</option></select></label><input id="search" placeholder="搜索素材编号或照片来源" aria-label="搜索"><span id="count"></span></div>
<main id="cases">CARDS</main><script>const cards=[...document.querySelectorAll('article')];function update(){const t=document.querySelector('#tone').value,s=document.querySelector('#split').value,q=document.querySelector('#search').value.toLowerCase(),k=document.querySelector('#sort').value;cards.sort((a,b)=>k==='id'?a.dataset.id.localeCompare(b.dataset.id):k==='gain'?+a.dataset.dc-+b.dataset.dc:+b.dataset[k]-+a.dataset[k]);let n=0;for(const c of cards){c.hidden=!!((t&&c.dataset.tone!==t)||(s&&c.dataset.split!==s)||(q&&!c.textContent.toLowerCase().includes(q)));if(!c.hidden)n++;document.querySelector('#cases').append(c)}document.querySelector('#count').textContent=n+' / 250例'}document.querySelectorAll('select,input').forEach(x=>x.addEventListener('input',update));update();</script></html>'''
    page=page.replace('TABLE',''.join(table)).replace('CONTROLS',controls).replace('CARDS',''.join(cards));path=OUT/'comparison.html';path.write_text(page,encoding='utf-8')
    import re
    for link in re.findall(r'(?:src|href)="([^"]+)"',page):assert (OUT/link).exists(),link
    assert page.count('<article ')==250
    print('Built250-case filterable three-model comparison:',path)
if __name__=='__main__':main()
