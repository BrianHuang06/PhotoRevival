"""Small local report and native-pixel boards for the frozen shoulder diagnostic."""
from __future__ import annotations
import html
import io
from pathlib import Path
import sys
from html.parser import HTMLParser
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.diagnostics import ablate_r2_shoulder as e


def table(head, rows):
    cells = lambda tag, values: ''.join(f'<{tag}>{html.escape(str(v))}</{tag}>' for v in values)
    return '<div class="scroll"><table><thead><tr>'+cells('th', head)+'</tr></thead><tbody>'+''.join('<tr>'+cells('td', row)+'</tr>' for row in rows)+'</tbody></table></div>'


def main():
    p = e.frozen(); records = e.read(e.OUT/'records.json'); a = e.read(e.OUT/'analysis.json')
    assert e.read(e.OUT/'verification.json')['status'] == 'passed'
    rows_by_id = {r['case']['id']: r for r in records}; choices = []
    for arm in e.ARMS:
        def change(r):
            old, new = (r['arms'][arm][c] for c in e.CONDITIONS)
            return new['axis_radius1']/new['axis_pixels']-old['axis_radius1']/old['axis_pixels']
        choices.append((max(records, key=lambda r:(change(r),r['case']['id']))['case']['id'], arm+'最大中心线恢复'))
        choices.append((min(records, key=lambda r:(change(r),r['case']['id']))['case']['id'], arm+'最大中心线下降'))
    choices += [('r2_withheld__image-007_w2_d12_bright','事前固定：首来源、宽2、亮'),
                ('r2_withheld__photo-0414_w1_d12_dark','事前固定：photo-0414、宽1、暗')]
    merged = {}
    for cid, reason in choices:
        merged.setdefault(cid, []).append(reason)
    assert len(merged) <= 6
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 20)
    examples = []
    for i, (cid, reasons) in enumerate(merged.items(), 1):
        r = rows_by_id[cid]; v = e.pair(r['case'], p)
        truth_image = v['clean'].copy()
        for region, color in [(v['main'], (30,190,120)), (v['shoulder'], (240,160,20)), (v['axis'], (0,230,250))]:
            truth_image = e.base.overlay(truth_image, region, color)
        panels = [('原始 R2 输入',v['original']), ('仅移去净反号旁带',v['shoulder_removed']), ('注入前底图',v['clean']), ('主带绿 / 中心轴青 / 移除区域橙',truth_image)]
        with np.load(e.PARENT/'masks'/(cid+'.npz')) as old, np.load(e.OUT/'masks'/(cid+'.npz')) as new:
            for arm, label in [('control','对照'),('paired','候选')]:
                masks = [old[arm+'_selected'],new[arm]]
                for cond, mask, desc in zip(e.CONDITIONS,masks,['原旁带','去旁带']):
                    value = r['arms'][arm][cond]
                    title = f'{label} {desc}：主带轴 {value["axis_radius1"]/value["axis_pixels"]:.1%}'
                    panels.append((title,e.base.overlay(v[cond],mask,(240,60,90))))
                panels += [(label+' 原输入→预测mask→Telea',e.base.repair(v['original'],masks[0])),
                           (label+' 去旁带→预测mask→Telea',e.base.repair(v['shoulder_removed'],masks[1]))]
        board = Image.new('RGB',(2048,1740),'#101823'); draw = ImageDraw.Draw(board)
        draw.text((12,10),cid+' | '+'；'.join(reasons),font=font,fill='white')
        for k,(label,image) in enumerate(panels):
            col,row=k%4,k//4; xx,yy=col*512,56+row*560
            draw.text((xx+8,yy+7),label,font=font,fill='white')
            board.paste(Image.fromarray(image),(xx,yy+40))
        path=f'examples/{i:02d}.png'; data=io.BytesIO(); board.save(data,format='PNG')
        e.store(path,data.getvalue())
        examples.append(dict(id=cid,reasons=reasons,path=path,size=list(board.size),native_panel_size=[512,512]))
    e.write('examples.json',examples)
    fmt=lambda x:f'{100*x:.2f}%'
    pp=lambda x:f'{100*x:+.2f} pp'
    main_rows=[]
    for arm,label in [('control','同预算对照'),('paired','配对约束候选')]:
        q=a['overall'][arm]; old,new=(q[c] for c in e.CONDITIONS); u=a['uncertainty'][arm]
        main_rows.append([label,fmt(old['axis_radius1_recall']),fmt(new['axis_radius1_recall']),pp(q['gains']['axis_radius1_recall']),
                          ' ～ '.join(pp(x) for x in u['source_bootstrap_95ci']),f'{u["improving_sources"]}/12',
                          f'{fmt(old["main_recall"])} → {fmt(new["main_recall"])}',f'{old["zero_main_tp_tracks"]} → {new["zero_main_tp_tracks"]}'])
    strata=[]
    for group,arms in a['by_group'].items():
        strata.append([group]+[pp(arms[arm]['gains']['axis_radius1_recall']) for arm in e.ARMS])
    source_rows=[]
    for sid,arms in a['by_source'].items():
        source_rows.append([sid]+[pp(arms[arm]['gains']['axis_radius1_recall']) for arm in e.ARMS])
    repair_rows=[]
    for arm,label in [('control','同预算对照'),('paired','配对约束候选')]:
        q=a['overall'][arm]
        for cond,desc in [('original','原旁带'),('shoulder_removed','去旁带')]:
            v=q[cond]; repair_rows.append([label+' / '+desc,f'{v["input_mse"]:.6f}',f'{v["repair"]["whole_mse"]:.6f}',
                f'{v["input_mse"]-v["repair"]["whole_mse"]:.6f}',f'{v["repair"]["main_visible_contribution"]:.6f}',
                f'{v["repair"]["unchanged_outside_contribution"]:.6f}',v['selected_outside_pixels'],f'{v["worse_than_input"]}/48'])
    description='去掉旁带后，中心线检出没有普遍恢复。按事前判据停止“旁带是主要干扰”这条支线，不据此新增训练或调参。'
    assert e.read(e.OUT/'decision.json')['outcome']=='little_or_negative_recovery'
    content='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>R2 主带固定、旁带移除诊断</title><style>
body{margin:0;background:#f4f6f8;color:#172532;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1280px;margin:0 auto;padding:36px 24px 70px}h1{font-size:30px}h2{font-size:23px;margin-top:34px}.lead{padding:20px;background:#e2f1eb;border-left:5px solid #287765;border-radius:8px}.meta{color:#526573}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:white;font-size:14px}td,th{padding:10px 12px;border:1px solid #dce3e8;text-align:left;white-space:nowrap}th{background:#e9eef2}figure{margin:24px 0}img{width:100%;height:auto;display:block;border-radius:6px}a{color:#176458}code{background:#e9eef2;padding:2px 5px}li{margin:6px 0}</style><main>
<p class="meta">2026-10-26 · 12 个重复开发来源 · 48 对输入 · 两版冻结检测器 · 0 训练 / 0 下载</p>
<h1>反向旁带是不是主要漏检原因？</h1>'''
    content+=f'<p class="lead">{description}</p>'
    content+='<p>每对输入保持划痕主带和中心轴像素逐字节一致，只把净反号旁带恢复为注入前底图。原图预测复用缓存；新图推理 96 次，另有 8 次旧图复现检查。对照阈值 0.77，候选阈值 0.24，均不重新选择。</p>'
    content+='<h2>同一主带上的检测变化</h2><p>中心线检出率：原可见中心轴距“预测正确的主带像素”不超过 1 像素。先在每个来源汇总计数，再对 12 来源等权平均；两条件用完全相同的标签分母。置信区间仅为重复开发来源的配对自助法描述，不能代表真实泛化。</p>'
    content+=table(['模型','原旁带中心线','去旁带中心线','变化','变化的来源自助法95%区间','改善来源','主带像素召回','零主带检出轨迹 /192'],main_rows)
    content+='<h2>平均值是否掩盖宽度差异？</h2><p>宽 1 组两版下降约 1.18 / 1.68 个百分点，宽 2 组回升约 1.34 / 1.15 个百分点；没有形成广泛恢复。细分亮暗组也未达到事前定义的 5 个百分点恢复幅度。</p>'
    content+=table(['固定组合','对照中心线变化','候选中心线变化'],strata)
    content+='<details><summary>展开全部 12 个来源</summary>'+table(['来源','对照中心线变化','候选中心线变化'],source_rows)+'</details>'
    content+='<h2>固定 Telea 的修复核查</h2><p>移除旁带本身减少了输入损坏，不能把两条件的整图误差下降当作模型改进。表中同时给出各自输入误差、修复收益和相同主带上的残余误差；所有修复仍只使用各模型预测 mask，Telea 半径固定 3。</p>'
    content+=table(['模型 / 输入','输入 MSE','修复 MSE','相对自身输入减少','主带误差贡献','未注入区误差贡献','未注入区选中像素','修复比自身输入差'],repair_rows)
    content+='<p>两版在 48 个样本中修复比自身输入更差的数量分别保持 10 和 14。未注入区选中像素反而略增；底图可能含未知旧伤，该区域指标是合成任务的误检代理。</p>'
    content+='<h2>原生像素对照</h2><p>按预先约定选取两版变化最大/最小的病例，并加入两张固定病例；这些图用于解释变化，不代替全量统计。每幅子图原生 512×512，无缩放推理。红色为预测，绿色为共同主带标签，青色为中心轴，橙色为移除区域。点击图片可查看原尺寸。</p>'
    for item in examples:
        label=item['id']+' · '+'；'.join(item['reasons'])
        content+=f'<figure><a href="{item["path"]}"><img loading="lazy" src="{item["path"]}" alt="{html.escape(label)}"></a><figcaption>{html.escape(label)}</figcaption></figure>'
    content+='<h2>这次结果改变了什么决定？</h2><p>不再为“反向旁带妨碍主体检测”增加训练、调阈值或调旁带强度。已有候选在 R0/R1 的局部收益继续保留，但先前跨绘制保护条件失败的判定不变，产品默认模型不变。</p><p>剩余问题是两版共同漏掉细弱主带。若继续推进，应先复用训练清单和已有预测，核查原生尺度的可见宽度、有效对比度与背景纹理覆盖是否缺位；没有可验证的数据缺口，就不重复此前的弱划痕过采样。</p>'
    content+='<h2>复现与边界</h2><ul><li>独立核验：48 对像素重建，192 组 EDT 检测 / Telea 重放，768 组轨迹检查；全部通过。</li><li>这是合成探针敏感性诊断，不是新检测器；已知真值才能移除旁带，因此不能直接部署为预处理。</li><li>移除的是净反号区域；保留主带内原先叠加的高斯旁带贡献，避免改变主带像素。</li><li>192 条轨迹共享来源与路径，不是 192 个独立照片。未使用新真实标注，未评估历史 54 来源。</li><li>未保存浮点分数或新增模型权重；HTML 做本地链接与图片完整性检查，未进行浏览器布局验证。</li></ul>'
    content+='<p>'+ ' · '.join(f'<a href="{f}">{label}</a>' for f,label in [('plan.json','事前计划'),('protocol.json','冻结协议'),('analysis.json','完整统计'),('verification.json','独立核验'),('decision.json','判定'),('execution.json','运行记录')])+'</p></main></html>'
    e.store('index.html',content.encode('utf-8'))
    class Links(HTMLParser):
        def __init__(self): super().__init__(); self.links=[]
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('src','href'): self.links.append(v)
    parser=Links(); parser.feed(content)
    for link in parser.links: assert (e.OUT/link).is_file(),link
    for item in examples:
        with Image.open(e.OUT/item['path']) as im: im.verify()
    e.write('report_verification.json',dict(status='passed',script_sha256=e.sha(__file__),relative_links_checked=len(parser.links),
        image_count=len(examples),native_panel_size=[512,512],browser_layout_verified=False,images_visually_reviewed=False))
    print('REPORT',len(examples),'native-pixel boards;',e.size(),'bytes',flush=True)


if __name__ == '__main__':
    main()
