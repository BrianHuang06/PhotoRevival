"""Local, evidence-linked dataset report; no model-performance claims."""
from pathlib import Path
from html import escape
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.data import build_native_point_mixed_v2 as data

OUT = data.OUT
read, write, sha = data.read, data.write, data.sha


def link(path):
    return escape(os.path.relpath(path, OUT).replace('\\', '/'), quote=True)


def main():
    p = data.frozen()
    v = read(OUT / 'verification.json')
    assert v['status'] == 'passed'
    s = read(OUT / 'generation_summary.json')
    a = read(OUT / 'audit_summary.json')
    sampling = read(OUT / 'sampling.json')
    r = read(OUT / 'source_visual_review.json')
    unique = sum(s['unique_rgb_inputs_by_role'].values())
    categories = {'outdoor_scene': '户外', 'architecture': '建筑', 'single_portrait': '单人人像',
                  'group_portrait': '多人像', 'other': '其他', 'indoor_scene': '室内'}
    table = ''.join(f'<tr><td>{categories[k]}</td><td>{n}</td><td>{n / 570:.1%}</td></tr>'
                    for k, n in sorted(sampling['corrected_content_counts'].items(), key=lambda kv: -kv[1]))
    previews = read(OUT / 'generator_previews.json')
    galleries = ''.join(f'''<figure><figcaption>{i['id']:02d} · {escape(i['group']['source_id'])} ·
      {escape(i['group']['family'])} · {escape(i['group']['density'])} / {escape(i['group']['layout'])}</figcaption>
      <a href="{link(ROOT / i['path'])}"><img loading="lazy" src="{link(ROOT / i['path'])}" alt="五种输入和相应类别标签"></a></figure>''' for i in previews)
    sheets = ''.join(f'<a href="{link(ROOT / q["path"])}"><img loading="lazy" src="{link(ROOT / q["path"])}" alt="来源缩略图表"></a>' for q in read(OUT / 'source_sheets.json'))
    examples = []
    for index, description in [(244, '保留：整图显示飞散泥土属于爆炸场景，不能凭裁块黑斑把场景内容标成破损。'),
                                (571, '隔离：人像原图有广泛斑驳，本版暂不将其用作配对参考，原文件保留。')]:
        row = next(q for q in data.sources().values() if q['audit_index'] == index)
        examples.append(f'<article><h3>{index}号 · {escape(row["source_id"])}</h3><p>{description}</p><a href="{link(ROOT / row["original_path"])}"><img loading="lazy" src="{link(ROOT / row["original_path"])}" alt="用于判断上下文的原图"></a></article>')
    binrows = ''.join(f'<tr><td>{k}</td><td>{n:,}</td></tr>' for k, n in s['visible_point_contrast_bins'].items())
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>原生点状与混合破损数据 v2</title><style>
:root{{color-scheme:light}}*{{box-sizing:border-box}}body{{margin:0;background:#eef2f5;color:#183044;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}}
main{{max-width:1200px;margin:auto;padding:36px 24px 70px}}h1{{font-size:34px;line-height:1.25}}h2{{margin-top:34px}}p{{max-width:100ch}}
.tag{{color:#14674e;font-weight:700}}.cards,.two{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}.two{{grid-template-columns:1fr 1fr}}
.cards>div,article,.notice{{background:white;border:1px solid #d7e0e7;border-radius:12px;padding:20px}}.cards strong{{display:block;font-size:32px}}
.notice{{border-left:5px solid #b77a22}}a{{color:#155ca0}}table{{border-collapse:collapse;background:white;min-width:420px}}td,th{{padding:9px 18px;border-bottom:1px solid #dce3e8;text-align:left}}
figure{{margin:24px 0;background:white;border-radius:10px;overflow:hidden;border:1px solid #dce3e8}}figcaption{{padding:10px 16px;font-weight:650}}img{{max-width:100%;height:auto;display:block}}article img{{max-height:520px;object-fit:contain;margin:auto}}
.sheets{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}small{{color:#516576}}code{{overflow-wrap:anywhere}}details{{margin:20px 0}}summary{{cursor:pointer;font-weight:650}}@media(max-width:700px){{.cards,.two,.sheets{{grid-template-columns:1fr}}table{{min-width:100%}}h1{{font-size:28px}}}}
</style><main><p class="tag">2026-10-27 · 数据准备完成 · 全量像素及标签核验通过</p>
<h1>原生点状与混合破损数据 v2</h1>
<p>用现有照片扩充独立背景，并丰富可追溯的点状形态。保持先检测再修复；本轮完成数据集、读取器和核验，训练及模型推理均为0。</p>
<div class="cards"><div><strong>570</strong>独立训练来源／原生裁块</div><div><strong>12</strong>既有开发来源</div><div><strong>{s['logical_conditions']:,}</strong>逻辑条件</div><div><strong>{unique:,}</strong>去重后的RGB输入</div></div>
<p class="notice">这些输入来自582张底图，不能称为23,520张独立照片。底图未获人工无损认证：标签只描述新增合成破损，未注入区是弱参考。数据正确性通过不等于检测或真实照片修复已经提升。</p>
<h2>规模与质量分别改了什么</h2>
<table><tr><th>维度</th><th>此前点状／混合诊断</th><th>本版</th></tr>
<tr><td>专项训练来源</td><td>点状4；混合数据训练角色8</td><td>570，全部来自既有训练划分</td></tr>
<tr><td>点状外观</td><td>混合诊断以椭圆点为主</td><td>不规则缺口＋颗粒剥落用于训练；软斑只用于开发</td></tr>
<tr><td>强度与布局</td><td>少量固定程序变体</td><td>亮／暗、弱／中／强，稀疏8–24、密集80–160个图元，分离／相交</td></tr>
<tr><td>混合监督</td><td>已有同图线点与两种顺序</td><td>保留；全量复算可见、遮挡、抵消及类别贡献</td></tr>
<tr><td>存储方式</td><td>小规模图层包</td><td>原图引用＋种子＋校验哈希；不另存全量RGB和分数</td></tr></table>
<h2>来源质量核查</h2><p>571个训练来源和12个开发来源完成文件、尺寸与原生裁块回放检查；训练571张中心裁块做了缩略图检查，另检查3张原生细节、2张完整原图。未发现完全重复或本次pHash距离≤6内的近重复，这不等于排除所有近似重复。隔离1个来源，发布570个中心裁块；另外571个候选裁块只保留坐标和统计，本版未纳入训练。</p>
<div class="two">{''.join(examples)}</div>
<p>模糊、偏暗、低对比和复杂纹理均保留为可审计标记，不直接等同损坏。元数据中571张全部带existing_damage标签，因此不能把目录名clean_near或旧质量标签当作人工确认的无损真值。</p>
<table><tr><th>内容元数据</th><th>来源数</th><th>占比</th></tr>{table}</table>
<p><small>类别为整图继承元数据，仅对244号明确错误做了修正；裁块可能不含整图主体。建议来源概率∝类别来源数的−½次方，缓和建筑／户外占比；这是数据采样建议，不是已验证的损失权重。</small></p>
<details><summary>展开已检查的12张来源缩略图表</summary><div class="sheets">{sheets}</div></details>
<h2>标签与划分</h2><p>训练：570×2种形态×2密度×2布局＝4,560组，每组5条件，共22,800条件，{s['unique_rgb_inputs_by_role']['train']:,}个不同输入。开发：12×3种形态×2密度×2布局＝144组，共720条件，{s['unique_rgb_inputs_by_role']['development']:,}个不同输入。相同底图控制、仅线条件及分离时的两个顺序存在重复。</p>
<p>点线类别允许重叠。最终图与底图的最大RGB差达到3才算总可见损伤；移除某类后的变化也达到3才算该类可见贡献。被覆盖、相互抵消、贡献不明或已有不确定性的像素按对应规则忽略。修复参考是注入前底图，不代表原生瑕疵已经修复。</p>
<p>按来源、内容组、原图及裁块哈希隔离训练／开发／历史回归。历史12来源多次使用，仍称开发集；54回归来源只比对旧元数据，本轮未读取像素。soft_pit仅留在开发清单，但与训练形态共享合成与标签代码，不能宣称独立真实域盲测。</p>
<h2>全量核验</h2><p>{v['native_crops_verified']}个原生裁块、{v['groups_replayed']:,}组种子、{v['rgb_conditions_independently_composited']:,}个输入和{v['label_bit_planes_independently_derived']:,}个标签位平面核验通过。用浮点实现独立复算整数合成结果；校验两布局的图元形状／强度配对、类别可见语义、分离间距、相交顺序差异及注入范围外像素不变。</p>
<table><tr><th>实际点状像素差分档</th><th>累计像素计数</th></tr>{binrows}</table>
<p><small>按组累计，布局变体相关；并非独立像素统计。support_under3为已有注入但低于可见门槛，不强行当作阳性。</small></p>
<h2>固定样例预览</h2><p>每个内容层按种子选一张，共6张训练样例；加2张预定开发样例。五列依次为：无新增损伤、仅线、仅点、先线后点、先点后线。下排：绿色线、红色点、紫色共同贡献、橙色忽略、黄色贡献不明。点击可查看原尺寸。</p>{galleries}
<h2>怎样判断下一步值得做</h2><p>下一项应是同初始化、同更新预算的小规模数据对照，先回答扩充来源与点状外观能否改善留出来源，而不是继续加训练时长。分别报告匹配／留出形态、稀疏／密集、单类／混合的召回、精确率、未注入区误改，以及固定Telea修复误差。原线状检测和整体修复退步时，不因点状召回上升就替换默认。</p>
<p>训练前还须明确弱参考区的监督策略，不能将本版normal_proxy直接升级为硬正常标签；不得按测试真值挑专家权重。当前数据不能解决真实破损的全部外观、污渍、撕裂或大面积缺失，也未证明模型收益。</p>
<p><a href="DATASET_CARD.md">数据卡与读取示例</a> · <a href="protocol.json">冻结协议</a> · <a href="train_manifest.json">训练清单</a> · <a href="development_manifest.json">开发清单</a> · <a href="verification.json">独立核验</a> · <a href="generation_summary.json">生成统计</a> · <a href="sampling.json">采样建议</a> · <a href="source_visual_review.json">来源复核记录</a></p>
<small>生成阶段的pending状态保留作过程记录；最终交付状态见completion.json。HTML链接与图像面板会作静态核验，未声称完成浏览器渲染测试。</small></main></html>'''
    with (OUT / 'index.html').open('x', encoding='utf-8') as f:
        f.write(body)
    card = f'''# Native point and mixed damage v2 — 2026-10-27

Verified synthetic dataset preparation only. No training, inference, downloads or product default change.

## Source and release scope

- 570 training source photos, one native 512×512 center crop each; 12 historically reused development source photos.
- 4,560 training groups / 22,800 logical conditions / {s['unique_rgb_inputs_by_role']['train']:,} distinct RGB inputs.
- 144 development groups / 720 logical conditions / {s['unique_rgb_inputs_by_role']['development']:,} distinct RGB inputs.
- Five conditions per group: control, line_only, spot_only, line_then_spot, spot_then_line.
- Original photographs are referenced, not duplicated. Versioned seeds reproduce layers and labels. Required installed versions and file hashes are in protocol.json; this release depends on those local originals and scripts.
- One source quarantined for widespread native mottling; 571 alternate crop candidates NOT released. Source244 retained after full-image context showed an explosion rather than paper loss.
- Existing source quality/content tags are noisy. Contact-sheet review is not native pixel certification. Historical54 images were not opened. Cross-role original/content/crop hashes were checked using metadata.

## Generation and confidence

Two training point families: ragged_chip and granular_flake. soft_pit appears only in development. All share compositing/visibility infrastructure; appearance holdout is limited, not a real-world blind test. New seed recipes do not erase historical exposure of the 12 development sources. Procedural line layers are unchanged controls, not reopened weak-longline research.

Every group has sparse8–24 or dense80–160 point primitives; overlapping primitives may merge. RGB paint uses local blurred color plus light/dark contrast and grain. The two layouts share point shape/strength seeds and use separate placement seeds. Point geometry is replayed with the original generator; composition and labels are checked independently. Actual visible contrast, not the requested scalar alone, determines positive labels.

16 boolean mask channels are decoded from uint16; see protocol.json bits. Visible total damage requires max RGB difference≥3 from the injection-free reference; class contribution additionally requires≥3 counterfactual difference after removing that class. line_visible and spot_visible are nonexclusive. Hidden/cancelled/subthreshold/class-ambiguous regions have corresponding ignores. The control means no NEW injection, NOT no original damage. normal_proxy is weak-reference material and MUST NOT automatically become reliable hard-normal supervision. No default loss multiplier is prescribed here.

Repair target is the injection-free original crop, which may itself contain native damage. No true clean-restoration target is fabricated. Future experiments must freeze supervision choices, source-level aggregation, training budget, thresholds and guards separately. Source sampling suggestions in sampling.json are not model loss weights.

## Load an exact frozen condition

```python
from scripts.data import build_native_point_mixed_v2 as data

protocol = data.frozen()  # validate versions/references separately when changing environments
manifest = data.read(data.OUT / 'train_manifest.json')
groups = {{g['id']: g for g in data.read(data.OUT / 'groups.json')}}
group = groups[manifest['group_ids'][0]]
damaged_rgb, weak_reference_rgb, masks = data.load_case(group, 'line_then_spot')
# Images: uint8 RGB512x512. Masks: boolean512x512. No resize.
# Do not interpret ~masks['spot_visible'] as certain normal pixels.
```

Load train_manifest.json for training; never concatenate the development manifest, quarantined sources or alternate candidates. Dataset condition repetitions are correlated, not independent photos. Match experimental exposure budgets rather than treating one full expanded epoch as comparable to one smallfit epoch. The 25% control /25% line /25% point /25% mixed proposal is a sampling baseline only and requires a frozen training plan; it does not prove retention or remove weak-negative uncertainty.

## Reproducibility and validation

Audit: scripts/data/audit_native_damage_pool.py. Generator: scripts/data/build_native_point_mixed_v2.py. Independent checker: scripts/data/verify_native_point_mixed_v2.py. Scripts use exclusive creation to protect existing artifacts; do not rerun build into the frozen release. Online load_case may be called repeatedly.

Verified582 native crops,23,520 RGB conditions and376,320 label bit planes;20 loader calls and196,608 color/alpha rounding comparisons. Inspect verification.json for exact counts and limitations. No all-condition RGB cache or model checkpoints. Full artifact bytes and hashes are recorded by completion.json. Local report index.html includes eight seeded previews and12 source sheets; data shape correctness does not establish realistic appearance or model gain.
'''
    with (OUT / 'DATASET_CARD.md').open('x', encoding='utf-8') as f:
        f.write(card)
    write(OUT / 'report_provenance.json', {'report_sha256': sha(OUT / 'index.html'),
        'dataset_card_sha256': sha(OUT / 'DATASET_CARD.md'), 'verification_sha256': sha(OUT / 'verification.json'),
        'report_script_sha256': sha(Path(__file__))})
    print('Report and dataset card written.', flush=True)


if __name__ == '__main__':
    main()
