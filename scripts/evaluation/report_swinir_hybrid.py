"""Score saved Hybrid/SwinIR masks and show all frozen legacy references."""
from __future__ import annotations
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import scratch_swinir_hybrid as exp
from report_legacy_scratch import aggregate, LABELS as OLD_LABELS

OUT = exp.OUT
LABELS = {**OLD_LABELS, "hybrid_direct": "旧 Hybrid 规则（原图）",
          "hybrid_resize_control": "旧 Hybrid 规则（仅缩放）", "hybrid_swinir": "SwinIR＋旧 Hybrid 规则"}


def audit(protocol, records):
    assert len(records) == len(protocol["inputs"]) == 47
    old = {r["sample_id"]: r for r in exp.read(exp.PREV / "records.json")}
    checked = 0
    for record, item in zip(records, protocol["inputs"]):
        assert record["sample_id"] == item["sample_id"]
        for mode, output in record["outputs"].items():
            for key in ("raw", "mask"):
                assert exp.sha(OUT / output[key+"_path"]) == output[key+"_sha256"]
            raw, mask = (np.asarray(Image.open(OUT / output[k+"_path"])) for k in ("raw", "mask"))
            assert list(mask.shape[::-1]) == item["working_size"]
            np.testing.assert_array_equal(mask, (raw >= 128).astype(np.uint8)*255)
            assert exp.score(mask, item) == output["scores"]
            assert exp.score(raw, item) == output["raw_positive_scores"]
            if mode in exp.NEW_MODES:
                assert exp.sha(OUT / output["native_path"]) == output["native_sha256"]
                native = Image.open(OUT / output["native_path"])
                assert native.size == (512, 512)
                np.testing.assert_array_equal(raw, np.asarray(native.resize(tuple(item["working_size"]), Image.Resampling.NEAREST)))
            else:
                assert output == old[item["sample_id"]]["outputs"][mode]
                for key in ("raw", "mask"):
                    assert exp.sha(exp.PREV / output[key+"_path"]) == output[key+"_sha256"]
            checked += 1
        for output in record["hybrid_followup"].values():
            assert exp.sha(OUT / output["path"]) == output["sha256"]
    complete = exp.read(OUT / "status.json")["status"] == "complete"
    if complete:
        assert checked == 517 and all(set(r["outputs"]) == set(exp.MODES) for r in records)
    return dict(complete=complete, inputs=47, masks_verified=checked, frozen_hashes_match=True,
                reference_results_unchanged=True, primary_secondary_metrics_recomputed=True,
                native512_mapping_verified=True, preprocessed_hashes_match=True, manual_masks_used=False)


def summary(records):
    paired = [r for r in records if set(r["outputs"]) == set(exp.MODES)]
    synthetic = [r for r in paired if r["kind"] == "synthetic"]
    controls = [r for r in paired if r["kind"] == "source_control"]
    groups = {"all": synthetic}
    groups.update({n: [r for r in synthetic if r["polarity"] == n] for n in ("bright", "dark")})
    groups.update({n: [r for r in synthetic if r["width_class"] == n] for n in ("thin", "thick")})
    result = dict(paired_images=len(paired), synthetic_images=len(synthetic),
        groups={g: {m: aggregate(rows, m) for m in exp.MODES} for g, rows in groups.items()},
        secondary_raw_positive={m: aggregate(synthetic, m, "raw_positive_scores") for m in exp.MODES},
        source_controls={m: dict(images=len(controls), mean_coverage=float(np.mean([r["outputs"][m]["scores"]["coverage"] for r in controls])) if controls else None) for m in exp.MODES},
        timing={m: dict(images=len(paired), mean_seconds=float(np.mean([r["outputs"][m]["cost"]["seconds"] for r in paired])) if paired else None) for m in exp.NEW_MODES})
    sources = sorted({r["source_id"] for r in synthetic})
    if sources:
        deltas = [aggregate([r for r in synthetic if r["source_id"] == s], "hybrid_swinir")["f1"] - aggregate([r for r in synthetic if r["source_id"] == s], "hybrid_resize_control")["f1"] for s in sources]
        result["paired_source_f1_change_swinir_vs_resize"] = dict(values=dict(zip(sources, deltas)), improved=sum(d > 0 for d in deltas), worsened=sum(d < 0 for d in deltas))
    return result


def render(protocol, records, stats, complete):
    (OUT / "overlays").mkdir(exist_ok=True)
    (OUT / "comparisons").mkdir(exist_ok=True)
    payload = []
    for item, record in zip(protocol["inputs"], records):
        rgb = Image.open(OUT / item["input_path"]).convert("RGB")
        outputs, painted = {}, {}
        for mode, output in record["outputs"].items():
            path = f"overlays/{item['sample_id']}_{mode}.png"
            target = OUT / path
            if mode not in exp.NEW_MODES and not target.exists():
                exp.link(exp.PREV / path, target)
            mask = np.asarray(Image.open(OUT / output["mask_path"])) > 0
            if mode in exp.NEW_MODES and not target.exists():
                rgba = np.zeros((*mask.shape, 4), np.uint8)
                rgba[mask] = [255, 45, 65, 255]
                Image.fromarray(rgba).save(target)
            outputs[mode] = dict(overlay=path, mask=output["mask_path"].replace("\\", "/"), raw=output["raw_path"].replace("\\", "/"), scores=output["scores"])
            if (item["kind"] == "real" or item["sample_id"] in ("s00_thick_dark", "s00_thin_bright")) and mode in exp.NEW_MODES + ("bopbtl_union",):
                pixels = np.asarray(rgb).copy()
                pixels[mask] = np.rint(pixels[mask]*.4 + np.array([255, 45, 65])*.6).astype(np.uint8)
                painted[mode] = Image.fromarray(pixels)
        prep = {m: v["path"] for m, v in record["hybrid_followup"].items()}
        if len(painted) == 4:
            sequence = ("input", *exp.NEW_MODES, "bopbtl_union")
            size = ImageOps.contain(rgb, (440, 650)).size
            board = Image.new("RGB", (size[0]*len(sequence), size[1]+28), "#18212b")
            draw = ImageDraw.Draw(board)
            for j, mode in enumerate(sequence):
                board.paste((rgb if mode == "input" else painted[mode]).resize(size), (j*size[0], 28))
                draw.text((j*size[0]+4, 6), mode, fill="white")
            board.save(OUT / "comparisons" / (item["sample_id"]+".jpg"), quality=95)
        payload.append(dict(id=item["sample_id"], kind=item["kind"], input=item["input_path"].replace("\\", "/"),
                            truth=item.get("truth_path", "").replace("\\", "/"), outputs=outputs, prep=prep))
    rows = []
    for mode in (*exp.NEW_MODES, *exp.previous.MODES):
        s, control = stats["groups"]["all"][mode], stats["source_controls"][mode]
        cells = f'<td>{s["precision"]:.2%}</td><td>{s["recall"]:.2%}</td><td>{s["f1"]:.4f}</td><td>{control["mean_coverage"]:.2%}</td>' if s and control["images"] else '<td colspan="4">等待完整共同样本</td>'
        rows.append(f'<tr><td>{LABELS[mode]}</td>{cells}</tr>')
    notes = (OUT / "interpretation.md").read_text(encoding="utf-8") if (OUT / "interpretation.md").exists() else "结果计算中；结论将在全部共同样本完成后记录。"
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SwinIR 与旧 Hybrid 检测复验</title>
    <style>body{margin:0;padding:24px;background:#111b25;color:#edf2f7;font:16px/1.65 system-ui}main{max-width:1800px;margin:auto}h1{font-size:28px}a{color:#8ed4ff}p{color:#bdcbd8}table{width:100%;border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #34495c;text-align:left}.scroll{overflow:auto}button,select{background:#243a4b;color:#fff;border:1px solid #638096;border-radius:6px;padding:7px;font:inherit}button{cursor:pointer}button.active{background:#18798b}.controls{display:flex;gap:10px;flex-wrap:wrap;margin:20px 0}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}figure{margin:0}figcaption{min-height:48px}img{display:block;width:100%}.stack{display:block;position:relative}.overlay{position:absolute;inset:0;opacity:.6}.notes{white-space:pre-wrap;background:#1a2b3a;padding:16px}@media(max-width:900px){.grid{grid-template-columns:1fr}body{padding:12px}}</style>
    <main><h1>SwinIR 是否帮助旧规则定位破损？</h1><p>__STATUS__。47 张冻结输入，3 组新实验＋8 组历史对照。掩码均由程序生成，没有人工修改。</p>
    <p>新实验：原图直接检测／仅复现 SwinIR 前后的缩放与像素转换／实际 SwinIR 后检测。三组调用同一个旧 Hybrid 规则函数，保留其固定 512×512 行为，掩码映射回共同原图坐标。</p>
    <div class="scroll"><table><thead><tr><th>方法</th><th>精确率</th><th>召回率</th><th>F1</th><th>来源图候选面积</th></tr></thead><tbody>__ROWS__</tbody></table></div>
    <p>仅统计各方法全部齐全的共同合成图：__COUNT__/32。真值只有新增划痕；7 张真实图没有像素真值。来源图也可能已有破损，候选面积不是误检率。本轮仅比较定位掩码，没有运行后续 SDXL 修复。</p>
    <details><summary>实验观察和结论</summary><div class="notes">__NOTES__</div></details>
    <p><a href="report.md">完整报告</a> · <a href="summary.json">数值</a> · <a href="protocol.json">冻结方案</a> · <a href="audit.json">校验</a></p>
    <div class="controls"><button data-kind="real">真实破损（7）</button><button data-kind="synthetic">合成划痕（32）</button><button data-kind="source_control">未注入原图（8）</button><button id="prev">上一张</button><select id="sample" aria-label="选择图片"></select><button id="next">下一张</button><label>红色透明度 <input id="opacity" type="range" min="0" max="100" value="60"></label></div>
    <h2 id="title"></h2><p id="links"></p><div class="grid"><figure><figcaption>待检测原图</figcaption><a id="input-link" target="_blank"><img id="input"></a></figure><figure><figcaption><select id="left-method" aria-label="左侧方法"></select></figcaption><div id="left-img"></div><p id="left-score"></p></figure><figure><figcaption><select id="right-method" aria-label="右侧方法"></select></figcaption><div id="right-img"></div><p id="right-score"></p></figure></div>
    <script>const records=__DATA__,labels=__LABELS__,sample=document.querySelector('#sample');const pct=n=>(100*n).toFixed(2)+'%';
    function opacity(){document.querySelectorAll('.overlay').forEach(e=>e.style.opacity=document.querySelector('#opacity').value/100)}
    function update(){const r=records.find(x=>x.id===sample.value);if(!r)return;document.querySelector('#title').textContent=r.id;document.querySelector('#input').src=r.input;document.querySelector('#input-link').href=r.input;let links=r.truth?`<a href="${r.truth}" target="_blank">新增划痕真值</a>`:'没有真实像素标签';if(r.prep.hybrid_swinir)links+=` · <a href="${r.prep.hybrid_swinir}" target="_blank">查看 SwinIR 处理图</a> · <a href="${r.prep.hybrid_resize_control}" target="_blank">仅缩放图</a>`;document.querySelector('#links').innerHTML=links;
      for(const side of ['left','right']){const m=document.querySelector('#'+side+'-method').value,o=r.outputs[m],box=document.querySelector('#'+side+'-img'),score=document.querySelector('#'+side+'-score');if(!o){box.innerHTML='<p>该结果尚未完成</p>';score.textContent='';continue}box.innerHTML=`<a class="stack" href="${o.mask}" target="_blank"><img src="${r.input}"><img class="overlay" src="${o.overlay}"></a>`;score.innerHTML=`候选面积 ${pct(o.scores.coverage)}`+(r.truth?` · F1 ${o.scores.f1.toFixed(4)}`:'')+`<br><a href="${o.mask}" download>二值掩码</a> · <a href="${o.raw}" target="_blank">原始模糊掩码</a>`}opacity()}
    function filter(kind){sample.innerHTML='';records.filter(r=>r.kind===kind).forEach(r=>{const o=document.createElement('option');o.value=r.id;o.textContent=r.id;sample.append(o)});document.querySelectorAll('[data-kind]').forEach(b=>b.classList.toggle('active',b.dataset.kind===kind));update()}
    for(const side of ['left','right']){const e=document.querySelector('#'+side+'-method');for(const [key,value] of Object.entries(labels)){const o=document.createElement('option');o.value=key;o.textContent=value;e.append(o)}e.value=side==='left'?'hybrid_resize_control':'hybrid_swinir';e.onchange=update}document.querySelectorAll('[data-kind]').forEach(b=>b.onclick=()=>filter(b.dataset.kind));sample.onchange=update;document.querySelector('#opacity').oninput=opacity;for(const [id,delta] of [['prev',-1],['next',1]])document.querySelector('#'+id).onclick=()=>{sample.selectedIndex=(sample.selectedIndex+delta+sample.options.length)%sample.options.length;update()};filter('real');</script></main></html>'''
    replacements = {"__STATUS__": "全部完成：141 份新结果，376 份历史结果" if complete else "计算中",
        "__ROWS__": "".join(rows), "__COUNT__": str(stats["synthetic_images"]), "__NOTES__": html.escape(notes),
        "__DATA__": json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"), "__LABELS__": json.dumps(LABELS, ensure_ascii=False)}
    for key, value in replacements.items():
        page = page.replace(key, value)
    (OUT / "index.html").write_text(page, encoding="utf-8")
    for item in payload:
        assert (OUT / item["input"]).is_file()
        for output in item["outputs"].values():
            assert all((OUT / output[k]).is_file() for k in ("overlay", "mask", "raw"))


def main():
    protocol, records = exp.verify(), exp.read(OUT / "records.json")
    checked = audit(protocol, records)
    stats = summary(records)
    exp.write(OUT / "summary.json", stats)
    lines = ["# SwinIR＋旧 Hybrid 检测补充实验", "", f"已完成新结果：{exp.read(OUT / 'status.json')['completed_new']}/141；历史对照：376。", "",
             "沿用同一批 47 张冻结图像。主掩码为旧规则512输出最近邻映射回共同坐标后 raw>=128，附加 raw>0；未做人工修改。", "",
             "| 分组 | 方法 | 精确率 | 召回率 | F1 | 平均边界 F1（2px） |", "|---|---|---:|---:|---:|---:|"]
    for group, modes in stats["groups"].items():
        for mode, s in modes.items():
            if s:
                lines.append(f'| {group} | {LABELS[mode]} | {s["precision"]:.2%} | {s["recall"]:.2%} | {s["f1"]:.5f} | {s["mean_boundary_f1_2px"]:.5f} |')
    lines += ["", "## 原始模糊掩码 raw>0 敏感性", "", "| 方法 | F1 |", "|---|---:|"]
    for mode in exp.NEW_MODES:
        s = stats["secondary_raw_positive"][mode]
        if s:
            lines.append(f'| {LABELS[mode]} | {s["f1"]:.5f} |')
    lines += ["", "## 限制", ""] + ["- "+s for s in protocol["limitations"]]
    if (OUT / "interpretation.md").exists():
        lines += ["", (OUT / "interpretation.md").read_text(encoding="utf-8")]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    render(protocol, records, stats, checked["complete"])
    checked.update(viewer_asset_paths_verified=True, report_source_sha256=exp.sha(Path(__file__)),
        logical_artifact_bytes=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()),
        singly_linked_file_bytes=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file() and p.stat().st_nlink == 1),
        storage_note="Input/reference files and overlays use hardlinks where supported; logical bytes double-count shared data.")
    exp.write(OUT / "audit.json", checked)
    print(json.dumps(dict(audit=checked, new_metrics={m:stats['groups']['all'][m] for m in exp.NEW_MODES}, controls={m:stats['source_controls'][m] for m in exp.NEW_MODES}, timing=stats['timing']), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
