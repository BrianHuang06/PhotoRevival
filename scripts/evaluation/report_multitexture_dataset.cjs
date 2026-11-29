const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const root=path.resolve(__dirname,'../..'),out=path.join(root,'data/work/clean_texture_scratch_v2');
const read=f=>JSON.parse(fs.readFileSync(path.join(out,f),'utf8'));
const write=(f,v)=>fs.writeFileSync(path.join(out,f),JSON.stringify(v,null,2)+'\n');
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const audit=read('audit.json'),records=read('records.json'),protocol=read('protocol.json');
assert.equal(audit.status,'passed');assert.equal(read('status.json').status,'complete');
const sources=read('cleaning_records.json').filter(s=>s.accepted).map(s=>{
 const id=path.parse(s.name).name;
 return {id,split:s.split,source_path:s.path,original_path:'clean_originals/'+s.name,clean_path:'target/'+id+'.png',
 levels:Object.fromEntries(records.filter(r=>r.source_id===id).map(r=>[r.level,{...r,layers:read(r.metadata_path).layers}]))};
});
write('viewer.json',sources);
const html=`<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>多素材叠加划痕 · v2</title>
<style>body{margin:0;background:#f3f2eb;color:#233833;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1480px;margin:auto;padding:28px}h1{font-size:30px;margin:0}h2{font-size:18px}.stats{display:flex;gap:14px;flex-wrap:wrap;margin:20px 0}.stat,.controls,.note{background:white;border-radius:12px;padding:16px 22px}.stat b{display:block;color:#24614f;font-size:28px}.controls,.note{margin:16px 0}select,button{font:inherit;background:white;border:1px solid #b9c9c0;border-radius:7px;padding:7px;margin:4px}button{cursor:pointer}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.card{background:white;border-radius:12px;padding:12px}.card h2{margin:0 0 8px}.card img{display:block;width:100%;height:530px;object-fit:contain;background:#e8e9e1}.layers img{height:210px;background:#151b18}.meta{font-size:13px;color:#50665b;overflow-wrap:anywhere}a{color:#18634c}summary{cursor:pointer;font-weight:600}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:8px;border-bottom:1px solid #ddd}@media(max-width:950px){.card img{height:380px}}@media(max-width:700px){main{padding:14px}.grid{grid-template-columns:1fr}.card img{height:auto;max-height:600px}.layers img{height:240px}}</style>
<main><h1>把你的不同纹理叠加到同一张照片</h1><p>仍用已清洗的 64 张照片。这版扩大素材范围，每张叠加 2–3 张不同的本地纹理，只提取划痕部分，不额外加入随机噪声、模糊、褪色或调色。</p>
<div class="stats"><div class="stat"><b>6 → ${audit.actual_material_files} 张</b>实际使用的纹理文件</div><div class="stat"><b>2–3 层</b>每张使用不同素材</div><div class="stat"><b>192 对</b>64 张照片 × 3 档深浅</div><div class="stat"><b>0 像素</b>新增划痕区域外变化</div></div>
<div class="controls"><button id="prev">上一张</button><select id="source" aria-label="照片"></select><button id="next">下一张</button><select id="level" aria-label="划痕深浅"><option value="light">浅划痕</option><option value="medium" selected>中等划痕</option><option value="heavy">深划痕</option></select><p id="meta" class="meta"></p><a id="original" target="_blank" rel="noopener">查看原始 JPG</a> · <a id="record" target="_blank" rel="noopener">查看这张的素材记录</a></div>
<div id="cards" class="grid"></div><p>点击图片查看原尺寸。三档固定纹理形状和位置，只调整透明度；“深”不代表每张覆盖面积相同。</p>
<details class="note" open><summary>这张照片叠加了哪些素材？</summary><p class="meta">下方是每张素材经过自动筛选、旋转和适配后的独立划痕图层，显示的是三档共同使用的基础透明度。文件名对应你的 textures 原素材；不是手绘标注，也不是把整张污渍纹理原样盖上去。</p><div id="layers" class="grid layers"></div></details>
<div class="note"><h2>本次数据情况</h2><p>32 张照片叠加 2 层，32 张叠加 3 层。新增划痕覆盖面积为 ${(audit.coverage_min*100).toFixed(2)}%–${(audit.coverage_max*100).toFixed(2)}%，平均 ${(audit.coverage_mean*100).toFixed(2)}%。这些是素材覆盖统计，不是修复或检测成绩。</p><p>仍保留原照片已有的颗粒、底色和轻微旧痕。掩码只标注本次新增的划痕；掩码以外与参考 PNG 完全一致。原始照片、textures 和 v1 均保留不变。</p><table><tr><th>划分</th><th>来源照片</th><th>合成配对</th></tr><tr><td>训练</td><td>54</td><td>162</td></tr><tr><td>验证</td><td>5</td><td>15</td></tr><tr><td>测试</td><td>5</td><td>15</td></tr></table><p>192 对来自 64 张照片，不能当作 192 个独立来源。同源变体留在同一划分；纹理池跨划分共享，测试照片以前也已查看，不能称为全新盲测。不同素材文件仍可能有相近形态。</p><p><a href="DATASET_CARD.md">数据说明</a> · <a href="manifest.csv">配对清单</a> · <a href="audit.json">核验记录</a> · <a href="material_usage.json">素材使用次数</a></p></div></main>
<script>const DATA=__DATA__;const source=document.getElementById('source'),level=document.getElementById('level');
DATA.sources.forEach((s,i)=>{const o=document.createElement('option');o.value=String(i);o.textContent=s.id+' · '+({train:'训练',validation:'验证',test:'测试'}[s.split]);source.appendChild(o)});source.value=String(Math.max(0,DATA.sources.findIndex(s=>s.id==='lrp_img52')));
function card(f,t,id){return '<article class="card"><h2>'+t+'</h2><a href="'+f+'" target="_blank" rel="noopener"><img src="'+f+'" alt="'+id+' '+t+'"></a></article>'}
function draw(){const s=DATA.sources[Number(source.value)],r=s.levels[level.value];document.getElementById('meta').textContent='源文件：'+s.source_path+' ｜ '+r.layer_count+' 层：'+r.texture_name+' ｜ 新划痕覆盖 '+(r.support_coverage*100).toFixed(2)+'%';document.getElementById('original').href=s.original_path;document.getElementById('record').href=r.metadata_path;document.getElementById('cards').innerHTML=[[s.clean_path,'清洗后的参考图'],[r.degraded_path,'叠加 '+r.layer_count+' 张纹理'],[r.mask_path,'合并后的新增划痕区域']].map(([f,t])=>card(f,t,s.id)).join('');document.getElementById('layers').innerHTML=r.layers.map((l,i)=>card(l.base_alpha_path,'图层 '+(i+1)+' · '+l.texture_name,s.id)).join('')}
source.onchange=level.onchange=draw;document.getElementById('prev').onclick=()=>{source.value=String((Number(source.value)+DATA.sources.length-1)%DATA.sources.length);draw()};document.getElementById('next').onclick=()=>{source.value=String((Number(source.value)+1)%DATA.sources.length);draw()};draw();</script></html>`.replace('__DATA__',JSON.stringify({sources,audit}).replaceAll('</','<\\/'));
fs.writeFileSync(path.join(out,'index.html'),html);
fs.writeFileSync(path.join(out,'DATASET_CARD.md'),`# 本地纹理叠加划痕 v2\n\n用户授权增加纹理种类并叠加不同素材。沿用 v1 已清洗的 64 张照片、原有 54/5/5 划分；目标 PNG 与 v1 逐字节一致。原始 JPG 另存。\n\n- 从 32 个本地候选文件自动提取划痕，18 个通过形状筛选；助手查看原素材缩略图和提取结果后剔除 3 个，共实际使用 ${audit.actual_material_files} 个文件。未手绘掩码。\n- 32 张叠加 2 层、32 张叠加 3 层；每张素材文件不同。共 160 个基础图层、192 对三档透明度配对。\n- 同图不同透明度使用相同形状与位置，不是 192 张独立原图。所有变体保留来源划分。\n- 原图与新增素材之间无噪声、模糊、全局调色等处理。素材原有点状和块状成分通过细长连通域过滤。不是原纹理整体叠加。\n- 每张使用一种中性浅色或深色划痕。逐层变换、素材 SHA256、基础透明度和合并透明度全部保留。\n- alpha = round(255 * (1 - product(1 - round(layer * level) / 255)))。对同一中性色合成一次，避免逐层舍入差异。二值 mask = alpha > 0。\n- 全部 192 对精确重合成核验通过，160 个图层逐一回放、${audit.actual_material_files} 个素材重新提取一致。新增掩码外改变像素为 0。\n- 图片原有颗粒、底色或细小旧痕仍然存在。掩码只标签本次新增划痕。\n- 素材池跨划分共享，测试照片以前已经查看。不能称为盲测或未知纹理测试；不宣称修复效果提升。\n\n原素材路径：${protocol.textures}\n\n实际素材：${audit.material_names.join(', ')}\n\n上一版全部 ${audit.old_release_files_unchanged} 个文件及全部 146 张原始来源照片核验未变。新版本单独存放。\n`);

async function check(){
 for(const [f,h] of Object.entries(protocol.dependencies))assert.equal(sha(f),h,f);
 const js=html.match(/<script>([\s\S]*?)<\/script>/)[1],el={};
 for(const m of html.matchAll(/\bid="([^"]+)"/g))el[m[1]]={value:'',innerHTML:'',children:[],appendChild(n){this.children.push(n)}};
 el.level.value='medium';new vm.Script(js).runInContext(vm.createContext({document:{getElementById(id){assert.ok(el[id],id);return el[id]},createElement(){return {}}}}));
 const assets=new Set();let combinations=0;
 for(let i=0;i<sources.length;i++)for(const level of ['light','medium','heavy']){
  el.source.value=String(i);el.level.value=level;el.source.onchange();const s=sources[i],r=s.levels[level];
  assert.equal((el.cards.innerHTML.match(/<article /g)||[]).length,3);
  assert.equal((el.layers.innerHTML.match(/<article /g)||[]).length,r.layer_count);
  for(const f of [s.clean_path,r.degraded_path,r.mask_path])assert.ok(el.cards.innerHTML.includes(f));
  for(const l of r.layers){assert.ok(el.layers.innerHTML.includes(l.base_alpha_path));assert.ok(el.layers.innerHTML.includes(l.texture_name))}
  assert.ok(el.meta.textContent.includes(r.texture_name));assert.equal(el.original.href,s.original_path);assert.equal(el.record.href,r.metadata_path);
  for(const f of [s.clean_path,s.original_path,r.degraded_path,r.mask_path,r.metadata_path,...r.layers.map(l=>l.base_alpha_path)]){
   assert.ok(fs.statSync(path.join(out,f)).isFile(),f);assets.add(f);
  }combinations++;
 }
 el.source.value='0';el.prev.onclick();assert.equal(el.source.value,'63');el.next.onclick();assert.equal(el.source.value,'0');
 const result={status:'passed',selector_combinations_checked:combinations,linked_assets_checked:assets.size,browser_render_visually_inspected:false};
 if(process.argv.includes('--http'))for(const f of ['index.html','DATASET_CARD.md','manifest.csv','audit.json',sources[0].clean_path,sources[0].levels.heavy.degraded_path,sources[0].levels.heavy.mask_path,sources[0].levels.heavy.layers[0].base_alpha_path]){
  const response=await fetch('http://127.0.0.1:8896/'+f);assert.equal(response.status,200,f);assert.ok(Buffer.from(await response.arrayBuffer()).equals(fs.readFileSync(path.join(out,f))));result.http_assets_checked=(result.http_assets_checked||0)+1;
 }
 write('page_check.json',result);
 const all=[];function walk(d){for(const e of fs.readdirSync(d,{withFileTypes:true})){const f=path.join(d,e.name);if(e.isDirectory())walk(f);else all.push(f)}}walk(out);
 const hashes={};for(const f of all){const rel=path.relative(out,f).replaceAll('\\','/');if(!['files_sha256.json','final_manifest.json'].includes(rel))hashes[rel]=sha(f)}
 write('files_sha256.json',hashes);write('final_manifest.json',{status:'complete',catalog_sha256:sha(path.join(out,'files_sha256.json')),report_script_sha256:sha(__filename)});
 result.dataset_MiB=all.reduce((n,f)=>n+fs.statSync(f).size,0)/2**20;console.log(JSON.stringify(result,null,2));
}
check().catch(e=>{console.error(e);process.exitCode=1});
