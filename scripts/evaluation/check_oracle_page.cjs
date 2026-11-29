// Exercise report selectors and verify every linked image. This is not browser visual QA.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const out=path.resolve(__dirname,'../../artifacts/evaluations/oracle_repair_diagnostic_20260917');
const read=f=>JSON.parse(fs.readFileSync(path.join(out,f),'utf8'));
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(path.join(out,f))).digest('hex');
async function main(){
 const html=fs.readFileSync(path.join(out,'index.html'),'utf8'),audit=read('audit.json');
 assert.equal(audit.status,'passed');assert.equal(sha('index.html'),audit.index_sha256);
 const js=html.match(/<script>([\s\S]*?)<\/script>/)[1];
 const data=JSON.parse(js.match(/const DATA=([\s\S]*?);const sample=/)[1]);
 assert.equal(data.length,8);assert.equal(new Set(data.map(s=>s.id)).size,8);
 const nodes={};
 for(const m of html.matchAll(/\bid="([^"]+)"/g)) nodes['#'+m[1]]={value:'',innerHTML:'',children:[],append(x){this.children.push(x)}};
 nodes['#sample'].value='0';nodes['#seed'].value='42';
 new vm.Script(js).runInContext(vm.createContext({document:{querySelector(id){assert.ok(nodes[id],id);return nodes[id]},createElement(){return {}}}}),{timeout:5000});
 assert.equal(nodes['#sample'].children.length,8);
 const assets=new Set(['index.html','findings.md','summary.json','mask_diagnostics.json','audit.json']);
 let draws=0;
 for(let i=0;i<data.length;i++)for(const seed of ['42','123']){
  nodes['#sample'].value=String(i);nodes['#seed'].value=seed;nodes['#sample'].onchange();
  const cards=nodes['#cards'].innerHTML,masks=nodes['#masks'].innerHTML,s=data[i];
  assert.equal((cards.match(/<article /g)||[]).length,6);assert.ok(!cards.includes('NaN'));
  for(const f of [s.input,s.clean,s.results['sdxl_auto_'+seed].path,s.results['sdxl_oracle_'+seed].path,s.results.telea_auto_None.path,s.results.telea_oracle_None.path])assert.ok(cards.includes(f));
  for(const f of Object.values(s.masks))assert.ok(masks.includes(f));
  for(const m of (cards+masks).matchAll(/src="([^"]+)"/g))assets.add(m[1]);
  draws++;
 }
 // Second page: both masks, both seeds, all eight synthetic sources and four real sources.
 const gh=fs.readFileSync(path.join(out,'telea_geometry/index.html'),'utf8'),ga=read('telea_geometry/audit.json');
 assert.equal(ga.status,'passed');assert.equal(ga.index_sha256,sha('telea_geometry/index.html'));
 const gj=gh.match(/<script>([\s\S]*?)<\/script>/)[1];
 const gm=gj.match(/const DATA=([\s\S]*?),REAL=([\s\S]*?);const el=/),gd=JSON.parse(gm[1]),gr=JSON.parse(gm[2]);
 const ge={};for(const m of gh.matchAll(/\bid="([^"]+)"/g))ge[m[1]]={value:'',innerHTML:'',children:[],append(x){this.children.push(x)}};
 ge.sample.value='0';ge.mask.value='auto';ge.seed.value='42';ge.real.value=gr[0];ge.realSeed.value='42';
 new vm.Script(gj).runInContext(vm.createContext({document:{getElementById(id){assert.ok(ge[id]);return ge[id]},createElement(){return {}}}}),{timeout:5000});
 let geometryDraws=0,realDraws=0;
 function geometryAsset(f){assets.add(path.relative(out,path.resolve(out,'telea_geometry',f)).replaceAll('\\','/'))}
 for(let i=0;i<8;i++)for(const mask of ['auto','oracle'])for(const seed of ['42','123']){
  ge.sample.value=String(i);ge.mask.value=mask;ge.seed.value=seed;ge.sample.onchange();
  const rendered=ge.cards.innerHTML+ge.extra.innerHTML;
  assert.equal((rendered.match(/<article /g)||[]).length,7);assert.ok(!rendered.includes('NaN'));
  assert.ok(rendered.includes(gd[i].sdxl[mask+'_'+seed].path));
  for(const variant of ['1024_expanded','1024_tight','512_expanded','512_tight'])assert.ok(rendered.includes(gd[i].results[mask+'_'+variant].path));
  for(const m of rendered.matchAll(/src="([^"]+)"/g))geometryAsset(m[1]);geometryDraws++;
 }
 for(const id of gr)for(const seed of ['42','123']){
  ge.real.value=id;ge.realSeed.value=seed;ge.real.onchange();assert.equal(ge.realImage.src,`real/${id}_seed${seed}_comparison.jpg`);assert.equal(ge.realLink.href,ge.realImage.src);geometryAsset(ge.realImage.src);realDraws++;
 }
 for(const file of ['index.html','summary.json','selection.json','audit.json','protocol.json','records.json','real_transfer.json'])assets.add('telea_geometry/'+file);
 for(const f of assets){assert.ok(path.resolve(out,f).startsWith(out+path.sep));assert.ok(fs.statSync(path.join(out,f)).isFile())}
 const result={status:'passed',draw_combinations:draws,geometry_draw_combinations:geometryDraws,real_draw_combinations:realDraws,assets_checked:assets.size,browser_render_visually_inspected:false,index_sha256:sha('index.html')};
 if(process.argv.includes('--http'))for(const f of ['index.html','findings.md',data[0].input,data[0].results.sdxl_oracle_42.path,'telea_geometry/index.html','telea_geometry/real/'+gr[0]+'_seed42_comparison.jpg']){
  const r=await fetch('http://127.0.0.1:8893/'+f);assert.equal(r.status,200);assert.ok(Buffer.from(await r.arrayBuffer()).equals(fs.readFileSync(path.join(out,f))));result.http_assets_checked=(result.http_assets_checked||0)+1;
 }
 const identity=f=>{const s=fs.statSync(f,{bigint:true});return String(s.dev)+':'+String(s.ino)};
 const borrowed=new Set();for(const s of read('protocol.json').samples)for(const k of ['crop_input_path','clean_path'])borrowed.add(identity(s[k]));
 for(const r of read('records.json').filter(r=>r.reused))borrowed.add(identity(r.roi_path));
 const ids=new Set();let bytes=0,newBytes=0;
 function walk(d){for(const entry of fs.readdirSync(d,{withFileTypes:true})){const f=path.join(d,entry.name);if(entry.isDirectory())walk(f);else{const st=fs.statSync(f,{bigint:true}),id=String(st.dev)+':'+String(st.ino);if(!ids.has(id)){ids.add(id);bytes+=Number(st.size);if(!borrowed.has(id))newBytes+=Number(st.size)}}}}
 walk(out);result.unique_file_bytes_under_report=bytes;result.new_file_content_bytes_excluding_reused_hardlinks=newBytes;
 fs.writeFileSync(path.join(out,'page_check.json'),JSON.stringify(result,null,2)+'\n');
 const manifest={status:'complete',files:{}};
 for(const f of ['protocol.json','protocol.sha256','records.json','summary.json','audit.json','resources.json','loader_equivalence.json','mask_diagnostics.json','observations.json','findings.md','index.html','page_check.json','telea_geometry/protocol.json','telea_geometry/protocol.sha256','telea_geometry/records.json','telea_geometry/summary.json','telea_geometry/selection.json','telea_geometry/audit.json','telea_geometry/real_transfer.json','telea_geometry/index.html'])manifest.files[f]=sha(f);
 manifest.real_files={};for(const f of fs.readdirSync(path.join(out,'telea_geometry/real')))manifest.real_files[f]=sha('telea_geometry/real/'+f);
 fs.writeFileSync(path.join(out,'final_manifest.json'),JSON.stringify(manifest,null,2)+'\n');
 console.log(JSON.stringify(result,null,2));
}
main().catch(e=>{console.error(e);process.exitCode=1});
