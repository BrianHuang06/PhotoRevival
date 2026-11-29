const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const root=path.resolve(__dirname,'../..'),out=path.join(root,'data/work/clean_texture_scratch_v1');
const local=f=>{const v=path.resolve(out,f);assert.ok(v.startsWith(out+path.sep));return v};
const read=f=>JSON.parse(fs.readFileSync(local(f),'utf8'));
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const write=(f,v)=>fs.writeFileSync(local(f),JSON.stringify(v,null,2)+'\n');
async function main(){
 const audit=read('audit.json');assert.equal(audit.status,'passed');assert.equal(audit.outside_mask_changed_pixels,0);
 assert.equal(read('status.json').status,'complete');assert.equal(read('records.json').length,192);
 for(const [f,h] of Object.entries(read('files_sha256.json')))assert.equal(sha(local(f)),h,f);
 const p=read('protocol.json');for(const [f,h] of Object.entries(p.dependencies))assert.equal(sha(f),h,f);
 for(const r of read('cleaning_records.json'))assert.equal(sha(r.path),r.sha256,r.path);
 for(const t of p.selected_textures)assert.equal(sha(t.path),t.sha256,t.path);
 const html=fs.readFileSync(local('index.html'),'utf8'),js=html.match(/<script>([\s\S]*?)<\/script>/)[1];
 const data=JSON.parse(js.match(/const DATA=([\s\S]*?);const source=/)[1]);
 assert.deepEqual(data.sources,read('viewer.json'));assert.deepEqual(data.audit,audit);
 const el={};for(const m of html.matchAll(/\bid="([^"]+)"/g))el[m[1]]={value:'',innerHTML:'',children:[],appendChild(n){this.children.push(n)}};
 el.level.value='medium';
 new vm.Script(js).runInContext(vm.createContext({document:{getElementById(id){assert.ok(el[id],id);return el[id]},createElement(){return {}}}}),{timeout:5000});
 assert.equal(el.source.children.length,64);const assets=new Set();let draws=0;
 for(let i=0;i<64;i++)for(const level of ['light','medium','heavy']){
  el.source.value=String(i);el.level.value=level;el.source.onchange();const s=data.sources[i],r=s.levels[level],rendered=el.cards.innerHTML;
  assert.equal((rendered.match(/<article /g)||[]).length,3);assert.ok(!rendered.includes('NaN'));
  for(const f of [s.clean_path,r.degraded_path,r.mask_path]){assert.ok(rendered.includes(f));assert.ok(fs.statSync(local(f)).isFile());assets.add(f)}
  assert.equal(el.original.href,s.original_path);assert.ok(fs.statSync(local(s.original_path)).isFile());assets.add(s.original_path);
  assert.ok(el.meta.textContent.includes(s.source_path));assert.ok(el.meta.textContent.includes(r.texture_name));draws++;
 }
 el.source.value='0';el.prev.onclick();assert.equal(el.source.value,'63');el.next.onclick();assert.equal(el.source.value,'0');
 const result={status:'passed',selector_combinations_checked:draws,image_assets_checked:assets.size,
     original_source_links_verified:64,source_files_and_selected_textures_unchanged:true,browser_render_visually_inspected:false};
 if(process.argv.includes('--http'))for(const f of ['index.html','DATASET_CARD.md','manifest.csv','excluded.csv',data.sources[0].clean_path,data.sources[0].levels.heavy.degraded_path,data.sources[0].levels.heavy.mask_path,data.sources[0].original_path]){
  const r=await fetch('http://127.0.0.1:8895/'+f);assert.equal(r.status,200,f);assert.ok(Buffer.from(await r.arrayBuffer()).equals(fs.readFileSync(local(f))));result.http_assets_checked=(result.http_assets_checked||0)+1;
 }
 const all=[];function walk(d){for(const e of fs.readdirSync(d,{withFileTypes:true})){const f=path.join(d,e.name);if(e.isDirectory())walk(f);else all.push(f)}}walk(out);
 result.dataset_file_bytes=all.reduce((sum,f)=>sum+fs.statSync(f).size,0);result.dataset_MiB=result.dataset_file_bytes/2**20;
 write('page_check.json',result);
 const hashes={},walkExtra=['page_check.json'];for(const f of walkExtra){const file=local(f);if(!all.includes(file))all.push(file)}
 for(const f of all){const relative=path.relative(out,f).replaceAll('\\','/');if(!['files_sha256.json','final_manifest.json'].includes(relative))hashes[relative]=sha(f)}
 write('files_sha256.json',hashes);
 write('final_manifest.json',{status:'complete',files_sha256_catalog:sha(local('files_sha256.json')),scripts:{
  prepare:sha(path.join(root,'scripts/data/prepare_clean_texture_release.py')),
  build:sha(path.join(root,'scripts/data/build_clean_texture_dataset.py')),
  report:sha(path.join(root,'scripts/evaluation/report_clean_texture_dataset.py')),
  page_check:sha(__filename)}});
 console.log(JSON.stringify(result,null,2));
}
main().catch(e=>{console.error(e);process.exitCode=1});
