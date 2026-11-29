// Verify actual report selector handlers, provenance and served assets. No browser-render claim.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const out=path.resolve(__dirname,'../../artifacts/evaluations/legacy_telea_transfer_20260917');
const read=f=>JSON.parse(fs.readFileSync(path.join(out,f),'utf8'));
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const local=f=>{const resolved=path.resolve(out,f);assert.ok(resolved.startsWith(out+path.sep));return resolved};
async function main(){
 const audit=read('audit.json'),p=read('protocol.json'),rows=read('records.json');
 assert.equal(audit.status,'passed');assert.equal(rows.length,48);assert.equal(read('status.json').status,'complete');
 assert.equal(sha(local('records.json')),audit.records_sha256);assert.equal(sha(local('protocol.json')),audit.protocol_sha256);
 assert.equal(p.generation.new_degraded_images,0);assert.equal(p.data_counts.train,63);assert.equal(p.samples.length,12);
 for(const [file,hash] of Object.entries(p.dependencies))assert.equal(sha(file),hash,file);
 const manifest=read('assets_manifest.json');
 for(const [file,info] of Object.entries(manifest)){assert.equal(sha(local(file)),info.sha256,file);assert.equal(sha(info.source),info.sha256,info.source)}
 const html=fs.readFileSync(local('index.html'),'utf8'),js=html.match(/<script>([\s\S]*?)<\/script>/)[1];
 const data=JSON.parse(js.match(/const DATA=([\s\S]*?);const labels=/)[1]);
 assert.deepEqual(data.samples,read('viewer.json'));assert.deepEqual(data.summary,read('summary.json'));
 const el={};for(const m of html.matchAll(/\bid="([^"]+)"/g))el[m[1]]={value:'',innerHTML:'',children:[],appendChild(n){this.children.push(n)}};
 el.scope.value='full';el.seed.value='42';
 new vm.Script(js).runInContext(vm.createContext({document:{getElementById(id){assert.ok(el[id],id);return el[id]},createElement(){return {}}}}),{timeout:5000});
 assert.equal(el.sample.children.length,12);assert.ok(!el.table.innerHTML.includes('NaN'));
 let draws=0;const accessed=new Set();
 for(let i=0;i<12;i++)for(const scope of ['full','roi'])for(const seed of ['42','123']){
  el.sample.value=String(i);el.scope.value=scope;el.seed.value=seed;el.sample.onchange();
  const rendered=el.cards.innerHTML,v=data.samples[i].views[scope];
  assert.equal((rendered.match(/<article /g)||[]).length,5);assert.ok(!rendered.includes('NaN'));
  assert.ok(el.paths.textContent.includes(data.samples[i].source_degraded_path));
  for(const file of [v.input,v.reference,v.sdxl[seed],v.telea_expanded,v.telea_tight])assert.ok(rendered.includes(file));
  for(const m of rendered.matchAll(/src="([^"]+)"/g)){assert.ok(manifest[m[1]]);accessed.add(m[1])}draws++;
 }
 el.sample.value='0';el.prev.onclick();assert.equal(el.sample.value,'11');el.next.onclick();assert.equal(el.sample.value,'0');
 assert.equal(accessed.size,Object.keys(manifest).length);
 const observations=read('observations.json');assert.equal(observations.observations.length,12);
 for(const s of p.samples)assert.ok(observations.observations.some(o=>o.sample_id===s.sample_id));
 const result={status:'passed',draw_combinations:draws,image_assets_checked:accessed.size,source_paths_displayed:true,
    browser_render_visually_inspected:false,saved_roi_comparisons_visually_reviewed:12,reviewed_sdxl_seed:42,index_sha256:sha(local('index.html'))};
 for(const m of html.matchAll(/href="([^"#]+)"/g)){if(!m[1].includes("'"))assert.ok(fs.statSync(local(m[1])).isFile())}
 if(process.argv.includes('--http'))for(const f of ['index.html','findings.md',...Object.values(data.samples[0].views.full).filter(v=>typeof v==='string'),data.samples[0].views.full.sdxl['42']]){
  const r=await fetch('http://127.0.0.1:8894/'+f);assert.equal(r.status,200);assert.ok(Buffer.from(await r.arrayBuffer()).equals(fs.readFileSync(local(f))));result.http_assets_checked=(result.http_assets_checked||0)+1;
 }
 const identity=f=>{const s=fs.statSync(f,{bigint:true});return String(s.dev)+':'+String(s.ino)};
 const borrowed=new Set(Object.values(manifest).filter(v=>!path.resolve(v.source).startsWith(out+path.sep)).map(v=>identity(v.source)));
 const seen=new Set();let bytes=0,newBytes=0;
 function walk(d){for(const ent of fs.readdirSync(d,{withFileTypes:true})){const f=path.join(d,ent.name);if(ent.isDirectory())walk(f);else{const st=fs.statSync(f,{bigint:true}),id=identity(f);if(!seen.has(id)){seen.add(id);bytes+=Number(st.size);if(!borrowed.has(id))newBytes+=Number(st.size)}}}}
 walk(out);result.unique_content_bytes_under_report=bytes;result.new_file_content_bytes_excluding_reused_hardlinks=newBytes;
 fs.writeFileSync(local('page_check.json'),JSON.stringify(result,null,2)+'\n');
 const final={status:'complete',files:{},scripts:{},comparison_images:{}};
 for(const f of ['protocol.json','protocol.sha256','records.json','status.json','resources.json','audit.json','summary.json','viewer.json','assets_manifest.json','observations.json','findings.md','index.html','page_check.json'])final.files[f]=sha(local(f));
 for(const f of ['restore_legacy_telea.py','report_legacy_telea.py','check_legacy_telea_page.cjs'])final.scripts[f]=sha(path.join(__dirname,f));
 for(const f of fs.readdirSync(local('comparisons')))final.comparison_images[f]=sha(local('comparisons/'+f));
 fs.writeFileSync(local('final_manifest.json'),JSON.stringify(final,null,2)+'\n');console.log(JSON.stringify(result,null,2));
}
main().catch(e=>{console.error(e);process.exitCode=1});
