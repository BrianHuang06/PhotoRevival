// Verify the actual report interactions and assets; no browser visual claim.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const out=path.resolve(__dirname,'../../artifacts/evaluations/legacy_pair_repair_20260915');
const read=f=>JSON.parse(fs.readFileSync(path.join(out,f),'utf8'));
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(path.join(out,f))).digest('hex');
async function main(){
 const html=fs.readFileSync(path.join(out,'index.html'),'utf8'),audit=read('audit.json'),summary=read('summary.json');
 assert.equal(audit.status,'passed');assert.equal(audit.results_verified,48);assert.equal(sha('index.html'),audit.index_sha256);
 const js=html.match(/<script>([\s\S]*?)<\/script>/)[1],data=JSON.parse(js.match(/const data=([\s\S]*?);const \$=/)[1]);
 assert.equal(data.length,12);assert.equal(new Set(data.map(s=>s.id)).size,12);
 const assets=new Set(['index.html','findings.md','protocol.json','summary.json','audit.json','observations.json']);
 const element={};for(const m of html.matchAll(/\bid="([^"]+)"/g)){assert.equal(element[m[1]],undefined);element[m[1]]={value:'',style:{}};}
 element.split.value='validation';element.seed.value='42';element.view.value='roi';
 new vm.Script(js).runInContext(vm.createContext({document:{getElementById(id){assert.ok(element[id],id);return element[id];}}}),{timeout:5000});
 let draws=0;
 for(const split of ['validation','test']){
  element.split.value=split;element.split.onchange();const ss=data.filter(s=>s.split===split);assert.equal(ss.length,6);
  for(let i=0;i<ss.length;i++){
   const s=ss[i];assets.add(s.window);for(const k of ['full','roi']){assets.add(s.input[k]);assets.add(s.target[k]);}
   for(const m of ['current','single_hard']){assets.add(s.overlays[m]);assets.add(s.writeback[m]);assets.add(s.targetMasks[m]);}
   for(const seed of ['42','123']){
    for(const m of ['current','single_hard']){assets.add(s.results[seed][m].full);assets.add(s.results[seed][m].roi);}
    for(const view of ['full','roi','mask']){
     element.sample.value=String(i);element.seed.value=seed;element.view.value=view;element.sample.onchange();const r=view==='full'?'full':'roi';
     assert.equal(element.img_input.src,s.input[r]);assert.equal(element.img_target.src,s.target[r]);
     for(const m of ['current','single_hard']){assert.equal(element['img_'+m].src,view==='mask'?s.overlays[m]:s.results[seed][m][r]);assert.ok(!element['metric_'+m].textContent.includes('NaN'));assert.equal(element['link_'+m].href,element['img_'+m].src);}
     assert.equal(element.window.src,s.window);assert.equal(element.targetCurrent.src,s.targetMasks.current);assert.equal(element.targetSingle.src,s.targetMasks.single_hard);draws++;
    }
   }
  }
  element.sample.value='0';element.prev.onclick();assert.equal(Number(element.sample.value),5);element.next.onclick();assert.equal(Number(element.sample.value),0);
 }
 for(const f of assets){assert.ok(path.resolve(out,f).startsWith(out+path.sep));assert.ok(fs.statSync(path.join(out,f)).isFile());}
 const observations=read('observations.json');assert.equal(observations.status,'reviewed_saved_comparisons');assert.equal(Object.keys(observations.notes).length,24);
 const identities=new Set();let bytes=0;
 function walk(d){for(const f of fs.readdirSync(d,{withFileTypes:true})){const t=path.join(d,f.name);if(f.isDirectory())walk(t);else{const st=fs.statSync(t,{bigint:true}),id=String(st.dev)+':'+String(st.ino);if(!identities.has(id)){identities.add(id);bytes+=Number(st.size);}}}}walk(out);
 const result={status:'passed',draw_combinations:draws,assets_checked:assets.size,saved_comparisons_reviewed:24,index_sha256:sha('index.html'),unique_file_bytes:bytes,browser_render_visually_inspected:false};
 if(process.argv.includes('--http'))for(const f of ['index.html','findings.md',data[0].input.full,data[0].results['42'].current.roi]){const r=await fetch('http://127.0.0.1:8892/'+f);assert.equal(r.status,200);assert.ok(Buffer.from(await r.arrayBuffer()).equals(fs.readFileSync(path.join(out,f))));result.http_assets_checked=(result.http_assets_checked||0)+1;}
 fs.writeFileSync(path.join(out,'page_check.json'),JSON.stringify(result,null,2)+'\n');
 const manifest={status:'complete',files:{}};for(const f of ['protocol.json','records.json','records_initial.json','records_after43.json','summary.json','audit.json','continuation.json','continuation_final.json','continuation_equivalence.json','resources_initial.json','resources_continuation.json','resources_final.json','findings.md','observations.json','index.html','page_check.json'])manifest.files[f]=sha(f);
 fs.writeFileSync(path.join(out,'final_manifest.json'),JSON.stringify(manifest,null,2)+'\n');console.log(JSON.stringify(result,null,2));
}
main().catch(error=>{console.error(error);process.exitCode=1;});
