// Functional report verification; does not claim an actual browser screenshot.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const out=path.resolve(__dirname,'../../artifacts/evaluations/context_holdout_repair_20260915');
const read=f=>JSON.parse(fs.readFileSync(path.join(out,f),'utf8'));
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(path.join(out,f))).digest('hex');
async function main(){
 const html=fs.readFileSync(path.join(out,'index.html'),'utf8'),audit=read('audit.json'),p=read('protocol.json');
 assert.equal(audit.status,'passed');assert.equal(audit.results_verified,72);assert.equal(sha('index.html'),audit.index_sha256);
 assert.equal(sha('protocol.json'),fs.readFileSync(path.join(out,'protocol.sha256'),'utf8').trim());
 const observations=read('observations.json');for(const s of p.samples)if(s.kind==='real')assert.ok(observations[s.sample_id].observation);
 const js=html.match(/<script>([\s\S]*?)<\/script>/)[1],data=JSON.parse(js.match(/const data=([\s\S]*?);const \$=/)[1]);
 assert.equal(data.length,12);assert.equal(new Set(data.map(r=>r.id)).size,12);
 const files=new Set(['index.html','findings.md','observations.json']);let outputs=0;
 for(const r of data){for(const k of ['crop','full','context'])files.add(r[k]);if(r.clean)files.add(r.clean);assert.deepEqual(Object.keys(r.outputs),['42','123']);
   for(const seed of ['42','123']){assert.deepEqual(Object.keys(r.outputs[seed]),['raw','previous_safe','context_safe']);for(const o of Object.values(r.outputs[seed])){for(const k of ['crop','full','overlay'])files.add(o[k]);outputs++;}}}
 assert.equal(outputs,72);for(const m of html.matchAll(/href="([^"]+)"/g))files.add(m[1]);
 for(const f of files){const resolved=path.resolve(out,f);assert.ok(resolved.startsWith(out+path.sep));assert.ok(fs.statSync(resolved).isFile());}
 const elements={};for(const m of html.matchAll(/\bid="([^"]+)"/g)){assert.equal(elements[m[1]],undefined);const e={value:'',style:{}};Object.defineProperty(e,'innerHTML',{set(v){this.markup=v;this.value='0';}});elements[m[1]]=e;}
 elements.kind.value='real';elements.seed.value='42';elements.view.value='crop';
 new vm.Script(js).runInContext(vm.createContext({document:{getElementById(id){assert.ok(elements[id],id);return elements[id];}}}),{timeout:3000});
 let draws=0;
 for(const kind of ['real','synthetic','texture']){
  elements.kind.value=kind;elements.kind.onchange();const subset=data.filter(r=>r.kind===kind);assert.equal(subset.length,4);
  for(let i=0;i<subset.length;i++)for(const seed of ['42','123'])for(const view of ['crop','full','overlay']){
   const r=subset[i];elements.sample.value=String(i);elements.seed.value=seed;elements.view.value=view;elements.sample.onchange();
   assert.equal(elements.img_input.src,view==='full'?r.full:r.crop);assert.equal(elements.cleanWrap.hidden,!r.clean);assert.equal(elements.context.src,r.context);
   if(r.clean)assert.equal(elements.clean.src,r.clean);
   for(const mode of ['raw','previous_safe','context_safe']){assert.equal(elements['img_'+mode].src,r.outputs[seed][mode][view]);assert.equal(elements['link_'+mode].href,r.outputs[seed][mode][view]);const text=elements['metric_'+mode].textContent;assert.ok(!text.includes('NaN'));assert.ok(text.includes(kind==='real'?'无真实像素真值':'破损区误差'));}
   draws++;
  }
  elements.sample.value='0';elements.prev.onclick();assert.equal(Number(elements.sample.value),subset.length-1);elements.next.onclick();assert.equal(Number(elements.sample.value),0);
 }
 const result={status:'passed',checked_at:new Date().toISOString(),images:data.length,outputs,local_assets_checked:files.size,functional_draw_combinations_checked:draws,index_sha256:sha('index.html'),browser_render_visually_inspected:false,method:'Node JavaScript execution with minimal DOM, local assets and hashes; not browser screenshot validation'};
 if(process.argv.includes('--http')){const targets=['index.html','findings.md','observations.json',data[0].crop,data[0].outputs['42'].context_safe.crop];for(const f of targets){const r=await fetch('http://127.0.0.1:8890/'+f);assert.equal(r.status,200);assert.ok(Buffer.from(await r.arrayBuffer()).equals(fs.readFileSync(path.join(out,f))));}result.http_assets_checked=targets.length;}
 fs.writeFileSync(path.join(out,'page_check.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result,null,2));
}
main().catch(e=>{console.error(e);process.exitCode=1;});
