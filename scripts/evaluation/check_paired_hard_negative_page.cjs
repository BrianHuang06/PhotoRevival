// Execute report interactions and verify assets; no browser screenshot claim.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const out=path.resolve(__dirname,'../../artifacts/evaluations/paired_hard_negative_20260915');
const read=f=>JSON.parse(fs.readFileSync(path.join(out,f),'utf8'));
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(path.join(out,f))).digest('hex');
async function main(){
 const html=fs.readFileSync(path.join(out,'index.html'),'utf8'),audit=read('audit.json');
 assert.equal(audit.status,'passed');assert.equal(audit.masks_verified,1519);assert.equal(sha('index.html'),audit.index_sha256);
 const observations=read('observations.json');assert.equal(observations.status,'reviewed_saved_comparisons');assert.equal(Object.keys(observations.notes).length,19);
 const js=html.match(/<script>([\s\S]*?)<\/script>/)[1],data=JSON.parse(js.match(/const data=([\s\S]*?);const \$=/)[1]);
 assert.equal(data.length,217);assert.equal(new Set(data.map(r=>r.id)).size,217);
 const files=new Set(['index.html','findings.md','observations.json','protocol.json','summary.json','audit.json']);
 for(const r of data){files.add(r.input);if(r.clean)files.add(r.clean);if(r.truthOverlay)files.add(r.truthOverlay);assert.equal(Object.keys(r.outputs).length,7);for(const o of Object.values(r.outputs)){files.add(o.mask);files.add(o.overlay);}}
 for(const f of files){assert.ok(path.resolve(out,f).startsWith(out+path.sep));assert.ok(fs.statSync(path.join(out,f)).isFile());}
 const elements={};for(const m of html.matchAll(/\bid="([^"]+)"/g)){assert.equal(elements[m[1]],undefined);const e={value:'',style:{},checked:false};Object.defineProperty(e,'innerHTML',{set(v){this.markup=v;this.value='0';}});elements[m[1]]=e;}
 elements.gate.value='safe';elements.opacity.value='50';
 new vm.Script(js).runInContext(vm.createContext({document:{getElementById(id){assert.ok(elements[id],id);return elements[id];}}}),{timeout:5000});
 let draws=0;
 for(const group of new Set(data.map(r=>r.group))){
  elements.group.value=group;elements.group.onchange();const rows=data.filter(r=>r.group===group);
  for(let i=0;i<rows.length;i++)for(const gate of ['safe','f1']){
   elements.sample.value=String(i);elements.gate.value=gate;elements.sample.onchange();const r=rows[i];
   assert.equal(elements.img_input.src,r.input);assert.equal(elements.cleanLink.hidden,!r.clean);
   for(const a of ['baseline','single_hard','paired_hard']){const o=r.outputs[a+'_'+gate];assert.equal(elements['img_'+a].src,r.input);assert.equal(elements['layer_'+a].src,o.overlay);assert.equal(elements['link_'+a].href,o.mask);assert.ok(!elements['metric_'+a].textContent.includes('NaN'));}
   elements.truth.checked=true;elements.truth.onchange();assert.equal(elements.layer_input.hidden,!r.truthOverlay);
   elements.opacity.value='0';elements.opacity.oninput();assert.equal(Number(elements.layer_paired_hard.style.opacity),0);
   elements.opacity.value='80';elements.opacity.oninput();assert.equal(Number(elements.layer_paired_hard.style.opacity),.8);
   draws++;
  }
  elements.sample.value='0';elements.prev.onclick();assert.equal(Number(elements.sample.value),rows.length-1);elements.next.onclick();assert.equal(Number(elements.sample.value),0);
 }
 let newBytes=0,linkedInputs=0;const stack=[out];while(stack.length){const d=stack.pop();for(const f of fs.readdirSync(d,{withFileTypes:true})){const target=path.join(d,f.name);if(f.isDirectory())stack.push(target);else {const st=fs.statSync(target);if(path.basename(d)==='inputs'&&st.nlink>1)linkedInputs++;else newBytes+=st.size;}}}
 const result={status:'passed',images:data.length,masks:1519,assets_checked:files.size,draw_combinations_checked:draws,index_sha256:sha('index.html'),reviewed_saved_comparisons:19,external_hardlinked_input_files:linkedInputs,new_bytes_excluding_verified_external_input_hardlinks:newBytes,browser_render_visually_inspected:false};
 if(process.argv.includes('--http'))for(const f of ['index.html','findings.md',data[0].input,data[0].outputs.paired_hard_safe.overlay]){const r=await fetch('http://127.0.0.1:8891/'+f);assert.equal(r.status,200);assert.ok(Buffer.from(await r.arrayBuffer()).equals(fs.readFileSync(path.join(out,f))));result.http_assets_checked=(result.http_assets_checked||0)+1;}
 fs.writeFileSync(path.join(out,'page_check.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result,null,2));
 const manifest={status:'complete',scientific_audit:'audit.json',visual_observations:'observations.json',page_verification:'page_check.json',files:{}};
 for(const f of ['protocol.json','selection.json','records.json','summary.json','audit.json','findings.md','observations.json','index.html','page_check.json'])manifest.files[f]=sha(f);
 fs.writeFileSync(path.join(out,'final_manifest.json'),JSON.stringify(manifest,null,2)+'\n');
}
main().catch(e=>{console.error(e);process.exitCode=1;});
