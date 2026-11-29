// Verify the saved report and controls; this is not a browser screenshot test.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const out=path.resolve(__dirname,'../../artifacts/evaluations/context_chain_verifier_20260915');
const read=f=>JSON.parse(fs.readFileSync(path.join(out,f),'utf8'));
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(path.join(out,f))).digest('hex');
async function main(){
  const html=fs.readFileSync(path.join(out,'index.html'),'utf8'),audit=read('audit.json');assert.equal(audit.status,'passed');
  for(const name of ['index','summary','records','protocol','selection'])assert.equal(sha(name+(name==='index'?'.html':'.json')),audit[name+'_sha256']);
  const observations=read('observations.json');assert.equal(observations.cases.length,7);assert.equal(observations.manual_masks_created_or_used,false);
  const js=html.match(/<script>([\s\S]*?)<\/script>/)[1];const data=JSON.parse(js.match(/const data=([\s\S]*?);const \$=/)[1]);
  assert.equal(data.length,205);assert.equal(new Set(data.map(r=>r.id)).size,205);
  const files=new Set(['index.html','findings.md','observations.json']);let outputs=0;
  for(const r of data){files.add(r.input);if(r.truth)files.add(r.truth);assert.equal(Object.keys(r.outputs).length,14);for(const o of Object.values(r.outputs)){files.add(o.mask);files.add(o.overlay);outputs++;}}
  assert.equal(outputs,2870);for(const m of html.matchAll(/href="([^"]+)"/g))files.add(m[1]);
  for(const f of files){const resolved=path.resolve(out,f);assert.ok(resolved.startsWith(out+path.sep));assert.ok(fs.statSync(resolved).isFile());}
  const elements={};
  for(const m of html.matchAll(/\bid="([^"]+)"/g)){assert.equal(elements[m[1]],undefined);const e={value:'',checked:false,style:{}};Object.defineProperty(e,'innerHTML',{set(v){this.markup=v;this.value='0';}});elements[m[1]]=e;}
  elements.kind.value='real';elements.arm.value='mixed';elements.profile.value='f1';elements.opacity.value='55';
  const ctx=vm.createContext({document:{getElementById(id){assert.ok(elements[id],id);return elements[id];}}});new vm.Script(js).runInContext(ctx,{timeout:3000});
  let draws=0;
  for(const kind of new Set(data.map(r=>r.kind))){
    elements.kind.value=kind;elements.kind.onchange();const rows=data.filter(r=>r.kind===kind);
    for(let i=0;i<rows.length;i++)for(const arm of ['mixed','mixed_repeat'])for(const profile of ['f1','safe'])for(const raw of [false,true]){
      const r=rows[i];elements.sample.value=String(i);elements.arm.value=arm;elements.profile.value=profile;elements.rawMask.checked=raw;elements.sample.onchange();
      assert.equal(elements.input.src,r.input);assert.equal(elements.truthWrap.hidden,!r.truth);if(r.truth)assert.equal(elements.truth.src,r.truth);
      const branches={raw:'raw',previous:'previous_'+profile,context:'context_'+profile,chain:'chain_f1',safe:'chain_safe'};
      for(const [key,suffix]of Object.entries(branches)){
        const o=r.outputs[arm+'_'+suffix];assert.equal(elements[key].src,raw?o.mask:r.input);assert.equal(elements[key+'_overlay'].src,o.overlay);assert.equal(elements[key+'_overlay'].style.opacity,raw?'0':'0.55');
        const text=elements[key+'_metric'].textContent;assert.ok(!text.includes('NaN'));if(!r.truth)assert.ok(text.includes('无像素真值'));if(r.kind==='new_lines')assert.ok(text.includes('连通'));
      }
      draws++;
    }
    elements.sample.value='0';elements.prev.onclick();assert.equal(Number(elements.sample.value),rows.length-1);elements.next.onclick();assert.equal(Number(elements.sample.value),0);
  }
  elements.rawMask.checked=false;elements.opacity.value='25';elements.opacity.oninput();assert.equal(elements.raw_overlay.style.opacity,'0.25');
  const result={status:'passed',checked_at:new Date().toISOString(),images:205,outputs,local_assets_checked:files.size,functional_draw_combinations_checked:draws,index_sha256:sha('index.html'),browser_render_visually_inspected:false,method:'Node JavaScript execution with minimal DOM, linked files and frozen hashes; not browser screenshot validation'};
  if(process.argv.includes('--http')){
    const targets=['index.html','findings.md','observations.json',data[0].input,data[0].outputs.mixed_chain_f1.overlay];
    for(const f of targets){const res=await fetch('http://127.0.0.1:8889/'+f);assert.equal(res.status,200);assert.ok(Buffer.from(await res.arrayBuffer()).equals(fs.readFileSync(path.join(out,f))));}result.http_assets_checked=targets.length;
  }
  fs.writeFileSync(path.join(out,'page_check.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result,null,2));
}
main().catch(e=>{console.error(e);process.exitCode=1;});
