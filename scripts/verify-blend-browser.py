"""Replay prior measurements in Chromium without fitting the network."""
import base64,io,runpy,shutil
from pathlib import Path
import numpy as np,joblib
here=Path(__file__).resolve().parent
g=runpy.run_path(str(here/'locked-blend.py'))
f=g['f']
raw=base64.b64decode((here.parent/'validation/temporal-weights.npz.b64').read_bytes())
assert g['digest'](raw)=='1e977a9640dce868d051aa373f0f669ae37d8e493dde495910d7ed306f06d25c'
weights=dict(np.load(io.BytesIO(raw)))
np.concatenate([w.ravel() for w in weights.values()]).astype('<f4').tofile('weights.f32')
assert f['sha']('weights.f32')=='3af80adf14106c31b4adf8fc82c5395cc4c58b40cca9268b89b5e9ac74c12d8e'
assert f['sha']('eight/models.joblib')=='25061788a7264386f7c20344d6e2fd0dc2e7229fd6d699e5d96f54e2a2319549'
regs=joblib.load('eight/models.joblib')
opts=g['read']('eight/freeze.json')['choices']
base={};pred={}
for i in range(4):
    src=Path('prior')/str(i)/'temporal-predictions.json'
    shutil.copyfile(src,f'rows{i}.json')
    rr,sub=f['read_rows'](src)
    assert sub==sorted(g['b']['test'])[i]
    for k in g['keys']:
        f['merge'](base,f['predict'](f['examples'](rr,k,opts[k]),k,regs[k]))
    pred.update(g['combine'](rr,base,weights))
f['dump']('expanded.json',base)
f['dump']('blend-predictions.json',pred)
shutil.copyfile(here/'blend-runtime.mjs','blend-runtime.mjs')
Path('test.html').write_text('<!doctype html><title>Local validation</title>')
from playwright.sync_api import sync_playwright
import json,os
from pathlib import Path
with sync_playwright() as p:
 b=p.chromium.launch()
 page=b.new_page()
 def local(route):
    name=route.request.url.removeprefix('https://replay.invalid/')
    if name not in ['test.html','blend-runtime.mjs','weights.f32','expanded.json','blend-predictions.json',*[f'rows{i}.json' for i in range(4)]]:
        return route.abort()
    route.fulfill(path=name,content_type={'html':'text/html','mjs':'text/javascript','json':'application/json','f32':'application/octet-stream'}[name.split('.')[-1]])
 page.route('**/*',local)
 page.goto('https://replay.invalid/test.html')
 print(page.evaluate("""async () => {
 const {createBlend}=await import('./blend-runtime.mjs');
 const read=async f=>(await fetch(f)).json();
 const blend=createBlend(new Float32Array(await (await fetch('weights.f32')).arrayBuffer()));
 const base=await read('expanded.json'),ref=await read('blend-predictions.json');
 let count=0,max=0,ms=0,trials=0,n=0;
 for(let i=0;i<4;i++){
 const rows=(await read('rows'+i+'.json')).rows;
 for(const group of Object.values(Object.groupBy(rows,r=>r.task+'-'+r.camera))){
 const start=performance.now(),out=blend(group,base);ms+=performance.now()-start;trials++;
 for(const r of group){
 n++;
 const a=out[r.id],b=ref[r.id];
 if(Object.keys(a).length!==Object.keys(b).length)throw Error('coverage');
 for(const k in b){count++;max=Math.max(max,Math.abs(a[k]-b[k]));}
 }
 try{blend([group[0],group[2]],base);throw Error('accepted gap')}catch(e){if(!e.message.includes('contiguous'))throw e}
 }
 }
 if(!(max<.001&&count===109322&&n===10970))throw Error(JSON.stringify({max,count,n}));
 return {max,count,n,ms,trials};
}"""))
 b.close()
