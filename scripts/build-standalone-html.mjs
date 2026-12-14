// QA-only single-file browser build. Run prepare before vite build, pack after.
// Source adjustments are made only in the disposable CI checkout.
import fs from 'node:fs';
import path from 'node:path';
const root = process.cwd();
const read = p => fs.readFileSync(path.join(root,p),'utf8');
const write = (p,s) => fs.writeFileSync(path.join(root,p),s);
function replaceOnce(s,a,b) {
  if (!s.includes(a)) throw new Error('Expected build marker missing: '+a);
  return s.replace(a,b);
}
if (process.argv[2] === 'prepare') {
  let cfg = read('vite.config.ts');
  cfg = replaceOnce(cfg,'emptyOutDir: true,','emptyOutDir: true,\n    assetsInlineLimit: 100000000,\n    cssCodeSplit: false,\n    modulePreload: false,\n    rollupOptions: { output: { inlineDynamicImports: true } },');
  write('vite.config.ts',cfg);
  let app = read('client/src/App.tsx');
  app = replaceOnce(app,'import { Route, Switch } from "wouter";','import { Route, Switch, Router as HashRouter } from "wouter";\nimport { useHashLocation } from "wouter/use-hash-location";');
  app = replaceOnce(app,'<Router />','<HashRouter hook={useHashLocation}><Router /></HashRouter>');
  write('client/src/App.tsx',app);
  for (const p of ['client/src/hooks/usePoseDetection.ts','client/src/pages/VideoUpload.tsx']) {
    let s=read(p);
    s=replaceOnce(s,'await FilesetResolver.forVisionTasks(MEDIAPIPE_CDN)','await FilesetResolver.forVisionTasks(MEDIAPIPE_CDN).then(files => ({ ...files, wasmLoaderPath: (globalThis as any).__ergoAsset(files.wasmLoaderPath), wasmBinaryPath: (globalThis as any).__ergoAsset(files.wasmBinaryPath) }))');
    s=replaceOnce(s,'modelAssetPath: MODEL_URL','modelAssetPath: (globalThis as any).__ergoAsset(MODEL_URL)');
    if(p.endsWith('VideoUpload.tsx')) s=s.replaceAll('modelAssetPath: HAND_MODEL_URL','modelAssetPath: (globalThis as any).__ergoAsset(HAND_MODEL_URL)');
    write(p,s);
  }
} else if (process.argv[2] === 'pack') {
  const dist=path.join(root,'dist/public');
  const asset=(p)=>fs.readFileSync(path.join(dist,p.replace(/^\/+/,'')));
  const b64=(p)=>asset(p).toString('base64');
  const cssFonts=(css)=>css.replace(/url\((['"]?)(\/fonts\/[^)'"]+)\1\)/g,(_,q,p)=>'url(data:font/'+(p.endsWith('.woff2')?'woff2':p.endsWith('.woff')?'woff':p.endsWith('.otf')?'otf':'ttf')+';base64,'+b64(p)+')');
  const assets={};
  const add=(p,mime)=>{assets[p]={mime,base64:b64(p)};};
  for (const file of fs.readdirSync(path.join(dist,'mediapipe/wasm'))) {
    if (/^vision_wasm.*\.(js|wasm)$/.test(file)) add('/mediapipe/wasm/'+file,file.endsWith('.wasm')?'application/wasm':'text/javascript');
  }
  for (const suffix of ['internal','nosimd_internal']) {
    for (const ext of ['js','wasm']) if (!assets['/mediapipe/wasm/vision_wasm_'+suffix+'.'+ext]) throw Error('Missing MediaPipe runtime '+suffix+'.'+ext);
  }
  add('/mediapipe/models/pose_landmarker_lite.task','application/octet-stream');
  add('/mediapipe/models/pose_landmarker_full.task','application/octet-stream');
  add('/mediapipe/models/hand_landmarker.task','application/octet-stream');
  let html=asset('index.html').toString('utf8');
  const escScript=s=>s.replace(/<\/script/gi,'<\\/script');
  const escStyle=s=>s.replace(/<\/style/gi,'<\\/style');
  let jsCount=0;
  html=html.replace(/<script\b([^>]*?)\bsrc=(["'])([^"']+)\2([^>]*)><\/script>/gi,(_,before,q,p,after)=>{
    jsCount++; return '<script type="module">'+escScript(asset(p).toString('utf8'))+'</script>';
  });
  if(jsCount!==1) throw Error('Expected one JS bundle; got '+jsCount);
  html=html.replace(/<link\b[^>]*>/gi,tag=>{
    if(!/\brel=["']stylesheet["']/i.test(tag)) return tag;
    const m=tag.match(/\bhref=["']([^"']+)["']/i);
    if(!m) throw Error('Stylesheet href missing');
    return '<style>'+escStyle(cssFonts(asset(m[1]).toString('utf8')))+'</style>';
  });
  // Vite may omit the public font link in the output; make the embedded font
  // stylesheet explicit if no font-face was included.
  if(!html.includes('@font-face')) html=html.replace('</head>','<style>'+escStyle(cssFonts(asset('fonts/fonts.css').toString('utf8')))+'</style></head>');
  // Only embedded data/blob resources may load at runtime. No network requests.
  const csp="default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval' blob:; style-src 'unsafe-inline'; font-src data: blob:; img-src data: blob:; media-src data: blob:; connect-src data: blob:; worker-src blob:; object-src 'none'; base-uri 'none'; form-action 'none'";
  const bootstrap='(function(){const assets='+JSON.stringify(assets)+';const urls=new Map();globalThis.__ergoAsset=function(p){if(urls.has(p))return urls.get(p);const a=assets[p];if(!a)throw Error("Missing embedded asset "+p);const bytes=Uint8Array.from(atob(a.base64),c=>c.charCodeAt(0));const url=URL.createObjectURL(new Blob([bytes],{type:a.mime}));urls.set(p,url);return url;};})();';
  html=html.replace('<head>','<head><meta http-equiv="Content-Security-Policy" content="'+csp+'"><script>'+escScript(bootstrap)+'</script>');
  if (/<script\b[^>]*\bsrc=/i.test(html)||/<link\b[^>]*\brel=["'](?:stylesheet|modulepreload)["']/i.test(html)) throw Error('External script or stylesheet remains');
  fs.mkdirSync('release',{recursive:true});
  const out='release/ErgoKit-QA.html';
  fs.writeFileSync(out,html);
  console.log('Single-file HTML: '+out+' ('+Math.round(Buffer.byteLength(html)/1e6)+' MB)');
} else throw Error('Usage: node scripts/build-standalone-html.mjs prepare|pack');
