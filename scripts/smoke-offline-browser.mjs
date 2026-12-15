// Real offline browser smoke test. Browser dependency installed in CI only.
// Uses a public sample image converted into a short video before network isolation.
import {createRequire} from 'node:module';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
const require=createRequire('/tmp/ergokit-browser/package.json');
const {chromium}=require('playwright');
const browser=await chromium.launch({headless:true,args:['--no-sandbox','--enable-webgl','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
try{
 const context=await browser.newContext({offline:true,acceptDownloads:true,viewport:{width:1440,height:1000}});
 const page=await context.newPage(), external=[],errors=[];
 await context.route(/^https?:\/\//,route=>{external.push(route.request().url());return route.abort();});
 page.on('pageerror',e=>{errors.push(e.message);console.error('PAGE ERROR',e.message);});
 page.on('console',m=>{if(m.type()==='error'||m.type()==='warning')console.log('BROWSER',m.text().slice(0,400));});
 const base=pathToFileURL(resolve('release/ErgoKit-QA.html')).href;
 await page.goto(base+'#/upload',{waitUntil:'load',timeout:90000});
 await page.getByText('Video Analysis',{exact:true}).first().waitFor({timeout:60000});
 await page.locator('#video-input').setInputFiles('/tmp/ergokit-fixture.webm');
 await page.getByRole('button',{name:/Video meets these requirements/}).click();
 await page.getByRole('button',{name:'Analyze Video',exact:true}).click();
 await page.getByText('Analysis complete',{exact:true}).waitFor({timeout:180000});
 await page.getByRole('button',{name:/View Report/}).first().click();
 await page.getByText('Sampled task exposure',{exact:true}).waitFor({timeout:30000});
 await page.getByText('Subject segment-length consistency',{exact:true}).waitFor();
 const [qa]=await Promise.all([page.waitForEvent('download'),page.getByRole('button',{name:'QA data',exact:true}).click()]);
 const data=JSON.parse(await readFile(await qa.path(),'utf8'));
 assert.ok(data.frames.length>0 && data.frames[0].landmarks.length===33,'No peak geometry exported');
 const [pdf]=await Promise.all([page.waitForEvent('download'),page.getByRole('button',{name:'Export PDF',exact:true}).click()]);
 const bytes=await readFile(await pdf.path());assert.equal(bytes.subarray(0,4).toString(),'%PDF');
 // Wait for the durable IndexedDB transaction rather than sleeping.
 await page.waitForFunction(async()=>{
  return await new Promise(resolve=>{
   const req=indexedDB.open('ergokit_assessments',1);
   req.onerror=()=>resolve(false);
   req.onsuccess=()=>{const db=req.result;try{const r=db.transaction('records','readonly').objectStore('records').get('sessions');r.onsuccess=()=>{resolve(Array.isArray(r.result)&&r.result.length>0);db.close();};r.onerror=()=>{resolve(false);db.close();};}catch{db.close();resolve(false);}};
  });
 },{},{timeout:30000});
 await page.reload({waitUntil:'load'});
 await page.getByText('Sampled task exposure',{exact:true}).waitFor({timeout:30000});
 assert.deepEqual(external,[],'Unexpected external requests');assert.deepEqual(errors,[],'Uncaught browser errors');
 console.log('OFFLINE E2E PASS: real model inference, upload, report, QA JSON, PDF, IndexedDB persistence and reload; no HTTP(S) requests or uncaught errors.');
 await context.close();
}finally{await browser.close();}
