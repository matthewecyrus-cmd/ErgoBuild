#!/usr/bin/env node
// Usage: node scripts/benchmark-geometry.mjs references.json [results.json]
// Bundle the TypeScript calculator locally; no network or model inference.
import {build} from 'esbuild';
import {readFile,writeFile,mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const [source,target]=process.argv.slice(2);
if(!source){console.error('Usage: node scripts/benchmark-geometry.mjs references.json [results.json]');process.exit(2);}
const temp=await mkdtemp(join(tmpdir(),'ergokit-geometry-'));
try{
 const out=join(temp,'benchmark.mjs');
 await build({entryPoints:[fileURLToPath(new URL('../client/src/lib/geometry-benchmark.ts',import.meta.url))],bundle:true,platform:'node',format:'esm',outfile:out});
 const {benchmarkGeometry}=await import(pathToFileURL(out).href);
 const result=benchmarkGeometry(JSON.parse(await readFile(source,'utf8')));
 const json=JSON.stringify(result,null,2)+'\n';
 if(target)await writeFile(target,json);else process.stdout.write(json);
}finally{await rm(temp,{recursive:true,force:true});}
