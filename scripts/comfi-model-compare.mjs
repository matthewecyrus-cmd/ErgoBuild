#!/usr/bin/env node
/**
 * comfi-model-compare.mjs
 *
 * Downloads the heavy pose model (if not present) and runs the COMFI benchmark
 * with both full and heavy models for side-by-side comparison. CI-only; not
 * included in the air-gapped production bundle.
 *
 * Usage: node scripts/comfi-model-compare.mjs
 * Requires: benchmark-work/ from comfi-prepare.py, vendored mediapipe wasm
 */
import { mkdir, access, stat } from 'node:fs/promises';
import { createWriteStream } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { pipeline } from 'node:stream/promises';
import { Readable } from 'node:stream';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, '..');
const MODELS_DIR = resolve(ROOT, 'client/public/mediapipe/models');

const HEAVY_URL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task';
const HEAVY_PATH = resolve(MODELS_DIR, 'pose_landmarker_heavy.task');

async function exists(p) {
  try { await access(p); return true; } catch { return false; }
}

async function downloadHeavy() {
  if (await exists(HEAVY_PATH)) {
    const { size } = await stat(HEAVY_PATH);
    console.log(`Heavy model already present (${(size / 1e6).toFixed(1)} MB)`);
    return;
  }
  console.log('Downloading pose_landmarker_heavy.task (~30 MB)...');
  await mkdir(MODELS_DIR, { recursive: true });
  const res = await fetch(HEAVY_URL);
  if (!res.ok || !res.body) throw new Error(`Download failed (${res.status})`);
  await pipeline(Readable.fromWeb(res.body), createWriteStream(HEAVY_PATH));
  const { size } = await stat(HEAVY_PATH);
  console.log(`✓ Heavy model downloaded (${(size / 1e6).toFixed(1)} MB)`);
}

await downloadHeavy();
console.log('\nHeavy model ready for benchmark comparison.');
console.log('Run the benchmark with --model=heavy to use it.');
