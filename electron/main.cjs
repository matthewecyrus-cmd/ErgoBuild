/**
 * electron/main.cjs — ErgoKit on-prem desktop shell
 *
 * Design goals for the ITAR / air-gapped target:
 *   1. No bundled web server and no listening port. The built SPA is served
 *      from inside the asar via a custom `app://` protocol (root-absolute paths
 *      like /mediapipe/wasm resolve correctly, and the wouter client router
 *      works because every unknown path falls back to index.html).
 *   2. Hard network egress block. Real network schemes (http/https/ws/wss/ftp)
 *      are cancelled at the session level — defense in depth so a stray CDN
 *      reference can never reach the network. Local schemes (app:/file:/blob:/
 *      data:) are allowed so the app can load its own assets.
 *   3. Camera access granted only to the app origin; everything else denied.
 *   4. contextIsolation on, nodeIntegration off, sandbox on.
 */
const { app, BrowserWindow, protocol, session } = require('electron');
const path = require('node:path');
const fs = require('node:fs');
const fsp = require('node:fs/promises');

// Content types for assets served over app://. application/wasm is required so
// MediaPipe can instantiate the pose model via streaming.
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.map': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.task': 'application/octet-stream',
  '.bin': 'application/octet-stream',
  '.data': 'application/octet-stream',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
  '.ttf': 'font/ttf',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.gif': 'image/gif',
  '.svg': 'image/svg+xml',
  '.webp': 'image/webp',
  '.ico': 'image/x-icon',
  '.txt': 'text/plain; charset=utf-8',
  '.webmanifest': 'application/manifest+json',
};
const mimeFor = (p) => MIME[path.extname(p).toLowerCase()] || 'application/octet-stream';

const isDev = !app.isPackaged;

// Locate the built client (the folder containing index.html) robustly. In a
// packaged build, electron-builder maps dist/public → /public at the asar root
// while main.cjs lives at /electron/main.cjs, so the client is one level UP from
// __dirname. Rather than hard-code that, probe the likely spots and use whichever
// actually has index.html.
function findAppRoot() {
  const candidates = isDev
    ? [path.resolve(__dirname, '..', 'dist', 'public')]
    : [
        path.join(__dirname, '..', 'public'),
        path.join(__dirname, 'public'),
        path.join(process.resourcesPath || __dirname, 'public'),
        path.join(__dirname, '..', 'dist', 'public'),
      ];
  for (const c of candidates) {
    try { if (fs.existsSync(path.join(c, 'index.html'))) return c; } catch { /* keep trying */ }
  }
  console.error('[app-root] index.html not found in any candidate:', candidates);
  return candidates[0];
}
const APP_ROOT = findAppRoot();

const APP_SCHEME = 'app';

// Must run before app `ready`.
protocol.registerSchemesAsPrivileged([
  {
    scheme: APP_SCHEME,
    privileges: {
      standard: true,
      secure: true,
      supportFetchAPI: true,
      stream: true,        // required so MediaPipe can stream the .wasm/.task
      corsEnabled: true,
    },
  },
]);

function resolveRequestPath(reqUrl) {
  // app://app/<path>  →  APP_ROOT/<path>
  const u = new URL(reqUrl);
  let p = decodeURIComponent(u.pathname);
  if (p === '/' || p === '') p = '/index.html';
  // Block path traversal.
  const full = path.normalize(path.join(APP_ROOT, p));
  if (!full.startsWith(APP_ROOT)) return path.join(APP_ROOT, 'index.html');
  return full;
}

function registerAppProtocol() {
  protocol.handle(APP_SCHEME, async (request) => {
    let filePath = resolveRequestPath(request.url);
    // SPA fallback: a client route (no file extension) → index.html.
    if (path.extname(filePath) === '') filePath = path.join(APP_ROOT, 'index.html');
    try {
      // Read directly from disk and return a Response. This deliberately does
      // NOT go through the network stack, so the egress lockdown never sees
      // (and never cancels) the app's own asset loads.
      const data = await fsp.readFile(filePath);
      return new Response(data, {
        status: 200,
        headers: { 'content-type': mimeFor(filePath), 'cache-control': 'no-cache' },
      });
    } catch {
      try {
        const idx = await fsp.readFile(path.join(APP_ROOT, 'index.html'));
        return new Response(idx, { status: 200, headers: { 'content-type': 'text/html; charset=utf-8' } });
      } catch {
        return new Response('Not found', { status: 404 });
      }
    }
  });
}

function lockDownNetwork(sess) {
  // Block real NETWORK egress (http/https/ws/wss/ftp). Everything local
  // (app:, file:, blob:, data:, devtools:) is allowed — the air-gap concern is
  // the network, not the local disk.
  const BLOCK = ['http:', 'https:', 'ws:', 'wss:', 'ftp:'];
  sess.webRequest.onBeforeRequest((details, cb) => {
    const url = details.url || '';
    if (isDev && url.startsWith('http://localhost')) { cb({ cancel: false }); return; } // vite dev server
    if (BLOCK.some((s) => url.startsWith(s))) {
      console.warn('[egress-blocked]', url);
      cb({ cancel: true });
      return;
    }
    cb({ cancel: false });
  });

  // Camera permission only; deny geolocation, notifications, etc.
  sess.setPermissionRequestHandler((_wc, permission, callback) => {
    callback(permission === 'media');
  });
  sess.setPermissionCheckHandler((_wc, permission) => permission === 'media');
}

function createWindow() {
  const win = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 1024,
    minHeight: 700,
    backgroundColor: '#0b0f17',
    show: false,
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
    },
  });

  win.once('ready-to-show', () => win.show());

  // Diagnostics: if the renderer ever fails to load, surface it instead of a
  // silent black window, and allow F12 to open the console.
  win.webContents.on('did-fail-load', (_e, code, desc, url) => {
    console.error('[did-fail-load]', code, desc, url);
    win.show();
  });
  win.webContents.on('before-input-event', (_e, input) => {
    if (input.type === 'keyDown' && (input.key === 'F12' || (input.control && input.shift && input.key.toLowerCase() === 'i'))) {
      win.webContents.toggleDevTools();
    }
  });

  // Load at the ROOT path (not /index.html) so the wouter client router reads
  // the location as "/" and renders Dashboard.
  win.loadURL(`${APP_SCHEME}://app/`);

  if (isDev) win.webContents.openDevTools({ mode: 'detach' });
  return win;
}

app.whenReady().then(() => {
  registerAppProtocol();
  lockDownNetwork(session.defaultSession);

  // Belt-and-suspenders CSP — no remote origins permitted.
  session.defaultSession.webRequest.onHeadersReceived((details, cb) => {
    cb({
      responseHeaders: {
        ...details.responseHeaders,
        'Content-Security-Policy': [
          "default-src 'self' app:; " +
          "script-src 'self' app: 'wasm-unsafe-eval'; " +
          "style-src 'self' app: 'unsafe-inline'; " +
          "img-src 'self' app: blob: data:; " +
          "media-src 'self' app: blob: data:; " +
          "connect-src 'self' app: blob: data:; " +
          "worker-src 'self' app: blob:; " +
          "font-src 'self' app: data:;",
        ],
      },
    });
  });

  createWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});

// Refuse any attempt to open external URLs or new windows.
app.on('web-contents-created', (_e, contents) => {
  contents.setWindowOpenHandler(() => ({ action: 'deny' }));
  contents.on('will-navigate', (e, url) => {
    if (!url.startsWith(`${APP_SCHEME}://`)) e.preventDefault();
  });
});
