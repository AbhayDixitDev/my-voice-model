//! Installable web app (PWA) assets: manifest, service worker, icon.
//! Phone: open http://<laptop-ip>:5050 -> browser menu -> "Add to Home screen".

pub const MANIFEST: &str = r##"{
  "name": "My Voice",
  "short_name": "My Voice",
  "description": "Text to speech in my own voice",
  "start_url": "/",
  "scope": "/",
  "display": "standalone",
  "orientation": "portrait",
  "background_color": "#0b0d12",
  "theme_color": "#0b0d12",
  "icons": [
    {"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any"},
    {"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "maskable"}
  ]
}"##;

pub const ICON: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#7c8cff"/><stop offset="1" stop-color="#b28cff"/></linearGradient></defs>
<rect width="512" height="512" rx="112" fill="url(#g)"/>
<g stroke="#fff" stroke-width="36" stroke-linecap="round" fill="none">
<path d="M256 120v272M176 192v128M336 192v128M104 236v40M408 236v40"/></g></svg>"##;

/// Cache the app shell so it opens instantly; never cache speech or API calls.
pub const SERVICE_WORKER: &str = r#"
const SHELL = 'myvoice-v1';
self.addEventListener('install', e => e.waitUntil(caches.open(SHELL).then(c => c.addAll(['/', '/manifest.json', '/icon.svg'])).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.pathname.startsWith('/api') || u.pathname.startsWith('/v1') || u.pathname === '/say') return;
  e.respondWith(fetch(e.request).then(r => { const c = r.clone(); caches.open(SHELL).then(s => s.put(e.request, c)); return r; })
    .catch(() => caches.match(e.request)));
});
"#;
