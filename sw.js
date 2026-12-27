const cacheName = 'harf-shell-v1';
const shell = ['/', '/manifest.webmanifest', '/icon-192.png', '/icon-512.png', '/apple-touch-icon.png'];
self.addEventListener('install', event => {
  event.waitUntil(caches.open(cacheName).then(cache => cache.addAll(shell)));
});
self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key.startsWith('harf-shell-') && key !== cacheName) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});
self.addEventListener('fetch', event => {
  const req = event.request;
  const url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== self.location.origin) return;
  const path = url.pathname === '/index.html' ? '/' : url.pathname;
  if (!shell.includes(path)) return;
  event.respondWith((async () => {
    let response;
    try { response = await fetch(req); } catch {}
    if (response?.ok) {
      if (!url.search && !response.redirected) {
        try { await (await caches.open(cacheName)).put(path, response.clone()); } catch {}
      }
      return response;
    }
    return (await caches.match(path, {cacheName})) || response || Response.error();
  })());
});
