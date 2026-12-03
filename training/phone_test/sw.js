// The page's service worker. A page may use several CPU threads only when its host says, with two headers, that it
// keeps apart from other sites; a host of plain files (GitHub Pages) does not send them. This passes on everything
// the page and its workers fetch, unchanged but for those two headers. It keeps nothing.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.cache === 'only-if-cached' && request.mode !== 'same-origin') return;  // The browser's developer tools ask this way.
  // Each file is asked of the host anew, which answers "unchanged" when it is. Left to itself a browser keeps a
  // script as long as the host allows (cashel.dev: four hours) and would run a changed page with the old ones.
  event.respondWith(fetch(request, { cache: 'no-cache' }).then((response) => {
    if (!response.status) return response;  // From another site, and not to be read: none is asked for.
    const headers = new Headers(response.headers);
    headers.set('Cross-Origin-Opener-Policy', 'same-origin');
    headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
    // An answer that by its number has no body must be passed on without one, or the browser refuses it.
    const body = [101, 204, 205, 304].includes(response.status) ? null : response.body;
    return new Response(body, { status: response.status, statusText: response.statusText, headers });
  }));
});
