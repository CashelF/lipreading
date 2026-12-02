// Loaded first by each page. The model needs several CPU threads, which a browser gives only to a page its host
// keeps apart from other sites. The service worker says so for the host (sw.js): it is set up on the first visit,
// and the page loads once more to come through it. `isolating` is true while that reload is on its way. A browser
// without service workers (some private windows) stays on one thread, and reads slower.
var isolating = false;
if (!crossOriginIsolated && navigator.serviceWorker) {
  try {
    isolating = !sessionStorage.getItem('isolating');  // Once a visit: no loop where the headers do not take.
    sessionStorage.setItem('isolating', '1');
  } catch (error) { isolating = false; }
  if (isolating) {
    navigator.serviceWorker.register('sw.js').then(() => navigator.serviceWorker.ready).then(() => location.reload())
      .catch(() => { isolating = false; dispatchEvent(new Event('isolated')); });
  }
}
