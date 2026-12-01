// The model's side of the live page, in its own worker: it loads the exported files and checks their output
// (loader.js), then turns the mouth frames the page sends into words as they arrive (reading.js). The page keeps
// its own thread for the camera and the screen, and a third worker finds the face (eyes.js).
importScripts('loader.js', 'reading.js');

let reader = null;

async function load({ base, threads }) {
  const model = await loadModel(base, threads);
  const pieces = await (await fetch(new URL('model/pieces.json', base).href, { cache: 'no-store' })).json();
  reader = new Reader(model, pieces);
  postMessage({ ready: model.loaded });
}

// The page sends the frames that arrived since it last sent any, and `end` when the camera or the video stopped; it
// sends again only after `idle`. A read follows when one is due (reading.js decides), and its answer goes back.
async function take({ pixels, count, end }) {
  reader.add(pixels, count);
  if (end || reader.due()) postMessage({ read: await reader.read(end), stopped: end });
  if (end) reader.reset();
  postMessage({ idle: true });
}

onmessage = (event) => {
  (event.data.base ? load(event.data) : take(event.data)).catch((error) => postMessage({ failed: String(error && error.message ? error.message : error).slice(0, 300) }));
};
