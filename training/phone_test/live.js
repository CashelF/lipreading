// The model's side of the live page, in its own worker: it loads the exported files and checks their output
// (loader.js), then turns the mouth frames the page sends into text (reading.js). The page keeps its own thread
// for the camera, face tracking and the screen.
importScripts('loader.js', 'reading.js');

let reader = null;

async function load({ base, threads }) {
  const model = await loadModel(base, threads);
  const pieces = await (await fetch(new URL('model/pieces.json', base).href, { cache: 'no-store' })).json();
  reader = new Reader(model, pieces);
  postMessage({ ready: model.loaded });
}

// The page sends the frames that arrived since it last sent any, and `end` when the speaker stopped; it sends
// again only after `idle`. Each answer is the whole utterance so far as text. `over` says the utterance ended
// there: because the speaker stopped (`stopped`), or because it is full, and then the frames after it start the next.
async function take({ pixels, count, end }) {
  const each = reader.size * reader.size;
  let from = 0;
  do {
    from += reader.add(pixels.subarray(from * each), count - from);
    const stopped = end && from >= count, over = stopped || reader.frames.length >= reader.longest;
    const read = await reader.read();
    postMessage({ read: read && { text: read.text, frames: read.frames, ms: read.ms }, over, stopped });
    if (over) reader.reset();
  } while (from < count);
  postMessage({ idle: true });
}

onmessage = (event) => {
  (event.data.base ? load(event.data) : take(event.data)).catch((error) => postMessage({ failed: String(error && error.message ? error.message : error).slice(0, 300) }));
};
