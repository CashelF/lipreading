// Shared by the workers of the page (live.js, eyes.js, convert.js) and of the speed test (model.js): fetch the large
// files, keeping them in the browser's cache storage, load the model, and check its output against the export's
// reference.
const say = (text) => postMessage({ say: text });
const median = (values) => values.slice().sort((a, b) => a - b)[Math.floor(values.length / 2)];

// What files.json says of the large files (build.py): each one's size and the parts it comes in.
let listed = null;
async function sizes(base) {
  listed = listed || await (await fetch(new URL('files.json', base).href, { cache: 'no-store' })).json();
  return listed;
}

// Tells the page how far a download of `total` bytes is, at each new hundredth: { doing, share, note }.
function teller(doing, total) {
  let shown = -1;
  return (done) => {
    const percent = Math.floor(done / total * 100);
    if (percent !== shown) postMessage({ doing, share: (shown = percent) / 100, note: `${Math.round(done / 1e6)} of ${Math.round(total / 1e6)} MB` });
  };
}

// One large file, put together from its parts. A part is named after its contents and kept in the browser's cache
// storage, so it is downloaded once, a download that broke off goes on where it stopped, and a new version of
// the page fetches only what changed. The browser's own cache is never used: it once served the files of an
// earlier export. told: is given the bytes there so far, whenever more have come down.
async function download(base, file, told) {
  const { bytes: total, parts } = (await sizes(base))[file];
  const bytes = new Uint8Array(total);
  let cache = null;
  try {
    cache = await caches.open('lipreader-speed-test');
    // Parts of files that are no longer the site's go.
    const wanted = new Set(Object.values(listed).flatMap((one) => one.parts.map((part) => new URL(part, base).href)));
    for (const old of await cache.keys()) if (!wanted.has(old.url)) await cache.delete(old);
  } catch (error) { cache = null; }  // Some private windows have no storage: then everything is downloaded each time.
  let done = 0, kept = true;
  for (const part of parts) {
    const url = new URL(part, base).href, start = done;
    const had = cache && await cache.match(url).catch(() => null);
    if (had) {
      const piece = new Uint8Array(await had.arrayBuffer());
      bytes.set(piece, done);
      done += piece.length;
      continue;
    }
    kept = false;
    const response = await fetch(url, { cache: 'no-store' });
    if (!response.ok) throw new Error(`${file}: ${response.status}`);
    const reader = response.body.getReader();
    for (;;) {
      const piece = await reader.read();
      if (piece.done) break;
      bytes.set(piece.value, done);
      done += piece.value.length;
      told(done);
    }
    if (cache) await cache.put(url, new Response(bytes.slice(start, done))).catch(() => null);
  }
  if (done !== total) throw new Error(`${file}: ${done} of ${total} bytes came`);
  return { bytes, kept };
}

// Loads the four graphs and checks them. Returns them with the export's description and what loading took.
async function loadModel(base, threads) {
  importScripts(new URL('ort/ort.wasm.min.js', base).href);  // Defines the global ort.
  ort.env.wasm.wasmPaths = new URL('ort/', base).href;
  // Several CPU threads need an isolated page (isolate.js).
  ort.env.wasm.numThreads = threads;
  const made = await (await fetch(new URL('model/export.json', base).href, { cache: 'no-store' })).json();
  const size = made.resolution;
  const loaded = { frame_size: size };
  // The 8-bit files are already optimized. Nothing else: the session entries that make the runtime use a file's
  // bytes in place give wrong output here without any error, which the check below would catch.
  const asSaved = { executionProviders: ['wasm'], graphOptimizationLevel: 'disabled' };
  const optimized = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  // One file at a time, each dropped once the runtime has its own copy: the encoder alone is a third of a gigabyte.
  const files = { encoder: 'model/encoder-int8.ort', frontend: 'model/frontend-int8.ort', memory: 'model/memory.onnx', decoder: 'model/decoder.onnx' };
  const large = await sizes(base);
  const told = teller('Downloading the model', Object.values(files).reduce((sum, file) => sum + large[file].bytes, 0));
  let megabytes = 0, waited = 0, loading = 0, keptModel = false, before = 0;
  const load = async (file, options) => {
    let start = performance.now();
    let fetched = await download(base, file, (done) => told(before + done));
    waited += performance.now() - start;
    before += fetched.bytes.length;
    megabytes += fetched.bytes.length / 1e6;
    keptModel = keptModel || (file === files.encoder && fetched.kept);
    if (file === files.encoder) say('Loading the model…');
    start = performance.now();
    const session = await ort.InferenceSession.create(fetched.bytes, options);
    loading += performance.now() - start;
    if (file === files.encoder) say('Loaded the model.');
    fetched = null;
    return session;
  };
  say('Downloading and loading the model…');
  const encoder = await load(files.encoder, asSaved);
  const frontend = await load(files.frontend, asSaved);
  const memory = await load(files.memory, optimized);
  const decoder = await load(files.decoder, optimized);
  Object.assign(loaded, { download_s: +(waited / 1000).toFixed(1), megabytes: Math.round(megabytes), kept_from_earlier: keptModel, load_s: +(loading / 1000).toFixed(1) });
  // Does this browser compute what the export computed? A made-up clip and the expected states come with the model.
  say('Checking the output…');
  const check = new Float32Array(await (await fetch(new URL('model/check.bin', base).href, { cache: 'no-store' })).arrayBuffer());
  const pixels = made.check_frames * size * size, width = made.state_width;
  const known = await frontend.run({ video: new ort.Tensor('float32', check.slice(0, pixels), [1, made.check_frames, size, size]) });
  const got = await (await encoder.run({ features: known.features })).states.getData();
  let agreement = 0;
  for (let frame = 0; frame < made.check_frames; frame += 1) {
    let dot = 0, mine = 0, theirs = 0;
    for (let i = frame * width; i < (frame + 1) * width; i += 1) { dot += got[i] * check[pixels + i]; mine += got[i] * got[i]; theirs += check[pixels + i] * check[pixels + i]; }
    agreement += dot / Math.sqrt(mine * theirs) / made.check_frames;
  }
  loaded.matches_reference = +agreement.toFixed(4);
  if (!(agreement > 0.98)) throw new Error(`wrong output: it matches the reference only ${agreement.toFixed(3)} where 1 is identical`);
  // The decoder too: from the reference states and a fixed start of a sentence it must give the export's scores.
  const stored = check.slice(pixels, pixels + made.check_frames * width), expected = check.subarray(pixels + made.check_frames * width);
  const recalled = (await memory.run({ states: new ort.Tensor('float32', stored, [1, made.check_frames, width]) })).memory;
  const begun = new ort.Tensor('int64', BigInt64Array.from(made.check_tokens, BigInt), [1, made.check_tokens.length]);
  const scores = await (await decoder.run({ memory: recalled, tokens: begun })).scores.getData();
  let off = 0;
  for (let i = 0; i < expected.length; i += 1) off = Math.max(off, Math.abs(scores[i] - expected[i]));
  loaded.decoder_difference = +off.toFixed(4);
  if (!(off < 0.05)) throw new Error(`wrong decoder output: its scores are off by up to ${off.toFixed(3)}`);
  return { made, frontend, encoder, memory, decoder, loaded };
}
