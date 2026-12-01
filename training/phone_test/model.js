// The model's side of the phone test, in its own worker as an app would run it: it loads the exported files,
// checks their output against the export's reference, and times them when told to. The page keeps its own
// thread for the screen and for face tracking.
const say = (text) => postMessage({ say: text });
const median = (values) => values.slice().sort((a, b) => a - b)[Math.floor(values.length / 2)];

async function download(base, file, label) {
  // Kept in the browser's cache storage under the file's date and size, so a later run or turn does not download
  // again. The browser's own cache is never used: it once served the files of an earlier export.
  const url = new URL(file, base).href;
  let cache = null, key = null;
  try {
    const head = await fetch(url, { method: 'HEAD', cache: 'no-store' });
    key = `${url}?v=${encodeURIComponent(head.headers.get('Last-Modified') + head.headers.get('Content-Length'))}`;
    cache = await caches.open('lipreader-speed-test');
    const kept = await cache.match(key);
    if (kept) return { bytes: new Uint8Array(await kept.arrayBuffer()), kept: true };
    for (const old of await cache.keys()) if (old.url.startsWith(url)) await cache.delete(old);
  } catch (error) { cache = null; }
  const response = await fetch(url, { cache: 'no-store' });
  if (!response.ok) throw new Error(`${file}: ${response.status}`);
  const total = Number(response.headers.get('Content-Length'));
  const bytes = new Uint8Array(total);
  const reader = response.body.getReader();
  let done = 0, shown = -1;
  for (;;) {
    const part = await reader.read();
    if (part.done) break;
    bytes.set(part.value, done);
    done += part.value.length;
    const percent = Math.floor(done / total * 10) * 10;
    if (percent !== shown) {
      shown = percent;
      // Shown on the page at every tenth; for a large file also sent back at every fifth, so a run that stops
      // part way says how far it got.
      postMessage(total > 5e7 && percent % 20 === 0 ? { say: `Downloading ${label}: ${percent}%` } : { show: `Downloading ${label}: ${percent}%` });
    }
  }
  if (cache) await cache.put(key, new Response(bytes)).catch(() => null);
  return { bytes, kept: false };
}

async function timed(session, feeds, output, seconds) {
  let result = await session.run(feeds);
  const times = [];
  for (let i = 0; i < 3; i += 1) {
    const start = performance.now();
    result = await session.run(feeds);
    times.push((performance.now() - start) / seconds);
  }
  return [Math.round(median(times)), result[output]];
}

let go = null;
const told = new Promise((resolve) => { go = resolve; });

async function work({ base, threads }) {
  importScripts(new URL('ort/ort.wasm.min.js', base).href);  // Defines the global ort.
  ort.env.wasm.wasmPaths = new URL('ort/', base).href;
  // Several CPU threads need an isolated page, which the server's headers ask for.
  ort.env.wasm.numThreads = threads;
  const made = await (await fetch(new URL('model/export.json', base).href, { cache: 'no-store' })).json();
  const size = made.resolution;
  const result = { frame_size: size };
  // The 8-bit files are already optimized. Nothing else: the session entries that make the runtime use a file's
  // bytes in place give wrong output here without any error, which the check below would catch.
  const asSaved = { executionProviders: ['wasm'], graphOptimizationLevel: 'disabled' };
  const optimized = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  // One file at a time, each dropped once the runtime has its own copy: the encoder alone is a third of a gigabyte.
  let megabytes = 0, waited = 0, loading = 0, keptModel = false;
  const load = async (file, label, options) => {
    let start = performance.now();
    let fetched = await download(base, file, label);
    waited += performance.now() - start;
    megabytes += fetched.bytes.length / 1e6;
    keptModel = keptModel || (file.includes('encoder') && fetched.kept);
    if (fetched.bytes.length > 5e7) say(`Loading ${label}…`);
    start = performance.now();
    const session = await ort.InferenceSession.create(fetched.bytes, options);
    loading += performance.now() - start;
    if (fetched.bytes.length > 5e7) say(`Loaded ${label}.`);
    fetched = null;
    return session;
  };
  say('Downloading and loading the model…');
  const encoder = await load('model/encoder-int8.ort', 'the model', asSaved);
  const frontend = await load('model/frontend-int8.ort', 'the front end', asSaved);
  const memory = await load('model/memory.onnx', 'the decoder', optimized);
  const decoder = await load('model/decoder.onnx', 'the decoder', optimized);
  Object.assign(result, { download_s: +(waited / 1000).toFixed(1), megabytes: Math.round(megabytes), kept_from_earlier: keptModel, load_s: +(loading / 1000).toFixed(1) });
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
  result.matches_reference = +agreement.toFixed(4);
  if (!(agreement > 0.98)) throw new Error(`wrong output: it matches the reference only ${agreement.toFixed(3)} where 1 is identical`);
  // The decoder too: from the reference states and a fixed start of a sentence it must give the export's scores.
  const stored = check.slice(pixels, pixels + made.check_frames * width), expected = check.subarray(pixels + made.check_frames * width);
  const recalled = (await memory.run({ states: new ort.Tensor('float32', stored, [1, made.check_frames, width]) })).memory;
  const begun = new ort.Tensor('int64', BigInt64Array.from(made.check_tokens, BigInt), [1, made.check_tokens.length]);
  const scores = await (await decoder.run({ memory: recalled, tokens: begun })).scores.getData();
  let off = 0;
  for (let i = 0; i < expected.length; i += 1) off = Math.max(off, Math.abs(scores[i] - expected[i]));
  result.decoder_difference = +off.toFixed(4);
  if (!(off < 0.05)) throw new Error(`wrong decoder output: its scores are off by up to ${off.toFixed(3)}`);
  postMessage({ ready: result });
  await told;
  say('Reading 4 seconds of video, four times…');
  const seconds = 4, frames = seconds * 25;
  const video = new Float32Array(frames * size * size);
  for (let i = 0; i < video.length; i += 1) video[i] = Math.random() * 2 - 1;
  let features, states;
  [result.frontend_ms_per_video_second, features] = await timed(frontend, { video: new ort.Tensor('float32', video, [1, frames, size, size]) }, 'features', seconds);
  [result.encoder_ms_per_video_second, states] = await timed(encoder, { features }, 'states', seconds);
  say('Writing the words…');
  // What the decoder reads of the clip is worked out once. Then one decoder call per word piece, each with every
  // piece so far, for the 3 candidate sentences the search keeps (wider gains nothing); speech is about 3 pieces a second.
  const beams = 3, start = performance.now();
  const remembered = (await memory.run({ states })).memory;
  for (let step = 1; step <= seconds * 3; step += 1) {
    const tokens = new ort.Tensor('int64', BigInt64Array.from({ length: beams * step }, () => 5n), [beams, step]);
    await decoder.run({ memory: remembered, tokens });
  }
  result.decoder_ms_per_video_second = Math.round((performance.now() - start) / seconds);
  result.total_ms_per_video_second = result.frontend_ms_per_video_second + result.encoder_ms_per_video_second + result.decoder_ms_per_video_second;
  // Give the memory back before the next turn loads its own copy.
  for (const session of [frontend, encoder, memory, decoder]) await session.release();
  postMessage({ timed: result });
}

onmessage = (event) => {
  if (event.data.go) go();
  else work(event.data).catch((error) => postMessage({ failed: String(error && error.message ? error.message : error).slice(0, 300) }));
};
