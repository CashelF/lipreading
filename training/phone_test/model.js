// The model's side of the phone test, in its own worker as an app would run it: it loads the exported files and
// checks their output (loader.js), and times them when told to. The page keeps its own thread for the screen
// and for face tracking.
importScripts('loader.js');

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
  const { made, frontend, encoder, memory, decoder, loaded: result } = await loadModel(base, threads);
  const size = made.resolution;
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
