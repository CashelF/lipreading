// From mouth frames to text in the browser, for the live page's worker (live.js). It does what
// training/model.py's LipReader does on video: the front end, the encoder, then a search over candidate
// sentences with the decoder, rescored with the CTC head. Uses the global `ort` and nothing of a worker.

// log p(words | clip) by the CTC head: the forward algorithm over the frames' log-probabilities (T x V, blank 0).
function ctcLogLikelihood(logProbs, frames, vocabulary, words) {
  const labels = [0];
  for (const word of words) labels.push(word, 0);
  const count = labels.length;
  let alpha = new Float64Array(count).fill(-Infinity);
  alpha[0] = logProbs[0];
  if (count > 1) alpha[1] = logProbs[labels[1]];
  const add = (a, b) => (a === -Infinity ? b : b === -Infinity ? a : Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b))));
  for (let t = 1; t < frames; t += 1) {
    const next = new Float64Array(count).fill(-Infinity);
    for (let s = 0; s < count; s += 1) {
      let reach = alpha[s];
      if (s > 0) reach = add(reach, alpha[s - 1]);
      if (s > 1 && labels[s] !== 0 && labels[s] !== labels[s - 2]) reach = add(reach, alpha[s - 2]);
      if (reach !== -Infinity) next[s] = reach + logProbs[t * vocabulary + labels[s]];
    }
    alpha = next;
  }
  return count > 1 ? add(alpha[count - 1], alpha[count - 2]) : alpha[0];
}

class Reader {
  // model: what loader.js's loadModel returns. pieces: the vocabulary's pieces by id (the export's pieces.json).
  constructor(model, pieces, beam = 3) {
    Object.assign(this, { model, pieces, beam, size: model.made.resolution, width: 768, longest: 400 });
    this.marker = pieces.length;  // The id after the last piece starts and ends a sentence.
    this.reset();
  }

  reset() {
    this.frames = [];   // One Float32Array (size x size) per frame of the utterance so far.
    this.features = new Float32Array(0);
    this.settled = 0;   // Features before this frame will not change when more frames arrive.
    this.latest = null; // What read() last answered, kept until more frames arrive.
  }

  // pixels: `count` normalized frames, size x size each, in one Float32Array. An utterance holds 16 seconds, as long
  // as the longest clips the model learned from; answers how many frames it took, for the caller to start the next
  // utterance with the rest.
  add(pixels, count) {
    const each = this.size * this.size, taken = Math.min(count, this.longest - this.frames.length);
    for (let i = 0; i < taken; i += 1) this.frames.push(pixels.subarray(i * each, (i + 1) * each));
    return taken;
  }

  // The front end sees two frames either side of each frame and nothing else of time, so only frames from two
  // before the first unsettled one are run again; the last two stay unsettled until more frames arrive.
  async see() {
    const count = this.frames.length, from = Math.max(0, this.settled - 2), each = this.size * this.size;
    const video = new Float32Array((count - from) * each);
    for (let t = from; t < count; t += 1) video.set(this.frames[t], (t - from) * each);
    const seen = await (await this.model.frontend.run({ video: new ort.Tensor('float32', video, [1, count - from, this.size, this.size]) })).features.getData();
    const features = new Float32Array(count * this.width);
    features.set(this.features.subarray(0, this.settled * this.width));
    features.set(seen.subarray((this.settled - from) * this.width), this.settled * this.width);
    this.features = features;
    this.settled = Math.max(0, count - 2);
  }

  // The search of LipReader.search: keep `beam` candidate sentences, extend each by its `beam` likeliest pieces,
  // stop when `beam` have ended, then rescore the ended ones with the CTC head and a bonus per piece.
  async search(memory, ctc, frames) {
    const vocabulary = this.marker + 1;
    let beams = [{ tokens: [this.marker], total: 0 }], ended = [];
    for (let step = 0; step < 120; step += 1) {
      const tokens = new ort.Tensor('int64', BigInt64Array.from(beams.flatMap((one) => one.tokens), BigInt), [beams.length, beams[0].tokens.length]);
      const scores = await (await this.model.decoder.run({ memory, tokens })).scores.getData();
      const next = [];
      beams.forEach((one, row) => {
        const likeliest = [];
        for (let piece = 0; piece < vocabulary; piece += 1) {
          const score = scores[row * vocabulary + piece];
          if (likeliest.length < this.beam || score > likeliest[likeliest.length - 1][0]) {
            likeliest.push([score, piece]);
            likeliest.sort((a, b) => b[0] - a[0]);
            likeliest.length = Math.min(likeliest.length, this.beam);
          }
        }
        for (const [score, piece] of likeliest) next.push({ tokens: [...one.tokens, piece], total: one.total + score });
      });
      next.sort((a, b) => b.total - a.total);
      beams = [];
      for (const one of next.slice(0, this.beam)) (one.tokens[one.tokens.length - 1] === this.marker ? ended : beams).push(one);
      if (!beams.length || ended.length >= this.beam) break;
    }
    let best = null;
    for (const one of ended.length ? ended : beams) {
      const words = one.tokens.slice(1).filter((piece) => piece !== this.marker);
      let score = one.total + 0.5 * words.length;
      if (words.length) {
        const fit = ctcLogLikelihood(ctc, frames, vocabulary, words);
        score = 0.9 * score + 0.1 * (fit === -Infinity ? 0 : fit);  // As the trainer scores it: an impossible fit counts as zero.
      }
      if (!best || score > best.score) best = { score, words };
    }
    return best.words;
  }

  // The utterance so far as text, or null while it is shorter than half a second.
  async read() {
    const count = this.frames.length;
    if (count < 12) return null;
    if (this.latest && this.latest.frames === count) return this.latest;
    const ms = {};
    let start = performance.now();
    await this.see();
    ms.frontend = performance.now() - start;
    start = performance.now();
    const read = await this.model.encoder.run({ features: new ort.Tensor('float32', this.features, [1, count, this.width]) });
    const ctc = await read.ctc.getData();
    ms.encoder = performance.now() - start;
    start = performance.now();
    const memory = (await this.model.memory.run({ states: read.states })).memory;
    const tokens = await this.search(memory, ctc, count);
    ms.decoder = performance.now() - start;
    const text = tokens.map((piece) => this.pieces[piece]).join('').replace(/▁/g, ' ').trim();
    this.latest = { tokens, text, frames: count, ms };
    return this.latest;
  }
}
