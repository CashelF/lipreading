// From mouth frames to text in the browser, for the live page's worker (live.js): the model's front end and encoder,
// and the words its CTC head finds, read as the video arrives.
//
// The words come from the CTC head, not from the decoder training/model.py searches with. The decoder writes a
// sentence for any video: for a still mouth, and past the end of what was said, it invents one and repeats it.
// The CTC head stays blank until someone speaks and says where in time each piece is, so words can settle one
// by one while the video goes on. On held-out clips read whole it gets 1.7 points more words wrong than the
// decoder (docs/TRAINING.md). Uses the global `ort` and nothing of a worker.

// In frames, 25 a second. Chosen on held-out clips and the local recordings (docs/TRAINING.md).
const MARGIN = 8;     // Read again from this far before the first word not settled: a word starts before its sign.
const KEEP = 20;      // A word is not settled before it is this far back.
const PAUSE = 30;     // This long without a sign of speech ends the paragraph.
const IDLE = 20;      // Kept while nobody speaks: a word shows no sign until about this far in.
const LEAST = 12;     // New frames before another read: half a second.
const MOST = 150;     // With this many new frames a read starts even on a device that cannot afford it.
const CONTEXT = 75;   // Settled frames read along as context, when the device can afford them.
const LONGEST = 400;  // One read takes 16 seconds at most, as long as the longest clips the model learned from.
const USE = 0.9;      // The share of real time reading may take, so a device never falls further behind.
const SPARE = 15;     // Unsettled frames a device may re-read, times its speed: 6 s at ten times real time, 1 s at 1.5.
const SETTLE = 150;   // No word stays unsettled longer than this.
const DOUBT = 4;      // A read that has lost this many pieces the read before found, and a quarter of them, is not
                      // believed at once: now and then the model reads seconds of speech as blank (docs/TRAINING.md).

class Reader {
  // model: what loader.js's loadModel returns. pieces: the vocabulary's pieces by id (the export's pieces.json).
  constructor(model, pieces) {
    Object.assign(this, { model, pieces, size: model.made.resolution, width: 768 });
    // Milliseconds per frame, measured at every read. Until the first, assume a fast device: it reads at once and knows.
    this.rate = { frontend: 1, encoder: 4 };
    this.reset();
  }

  reset() {
    this.frames = [];     // One Float32Array (size x size) per frame not yet let go of.
    this.features = new Float32Array(0);
    this.seen = 0;        // Features before this frame (counted in `frames`) will not change when more frames arrive.
    this.first = 0;       // Where frames[0] is in the stream. Everything below counts frames of the stream.
    this.floor = 0;       // Nothing before this is read again: a pause or quiet lies before it.
    this.upto = 0;        // Read so far.
    this.settled = 0;     // Pieces before this are settled.
    this.paragraph = [];  // The settled pieces of the paragraph being spoken: [piece, frame].
    this.loose = [];      // The pieces the last read found and left unsettled, and where that read ended.
    this.looseTo = 0;
    this.doubted = false; // The last read was not believed.
  }

  // pixels: `count` normalized frames, size x size each, in one Float32Array.
  add(pixels, count) {
    const each = this.size * this.size;
    for (let i = 0; i < count; i += 1) this.frames.push(pixels.subarray(i * each, (i + 1) * each));
  }

  get arrived() { return this.first + this.frames.length; }

  // Frames the encoder may take in a read that `fresh` frames of new video pay for.
  afford(fresh) {
    return Math.floor((USE * 40 - this.rate.frontend) * fresh / this.rate.encoder);
  }

  // Whether to read now: enough is new, and the device can afford everything not settled.
  due() {
    const fresh = this.arrived - this.upto, unsettled = this.arrived - Math.max(this.floor, this.settled - MARGIN);
    return fresh >= LEAST && (fresh >= MOST || this.afford(fresh) >= unsettled);
  }

  // The front end sees two frames either side of each frame and nothing else of time, so only frames from two
  // before the first unsettled one are run again; the last two stay unsettled until more frames arrive.
  async see() {
    const count = this.frames.length, from = Math.max(0, this.seen - 2), each = this.size * this.size;
    const video = new Float32Array((count - from) * each);
    for (let t = from; t < count; t += 1) video.set(this.frames[t], (t - from) * each);
    const seen = await (await this.model.frontend.run({ video: new ort.Tensor('float32', video, [1, count - from, this.size, this.size]) })).features.getData();
    const features = new Float32Array(count * this.width);
    features.set(this.features.subarray(0, this.seen * this.width));
    features.set(seen.subarray((this.seen - from) * this.width), this.seen * this.width);
    this.features = features;
    this.seen = Math.max(0, count - 2);
    return count - from;
  }

  // The pieces the CTC head finds in frames [from, to) of the stream, each with the frame it first shows at:
  // wherever its likeliest output is a piece and not the one before.
  async find(from, to) {
    const count = to - from, vocabulary = this.pieces.length + 1, start = (from - this.first) * this.width;
    const ctc = await (await this.model.encoder.run({ features: new ort.Tensor('float32', this.features.slice(start, start + count * this.width), [1, count, this.width]) })).ctc.getData();
    const found = [];
    let before = 0;
    for (let t = 0; t < count; t += 1) {
      let best = 0;
      for (let piece = 1; piece < vocabulary; piece += 1) if (ctc[t * vocabulary + piece] > ctc[t * vocabulary + best]) best = piece;
      if (best && best !== before) found.push([best, from + t]);
      before = best;
    }
    return found;
  }

  text(found) {
    return found.map(([piece]) => this.pieces[piece]).join('').replace(/▁/g, ' ').trim();
  }

  // Reads what has arrived. `end`: the stream stops here. Answers:
  //   over: paragraphs that ended in this read, each { text, from, to } with its place in the stream in frames;
  //   firm and loose: the paragraph being spoken, its settled words and the ones a later read may still change.
  // A paragraph ends at a pause or at `end`. While nobody speaks all three are empty.
  async read(end = false) {
    const start = performance.now(), arrived = this.arrived, fresh = arrived - this.upto, over = [];
    const close = () => {
      const [from, to] = [this.paragraph[0][1], this.paragraph[this.paragraph.length - 1][1]];
      over.push({ text: this.text(this.paragraph), from: Math.max(0, from - MARGIN), to: Math.min(arrived, to + MARGIN) });
      this.paragraph = [];
    };
    const ran = this.frames.length ? await this.see() : 0;
    const looked = performance.now();
    // Everything not settled is read; what the device can afford beyond that goes to settled frames before it, as
    // context. Two reads take all their context whatever arrived since the one before, because the model can read a
    // stretch as blank that it reads well with more before it (docs/TRAINING.md): the last, whose words are final,
    // and the one after a read that was not believed, so that it begins elsewhere.
    const need = Math.max(this.floor, this.settled - MARGIN);
    const context = end || this.doubted ? CONTEXT : Math.min(CONTEXT, Math.max(0, this.afford(fresh) - (arrived - need)));
    const begin = Math.max(this.floor, arrived - LONGEST, need - context, this.first);
    let found = arrived - begin >= 12 ? (await this.find(begin, arrived)).filter(([, frame]) => frame >= this.settled) : [];
    const now = performance.now();
    this.upto = arrived;
    // What this read took sets the pace of the next ones.
    const paced = () => {
      if (ran) this.rate.frontend = (looked - start) / ran;
      if (arrived - begin >= 12) this.rate.encoder = (now - looked) / (arrived - begin);
    };
    // Speech the read before found cannot have gone quiet since. A read that lost much of it is not believed: the
    // words stay as that read left them, and the next read decides. A second read that has lost them too is
    // believed, and so is the last read, since nothing comes after it.
    const had = this.loose.filter(([, frame]) => frame < this.looseTo - KEEP).length;
    const has = found.filter(([, frame]) => frame < this.looseTo - KEEP).length;
    this.doubted = !end && !this.doubted && had - has >= Math.max(DOUBT, had / 4);
    if (this.doubted) {
      paced();
      return { over, firm: this.text(this.paragraph), loose: this.text(this.loose), upto: arrived, ms: now - start, frames: arrived - begin, doubted: true };
    }
    if (!found.length) {
      // Nobody speaking.
      if (this.paragraph.length) close();
      this.floor = Math.max(this.floor, arrived - IDLE);
      this.settled = Math.max(this.settled, this.floor);
    } else if (end || arrived - 1 - found[found.length - 1][1] >= PAUSE) {
      this.paragraph.push(...found);
      found = [];
      close();
      this.floor = Math.max(this.floor, arrived - IDLE);
      this.settled = arrived;
    } else {
      // Words stay unsettled, and are read again with all that follows, for as long as the device can afford:
      // the slower it is, the sooner a word settles. They settle up to the start of a word, never inside one.
      const room = Math.min(SETTLE, Math.max(KEEP, SPARE * 40 / (this.rate.frontend + this.rate.encoder)));
      for (let index = found.length - 1; index > 0; index -= 1) {
        if (this.pieces[found[index][0]].startsWith('▁') && found[index][1] <= arrived - room) {
          this.paragraph.push(...found.slice(0, index));
          // Between the last settled piece and the first unsettled one: a later read places them a frame or two apart.
          this.settled = (found[index - 1][1] + found[index][1] + 1) >> 1;
          found = found.slice(index);
          break;
        }
      }
    }
    // Let go of what no read will take again.
    const gone = (end ? arrived : Math.max(this.floor, this.settled - MARGIN - CONTEXT, arrived - LONGEST)) - this.first;
    if (gone > 0) {
      this.frames.splice(0, gone);
      this.features = this.features.slice(gone * this.width);
      this.seen = Math.max(0, this.seen - gone);
      this.first += gone;
    }
    [this.loose, this.looseTo] = [found, arrived];
    paced();
    return { over, firm: this.text(this.paragraph), loose: this.text(found), upto: arrived, ms: now - start, frames: arrived - begin };
  }
}
