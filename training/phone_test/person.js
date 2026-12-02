// Knows the face a person picked in a video from the other faces in it, so the reading stays with that person
// through cuts and absences (eyes.js). A recognition model (SFace, from OpenCV's model zoo) turns a face into 128
// numbers, the face's print: the prints of two pictures of one person point much the same way, those of two people
// do not. The face is first turned and scaled so that its eyes, nose and mouth sit where the model expects them.
// Needs mouth.js, and for the model loader.js.

// [where on the model's 112x112 picture, the MediaPipe landmarks whose middle belongs there]: the eyes from the
// picture's left (the middle of each eye's two corners), the tip of the nose, the corners of the mouth.
const FEATURES = [[38.2946, 51.6963, [33, 133]], [73.5318, 51.5014, [362, 263]], [56.0252, 71.7366, [1]], [41.5493, 92.3655, [61]], [70.7299, 92.2041, [291]]];
const FACE = 112;

// The face `face` (mouth.js's faceIn) of `source` as the recognition model takes it: 112x112, red then green then
// blue, each from 0 to 255. context: of a canvas that size, read from often.
function portrait(source, face, context) {
  const from = FEATURES.map(([, , marks]) => marks.reduce(([x, y], mark) => [x + face.at(mark)[0] / marks.length, y + face.at(mark)[1] / marks.length], [0, 0]));
  // The model counts a pixel's middle as its number; a canvas counts its corner, half a pixel less.
  const [a, b, x, y] = similarity(from, FEATURES.map(([u, v]) => [u + 0.5, v + 0.5]));
  context.setTransform(a, b, -b, a, x, y);
  context.imageSmoothingQuality = 'high';  // A large face is shrunk several times over.
  context.drawImage(source, 0, 0);
  const pixels = context.getImageData(0, 0, FACE, FACE).data, planes = new Float32Array(3 * FACE * FACE);
  for (let i = 0; i < FACE * FACE; i += 1) for (let colour = 0; colour < 3; colour += 1) planes[colour * FACE * FACE + i] = pixels[4 * i + colour];
  return planes;
}

// The recognition model in this worker, on one thread: it is asked a few times a second at most. `base` is the
// page's folder. Gives a function from a picture and a face in it to the face's print, as long as 1.
async function recognizer(base) {
  const folder = new URL('ort/', base).href, file = 'ort/face_recognition_sface_2021dec.onnx';
  importScripts(`${folder}ort.wasm.min.js`);  // Defines the global ort.
  ort.env.wasm.wasmPaths = folder;
  ort.env.wasm.numThreads = 1;
  const { bytes } = await download(base, file, teller('Downloading what tells faces apart', (await sizes(base))[file].bytes));
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  const context = new OffscreenCanvas(FACE, FACE).getContext('2d', { willReadFrequently: true });
  return async (source, face) => {
    const print = await (await session.run({ data: new ort.Tensor('float32', portrait(source, face, context), [1, 3, FACE, FACE]) })).fc1.getData();
    const length = Math.hypot(...print);
    return print.map((value) => value / length);
  };
}

// How alike a face must be to everything known of the person: the cosine between prints, 1 for the same print and
// about 0 for two people. One look is not enough to tell some people apart, so the face is theirs when the prints
// of three looks, added up, are at least SAME like theirs; it gets those three looks when the first is at least
// MAYBE like them; and its prints are added to what is known of them only when they are at least SURE like it, so
// that a face let through by a hair does not change whom the page is looking for. docs/TRAINING.md has what these
// give on photographs and in videos.
const SAME = 0.45, MAYBE = 0.3, SURE = 0.55, LOOKS = 3;
// Two frames in a row, cut the same way, that differ by more than this on average, in the model's units, show
// another scene: the video was cut. A face that moved further between two fixes than this share of its width, or
// changed size by more than a third, was cut to as well.
const SUDDEN = 0.65, JUMP = 0.5;
// Fixes between two rounds of looks at a face that is followed without anything sudden: about two seconds.
const EVERY = 16;
// Prints kept of the other people in the video. A face beside theirs that is this much like them is not kept: it
// may be their own, in a mirror or on a screen.
const OTHERS = 40, OWN = 0.6;

// How alike two prints, or sums of prints, are: the cosine between them.
function alike(one, other) {
  let [both, mine, theirs] = [0, 0, 0];
  for (let i = 0; i < one.length; i += 1) [both, mine, theirs] = [both + one[i] * other[i], mine + one[i] ** 2, theirs + other[i] ** 2];
  return both / Math.sqrt(mine * theirs);
}

// The mean difference between two of the model's frames.
function difference(frame, before) {
  let sum = 0;
  for (let i = 0; i < frame.length; i += 1) sum += Math.abs(frame[i] - before[i]);
  return sum / frame.length;
}

// The person picked in a video, and where the reading of them stands. Their face is followed as a camera's is
// (mouth.js), and it must be theirs: a round of three looks decides that when the following starts, every two
// seconds after, and at once when the video seems to have been cut. Until a round has decided, the face's frames
// are not `sure`, and the page holds them back. When no face that may be theirs is where the face was, the person
// is `away`: that place and every face in the picture are looked at five times a second until one may be theirs.
// A face seen in one picture with theirs is someone else for certain. Its print is kept, and no face that is more
// like one of those than like the person is taken for theirs: people the model finds alike are told apart that way.
class Person {
  // mouth: follows a face and cuts its mouth out (mouth.js). finder: MediaPipe's landmarks for single pictures.
  // print: from a picture and a face in it (faceIn) to the face's print. first: the print of the face picked.
  constructor(mouth, finder, print, first) {
    Object.assign(this, { mouth, finder, print });
    this.known = Float32Array.from(first);  // Every print taken for theirs, added up: it points where they do on average.
    this.others = [];    // Prints of other people's faces: those seen in one picture with theirs.
    this.away = false;   // Not in the picture, as far as its faces tell.
    this.sure = false;   // The face followed is theirs: the last round of looks said so.
    this.looks = [];     // The prints of the round of looks under way; none between two rounds.
    this.fresh = false;  // The following started over on this picture, so frames held from before it are not theirs.
    this.since = 0;      // Pictures since the last fix.
    this.unchecked = 0;  // Fixes since the last round of looks.
    this.before = null;  // The frame of the picture before this one.
  }

  // Whether a print, or prints added up, may be this person's: at least `level` like what is known of them, and
  // more like that than like anyone seen beside them.
  is(print, level) {
    const theirs = alike(print, this.known);
    return theirs >= level && this.others.every((other) => alike(print, other) < theirs);
  }

  // Keeps the print of someone else's face, unless a print much like it is kept already.
  not(print) {
    if (this.others.some((other) => alike(print, other) > 0.8)) return;
    if (this.others.length >= OTHERS) this.others.shift();
    this.others.push(print);
  }

  // The followed face is theirs, so every other face in the picture is someone else's, unless it is so like them
  // that it may be their own, in a mirror or on a screen.
  async meet(picture) {
    for (const face of facesIn(this.finder, picture)) {
      if (!this.mouth.far(face)) continue;
      const print = await this.print(picture, face);
      if (alike(print, this.known) < OWN) this.not(print);
    }
  }

  // The following starts over at `face`, with a round of looks at whose it is.
  restart(face) {
    this.mouth.follow(face.middle, true, face.box[2] - face.box[0]);
    [this.sure, this.looks, this.fresh] = [false, [], true];
  }

  // Whether `face`, found where the followed face was, lies or measures too differently from the last fix to be
  // that face a moment later.
  jumped(face) {
    const { box, target } = this.mouth;
    if (!box) return false;
    const [was, wide] = [box[2] - box[0], face.box[2] - face.box[0]];
    return Math.hypot(face.middle[0] - target[0], face.middle[1] - target[1]) > JUMP * was || wide > 1.33 * was || was > 1.33 * wide;
  }

  // A round of looks is in. A face that is surely theirs adds its prints to what is known of them. One that is not, after
  // it was theirs and nothing sudden happened, gets a second round, its frames held back; else the person is away.
  // Whether the face is theirs.
  judge() {
    const sum = new Float32Array(this.known.length);
    for (const print of this.looks) for (let i = 0; i < sum.length; i += 1) sum[i] += print[i];
    if (this.is(sum, SAME)) {
      if (alike(sum, this.known) >= SURE) for (let i = 0; i < sum.length; i += 1) this.known[i] += sum[i];
      [this.sure, this.looks, this.unchecked] = [true, null, 0];
      return true;
    }
    if (this.sure) {
      [this.sure, this.looks] = [false, []];
    } else {
      [this.away, this.looks] = [true, null];
    }
    return false;
  }

  // The face in the picture most like this person, if one look says it may be theirs: { face, print }, or none.
  async among(picture) {
    let best = null, most = 0;
    for (const face of facesIn(this.finder, picture)) {
      const print = await this.print(picture, face), theirs = alike(print, this.known);
      if (this.is(print, MAYBE) && theirs > most) [best, most] = [{ face, print }, theirs];
    }
    return best;
  }

  // Finds this person's face in the picture and lays the cut on it: where the face was, and when no face that may
  // be theirs is there, wherever in the picture one is. Whether it found one; when not, they are away.
  // sudden: the video seems to have been cut, so whose face this is must show again.
  async fix(picture, sudden = false) {
    const { mouth } = this;
    this.since = 0;
    let face = mouth.find(picture, picture.width, picture.height, performance.now());
    if (face) {
      if (this.away || this.jumped(face)) this.restart(face);
      else if (sudden) [this.sure, this.looks] = [false, []];
      this.unchecked += 1;
      if (!this.looks && this.unchecked >= EVERY) this.looks = [];
      if (this.looks) {
        const print = await this.print(picture, face);
        // A face that may be someone else's and at first look is nothing like them is not theirs.
        if (!this.sure && !this.looks.length && !this.is(print, MAYBE)) face = null;
        else this.looks.push(print);
      }
    }
    if (!face) {
      const found = await this.among(picture);
      if (found) {
        if (this.away || mouth.far(found.face)) this.restart(found.face);
        [face, this.looks] = [found.face, [found.print]];
      }
    }
    // A face that is not found has no frames: turned away or covered, its mouth could not be read anyway, and
    // what else is where it was must not be.
    this.away = !face;
    if (face && this.looks && this.looks.length >= LOOKS && this.judge()) await this.meet(picture);
    if (this.away) [this.sure, this.looks] = [false, null];
    return !this.away && mouth.place(face);
  }

  // One picture of the video, with `waiting` pictures behind it. Fills in `answer`: the model's frame of the mouth
  // followed, or none while the person is away, whether it is theirs for sure, and what a fix found if one was made.
  async see(picture, waiting, answer) {
    const { mouth } = this;
    const cut = () => {
      if (this.away || !mouth.placed) return null;
      const start = performance.now(), frame = mouth.cut(picture);
      answer.cutMs += performance.now() - start;
      return frame;
    };
    this.fresh = false;
    const due = this.away ? this.since >= 12 || (this.since >= 5 && waiting <= 2) : !mouth.placed || this.since >= 12 || (this.since >= 3 && waiting <= 2);
    // Cut as the picture before was, the frame tells whether the scene is still the same; a fix then moves the cut.
    let frame = cut();
    const sudden = Boolean(frame && this.before && difference(frame, this.before) > SUDDEN);
    if (due || sudden) {
      const start = performance.now();
      answer.found = await this.fix(picture, sudden);
      answer.fixMs = performance.now() - start;
      frame = cut();
    }
    this.since += 1;
    this.before = frame && frame.slice();  // A copy: the frame itself goes to the page.
    Object.assign(answer, { frame, box: answer.found ? mouth.box : null, sure: this.sure, fresh: this.fresh, away: this.away });
  }
}
