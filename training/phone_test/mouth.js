// Finds the mouth in a camera picture and cuts it out as the model was trained to see it, as the app's
// backend/preprocessing.py does: turn and scale the face so five steady points (eye corners, under the nose) sit
// where they do on an average face 256 pixels wide, take the 88x88 grey square around the mouth, shrink it to the
// model's frame size and normalize it. The app finds its points with FAN; a page has MediaPipe's face landmarks,
// which are numbered differently.

// MediaPipe's face landmarks, on this page's thread, on the GPU where the browser allows it. `base` is the folder
// with MediaPipe's files (docs/TRAINING.md).
async function faceLandmarker(base) {
  const vision = await import(`${base}vision_bundle.mjs`);
  const files = await vision.FilesetResolver.forVisionTasks(base.slice(0, -1));
  const make = (delegate) => vision.FaceLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: `${base}face_landmarker.task`, delegate }, runningMode: 'VIDEO', numFaces: 1 });
  try { return { tracker: await make('GPU'), delegate: 'GPU' }; } catch (error) { return { tracker: await make('CPU'), delegate: 'CPU' }; }
}

// [MediaPipe landmark, its place on the average face]: under the nose, then the eye corners from the picture's left.
const STEADY = [[2, 128.87, 137.303], [33, 92.522, 94.369], [133, 112.772, 94.944], [362, 145.525, 94.535], [263, 166.677, 93.566]];
// The lips' outline, outer then inner: the twenty points whose middle the app takes as the mouth's.
const LIPS = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 78, 81, 13, 311, 308, 402, 14, 178];
const MEAN = 0.421, STD = 0.165, CUT = 88;

// The turn, scale and shift that best carry `from` onto `to` (least squares, no mirroring): [a, b, x, y] with
// (u, v) -> (a u - b v + x, b u + a v + y).
function similarity(from, to) {
  const middle = (points) => points.reduce(([x, y], [u, v]) => [x + u / points.length, y + v / points.length], [0, 0]);
  const [fx, fy] = middle(from), [tx, ty] = middle(to);
  let a = 0, b = 0, spread = 0;
  from.forEach(([u, v], i) => {
    const [p, q, r, s] = [u - fx, v - fy, to[i][0] - tx, to[i][1] - ty];
    a += p * r + q * s;
    b += p * s - q * r;
    spread += p * p + q * q;
  });
  [a, b] = [a / spread, b / spread];
  return [a, b, tx - (a * fx - b * fy), ty - (b * fx + a * fy)];
}

// For each of `to` output pixels along one side: where its input pixels start and their weights. The averaging
// PyTorch's antialiased bilinear resize does, which the model's frames were shrunk with in training.
function shrinkWeights(from, to) {
  const scale = from / to, support = Math.max(scale, 1);
  return Array.from({ length: to }, (_, i) => {
    const centre = scale * (i + 0.5);
    const first = Math.max(0, Math.floor(centre - support + 0.5)), last = Math.min(from, Math.floor(centre + support + 0.5));
    const weights = Array.from({ length: last - first }, (_, j) => Math.max(0, 1 - Math.abs((j + first - centre + 0.5) / support)));
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    return { first, weights: weights.map((weight) => weight / total) };
  });
}

// A square grey picture (`from` pixels a side, in a Float32Array) shrunk to `weights.length` a side.
function shrink(picture, from, weights) {
  const to = weights.length, rows = new Float32Array(to * from), small = new Float32Array(to * to);
  for (let y = 0; y < to; y += 1) {
    const { first, weights: w } = weights[y];
    for (let j = 0; j < w.length; j += 1) for (let x = 0; x < from; x += 1) rows[y * from + x] += w[j] * picture[(first + j) * from + x];
  }
  for (let x = 0; x < to; x += 1) {
    const { first, weights: w } = weights[x];
    for (let j = 0; j < w.length; j += 1) for (let y = 0; y < to; y += 1) small[y * to + x] += w[j] * rows[y * from + first + j];
  }
  return small;
}

class Mouth {
  // tracker: MediaPipe's. size: the model's frame size. canvas: an 88x88 canvas the cut is drawn on, which a page may show.
  constructor(tracker, size, canvas) {
    Object.assign(this, { tracker, size, canvas, weights: shrinkWeights(CUT, size) });
    [canvas.width, canvas.height] = [CUT, CUT];
    this.context = canvas.getContext('2d', { willReadFrequently: true });
    this.forget();
  }

  forget() {
    this.fixes = [];    // The steady points of the last four fixes: 12 frames, the span the app smooths over.
    this.placed = null; // How the latest fix lays the picture onto the 88x88 cut.
  }

  // Looks for the face in `source` (a video or picture, width x height) at `time` in ms, which must keep rising.
  // Whether it found one; when not, the cut stays where the last fix put it.
  fix(source, width, height, time) {
    const found = this.tracker.detectForVideo(source, time).faceLandmarks[0];
    if (!found) return false;
    const at = (index) => [found[index].x * width, found[index].y * height];
    this.fixes.push(STEADY.map(([index]) => at(index)));
    if (this.fixes.length > 4) this.fixes.shift();
    const smoothed = STEADY.map((_, point) => this.fixes.reduce(([x, y], fix) => [x + fix[point][0] / this.fixes.length, y + fix[point][1] / this.fixes.length], [0, 0]));
    // The average face counts a pixel's middle as its number; a canvas counts its corner, half a pixel less.
    const [a, b, x, y] = similarity(smoothed, STEADY.map(([, u, v]) => [u + 0.5, v + 0.5]));
    // The mouth's middle is this frame's own, on whole pixels and kept inside the average face, as the app has it.
    let [mx, my] = [0, 0];
    for (const index of LIPS) {
      const [u, v] = at(index);
      mx += (a * u - b * v + x - 0.5) / LIPS.length;
      my += (b * u + a * v + y - 0.5) / LIPS.length;
    }
    const inside = (value) => Math.min(208, Math.max(48, Math.round(value)));
    this.placed = [a, b, x - (inside(mx) - CUT / 2), y - (inside(my) - CUT / 2)];
    return true;
  }

  // The mouth of `source` as the model's frame: size x size, normalized. Needs a fix first.
  cut(source) {
    const [a, b, x, y] = this.placed;
    this.context.setTransform(a, b, -b, a, x, y);
    this.context.drawImage(source, 0, 0);
    const pixels = this.context.getImageData(0, 0, CUT, CUT).data, grey = new Float32Array(CUT * CUT);
    for (let i = 0; i < grey.length; i += 1) {
      // OpenCV's grey, rounded to a whole level as the app's 8-bit crops are.
      grey[i] = (Math.round(0.299 * pixels[4 * i] + 0.587 * pixels[4 * i + 1] + 0.114 * pixels[4 * i + 2]) / 255 - MEAN) / STD;
    }
    return shrink(grey, CUT, this.weights);
  }
}
