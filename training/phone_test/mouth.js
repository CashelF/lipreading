// Finds the mouth in a camera picture and cuts it out as the model was trained to see it, as the app's
// backend/preprocessing.py does: turn and scale the face so five steady points (eye corners, under the nose) sit
// where they do on an average face 256 pixels wide, take the 88x88 grey square around the mouth, shrink it to the
// model's frame size and normalize it. The app finds its points with FAN; a page has MediaPipe's face landmarks,
// which are numbered differently.

// MediaPipe's face landmarks, on the GPU where the browser allows it. `base` is the folder with MediaPipe's files
// (docs/TRAINING.md). `options`: for a video's frames one after another, or for single pictures and several faces.
// Works on a page and in a worker.
async function faceLandmarker(base, options = { runningMode: 'VIDEO', numFaces: 1 }) {
  const vision = await import(`${base}vision_bundle.mjs`);
  const files = await vision.FilesetResolver.forVisionTasks(base.slice(0, -1));
  const make = (delegate) => vision.FaceLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: `${base}face_landmarker.task`, delegate }, ...options });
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

// One face as MediaPipe gives it for the part of a picture at (left, top), `size` pixels wide and high: a function
// from a landmark's number to its place in the picture, the box around the face, its steady points and their middle.
function faceIn(found, left, top, size) {
  const at = (index) => [left + found[index].x * size[0], top + found[index].y * size[1]];
  const box = [Infinity, Infinity, 0, 0];
  for (let index = 0; index < found.length; index += 1) {
    const [x, y] = at(index);
    [box[0], box[1], box[2], box[3]] = [Math.min(box[0], x), Math.min(box[1], y), Math.max(box[2], x), Math.max(box[3], y)];
  }
  const steady = STEADY.map(([index]) => at(index));
  return { at, box, steady, middle: steady.reduce(([x, y], [u, v]) => [x + u / steady.length, y + v / steady.length], [0, 0]) };
}

// Every face in a picture, small ones too: MediaPipe finds faces that fill a fair part of what it is shown, so it
// is shown the whole picture and then squares of it, as tall as the picture is and half a square apart.
// finder: MediaPipe's landmarks for single pictures.
function facesIn(finder, picture) {
  const [width, height] = [picture.width, picture.height], side = Math.min(width, height), found = [];
  const add = (faces) => {
    for (const face of faces) {
      // The same face again when its middle lies in a box already found.
      if (!found.some(({ box }) => face.middle[0] >= box[0] && face.middle[0] <= box[2] && face.middle[1] >= box[1] && face.middle[1] <= box[3])) found.push(face);
    }
  };
  add(finder.detect(picture).faceLandmarks.map((one) => faceIn(one, 0, 0, [width, height])));
  // One canvas for every square of every picture: a video's faces are looked for several times a second, which
  // with a canvas for each look would be thousands of them in a few minutes.
  if (!facesIn.square) facesIn.square = new OffscreenCanvas(side, side);
  const square = facesIn.square, long = Math.max(width, height);
  if (square.width !== side) [square.width, square.height] = [side, side];
  for (let along = 0; long > side && along < long - side / 2; along += side / 2) {
    const start = Math.round(Math.min(along, long - side)), [left, top] = width > height ? [start, 0] : [0, start];
    square.getContext('2d').drawImage(picture, left, top, side, side, 0, 0, side, side);
    add(finder.detect(square).faceLandmarks.map((one) => faceIn(one, left, top, [side, side])));
  }
  return found;
}

class Mouth {
  // tracker: MediaPipe's landmarks for a video's frames, one face. size: the model's frame size.
  constructor(tracker, size) {
    Object.assign(this, { tracker, size, weights: shrinkWeights(CUT, size) });
    this.context = new OffscreenCanvas(CUT, CUT).getContext('2d', { willReadFrequently: true });
    this.zoomed = new OffscreenCanvas(256, 256);
    this.follow(null, false);
  }

  // Whose mouth: the face at `point` (in the picture's pixels) from now on, or with no point the first face found.
  // `chosen`: a person picked that face, so no other face may stand in for it when it is not found.
  follow(point, chosen, width = 0) {
    Object.assign(this, { target: point, chosen });
    this.zoom = point && width ? this.around(point, width) : null;  // The square of the picture MediaPipe is shown.
    this.fixes = [];    // The steady points of the last four fixes: 12 frames, the span the app smooths over.
    this.placed = null; // How the latest fix lays the picture onto the 88x88 cut.
    this.box = null;    // Where the latest fix found the face: [left, top, right, bottom] in the picture's pixels.
    this.missed = 0;    // Fixes in a row that did not find the face.
  }

  // The square around a face `width` pixels wide at `middle`: three faces wide, so the face fills what MediaPipe sees.
  around(middle, width) {
    return { left: Math.round(middle[0] - 1.5 * width), top: Math.round(middle[1] - 1.5 * width), side: Math.round(3 * width) };
  }

  // Looks for the followed face in `source` (width x height) at `time` in ms, which must keep rising, and lays the
  // cut on it. Whether it found it; when not, the cut stays where the last fix put it.
  fix(source, width, height, time) {
    const face = this.find(source, width, height, time);
    return face ? this.place(face) : this.miss();
  }

  // The followed face in `source` as MediaPipe's tracking finds it (faceIn), or none.
  find(source, width, height, time) {
    // A camera's face that fills most of the picture is looked for in all of it; a smaller one in the square around
    // it. A face a person picked is always looked for in its square: of the whole picture MediaPipe gives one face,
    // and beside another large face that may be the other one.
    const zoom = this.zoom && (this.chosen || this.zoom.side < 0.8 * Math.min(width, height)) ? this.zoom : null;
    let found;
    if (zoom) {
      // The square at the picture's own scale, so the face's points come out as exact as from the whole picture:
      // enlarged to 256 pixels when smaller, and shrunk to 768 when larger, which still shows MediaPipe a face
      // larger than it works on.
      const side = Math.min(768, Math.max(256, zoom.side));
      if (this.zoomed.width !== side) [this.zoomed.width, this.zoomed.height] = [side, side];
      const context = this.zoomed.getContext('2d');
      context.fillRect(0, 0, side, side);
      context.drawImage(source, zoom.left, zoom.top, zoom.side, zoom.side, 0, 0, side, side);
      found = this.tracker.detectForVideo(this.zoomed, time).faceLandmarks.map((one) => faceIn(one, zoom.left, zoom.top, [zoom.side, zoom.side]));
    } else {
      found = this.tracker.detectForVideo(source, time).faceLandmarks.map((one) => faceIn(one, 0, 0, [width, height]));
    }
    const face = found[0];
    return face && !this.far(face) ? face : null;
  }

  // A face that is further from the last fix than it is wide is someone else.
  far(face) {
    return Boolean(this.target) && Math.hypot(face.middle[0] - this.target[0], face.middle[1] - this.target[1]) > face.box[2] - face.box[0];
  }

  // A picture in which the followed face was not found.
  miss() {
    this.missed += 1;
    // A camera's face that went missing may be anywhere when it is back; a chosen face must come back where it was.
    if (!this.chosen && this.missed >= 2) [this.target, this.zoom] = [null, null];
    return false;
  }

  // Lays the cut on `face` (faceIn), the followed face as found in the latest picture.
  place(face) {
    const wide = face.box[2] - face.box[0];
    Object.assign(this, { target: face.middle, box: face.box, missed: 0 });
    // The square moves only when the face has left its middle or changed size, so MediaPipe keeps its own track.
    if (!this.zoom || Math.hypot(face.middle[0] - this.zoom.left - this.zoom.side / 2, face.middle[1] - this.zoom.top - this.zoom.side / 2) > wide / 2 || Math.abs(this.zoom.side / (3 * wide) - 1) > 0.3) {
      this.zoom = this.around(face.middle, wide);
    }
    this.fixes.push(face.steady);
    if (this.fixes.length > 4) this.fixes.shift();
    const smoothed = STEADY.map((_, point) => this.fixes.reduce(([x, y], fix) => [x + fix[point][0] / this.fixes.length, y + fix[point][1] / this.fixes.length], [0, 0]));
    // The average face counts a pixel's middle as its number; a canvas counts its corner, half a pixel less.
    const [a, b, x, y] = similarity(smoothed, STEADY.map(([, u, v]) => [u + 0.5, v + 0.5]));
    // The mouth's middle is this frame's own, on whole pixels and kept inside the average face, as the app has it.
    let [mx, my] = [0, 0];
    for (const index of LIPS) {
      const [u, v] = face.at(index);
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
