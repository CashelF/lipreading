// The live page's eyes, in their own worker: they find the face in each picture the page sends and cut the mouth
// out of it as the model's frame (mouth.js). On the page's own thread this work held the camera back: a phone
// handled 9 to 14 pictures a second where the model needs 25. In a video they also know the face a person picked
// from the others, and find it again after a cut or an absence (person.js).
importScripts('mouth.js', 'loader.js', 'person.js');

let base = null, folder = null;  // The page's folder, and the one in it with MediaPipe's files and the runtime's.
let mouth = null, finder = null, print = null;
let since = 0;      // Pictures since the last fix.
let offered = null; // Video: the picture last looked at for faces to pick from, and those faces.
let person = null;  // Video: the person picked. None for a camera, which is read whichever face it shows.
let line = Promise.resolve();  // One message at a time: a picture's answer may wait for the recognition model.

async function open({ base: site, size }) {
  [base, folder] = [site, new URL('ort/', site).href];
  const face = await faceLandmarker(folder);
  mouth = new Mouth(face.tracker, size);
  postMessage({ ready: face.delegate });
}

// One picture of the camera or the video, filling `slots` places of the model's 25 frames a second. A fix on every
// third picture is enough, a head moves slowly; when pictures are `waiting` behind this one the fix waits too, but
// not beyond the twelfth. Answers with the model's frame, or none while no face is found or the person is away;
// a frame that is not `sure` may be of someone else's mouth.
async function see({ picture, id, slots, time, waiting }) {
  const answer = { id, slots, time, frame: null, found: null, box: null, fixMs: null, cutMs: 0, sure: true, fresh: false, away: false };
  if (person) {
    await person.see(picture, waiting, answer);
  } else {
    let start = performance.now();
    if (!mouth.placed || since >= 12 || (since >= 3 && waiting <= 2)) {
      answer.found = mouth.fix(picture, picture.width, picture.height, start);
      answer.fixMs = performance.now() - start;
      answer.box = mouth.box;
      since = 0;
    }
    since += 1;
    start = performance.now();
    if (mouth.placed) answer.frame = mouth.cut(picture);
    answer.cutMs = performance.now() - start;
  }
  answer.missed = mouth.missed;
  picture.close();
  postMessage(answer, answer.frame ? [answer.frame.buffer] : []);
}

// Every face in one picture, for a person to pick from. The picture is kept until the next one, for the print of
// the face picked. A video's first look also loads what tells faces apart.
async function look(picture) {
  if (!finder) finder = (await faceLandmarker(folder, { runningMode: 'IMAGE', numFaces: 4 })).tracker;
  if (!print) print = await recognizer(base);
  if (offered) offered.picture.close();
  offered = { picture, faces: facesIn(finder, picture) };
  postMessage({ faces: offered.faces.map((face) => ({ box: face.box, middle: face.middle })) });
}

// Whose mouth from now on: face number `face` of the picture last looked at, which a person picked, or with no
// point whichever face the camera shows.
async function follow({ follow: point, chosen, width, face }) {
  mouth.follow(point, chosen, width);
  since = 0;
  person = chosen ? new Person(mouth, finder, print, await print(offered.picture, offered.faces[face])) : null;
}

onmessage = ({ data }) => {
  line = line.then(() => (data.base ? open(data) : data.look ? look(data.look) : data.picture ? see(data) : follow(data)))
    .catch((error) => postMessage({ failed: String(error && error.message ? error.message : error).slice(0, 300) }));
};
