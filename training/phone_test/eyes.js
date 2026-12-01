// The live page's eyes, in their own worker: they find the face in each picture the page sends and cut the mouth
// out of it as the model's frame (mouth.js). On the page's own thread this work held the camera back: a phone
// handled 9 to 14 pictures a second where the model needs 25.
importScripts('mouth.js');

let base = null, mouth = null, finder = null;
let since = 0;  // Pictures since the last fix.

async function open({ folder, size }) {
  base = folder;
  const face = await faceLandmarker(base);
  mouth = new Mouth(face.tracker, size);
  postMessage({ ready: face.delegate });
}

// One picture of the camera or the video, filling `slots` places of the model's 25 frames a second. A fix on every
// third picture is enough, a head moves slowly; when pictures are `waiting` behind this one the fix waits too, but
// not beyond the twelfth. Answers with the model's frame, or none while no face has been found.
function see({ picture, id, slots, waiting }) {
  const answer = { id, slots, frame: null, found: null, box: null, fixMs: null };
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
  answer.missed = mouth.missed;
  picture.close();
  postMessage(answer, answer.frame ? [answer.frame.buffer] : []);
}

// Every face in one picture, for a person to pick from.
async function look(picture) {
  if (!finder) finder = (await faceLandmarker(base, { runningMode: 'IMAGE', numFaces: 4 })).tracker;
  postMessage({ faces: facesIn(finder, picture).map((face) => ({ box: face.box, middle: face.middle })) });
  picture.close();
}

onmessage = ({ data }) => {
  const failed = (error) => postMessage({ failed: String(error && error.message ? error.message : error).slice(0, 300) });
  try {
    if (data.folder) open(data).catch(failed);
    else if (data.look) look(data.look).catch(failed);
    else if (data.picture) see(data);
    else {
      // Whose mouth from now on: the face a person picked, or with no point whichever face the camera shows.
      mouth.follow(data.follow, data.chosen, data.width);
      since = 0;
    }
  } catch (error) {
    failed(error);
  }
};
