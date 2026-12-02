// The live page's converter, in its own worker: makes a video file this browser cannot play into one it can, on
// this device, with ffmpeg built for the browser (docs/TRAINING.md). Nothing of the file leaves the device.
//
// Two ways, asked for one after the other by the page, which alone can tell whether the result plays:
//   'repackaged'  the pictures as they are, in a kind of file the browser reads. Takes a moment. Only for
//                 pictures a browser may be able to decode, which are whole frames.
//   'converted'   the pictures decoded and encoded again as H.264 in MP4, as wide players show them: whole frames
//                 (a camcorder's half-frames joined), 25 a second, square pixels, video's usual range of grey, at
//                 most 1280 on the longer side (the size the page hands its face tracking), and a phone's
//                 high-dynamic-range video brought to ordinary brightness. On one thread: the build that uses
//                 several stops dead at the first frame.
importScripts('loader.js');  // download(): large files are kept in the browser's cache storage.

// The pictures browsers decode, and the kind of file a browser reads each from.
const BOXES = { h264: 'mp4', hevc: 'mp4', vp8: 'webm', vp9: 'webm', av1: 'webm' };
const PICTURE = "bwdif=mode=send_frame:deint=interlaced,fps=25,scale='2*trunc(iw*sar*min(1,1280/max(iw*sar,ih))/2)':'2*trunc(ih*min(1,1280/max(iw*sar,ih))/2)':out_range=limited,setsar=1";
// This way gives back the greys of an ordinary video that was made high-range (docs/TRAINING.md).
const HDR = 'zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=mobius:desat=0,zscale=t=bt709:m=bt709:r=tv,';

// ffmpeg's arguments for one of the two ways, and the kind of file they write. `about`: what ffprobe says of the
// file's first video stream. Null when the pictures cannot be repackaged as they are.
function recipe(about, how, source) {
  const from = ['-nostdin', '-i', source, '-map', '0:V:0', '-an', '-sn', '-dn'];
  if (how === 'repackaged') {
    const kind = BOXES[about.codec_name];
    if (!kind || !['progressive', 'unknown', undefined].includes(about.field_order)) return null;
    // Apple's browsers read H.265 only under this name.
    return { kind, args: [...from, '-c', 'copy', ...(about.codec_name === 'hevc' ? ['-tag:v', 'hvc1'] : []), ...(kind === 'mp4' ? ['-movflags', '+faststart'] : []), '-f', kind, '-y', `out.${kind}`] };
  }
  const pictures = (['smpte2084', 'arib-std-b67'].includes(about.color_transfer) ? HDR : '') + PICTURE;
  // The fastest setting: without the processor's own instructions the encoder is slow, and this one keeps the
  // pictures as close to the original as the slower ones do, in a larger file.
  return { kind: 'mp4', args: [...from, '-vf', pictures, '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-f', 'mp4', '-y', 'out.mp4'] };
}

// No copy can be made. `reason` is one of a few fixed phrases; `detail` is ffmpeg's own complaint.
class Refused extends Error {
  constructor(reason, detail = '') {
    super(reason);
    this.detail = detail;
  }
}

let core = null, about = null, seconds = 0;
let written = [], complaint = '';  // What ffprobe wrote; ffmpeg's last complaint.

async function open(base, file) {
  const { bytes } = await download(base, 'ort/ffmpeg-core.wasm', teller('Downloading the converter', (await sizes(base))['ort/ffmpeg-core.wasm'].bytes));
  importScripts(new URL('ort/ffmpeg-core.js', base).href);  // Defines createFFmpegCore.
  core = await createFFmpegCore({ wasmBinary: bytes.buffer });
  core.setLogger(({ type, message }) => {
    if (type === 'stdout') written.push(message);
    // 'Aborted()' ends every run of this build, and the file goes by a name of the converter's own.
    else if (message !== 'Aborted()') complaint = message.replace('/in/source: ', '').slice(0, 300);
  });
  // The file is read where it is, not copied into the converter's memory.
  core.FS.mkdir('/in');
  core.FS.mount(core.FS.filesystems.WORKERFS, { blobs: [{ name: 'source', data: file }] }, '/in');
  core.ffprobe('-v', 'error', '-select_streams', 'V:0', '-show_entries', 'stream=codec_name,field_order,color_transfer:format=duration', '-of', 'json', '/in/source');
  core.reset();
  let said = {};
  try { said = JSON.parse(written.join('')); } catch (error) { /* Nothing it could read. */ }
  if (!said.streams || !said.streams.length) throw new Refused('no video could be read from it', complaint);
  about = said.streams[0];
  seconds = Number(said.format && said.format.duration) || 0;  // Some kinds of file do not say how long they are.
}

function make(how) {
  const made = recipe(about, how, '/in/source');
  if (!made) return null;
  const doing = how === 'repackaged' ? 'Repackaging the video on this device' : 'Converting the video on this device';
  postMessage({ doing });
  let shown = -1;
  core.setProgress(({ time }) => {
    const percent = seconds ? Math.min(99, Math.floor(time / 1e6 / seconds * 100)) : -1;
    if (percent > shown) postMessage({ doing, share: (shown = percent) / 100 });
  });
  complaint = '';
  let code = -1;
  try {
    core.exec(...made.args);
    code = core.ret;
  } catch (error) {
    complaint = complaint || 'this browser ran out of memory for it';
  }
  core.reset();
  const name = `out.${made.kind}`;
  let node = null;
  try { node = core.FS.lookupPath(name).node; } catch (error) { /* Nothing was written. */ }
  // One copy of the result, straight from the converter's file, which is then let go of.
  const video = code === 0 && node && node.usedBytes ? new Blob([node.contents.subarray(0, node.usedBytes)], { type: `video/${made.kind}` }) : null;
  if (node) core.FS.unlink(name);
  if (!video && how === 'converted') throw new Refused('the video could not be converted', complaint);
  return video;  // Null for pictures that would not go into the other kind of file: the page asks for the other way.
}

// From the page: { base, file, how }, the same file each time. Answers { video } (a Blob, or null when that way
// does not apply) or { failed, detail }, and on the way { doing, share } for the person: what it is at and how far.
onmessage = async ({ data }) => {
  try {
    if (!core) await open(data.base, data.file);
    postMessage({ video: make(data.how) });
  } catch (error) {
    postMessage(error instanceof Refused ? { failed: error.message, detail: error.detail } : { failed: 'the converter stopped', detail: String(error && error.message ? error.message : error).slice(0, 300) });
  }
};
