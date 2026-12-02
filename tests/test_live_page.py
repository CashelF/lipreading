"""The live page's JavaScript: its frame shrinking and face alignment against the Python they copy, and its
reader's rules on a made-up model.

Runs in the model environment (.venv-model) where Node is installed; skipped elsewhere.
"""
import json
import math
from pathlib import Path
import shutil
import subprocess

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('torchaudio')

from training.model import shrink

NODE = shutil.which('node')
pytestmark = pytest.mark.skipif(NODE is None, reason='needs Node')
PAGE = Path(__file__).resolve().parents[1] / 'training/phone_test'


def in_page(script: str, given: dict, tmp_path):
    """Run ``script`` in Node with the page's libraries loaded and ``given`` in scope; what it returns, as JSON."""
    (tmp_path / 'given.json').write_text(json.dumps(given))
    program = f"""
const vm = require('node:vm'), fs = require('node:fs');
for (const name of ['mouth.js', 'person.js', 'reading.js']) vm.runInThisContext(fs.readFileSync({json.dumps(str(PAGE))} + '/' + name, 'utf8'), {{ filename: name }});
const given = JSON.parse(fs.readFileSync({json.dumps(str(tmp_path / 'given.json'))}));
(async () => {{ {script} }})().then((answer) => console.log(JSON.stringify(answer)));
"""
    done = subprocess.run([NODE, '-e', program], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


@pytest.mark.parametrize('size', [48, 64])
def test_frames_shrink_as_in_training(size, tmp_path):
    picture = torch.randn(88, 88, generator=torch.Generator().manual_seed(size))
    got = in_page('return Array.from(shrink(Float32Array.from(given.picture), 88, shrinkWeights(88, given.size)));',
                  {'picture': picture.flatten().tolist(), 'size': size}, tmp_path)
    assert torch.allclose(torch.tensor(got), shrink(picture[None, None], size).flatten(), atol=1e-4)


def test_alignment_recovers_a_turn_a_scale_and_a_shift(tmp_path):
    points = torch.rand(5, 2, generator=torch.Generator().manual_seed(1)) * 300
    turn, scale, shift = 0.3, 0.6, torch.tensor([40., -25.])
    a, b = scale * math.cos(turn), scale * math.sin(turn)
    moved = points @ torch.tensor([[a, b], [-b, a]]) + shift
    got = in_page('return similarity(given.from, given.to);', {'from': points.tolist(), 'to': moved.tolist()}, tmp_path)
    assert got == pytest.approx([a, b, 40, -25], abs=1e-3)


# Following a face, with a stand-in for MediaPipe that gives one face, as the page's tracker does: of a whole
# picture the larger face, of the square it is shown the face nearest that square's middle.
FOLLOW = """
  const shown = [];  // What MediaPipe was shown at each fix: 'picture', or the square [left, top, side, pixels].
  globalThis.OffscreenCanvas = class {
    constructor(width, height) { Object.assign(this, { width, height, square: null }); }
    getContext() { const canvas = this; return { fillRect() {}, drawImage(source, left, top, side) { canvas.square = [left, top, side]; } }; }
  };
  // A face's landmarks: the corners of its box, with the eyes, nose and lips where an average face has them.
  const landmarks = ([cx, cy], wide, left, top, size) => Array.from({ length: 478 }, (_, index) => {
    const steady = STEADY.find(([number]) => number === index);
    const [u, v] = steady ? [steady[1] / 256 - 0.5, steady[2] / 256 - 0.5] : LIPS.includes(index) ? [0, 0.2] : [[-0.5, -0.5], [0.5, 0.5]][index % 2];
    return { x: (cx + u * wide - left) / size[0], y: (cy + v * wide - top) / size[1] };
  });
  const tracker = { detectForVideo(source) {
    if (source === given.picture.name) {
      shown.push('picture');
      const largest = given.faces.reduce((best, face) => (face.wide > best.wide ? face : best));
      return { faceLandmarks: [landmarks(largest.middle, largest.wide, 0, 0, [given.picture.width, given.picture.height])] };
    }
    const [left, top, side] = source.square;
    shown.push([left, top, side, source.width]);
    const inside = given.faces.filter(({ middle }) => middle[0] > left && middle[0] < left + side && middle[1] > top && middle[1] < top + side);
    const far = ({ middle }) => Math.hypot(middle[0] - left - side / 2, middle[1] - top - side / 2);
    return { faceLandmarks: inside.sort((a, b) => far(a) - far(b)).slice(0, 1).map((face) => landmarks(face.middle, face.wide, left, top, [side, side])) };
  } };
  const mouth = new Mouth(tracker, 48), picked = given.faces[given.pick];
  if (picked) mouth.follow(picked.middle, true, picked.wide);
  const found = [0, 40, 80].map((time) => mouth.fix(given.picture.name, given.picture.width, given.picture.height, time));
  return { found, box: mouth.box, shown };
"""


def test_a_picked_face_is_followed_beside_a_larger_one(tmp_path):
    # Two faces that each fill much of a 980x360 picture: the picked one is the smaller.
    faces = [{'middle': [220, 170], 'wide': 110}, {'middle': [720, 170], 'wide': 130}]
    got = in_page(FOLLOW, {'picture': {'name': 'picture', 'width': 980, 'height': 360}, 'faces': faces, 'pick': 0}, tmp_path)
    assert got['found'] == [True, True, True]
    assert got['box'] == pytest.approx([165, 115, 275, 225], abs=1)
    # Looked for in the square three faces wide around it, at the picture's own scale.
    assert got['shown'] == [[55, 5, 330, 330]] * 3


@pytest.mark.parametrize('wide, pixels', [(60, 256), (150, 450), (400, 768)])
def test_a_picked_face_is_shown_at_the_pictures_scale_within_limits(wide, pixels, tmp_path):
    got = in_page(FOLLOW, {'picture': {'name': 'picture', 'width': 1280, 'height': 720}, 'faces': [{'middle': [640, 360], 'wide': wide}], 'pick': 0}, tmp_path)
    assert got['found'] == [True, True, True]
    assert [square[2:] for square in got['shown']] == [[3 * wide, pixels]] * 3


def test_a_cameras_face_that_fills_the_picture_is_looked_for_in_all_of_it(tmp_path):
    got = in_page(FOLLOW, {'picture': {'name': 'picture', 'width': 640, 'height': 480}, 'faces': [{'middle': [320, 240], 'wide': 250}], 'pick': None}, tmp_path)
    assert got['found'] == [True, True, True]
    assert got['shown'] == ['picture'] * 3


# A picked person through a made-up video. Each picture: the faces in it, as [who, x, y], each 100 wide, and the
# `level` of grey where the followed mouth is, which jumps when the scene is cut. A face's print is its owner's:
# ann's and bob's have nothing in common; cat's is 0.4 like ann's, enough for one look to take her for ann and too
# little for three; dee's is 0.5 like ann's, enough for three. The stand-in for the mouth follows a face as mouth.js
# does, without MediaPipe.
PERSON = """
  const prints = { ann: [1, 0, 0], bob: [0, 1, 0], cat: [0.4, Math.sqrt(1 - 0.16), 0], odd: [0.2, 0, Math.sqrt(1 - 0.04)], dee: [0.5, Math.sqrt(1 - 0.25), 0] };
  const face = ([who, x, y]) => ({ who, middle: [x, y], box: [x - 50, y - 50, x + 50, y + 50] });
  globalThis.facesIn = (finder, picture) => picture.faces.map(face);
  const mouth = {
    follow(point) { Object.assign(this, { target: point, placed: null, box: null, missed: 0 }); },
    far(one) { return Math.hypot(one.middle[0] - this.target[0], one.middle[1] - this.target[1]) > 100; },
    find(picture) { return picture.faces.map(face).find((one) => !this.far(one)) || null; },
    place(one) { Object.assign(this, { target: one.middle, box: one.box, placed: true, missed: 0 }); return true; },
    miss() { this.missed += 1; return false; },
    cut(picture) { return new Float32Array(4).fill(picture.level); },
  };
  let looks = 0;
  const print = async (picture, one) => { looks += 1; return prints[one.who]; };
  mouth.follow(given.pick.slice(1), true, 100);
  const person = new Person(mouth, null, print, prints[given.pick[0]]);
  // What the page does with the answers: frames wait until their face is sure, and are dropped when the following
  // starts over or the person is away. For each picture: 'r' read, 'd' dropped, '.' no frame.
  const fate = [];
  let held = [];
  for (const [index, picture] of given.pictures.entries()) {
    const answer = { frame: null, found: null, fixMs: null, cutMs: 0 };
    await person.see(picture, 0, answer);
    if (answer.fresh || answer.away) { for (const one of held) fate[one] = 'd'; held = []; }
    if (answer.frame) held.push(index); else fate[index] = '.';
    if (answer.frame && answer.sure) { for (const one of held) fate[one] = 'r'; held = []; }
  }
  for (const one of held) fate[one] = '?';
  return { fate: fate.join(''), looks, away: person.away };
"""
ANN, BOB, CAT = ['ann', 300, 200], ['bob', 300, 200], ['cat', 300, 200]


def scene(faces, level, pictures):
    return [{'faces': faces, 'level': level}] * pictures


def followed(pictures, tmp_path):
    return in_page(PERSON, {'pick': ANN, 'pictures': pictures}, tmp_path)


def test_a_picked_person_is_read_from_the_first_picture_once_three_looks_agree(tmp_path):
    got = followed(scene([ANN], 0, 30), tmp_path)
    # Her frames wait for the looks at pictures 0, 3 and 6 and are then all read.
    assert got['fate'] == 'r' * 30
    assert got['looks'] == 3


def test_a_cut_to_someone_else_in_her_place_reads_nothing_of_them_and_she_is_read_when_back(tmp_path):
    got = followed(scene([ANN], 0, 20) + scene([BOB], 2, 20) + scene([ANN], 0, 20), tmp_path)
    assert got['fate'][:40] == 'r' * 20 + '.' * 20
    # Away, the picture's faces are looked at on every fifth picture: she is read from the first look that sees her.
    assert got['fate'][40:].lstrip('.') == 'r' * len(got['fate'][40:].lstrip('.')) and len(got['fate'][40:].lstrip('.')) >= 16


@pytest.mark.parametrize('first', [20, 21, 22])
def test_a_cut_is_noticed_on_whichever_picture_it_falls(first, tmp_path):
    # Fixes fall on every third picture, 21 among them: there the cut moves, and the frame cut as before still tells.
    got = followed(scene([ANN], 0, first) + scene([BOB], 2, 20), tmp_path)
    assert got['fate'] == 'r' * first + '.' * 20


def test_a_face_that_jumps_between_two_fixes_must_show_whose_it_is(tmp_path):
    # The grey where the mouth was stays the same, so only the fix tells: the face is 60 of its 100 pixels further on.
    got = followed(scene([ANN], 0, 20) + scene([['ann', 360, 200]], 0, 20), tmp_path)
    assert got['fate'] == 'r' * 40
    assert got['looks'] == 6
    got = followed(scene([ANN], 0, 20) + scene([['bob', 360, 200]], 0, 20), tmp_path)
    assert got['fate'] == 'r' * 21 + '.' * 19


def test_after_a_cut_she_is_found_elsewhere_in_the_picture_with_someone_else_where_she_was(tmp_path):
    got = followed(scene([ANN], 0, 20) + scene([BOB, ['ann', 900, 300]], 2, 20), tmp_path)
    assert got['fate'] == 'r' * 40


def test_a_face_one_look_takes_for_hers_gets_three_and_none_of_it_is_read(tmp_path):
    got = followed(scene([ANN], 0, 20) + scene([['cat', 900, 300]], 2, 20), tmp_path)
    assert got['fate'][:20] == 'r' * 20
    assert set(got['fate'][20:]) <= set('d.') and 'd' in got['fate'][20:]
    assert got['away']


def test_a_face_alike_enough_to_pass_is_not_hers_once_it_was_seen_beside_her(tmp_path):
    # Dee by herself, after a cut, passes three looks and is read as ann: the model finds them that alike.
    alone = followed(scene([ANN], 0, 20) + scene([['dee', 900, 300]], 2, 20), tmp_path)
    assert alone['fate'] == 'r' * 40
    # Seen in one picture with ann first, she is known to be someone else.
    met = followed(scene([ANN, ['dee', 900, 300]], 0, 20) + scene([['dee', 900, 300]], 2, 20), tmp_path)
    assert met['fate'] == 'r' * 20 + '.' * 20
    assert met['away']


def test_her_own_face_on_a_screen_beside_her_does_not_make_her_someone_else(tmp_path):
    got = followed(scene([ANN, ['ann', 900, 300]], 0, 20) + scene([], 2, 10) + scene([ANN], 0, 20), tmp_path)
    assert got['fate'][:20] == 'r' * 20 and got['fate'].endswith('r' * 14)


def test_a_face_that_is_not_found_has_no_frames_until_it_is_found_again(tmp_path):
    # No face is found, though the picture where the mouth was has not changed: she turned away, or was covered.
    got = followed(scene([ANN], 0, 20) + scene([], 0, 20) + scene([ANN], 0, 20), tmp_path)
    assert got['fate'][:21] == 'r' * 21 and set(got['fate'][22:40]) == {'.'}
    # Back, she is read from the first look that sees her, at most five pictures on.
    assert got['fate'][45:] == 'r' * 15 and not got['away']


def test_someone_who_took_her_place_without_a_cut_is_found_out_within_three_seconds(tmp_path):
    got = followed(scene([ANN], 0, 20) + scene([BOB], 0, 100), tmp_path)
    read = len(got['fate'].rstrip('.d'))
    assert got['fate'][:read] == 'r' * read and read - 20 <= 75
    assert got['away']


def test_one_round_of_looks_that_does_not_know_her_costs_no_frames(tmp_path):
    # Followed without a cut, she shows a side of her face that her prints do not match, through the whole round of
    # looks that falls two seconds after the first (pictures 54, 57 and 60). The round after it knows her again.
    got = followed(scene([ANN], 0, 52) + scene([['odd', 300, 200]], 0, 11) + scene([ANN], 0, 40), tmp_path)
    assert got['fate'] == 'r' * 103
    assert got['looks'] == 9
    assert not got['away']


# The converter's choice of ffmpeg arguments, from what ffprobe says of a file's pictures.
RECIPES = """
  globalThis.importScripts = () => {};
  vm.runInThisContext(fs.readFileSync(given.page + '/convert.js', 'utf8'), { filename: 'convert.js' });
  return given.abouts.map((about) => { const made = recipe(about, given.how, 'in'); return made && { kind: made.kind, args: made.args.join(' ') }; });
"""


def test_pictures_a_browser_may_decode_are_repackaged_as_they_are(tmp_path):
    abouts = [{'codec_name': 'h264', 'field_order': 'progressive'}, {'codec_name': 'h264'}, {'codec_name': 'hevc', 'field_order': 'progressive'},
              {'codec_name': 'vp8', 'field_order': 'progressive'}, {'codec_name': 'h264', 'field_order': 'tt'}, {'codec_name': 'mpeg4'}, {'codec_name': 'wmv3', 'field_order': 'progressive'}]
    plain, unknown, apple, webm, halves, old, older = in_page(RECIPES, {'page': str(PAGE), 'how': 'repackaged', 'abouts': abouts}, tmp_path)
    assert plain == unknown == {'kind': 'mp4', 'args': '-nostdin -i in -map 0:V:0 -an -sn -dn -c copy -movflags +faststart -f mp4 -y out.mp4'}
    assert apple['kind'] == 'mp4' and '-c copy -tag:v hvc1' in apple['args']
    assert webm == {'kind': 'webm', 'args': '-nostdin -i in -map 0:V:0 -an -sn -dn -c copy -f webm -y out.webm'}
    # Half-frames must be joined, and what no browser decodes must be decoded here: neither can stay as it is.
    assert halves is None and old is None and older is None


def test_converted_pictures_are_h264_without_sound_and_high_range_is_brought_down(tmp_path):
    abouts = [{'codec_name': 'mpeg4'}, {'codec_name': 'hevc', 'color_transfer': 'arib-std-b67'}, {'codec_name': 'hevc', 'color_transfer': 'smpte2084'}, {'codec_name': 'h264', 'color_transfer': 'bt709', 'field_order': 'tt'}]
    plain, hlg, pq, halves = in_page(RECIPES, {'page': str(PAGE), 'how': 'converted', 'abouts': abouts}, tmp_path)
    for made in (plain, hlg, pq, halves):
        assert made['kind'] == 'mp4' and ' -an ' in made['args'] and made['args'].endswith('-c:v libx264 -preset ultrafast -crf 18 -pix_fmt yuv420p -movflags +faststart -f mp4 -y out.mp4')
    assert ' -vf bwdif=mode=send_frame:deint=interlaced,fps=25,scale=' in plain['args'] and plain['args'] == halves['args']
    assert ' -vf zscale=t=linear' in hlg['args'] and 'tonemap=mobius' in hlg['args'] and hlg['args'] == pq['args']


# The reader on a made-up model whose CTC head says, for each frame, the piece written into the frame itself
# (0 is blank), whatever surrounds it. So what the reader should say is known, however the frames arrive.
PIECES = ['<blank>', '<unk>', '\u2581go', 'ing', '\u2581to', '\u2581the', '\u2581shop', 's']
READ = """
  globalThis.ort = { Tensor: class { constructor(type, data, dims) { Object.assign(this, { data, dims }); } } };
  const vocabulary = given.pieces.length + 1;
  let calls = 0;
  const model = { made: { resolution: 2 },
    frontend: { run: async ({ video }) => {
      const features = new Float32Array(video.dims[1] * 768);
      for (let t = 0; t < video.dims[1]; t += 1) features[t * 768] = video.data[t * 4];
      return { features: { getData: async () => features } };
    } },
    encoder: { run: async ({ features }) => {
      const ctc = new Float32Array(features.dims[1] * vocabulary);
      // `given.blank`: on the encoder's reads of these numbers, the model sees no speech after the first 40 frames.
      calls += 1;
      const upto = (given.blank || []).includes(calls) ? 40 : features.dims[1];
      for (let t = 0; t < features.dims[1]; t += 1) ctc[t * vocabulary + (t < upto ? features.data[t * 768] : 0)] = 1;
      return { ctc: { getData: async () => ctc } };
    } } };
  const reader = new Reader(model, given.pieces), answers = [], held = [];
  for (let from = 0; from < given.stream.length; from += given.step) {
    const some = given.stream.slice(from, from + given.step), end = !given.open && from + given.step >= given.stream.length;
    reader.add(Float32Array.from(some.flatMap((piece) => [piece, 0, 0, 0])), some.length);
    reader.rate = { ...given.rate };  // As slow as the test says, whatever this machine is.
    if (end || reader.due()) answers.push(await reader.read(end));
    held.push(reader.frames.length);
  }
  return { answers, held };
"""
FAST, SLOW = {'frontend': 1, 'encoder': 3}, {'frontend': 9, 'encoder': 18}  # Milliseconds a frame: a desktop and a phone.


def spoken(words, gap=6):
    """A stream of frames saying ``words`` (lists of piece ids), a piece every ``gap`` frames, and what that reads as."""
    stream = []
    for word in words:
        for piece in word:
            stream += [piece, piece] + [0] * (gap - 2)  # A piece shows for two frames: one sign, not two.
    return stream, ' '.join(''.join(PIECES[piece] for piece in word).replace('\u2581', '') for word in words)


def read(stream, rate, step, tmp_path, blank=()):
    return in_page(READ, {'pieces': PIECES, 'stream': stream, 'step': step, 'rate': rate, 'blank': list(blank)}, tmp_path)


@pytest.mark.parametrize('rate', [FAST, SLOW])
def test_a_quiet_stream_gets_no_words_and_is_let_go_of(rate, tmp_path):
    got = read([0] * 500, rate, 5, tmp_path)
    assert got['answers'] and all(not answer['over'] and answer['firm'] == answer['loose'] == '' for answer in got['answers'])
    assert max(got['held']) < 200  # Not the 500 frames that arrived: only what a word starting now could need.


@pytest.mark.parametrize('rate,step', [(FAST, 5), (FAST, 40), (SLOW, 5), (SLOW, 40)])
def test_every_word_is_said_once_however_the_frames_arrive(rate, step, tmp_path):
    sentence = [[2, 3], [4], [5], [6, 7], [4], [2], [4], [5], [6]] * 5  # 18 seconds without a pause.
    stream, text = spoken(sentence)
    got = read([0] * 40 + stream + [0] * 3, rate, step, tmp_path)
    said = ' '.join(part['text'] for answer in got['answers'] for part in answer['over'])
    assert said == text
    # Settled words only grow, and they are the start of what is said in the end.
    firm = [answer['firm'] for answer in got['answers'][:-1]]
    assert all(later.startswith(earlier) for earlier, later in zip(firm, firm[1:]))
    assert all(text.startswith(answer['firm']) for answer in got['answers'][:-1])


@pytest.mark.parametrize('blank', [[20], [15, 19]])
def test_one_read_that_goes_blank_on_speech_loses_no_words(blank, tmp_path):
    # The real model now and then reads seconds of speech as blank that the read before read well. The made-up one
    # does so on the reads numbered in `blank`: everything after their first 40 frames. A fast device, which reads
    # every stretch several times: a slow one reads most frames once and has nothing to hold such a read against.
    sentence = [[2, 3], [4], [5], [6, 7], [4], [2], [4], [5], [6]] * 5  # 18 seconds without a pause.
    stream, text = spoken(sentence)
    got = read([0] * 40 + stream + [0] * 3, FAST, 5, tmp_path, blank)
    parts = [part['text'] for answer in got['answers'] for part in answer['over']]
    assert parts == [text]  # Every word once, and no paragraph ended in the middle of the speech.
    assert sum(bool(answer.get('doubted')) for answer in got['answers']) == len(blank)
    # The words on the page do not shrink at the read that is not believed.
    for before, answer in zip(got['answers'], got['answers'][1:]):
        if answer.get('doubted'):
            assert (answer['firm'], answer['loose']) == (before['firm'], before['loose'])


def test_speech_that_stays_gone_in_a_second_read_is_gone(tmp_path):
    # Two reads in a row that find no speech where one before found it are believed: the paragraph ends there.
    stream, text = spoken([[2, 3], [4], [5], [6, 7], [4], [2], [4], [5], [6]] * 5)
    got = read([0] * 40 + stream + [0] * 3, FAST, 5, tmp_path, [20, 21])
    parts = [part['text'] for answer in got['answers'] for part in answer['over']]
    assert len(parts) == 2 and len(' '.join(parts).split()) < len(text.split())
    assert [bool(answer.get('doubted')) for answer in got['answers'][19:21]] == [True, False]


def test_a_slow_device_settles_words_sooner_and_reads_less_often(tmp_path):
    stream, _ = spoken([[2, 3], [4], [5], [6, 7], [4], [2], [4], [5], [6]] * 5)
    unsettled, reads = {}, {}
    for name, rate in (('fast', FAST), ('slow', SLOW)):
        answers = read(stream, rate, 5, tmp_path)['answers']
        unsettled[name] = max(len(answer['loose'].split()) for answer in answers)
        reads[name] = len(answers)
    # A fast device re-reads up to 6 seconds of words; a slow one cannot afford more than the last second or two.
    assert unsettled['slow'] < 12 < unsettled['fast']
    assert reads['fast'] > 2 * reads['slow'] > 4


def test_a_pause_ends_the_paragraph_and_says_where_it_was(tmp_path):
    first, first_text = spoken([[2, 3], [4], [5], [6]])
    second, second_text = spoken([[2], [4], [5], [6, 7]])
    got = read([0] * 50 + first + [0] * 60 + second + [0] * 60, FAST, 5, tmp_path)
    parts = [part for answer in got['answers'] for part in answer['over']]
    assert [part['text'] for part in parts] == [first_text, second_text]
    # Each paragraph's place in the stream, within a margin of its first and last piece.
    starts = [50, 50 + len(first) + 60]
    for part, start, stream in zip(parts, starts, (first, second)):
        assert start - 10 <= part['from'] <= start and start + len(stream) - 10 <= part['to'] <= start + len(stream) + 10


def test_the_last_read_takes_its_full_context_when_nothing_new_arrived(tmp_path):
    # A real model can read a stretch as blank that it read well with more video before it, and the last read's
    # words are final. The made-up model reads the same either way, so this checks the frames the read takes.
    stream, text = spoken([[2, 3], [4], [5], [6, 7], [4], [2], [4], [5], [6]] * 5)
    got = in_page(READ.replace("return { answers, held };", """
      const unsettled = reader.arrived - reader.settled;
      reader.add(new Float32Array(0), 0);
      answers.push(await reader.read(true));
      return { answers, unsettled };"""), {'pieces': PIECES, 'stream': stream + [0], 'step': 12, 'rate': {'frontend': 0.5, 'encoder': 1.5}, 'open': True}, tmp_path)
    *before, last = got['answers']
    assert not any(answer['over'] for answer in before) and [part['text'] for part in last['over']] == [text]
    assert last['frames'] >= got['unsettled'] + 75
