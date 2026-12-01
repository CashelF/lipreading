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
    """Run ``script`` in Node with the page's two libraries loaded and ``given`` in scope; what it returns, as JSON."""
    (tmp_path / 'given.json').write_text(json.dumps(given))
    program = f"""
const vm = require('node:vm'), fs = require('node:fs');
for (const name of ['mouth.js', 'reading.js']) vm.runInThisContext(fs.readFileSync({json.dumps(str(PAGE))} + '/' + name, 'utf8'), {{ filename: name }});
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


# The reader on a made-up model whose CTC head says, for each frame, the piece written into the frame itself
# (0 is blank), whatever surrounds it. So what the reader should say is known, however the frames arrive.
PIECES = ['<blank>', '<unk>', '\u2581go', 'ing', '\u2581to', '\u2581the', '\u2581shop', 's']
READ = """
  globalThis.ort = { Tensor: class { constructor(type, data, dims) { Object.assign(this, { data, dims }); } } };
  const vocabulary = given.pieces.length + 1;
  const model = { made: { resolution: 2 },
    frontend: { run: async ({ video }) => {
      const features = new Float32Array(video.dims[1] * 768);
      for (let t = 0; t < video.dims[1]; t += 1) features[t * 768] = video.data[t * 4];
      return { features: { getData: async () => features } };
    } },
    encoder: { run: async ({ features }) => {
      const ctc = new Float32Array(features.dims[1] * vocabulary);
      for (let t = 0; t < features.dims[1]; t += 1) ctc[t * vocabulary + features.data[t * 768]] = 1;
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


def read(stream, rate, step, tmp_path):
    return in_page(READ, {'pieces': PIECES, 'stream': stream, 'step': step, 'rate': rate}, tmp_path)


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
