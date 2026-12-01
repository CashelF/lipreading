"""The live page's JavaScript against the Python it copies: frame shrinking, face alignment, the CTC score and
the search over candidate sentences.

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

import torch.nn.functional as F

from training.model import LipReader, shrink

NODE = shutil.which('node')
pytestmark = pytest.mark.skipif(NODE is None, reason='needs Node')
PAGE = Path(__file__).resolve().parents[1] / 'training/phone_test'
# Torch 2.9.1's CPU CTC loss crashes with several OpenMP threads on this machine.
torch.set_num_threads(1)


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


def test_ctc_score_is_torchs(tmp_path):
    frames, vocabulary = 30, 12
    log_probs = torch.randn(frames, vocabulary, generator=torch.Generator().manual_seed(2)).log_softmax(-1)
    # A repeated piece needs a blank between; the last is longer than the clip can hold, which Torch scores as infinite.
    targets = [[3], [5, 5, 7], [2, 9, 9, 9, 4, 1], list(range(1, 12)) * 3]
    got = in_page('return given.targets.map((words) => ctcLogLikelihood(Float32Array.from(given.scores), given.frames, given.vocabulary, words));',
                  {'scores': log_probs.flatten().tolist(), 'frames': frames, 'vocabulary': vocabulary, 'targets': targets}, tmp_path)
    for words, mine in zip(targets, got):
        loss = F.ctc_loss(log_probs[:, None], torch.tensor([words]), torch.tensor([frames]), torch.tensor([len(words)]), blank=0, reduction='sum')
        assert (mine is None and math.isinf(float(loss))) or mine == pytest.approx(-float(loss), abs=1e-3)  # JSON has no infinity.


def test_search_picks_the_trainers_sentence(tmp_path):
    # Both searches get the same made-up decoder, whose next-piece scores depend on the last piece only, and the
    # same made-up CTC scores, 36 times over. The cases are close races between sentences of a few pieces, so a
    # changed weight, bonus, width or stopping rule picks another sentence somewhere: `ending` makes sentences end
    # sooner (at 0 they run to the limit), no sentence is empty, and a third of the clips are too short for their
    # sentences, which the CTC head then cannot score.
    vocabulary = 41
    model = LipReader(vocabulary, keep=[0], dim=32, layers=1, heads=2, decoder_layers=1).eval()
    cases, wanted = [], []
    for seed in range(36):
        generator = torch.Generator().manual_seed(seed)
        frames = 3 if seed % 3 == 2 else 40
        table = torch.randn(vocabulary, vocabulary, generator=generator)
        table[:, model.sos_eos] += (0.0, 1.0, 1.5, 2.5)[seed % 4]
        table[model.sos_eos, model.sos_eos] = -30
        table = table.log_softmax(-1)
        ctc = torch.randn(1, frames, vocabulary, generator=generator)
        ctc[..., 0] += 1
        ctc = ctc.log_softmax(-1)
        model.decode_step = lambda tokens, states, padding: table[tokens]
        model.__dict__['ctc'] = lambda states: ctc
        wanted.append(model.search(torch.zeros(1, frames, 32), beam=3))
        cases.append({'table': table.tolist(), 'ctc': ctc.flatten().tolist(), 'frames': frames})
    got = in_page("""
      globalThis.ort = { Tensor: class { constructor(type, data, dims) { Object.assign(this, { data, dims }); } } };
      const answers = [];
      for (const { table, ctc, frames } of given.cases) {
        const decoder = { run: async ({ tokens }) => {
          const [beams, length] = tokens.dims, scores = [];
          for (let row = 0; row < beams; row += 1) scores.push(...table[Number(tokens.data[row * length + length - 1])]);
          return { scores: { getData: async () => Float32Array.from(scores) } };
        } };
        const reader = new Reader({ made: { resolution: 48 }, decoder }, Array(table.length - 1).fill('x'), 3);
        answers.push(await reader.search(null, Float32Array.from(ctc), frames));
      }
      return answers;""", {'cases': cases}, tmp_path)
    assert got == wanted
    lengths = sorted(len(words) for words in wanted)
    assert 0 < lengths[0] < 10 and lengths[-1] == 120  # Sentences that ended and sentences that ran to the limit.
