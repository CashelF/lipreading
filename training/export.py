#!/usr/bin/env python3
"""Export a trained checkpoint for the browser (ONNX), and measure what the exported files give.

Writes into ``--output``:

- ``frontend.onnx``: normalized video (1, T, R, R) at the front end's frame size to one standardized
  feature vector per frame (1, T, 768), in 32-bit floats. Small enough for a phone, and the part a
  browser can run on the GPU;
- ``encoder.onnx``: those features to the text side's states (1, T, D) and CTC log-probabilities
  (1, T, V), in floats. The reference; four times too large for a phone;
- ``frontend-int8.ort`` and ``encoder-int8.ort``: the same two with every weight matrix stored and
  multiplied as 8-bit integers, already optimized and in ONNX Runtime's own format. What a
  phone's CPU runs. The front end's depthwise convolutions are 8-bit too, with value ranges
  measured on the ``--calibration`` clips: in floats a browser runs them on one thread however
  many it has;
- ``check.bin``: a made-up clip, what the 8-bit graphs give for it here, and what the decoder then
  gives for a fixed start of a sentence, so a browser can check that it computes the same
  before anyone trusts its timings;
- ``memory.onnx``: a clip's states to what the decoder reads of them, once per clip;
- ``decoder.onnx``: that memory and the tokens so far to the next token's log-probabilities;
- ``export.json``: sizes and, with ``--shards``, word error rates. Numbers only.

Needs ``onnx`` and ``onnxruntime``, which the model environment does not carry (docs/TRAINING.md).
"""
from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from training.model import Frontend, LipReader, positions, shrink

OPSET = 17
CHECK_FRAMES = 50
CHECK_TOKENS = (5, 7)


def attention_for_export(module: nn.MultiheadAttention, query, key, value, attn_mask=None, **_):
    """What nn.MultiheadAttention gives for unpadded input. Its own code reads the sequence length in a
    way a traced export freezes at the example's length. ``attn_mask`` marks what to hide."""
    if not module.batch_first:
        query, key, value = (x.transpose(0, 1) for x in (query, key, value))
    weights, biases = module.in_proj_weight.chunk(3), module.in_proj_bias.chunk(3)
    query, key, value = (F.linear(x, weight, bias).view(x.shape[0], x.shape[1], module.num_heads, -1).transpose(1, 2)
                         for x, weight, bias in zip((query, key, value), weights, biases))
    attended = F.scaled_dot_product_attention(query, key, value, attn_mask=None if attn_mask is None else ~attn_mask)
    attended = module.out_proj(attended.transpose(1, 2).reshape(attended.shape[0], attended.shape[2], -1))
    return attended if module.batch_first else attended.transpose(0, 1), None


class FrontendForExport(nn.Module):
    """One clip's frames to one standardized feature vector each."""

    def __init__(self, model: LipReader):
        super().__init__()
        self.frontend = model.frontend
        # The 3D stem written as a 2D convolution over 5 stacked frames. It gives the same numbers,
        # and 2D convolutions are what browser back ends run best.
        self.stem = nn.Conv2d(5, 96, 4, 4, bias=False)
        self.stem.weight.data.copy_(model.frontend.frontend3D[0].weight.data[:, 0])

    def forward(self, video):
        frames = video.shape[1]
        padded = F.pad(video, (0, 0, 0, 0, 2, 2))
        windows = torch.stack([padded[0, index:index + frames] for index in range(5)], 1)  # (T, 5, R, R)
        return F.layer_norm(self.frontend.trunk(self.frontend.frontend3D[1](self.stem(windows)))[None], (Frontend.dim,))


class EncoderForExport(nn.Module):
    """The front end's features to the text side's states and CTC scores, for one clip, so nothing is padded."""

    def __init__(self, model: LipReader):
        super().__init__()
        self.model = model

    def forward(self, features):
        padding = torch.zeros(features.shape[:2], dtype=torch.bool, device=features.device)
        deep = F.layer_norm(self.model.flare(features, padding), (Frontend.dim,))
        states = self.model.read(deep, padding)
        return states, self.model.ctc(states).log_softmax(-1)


class MemoryForExport(nn.Module):
    """One clip's states (1, T, D) to what the decoder's cross-attention reads of them: for each decoder
    layer its keys, then its values (2 x layers, T, D). Computed once per clip. Inside the decoder it
    would be computed again at every token, and it is most of the decoder's work."""

    def __init__(self, model: LipReader):
        super().__init__()
        self.model = model

    def forward(self, states):
        rows = []
        for layer in self.model.decoder.layers:
            (_, key, value), (_, key_bias, value_bias) = layer.multihead_attn.in_proj_weight.chunk(3), layer.multihead_attn.in_proj_bias.chunk(3)
            rows += [F.linear(states[0], key, key_bias), F.linear(states[0], value, value_bias)]
        return torch.stack(rows)


class DecoderForExport(nn.Module):
    """The model's ``decode_step`` for its last position, reading the memory instead of the states."""

    def __init__(self, model: LipReader):
        super().__init__()
        self.model = model

    def forward(self, memory, tokens):
        """memory (2 x layers, T, D) from MemoryForExport; tokens (B, U), each row starting with the sentence marker. Returns (B, V)."""
        model = self.model
        x = model.embed(tokens) * math.sqrt(model.dim) + positions(tokens.shape[1], model.dim, tokens.device)
        order = torch.arange(tokens.shape[1], device=tokens.device)
        later = order[None] > order[:, None]  # A position never sees the ones after it.
        for index, layer in enumerate(model.decoder.layers):
            y = layer.norm1(x)
            x = x + attention_for_export(layer.self_attn, y, y, y, attn_mask=later)[0]
            cross, heads = layer.multihead_attn, layer.multihead_attn.num_heads
            query = F.linear(layer.norm2(x), cross.in_proj_weight.chunk(3)[0], cross.in_proj_bias.chunk(3)[0])
            query = query.view(x.shape[0], x.shape[1], heads, -1).transpose(1, 2)
            keys, values = (memory[2 * index + part].view(1, memory.shape[1], heads, -1).transpose(1, 2) for part in (0, 1))
            attended = F.scaled_dot_product_attention(query, keys, values)  # One clip's memory serves every candidate.
            x = x + cross.out_proj(attended.transpose(1, 2).reshape(attended.shape[0], attended.shape[2], -1))
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm3(x))))
        return model.output(model.decoder.norm(x))[:, -1].log_softmax(-1)


def export(model: LipReader, output: Path, calibration: list) -> dict:
    """Write the six graphs; returns each file's size in MB. ``calibration``: normalized clips
    (1, T, R, R) at the front end's frame size, as arrays, from video like the model will see."""
    import onnx
    import onnxruntime
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static

    class Clips(CalibrationDataReader):
        def __init__(self):
            self.left = iter(calibration)

        def get_next(self):
            clip = next(self.left, None)
            return None if clip is None else {'video': clip}

    output.mkdir(parents=True, exist_ok=True)
    model = model.cpu().float().eval()
    attentions = [module for module in model.modules() if isinstance(module, nn.MultiheadAttention)]
    for module in attentions:
        module.forward = functools.partial(attention_for_export, module)
    try:
        video = torch.randn(1, 30, model.resolution, model.resolution)
        frontend, encoder = FrontendForExport(model).eval(), EncoderForExport(model).eval()
        torch.onnx.export(frontend, (video,), str(output / 'frontend.onnx'), input_names=['video'], output_names=['features'],
                          opset_version=OPSET, dynamo=False, dynamic_axes={'video': {1: 'frames'}, 'features': {1: 'frames'}})
        with torch.no_grad():
            features = frontend(video)
        torch.onnx.export(encoder, (features,), str(output / 'encoder.onnx'), input_names=['features'],
                          output_names=['states', 'ctc'], opset_version=OPSET, dynamo=False,
                          dynamic_axes={'features': {1: 'frames'}, 'states': {1: 'frames'}, 'ctc': {1: 'frames'}})
        with torch.no_grad():
            states = encoder(features)[0]
        remember = MemoryForExport(model).eval()
        torch.onnx.export(remember, (states,), str(output / 'memory.onnx'), input_names=['states'], output_names=['memory'],
                          opset_version=OPSET, dynamo=False, dynamic_axes={'states': {1: 'frames'}, 'memory': {1: 'frames'}})
        with torch.no_grad():
            memory = remember(states)
        tokens = torch.full((2, 3), model.sos_eos, dtype=torch.long)
        torch.onnx.export(DecoderForExport(model).eval(), (memory, tokens), str(output / 'decoder.onnx'),
                          input_names=['memory', 'tokens'], output_names=['scores'], opset_version=OPSET, dynamo=False,
                          dynamic_axes={'memory': {1: 'frames'}, 'tokens': {0: 'beams', 1: 'tokens'}, 'scores': {0: 'beams'}})
    finally:
        for module in attentions:
            del module.forward  # Back to the class's own.
    # The front end's depthwise convolutions, in 8 bits with fixed value ranges. In floats the browser
    # runtime gives them one thread whatever it has; in 8 bits it spreads them over all of them.
    depthwise = [node.name for node in onnx.load(output / 'frontend.onnx').graph.node
                 if node.op_type == 'Conv' and any(attribute.name == 'group' and attribute.i > 1 for attribute in node.attribute)]
    calibrated = output / 'frontend-calibrated.onnx'
    quantize_static(output / 'frontend.onnx', calibrated, Clips(), quant_format=QuantFormat.QDQ, op_types_to_quantize=['Conv'],
                    nodes_to_quantize=depthwise, per_channel=True, activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8, extra_options={'ActivationSymmetric': False, 'WeightSymmetric': True})
    for name, source in (('frontend', calibrated), ('encoder', output / 'encoder.onnx')):
        rounded = output / f'{name}-int8.onnx'
        # Every product with a stored weight matrix becomes 8-bit; the other convolutions and
        # attention's products of two activations stay float.
        quantize_dynamic(source, rounded, op_types_to_quantize=['MatMul'], weight_type=QuantType.QInt8)
        # Saved already optimized, in the runtime's own format; the browser loads it with
        # graphOptimizationLevel 'disabled'. Do not add the session entries that make the runtime use
        # the file's bytes in place: the browser build frees those bytes after loading, and the
        # encoder then computes from freed memory (wrong output, nothing raised).
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        options.optimized_model_filepath = str(output / f'{name}-int8.ort')
        options.add_session_config_entry('session.save_model_format', 'ORT')
        onnxruntime.InferenceSession(str(rounded), options, providers=['CPUExecutionProvider'])
        rounded.unlink()
    calibrated.unlink()
    # A made-up clip and the graphs' answers for it, all float32: video (1, CHECK_FRAMES, R, R), the 8-bit graphs'
    # states (1, CHECK_FRAMES, D), then the decoder's scores (V) for CHECK_TOKENS after the sentence marker.
    video = np.random.default_rng(0).standard_normal((1, CHECK_FRAMES, model.resolution, model.resolution)).astype(np.float32)
    features = session(output / 'frontend-int8.ort', 1, as_saved=True).run(None, {'video': video})[0]
    states = session(output / 'encoder-int8.ort', 1, as_saved=True).run(None, {'features': features})[0]
    memory = session(output / 'memory.onnx', 1).run(None, {'states': states})[0]
    tokens = np.array([[model.sos_eos, *CHECK_TOKENS]], np.int64)
    scores = session(output / 'decoder.onnx', 1).run(None, {'memory': memory, 'tokens': tokens})[0]
    (output / 'check.bin').write_bytes(video.tobytes() + states.astype(np.float32).tobytes() + scores.astype(np.float32).tobytes())
    names = ('frontend.onnx', 'frontend-int8.ort', 'encoder.onnx', 'encoder-int8.ort', 'memory.onnx', 'decoder.onnx')
    return {name: round((output / name).stat().st_size / 1e6, 1) for name in names}


def session(path: Path, threads: int = 8, as_saved: bool = False):
    """``as_saved`` runs the graph exactly as it is in the file, the way the browser loads the 8-bit files."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    if as_saved:
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    return onnxruntime.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--frontend', type=Path, help='Front end from train_frontend.py to export in place of the checkpoint\'s.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, nargs='+', required=True,
                        help='Clip shards the front end was trained on (the dev shards do): 64 of their clips set the '
                             'value ranges of its 8-bit convolutions. Not the held-out shards.')
    parser.add_argument('--vocabulary', type=Path, required=True)
    parser.add_argument('--shards', type=Path, nargs='+', help='Held-out clip shards: score the exported graphs on them.')
    parser.add_argument('--beam', type=int, default=5)
    parser.add_argument('--limit', type=int, default=120)
    args = parser.parse_args()

    from training.evaluate import load

    from training.data import ClipBatches, prepare
    from training.text import Vocabulary

    model = load(args.checkpoint, torch.device('cpu'), args.frontend)
    calibration = []
    for shard in args.calibration:  # The same number of clips from each source.
        clips = ClipBatches([shard], args.vocabulary, frames_per_batch=3000, shuffle=True, seed=1, pool=200)
        for video, frames, _, _ in clips:
            small = shrink(prepare(video, frames), model.resolution)
            calibration += [small[index:index + 1, :frames[index]].numpy() for index in range(len(frames))]
            if len(calibration) >= 64 * (args.calibration.index(shard) + 1) // len(args.calibration):
                break
    # The word pieces by id, for a page to turn the decoder's ids into text.
    vocabulary = Vocabulary(args.vocabulary)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'pieces.json').write_text(json.dumps(vocabulary.piece_texts()))
    report = {'checkpoint': args.checkpoint.name, 'resolution': model.resolution, 'calibration_clips': len(calibration),
              'check_frames': CHECK_FRAMES, 'state_width': model.dim, 'check_tokens': [model.sos_eos, *CHECK_TOKENS],
              'parameters_m': round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
              'megabytes': export(model, args.output, calibration)}
    if args.shards:
        from torch.utils.data import DataLoader

        from backend.word_errors import bootstrap_interval, corpus_wer, score

        # The search runs on the GPU: Torch's CPU CTC loss is not safe with several threads (docs/TRAINING.md).
        device = torch.device('cuda')
        model = model.to(device)
        # Each pair is a front end and the encoder that reads it.
        encoders = {'float': (session(args.output / 'frontend.onnx'), session(args.output / 'encoder.onnx')),
                    'int8': (session(args.output / 'frontend-int8.ort'), session(args.output / 'encoder-int8.ort'))}
        remember, decoder = session(args.output / 'memory.onnx'), session(args.output / 'decoder.onnx')
        rows = {'torch': [], **{name: [] for name in encoders}}
        agree = {name: [0, 0] for name in encoders}  # Frames whose best CTC token is the PyTorch model's; frames.
        decoder_gap = 0.0
        dataset = ClipBatches(args.shards, args.vocabulary, frames_per_batch=6000, shuffle=False, with_text=True)
        for video, frames, _, _, texts in DataLoader(dataset, batch_size=None, num_workers=2):
            small = shrink(prepare(video.to(device), frames), model.resolution)
            for index, text in enumerate(texts):
                clip = small[index:index + 1, :frames[index]]
                with torch.no_grad():
                    features = F.layer_norm(model.frontend(clip), (Frontend.dim,))
                    states, _, _, _ = model.encode(features, frames[index:index + 1].to(device))
                    best = model.ctc(states).argmax(-1)[0].cpu()
                    ids = model.search(states, beam=args.beam)
                    rows['torch'].append(score(text, vocabulary.decode(ids)))
                    prefix = torch.tensor([[model.sos_eos] + ids[:5]], device=device)
                    wanted = model.decode_step(prefix, states, torch.zeros_like(states[..., 0], dtype=torch.bool))[:, -1].log_softmax(-1)
                    memory = remember.run(None, {'states': states.cpu().numpy()})[0]
                    got = decoder.run(None, {'memory': memory, 'tokens': prefix.cpu().numpy()})[0]
                    decoder_gap = max(decoder_gap, float((torch.from_numpy(got) - wanted.cpu()).abs().max()))
                    for name, (frontend, encoder) in encoders.items():
                        exported, ctc = encoder.run(None, {'features': frontend.run(None, {'video': clip.cpu().numpy()})[0]})
                        agree[name][0] += int((torch.from_numpy(ctc).argmax(-1)[0] == best).sum())
                        agree[name][1] += len(best)
                        ids = model.search(torch.from_numpy(exported).to(device), beam=args.beam)
                        rows[name].append(score(text, vocabulary.decode(ids)))
            if len(rows['torch']) >= args.limit:
                break
        report.update({'clips': len(rows['torch']), 'beam': args.beam, 'decoder_largest_difference': round(decoder_gap, 5),
                       'wer': {name: corpus_wer(scored) for name, scored in rows.items()},
                       'wer_95_interval': {name: bootstrap_interval(scored) for name, scored in rows.items()},
                       'ctc_frames_agreeing': {name: round(same / total, 4) for name, (same, total) in agree.items()},
                       'captions_saved': False})
    print(json.dumps(report, indent=2))
    (args.output / 'export.json').write_text(json.dumps(report, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
