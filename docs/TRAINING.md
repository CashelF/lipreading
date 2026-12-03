# Training the pilot lipreader

Research code for the phone-sized model in [SMALL_MODEL_PLAN.md](SMALL_MODEL_PLAN.md). The live app never imports `training/`, and training never uses video from app sessions.

## Environment

Training runs in the model environment from [MODEL.md](../MODEL.md#install). Its only extra package is PyAV (`av`, listed in `requirements-model.txt`), which has no dependencies and leaves the pinned NumPy and OpenCV alone:

```bash
.venv-model/bin/python -m pip install --no-deps av==17.1.0
.venv-model/bin/python -m pytest -q tests/test_training.py
```

Import Torch before PyAV in new scripts, and compute the CTC loss on the GPU: Torch 2.9.1's CPU CTC loss crashes with several OpenMP threads on the development machine, so the tests pin one thread.

## Data

The pilot uses two parts of the public [AVYT release](https://huggingface.co/datasets/nguyenvulebinh/AVYT): `avyt/talking-train` (about 1,450 hours) and `vox2/` (VoxCeleb2 English). Both are 96×96 mouth clips at 25 fps with a transcript per clip. They carry no license and come from YouTube, so models trained on them are research prototypes only.

```bash
.venv-model/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('nguyenvulebinh/AVYT', repo_type='dataset', local_dir='data/train/avyt', allow_patterns=['avyt/talking-train-*.tar', 'vox2/vox2-*.tar'])"
.venv-model/bin/python training/prepare_avyt.py --source data/train/avyt/avyt --output data/train/lips
```

**Keep storage small.** `prepare_avyt.py` rewrites each 1.1 GB `talking-train` shard as grayscale H.264 (CRF 17) plus a 16 kbit/s Opus soundtrack, about 95 MB, and then deletes the source shard. Pass `--watch <systemd unit>` to convert while a download is still running. The `vox2/` shards are already compact and are read as they are. For any larger set, crop and convert while streaming and never keep the source video.

A shard is a tar of `<clip>.mp4`, `<clip>.txt` and optionally `<clip>.ogg` (upstream shards use `.video` and `.label`; both layouts are read). Everything under `data/` is ignored by Git.

## How it learns

The model is FLARE, the large model the app runs, with its 7B language model taken out and the rest cut down in steps. Every part starts from FLARE's own weights; nothing but the small text side is trained from scratch.

- **Front end:** FLARE's lip front end (a 3D patch stem and a small ConvNeXt, 14M parameters). It is most of the compute, and [a cheaper version](#a-cheaper-front-end) of it works from smaller frames.
- **Encoder:** FLARE's 18 encoder layers (314M parameters), or some of them.
- **Text side:** a 12-layer Conformer (width 256), a CTC head and a 6-layer attention decoder: 26M parameters, in place of FLARE's language model.

The steps, each a script in `training/`:

1. **Extract features** (`extract_features.py`): FLARE runs once over every clip.
2. **Stage 1** (`train.py`): the text side learns to read FLARE's whole encoder, which stays frozen. Training reads the encoder's stored output, so no FLARE layer runs.
3. **A cheaper front end** (`train_frontend.py`): the front end learns to work from 48×48 frames instead of 88×88 (64×64 for devices faster than a phone).
4. **Stage 2** (`train.py --init`, optional): everything behind the front end is trained together, starting from stage 1, to give what FLARE's whole encoder gave while still reading text. With `--keep-layers` it does so with fewer encoder layers. It has not paid off yet ([results](#results-so-far)), so the phone model below skips it.
5. **Export** (`export.py`): the files a browser runs, with 8-bit weights, and their word error rate.
6. **Phone test** (`phone_test/`): a page that times the exported model in a phone's browser.
7. **Live page** (`phone_test/live.html`): reads lips from the camera, or from a face in a video file, with the exported model, all in the browser. `phone_test/build.py` writes it as plain files for a public site.

**What did not work** (2026-11-27 and 28; logs in `data/train/archive/`): training on text alone, with or without audio targets (dev WER never under 100% in 2,800 video-hours); a small encoder trained from scratch to copy FLARE's output (40M model, best dev WER 74%); FLARE's first six layers frozen with a Conformer above them (146M, best 67%); six layers picked evenly from the 18 and trained from FLARE's weights; a per-layer target for each kept layer in stage 2 (no better than the final output alone); training all 18 layers in stage 2 (after its 2,400 video-hours, 29.7% dev WER and 29.7% on the 600 held-out clips, against stage 1's 28.8% and 28.9%); a text side twice as wide in stage 1 (`--dim 512`, 100M parameters in place of 26M: 28.2% dev and 28.5% held-out, a gain inside the noise for 74M more parameters); switching off the least useful hidden units of every FLARE layer (a quarter of them takes dev WER from 30.4% to 40.5% before any retraining, half to 68%); running FLARE's upper layers on every other frame (the top three alone take it from 29.7% to 39.3%); re-ranking the model's 20 best candidate sentences with a small language model (SmolLM2 135M and 360M, GPT-2, DistilGPT-2: 28.6–28.9% on 600 held-out clips against 28.8% without, because the right sentence is rarely among the candidates). The two from-scratch encoder runs also collapsed after about 88,000 steps at a learning rate of 4e-4 or more: their losses jumped back to the untrained level.

## Results so far

Measured 2026-11-28. Held-out WER is on VoxCeleb2 speakers that nothing here trained on (`vox2-test-000000`), from raw video with beam 5 (beam 10 scores the same). Every model read the same clips: the first 600, or the 159 shortest of those, which are harder. Dev WER is greedy decoding from saved features on the dev shards of both sources (FLARE trained on those clips).

| Model | Size | Held-out WER, 600 clips | Held-out WER, 159 shortest | Dev WER |
| --- | --- | --- | --- | --- |
| FLARE with its 7B LLM, lip stream only, beam 30 | 7.6B parameters | 23.7% (22–26%) | 29.5% (25–34%) | — |
| Stage 1: FLARE's whole encoder + text side | 355M | 28.9% (27–31%) | 34.5% (31–39%) | 28.8% |
| **The phone model:** stage 1 with the [48×48 front end](#a-cheaper-front-end), [exported](#export-for-the-browser) with 8-bit weights | 355M, 391 MB to download | 32.0% (30–34%) | — | — |
| The same reading 64×64 frames, for faster devices | 355M, 391 MB to download | 30.6% (29–32%) | — | — |
| The 64×64 one in 32-bit floats | 355M, 1.4 GB | 29.9% (28–32%) | 36.0% (32–40%) | — |
| Stage 2, 12 layers kept (0 1 5 6 7 9 11 12 13 14 15 17) | 250M | — | 43.5% (40–48%) | 38.6% |
| Stage 2, 9 layers kept (0 6 7 9 11 12 13 15 17) | 198M | — | 51.4% (47–56%) | 47.9% |

- **Taking out the language model costs about 5 points.** 28.9% against 23.7% on the same 600 clips is 22% more errors, in a model 20 times smaller. The FLARE paper reports the same relative gap between its own small decoder and the LLM (15.9% against 13.2% on LRS3).
- **Smaller frames and 8-bit arithmetic cost the rest.** Reading 64×64 frames costs 1 point and 8-bit arithmetic 0.7; going on to 48×48 costs 1.4 more. So the phone model is 8.3 points behind FLARE and the 64×64 one 6.9.
- **Dropping layers costs accuracy and saves little.** After a full 2,400-hour stage 2, 12 of the 18 layers score 43.5% where all 18 score 34.5%, and 9 score 51.4%. A layer is 17M parameters but about 3% of the compute.
- **Compute is in the front end.** Per second of video, in 32-bit floats through ONNX Runtime Web on one CPU thread of this machine: front end 508 ms at 88×88, 301 ms at 64×64, 204 ms at 48×48; one FLARE layer 19 ms; one text-side layer 2 ms. On the GPU the front end is 63% of the encoder side.
- **8-bit weights are required in a browser.** In floats the model needs 4 GB of memory there; in 8 bits about 1.1 GB, and it runs faster.
- **It runs in a browser about ten times faster than real time on this desktop:** 0.10 s per second of video on four CPU threads for the phone model, 0.12 s for the 64×64 one ([measured in Chrome](#export-for-the-browser)).
- **On a real phone it works in real time beside face tracking:** an Android phone loads the phone model, passes the output checks and takes 0.66 s per second of video on four threads while face tracking keeps up beside it; the 64×64 one takes 0.77 s alone ([the phone test](#phone-test)). Cashel chose 48×48 for phones on 2026-11-30 for that margin.

## Extract features

FLARE runs once over every clip and saves what training reads:

```bash
.venv-model/bin/python training/extract_features.py --output data/train/features \
  --shards "data/train/lips/avyt-talking-*.tar" "data/train/avyt/vox2/vox2-dev-*.tar"
```

- **Output:** one folder per clip shard, plus `encoder.pt` (FLARE's encoder weights, which every model starts from). For every video frame it holds FLARE's lip front-end output (`front.npy`, the small model's input) and FLARE's encoder output (`teacher.npy`, its target), each 768 values standardized per frame and stored as int8. `index.json` lists each clip's key, transcript and frame count. `frontend.pt` holds the front end's weights and frame size, which every trained checkpoint keeps.
- **With `--frontend data/train/frontends/res48/frontend.pt`** the stored input comes from that [cheaper front end](#a-cheaper-front-end) at its frame size, into a second features folder; the target is still FLARE's output at full size. Stage 2 on that folder trains the model behind the front end it will ship with.
- **Cost:** 131 MB per video-hour (about 320 GB for the pilot). The AVYT shards ran at about 1,000 times real time on this GPU; the VoxCeleb2 shards were far slower while the machine was short of memory. Finished shards are skipped on a rerun.
- **Memory:** about 40 GB with the default 8 workers. Start it with a cap (`systemd-run --property=MemoryMax=60G ...`). The first full run used 16 workers holding 4,000 clips each, peaked at 125 GB beside other jobs, and the machine's out-of-memory killer took other people's processes with it.
- **Needs** the app's model setup (`scripts/setup_model.py`): `vendor/flare_runtime` and `models/FLARE-checkpoints`. Training itself needs neither, so it can run on a machine that has only the features.
- **No padding.** A batch holds only clips of the same length. FLARE's encoder lets padded frames leak into real ones: a clip padded beside a longer one got features only 0.55–0.97 similar to those it gets alone, which is how the app runs it.
- FLARE's face stream is switched off (the clips are mouth crops) and skipped, which halves the cost and does not change the output.

## Train

```bash
systemd-run --user --unit=lipreading-pilot-train --property=MemoryMax=60G --property=MemorySwapMax=0 \
  --property=KillMode=mixed --property=TimeoutStopSec=180 --property=WorkingDirectory="$PWD" training/run_pilot.sh
tail -f data/train/runs/*/train.jsonl
systemctl --user stop lipreading-pilot-train    # saves a checkpoint; start again to resume
```

`training/run_pilot.sh` waits for the download and conversion units, builds a 1,000-piece SentencePiece vocabulary once, then runs the steps that are measured to work: features, stage 1, the 64×64 front end, and the export. Stage 1 and the optional stage 2 are both `training/train.py`:

```bash
# Stage 1: text side on FLARE's whole encoder (5 passes, about 3 hours).
.venv-model/bin/python training/train.py --features data/train/features --train "avyt-talking-*" "vox2-dev-*" \
  --dev avyt-talking-000000 vox2-dev-000000 --vocabulary data/train/vocabulary/unigram1000.model \
  --output data/train/runs/flare-18 --hours 2400 --epochs 5 --frames-per-batch 9600 --lr 5e-4
# Stage 2: train FLARE's layers too, starting from stage 1. All 18 here; add --keep-layers to drop some.
.venv-model/bin/python training/train.py ... --output data/train/runs/tune-18 --init data/train/runs/flare-18/best.pt \
  --hours 2400 --epochs 1 --lr 1e-4
```

- **Always cap memory** (`--property=MemoryMax=24G --property=MemorySwapMax=0` on the unit) and check `free -g` first. The machine is shared, and a job without a cap takes other people's processes down with it when memory runs out.
- **Speed:** stage 1 about 4,000 video-hours per hour in 5 GiB of GPU memory, because no video is decoded and no FLARE layer runs. Stage 2 runs the kept layers with gradients: about 1,100 video-hours per hour and 21 GiB with 12 layers, 30 GiB with all 18.
- **Losses:** 0.1 CTC + 0.9 attention (with label smoothing), both per token. In stage 2, plus 5 × the teacher loss (`--teacher-weight`): mean absolute error plus one minus cosine similarity between the kept layers' output and FLARE's stored encoder output, both standardized per frame.
- **Recipe:** AdamW, warm-up then cosine decay measured in hours of video seen, 9,600 frames per batch, bf16 autocast. Peak learning rate 5e-4 for stage 1 and 1e-4 for stage 2; long runs at 4e-4 or more have collapsed. The only augmentation is time masking of the input features.
- **Padding:** padded frames are zeroed before each convolution in both the FLARE layers and the Conformer, so a clip is encoded the same alone or batched with longer clips.
- **Files in a run folder:** `train.jsonl` (numbers only), `last.pt` and `best.pt` (lowest dev WER). Dev WER is measured and `last.pt` written every 5,000 steps (about 470 video-hours) and at the end; the run resumes from `last.pt`. A checkpoint is the whole model, front end and FLARE layers included.
- The first shard of each source is the dev set and is excluded from training. Their speakers can also appear in training video, so dev WER is for tracking progress, not a held-out result.

## A cheaper front end

The front end is most of the model's compute: on this GPU 1.7 ms per second of video, against 0.8 ms for all 18 FLARE layers and 0.2 ms for the Conformer. Its cost falls with the square of the frame size, so `training/train_frontend.py` teaches it to work from smaller frames:

```bash
.venv-model/bin/python training/train_frontend.py --resolution 48 --hours 600 --features data/train/features \
  --clips "data/train/lips/avyt-talking-*.tar" "data/train/avyt/vox2/vox2-dev-*.tar" \
  --dev data/train/lips/avyt-talking-000000.tar data/train/avyt/vox2/vox2-dev-000000.tar \
  --vocabulary data/train/vocabulary/unigram1000.model --output data/train/frontends/res48
```

It starts from FLARE's front-end weights and learns, from video resized to the given size, to reproduce what `extract_features.py` saved at full resolution: the front end's own features and, through FLARE's frozen encoder, the encoder's output. `evaluate.py --frontend data/train/frontends/res64/frontend.pt` scores any trained checkpoint with it swapped in. 600 video-hours take about two and a half hours on a shared GPU; a rerun starts over.

Measured 2026-11-28 behind the stage-1 checkpoint, with nothing but the front end changed. Held-out WER is on the 159 shortest clips, beam 5.

| Front end | Trained on | Held-out WER |
| --- | --- | --- |
| FLARE's, 88×88 | — | 34.5% (31–39%) |
| 64×64, its own features as the only target | 400 video-hours of AVYT | 38.3% (34–43%) |
| 64×64, both targets | 197 video-hours of both sources | 36.8% (33–41%) |
| 64×64, both targets | 600 video-hours of both sources | 36.0% (32–40%) |

On 600 clips the last one scores 29.9% against 28.9% for FLARE's own. It reproduces FLARE's encoder output with a cosine similarity of 0.975 on the dev shards, was still improving slowly when its 600 hours ended, and costs 1.7 times less (301 ms against 508 ms per second of video on one CPU thread, in floats). The same weights at 64×64 without this training are unusable (58% dev WER against 24.5%, measured 2026-11-27 on an earlier checkpoint).

**Smaller frames trade accuracy for time.** Each size below was trained the same way (600 video-hours of both sources), exported with 8-bit weights and scored on the 600 held-out clips; the time is the whole model in Chrome on four CPU threads of this machine, per second of video.

| Frame size | Held-out WER, 600 clips | Whole model | Of which front end |
| --- | --- | --- | --- |
| 64×64 | 30.6% (29–32%) | 155 ms | 73 ms |
| 48×48 (the phone model) | 32.0% (30–34%) | 136 ms | 51 ms |
| 40×40, before the front end's convolutions went 8-bit | 35.1% (33–37%) | 130 ms | 54 ms |

So 48×48 buys 12% of the time for 1.4 points on this desktop, and more on a phone, where the front end is a larger share (0.64 s against 0.77 s on the phone tested); 40×40 costs too much. `data/train/exports/` holds both the 48×48 and the 64×64 export.

**Fewer bits.** The export uses 8 bits. Plain rounding to fewer breaks the model: on that earlier checkpoint dev WER went from 28.7% at 8 bits to 30.9% at 6 bits (266 MB), 43% at 5 and 55% at 4.

## Watch

```bash
systemd-run --user --unit=lipreading-dashboard --property=WorkingDirectory="$PWD" \
  python3 training/dashboard.py --bind "$(tailscale ip -4)" --port 8470
```

Open `http://<machine's Tailscale name>:8470` from any device on the tailnet. The page charts dev WER, the text and teacher losses, speed and learning rate against hours of video seen, for every run under `data/train/runs/`, and refreshes every 30 seconds. It serves only the numbers in each `train.jsonl`. Move a finished experiment's folder out of `runs/` to drop it from the page.

## Evaluate

```bash
.venv-model/bin/python training/evaluate.py --checkpoint data/train/runs/pilot/best.pt \
  --vocabulary data/train/vocabulary/unigram1000.model --shards data/train/avyt/vox2/vox2-test-*.tar
```

`vox2-test` speakers are not in `vox2-dev`. Its transcripts are machine-made, so read small differences with care. Reports hold error counts only.

**Search width.** The decoder keeps `--beam` candidate sentences. On the 600 held-out clips the phone model in floats scores 31.3% keeping 1, 30.3% keeping 2, 30.0% keeping 3 and 29.9% keeping 5, so a phone should keep 3; more only costs time.

## Export for the browser

```bash
.venv-model/bin/python -m pip install --no-deps --target data/train/onnx-tools \
  onnx==1.16.2 onnxruntime==1.19.2 protobuf==5.28.3 flatbuffers==25.12.19
PYTHONPATH=data/train/onnx-tools .venv-model/bin/python training/export.py \
  --checkpoint data/train/runs/flare-18/best.pt --frontend data/train/frontends/res48/frontend.pt \
  --output data/train/exports/flare-18-res48 --vocabulary data/train/vocabulary/unigram1000.model \
  --calibration data/train/lips/avyt-talking-000000.tar data/train/avyt/vox2/vox2-dev-000000.tar \
  --shards data/train/avyt/vox2/vox2-test-000000.tar
```

The export packages live in a folder of their own: the app runs from the model environment, and nothing is added to its pinned packages.

- **`frontend-int8.ort`** (19 MB) and **`encoder-int8.ort`** (344 MB): what a phone's CPU runs. The first turns video at the front end's frame size into one feature vector per frame; the second turns those into the text side's states and CTC scores. Every product with a stored weight matrix runs in 8-bit integers (ONNX Runtime's dynamic quantization of `MatMul`); convolutions and attention's products of two activations stay in floats.
- **`frontend.onnx`** (57 MB): the front end in floats, the reference the 8-bit front end is checked against.
- **`memory.onnx`** (3 MB) and **`decoder.onnx`** (24 MB): the first turns a clip's states into what the decoder reads of them, once per clip; the second turns that memory and the tokens so far into the next token's scores. Inside the decoder that work would be redone at every token.
- **`encoder.onnx`** (1.3 GB): the float reference the 8-bit encoder is checked against. Not for a phone.
- **`export.json`:** sizes and, with `--shards`, held-out WER through PyTorch, the float graphs and the 8-bit graphs. Measured for the model above with `--limit 600`: 31.3%, 31.3% and 32.0%.
- **`check.bin`:** a made-up clip, the states the 8-bit graphs give for it, and the decoder's scores for a fixed start of a sentence, so a browser can check that it computes the same from the first graph to the last.
- **Loading it:** the 8-bit files are already optimized and in ONNX Runtime's own format, so create each session with `graphOptimizationLevel: 'disabled'` and nothing else. Do not add the session entries `use_ort_model_bytes_directly` and `use_ort_model_bytes_for_initializers`: the browser build frees the file's bytes after loading, and the encoder then computes from freed memory. It raises nothing, takes the same time and gives wrong output (it matched the reference at 0.02 where the right loading matches at 0.998). This guide recommended those entries from 2026-11-28 morning until that evening, and the 0.7 GB of memory reported with them was wrong: the model needs about 1.1 GB, 1.3 GB while loading.
- **`pieces.json`:** the vocabulary's word pieces by id. A page joins an utterance's pieces, turns every `▁` into a space and trims.
- **Left to the page:** the front end takes frames already cut to the centre 88×88 of the mouth crop, resized to its frame size and normalized (`training.data.prepare`, `training.model.shrink`). The [live page](#live-page) does that in JavaScript and takes its words from the encoder's CTC scores; `memory.onnx` and `decoder.onnx` are for a page that reads whole clips with `LipReader.search`.

Measured 2026-11-29 in Chrome 154 on this machine (ONNX Runtime Web 1.29.0, WebAssembly, the model in a worker), for the 64×64 export loaded as above: front end, encoder, and the decoder keeping 3 candidates, per second of video. The phone model, reading 48×48 frames, takes about 100 ms on four threads.

| CPU threads | Whole model | Front end | Encoder | Decoder |
| --- | --- | --- | --- | --- |
| 1 | 378 ms | 203 ms | 152 ms | 23 ms |
| 2 | 226 ms | 113 ms | 99 ms | 14 ms |
| 4 | 117 ms | 65 ms | 44 ms | 8 ms |

It matches the export's check file at 0.998. In floats the model takes 4 GB of memory, so the 8-bit files are the only ones a phone can run. With MediaPipe's face landmarks running beside it at 25 frames a second (in software here, 36 ms a frame), the model takes 141 ms on four threads and face tracking holds 24.6 frames a second.

**The front end's depthwise convolutions are 8-bit too.** In floats the browser runtime runs them on one thread however many are available (39 ms for one of them at 100 frames, on one thread or four), which made them a third of the front end's time on four threads. In 8 bits it spreads them over the threads: the front end went from 105 ms to 73 ms per second of video on four threads, for 30.6% against 30.4% on the 600 held-out clips. Their value ranges are fixed at export from 64 clips of the `--calibration` shards, so those must be video like the model will see and must not be the held-out shards. Tried and not kept: the patch convolutions written as matrix products (9% faster on one thread, no faster on four).

**Tried and not kept: the runtime built with relaxed SIMD.** The encoder's time is 8-bit matrix products, and ONNX Runtime Web's source has a kernel for them that uses relaxed SIMD, which the published files are built without. Built from the 1.29.0 source with `--enable_wasm_relaxed_simd` added to the flags of its own browser workflow (12 minutes on 32 cores), it halved the encoder's time in Chrome on this x86 desktop (43 ms to 27 ms on four threads) and matched the check file. On the Android phone it changed nothing: 416 ms against 420 ms for the encoder. So the page uses the published runtime. Worth trying again when phone browsers turn relaxed SIMD into the CPU's dot-product instructions.

## Phone test

```bash
mkdir -p data/train/ort-web && (cd data/train/ort-web &&
  for file in ort.wasm.min.js ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm; do
    curl -sSO "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.29.0/dist/$file"; done &&
  for file in vision_bundle.mjs wasm/vision_wasm_internal.js wasm/vision_wasm_internal.wasm; do
    curl -sSO "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/$file"; done &&
  for file in ffmpeg-core.js ffmpeg-core.wasm; do
    curl -sSO "https://cdn.jsdelivr.net/npm/@ffmpeg/core@0.12.10/dist/umd/$file"; done &&
  curl -sSO https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task &&
  curl -sSLO https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx &&
  curl -sSO https://storage.googleapis.com/mediapipe-assets/portrait.jpg)
systemd-run --user --unit=lipreading-phone-test --property=WorkingDirectory="$PWD" \
  --property=MemoryMax=6G --property=MemorySwapMax=0 --property=CPUQuota=800% --setenv=PATH="$PATH" \
  python3 training/phone_test/server.py --model data/train/exports/flare-18-res48 --runtime data/train/ort-web
tailscale serve --bg --https=8453 http://127.0.0.1:8471
```

The server has two pages: the speed test here and the [live page](#live-page) at `/live`. It serves both as a host of plain files would, the large files in parts and without the headers that give a page several threads ([as a public site](#as-a-public-site)). For the speed test, open `https://<machine's Tailscale name>:8453` on a phone in the tailnet and press Start. The page downloads the exported model once and keeps it in the browser's storage. It runs the model in a worker on four CPU threads, as an app would, and takes two turns, reloading itself in between:

1. **The model alone.** It first checks its output against the export's `check.bin`, the encoder's states and the decoder's scores, and stops if either does not match, then reads four seconds of made-up video and times the front end, the encoder and the decoder keeping 3 candidates.
2. **The model with face tracking beside it.** On the page's own thread and the GPU, a 640×480 picture of a stock portrait is drawn 25 times a second, as an app grabs each camera frame and cuts the mouth out of it, and on every third frame MediaPipe's face landmarks find where the mouth is. Meanwhile the same timing repeats. It reports the frames and the fixes a second that face tracking reached by itself and during the model's work.

The verdict is whether both keep up at once: the model faster than real time, at least 24 frames handled and at least 7.5 fixes a second. Eight fixes a second is an assumption about what keeps a crop on a slowly moving mouth, not something measured; landmarks on every frame are out of reach on the phone below even with nothing beside them. The first turn also records whether the browser offers WebNN, the interface to a phone's neural processor, and for which devices; the model does not use it. Each turn's numbers are posted back; the server appends them to `phone-results.jsonl` in the export folder. The page asks the phone to keep its screen on, because a phone that dims stops the download, and it sends back how far the download and the loading got, so a run that stops part way says where. No camera is used and nothing but timings and the browser's name is recorded. `?threads=N` tries another thread count and `?auto` starts without the button.

Measured 2026-11-28 on an Android phone (Chrome 158, 8 cores, a Qualcomm Adreno 7xx GPU, 8 GB of memory or more), the phone model at 64×64 frames, per second of video, from the two runs that loaded it correctly (output check passed at 0.998, runtime 1.29.0):

| CPU threads | Whole model | Front end | Encoder | Decoder |
| --- | --- | --- | --- | --- |
| 3 | 1,034 ms | 439 ms | 517 ms | 78 ms |
| 4 | 839 ms and 809 ms | 354 and 329 ms | 420 and 407 ms | 65 and 73 ms |
| 5 | 2,841 ms | 1,096 ms | 1,447 ms | 298 ms |
| 6 | 2,998 ms | 1,142 ms | 1,515 ms | 341 ms |

Measured 2026-11-30 on the same phone with the 48×48 export, the model in a worker, both output checks passing, and face tracking as the page runs it now (every frame handled, a fix on every third):

| | Whole model | Front end | Encoder | Decoder | Face tracking |
| --- | --- | --- | --- | --- | --- |
| The model alone | 643 ms | 221 ms | 386 ms | 36 ms | — |
| With face tracking beside it | 661 ms | 223 ms | 405 ms | 33 ms | 24.2 frames and 8.1 fixes a second, 70 ms a fix |

- **Both keep up on that phone with the 48×48 export,** with a third of the time to spare. Face tracking costs the model 18 ms.
- Two earlier attempts that day stopped during the download or the load and left one progress row each; the page has since asked the phone to stay awake and reports how far it got.

Measured the same day with the 64×64 export, with landmarks on every frame, which is how the page ran them then:

| | Whole model | Front end | Encoder | Decoder | Face landmarks |
| --- | --- | --- | --- | --- | --- |
| The model alone | 769 ms | 333 ms | 396 ms | 40 ms | — |
| With landmarks on every frame beside it | 919 ms | 409 ms | 477 ms | 33 ms | 16 a second, 62 ms each |

- **The model keeps up even then:** 0.92 s per second of video with face tracking taking all the time it can get.
- **Landmarks on every frame do not, with or without the model:** one fix takes 34 ms on that phone with the model idle, so 25 a second is at its limit alone and falls to 16 beside the model. The page now asks for what an app needs instead, a fix on every third frame; with the 64×64 export that is not measured on the phone.
- **The decoder** went from about 70 ms to 40 ms with its work on the clip done once.
- **The browser offers no WebNN,** so a web page cannot reach that phone's neural processor.

- **It works on the phone.** The browser's output matches the reference, and the model loaded three times in a row at its real size of about 1.1 GB. Loading takes up to 27 s.
- **Four threads exactly.** A fifth lands on one of the phone's slow cores and makes everything three times worse; three take 1.0 s and two 1.6 s.
- **The 48×48 export is not measured on the phone yet.** The run meant for it timed the 64×64 model again, because the page took the front end and the check file from the browser's own cache. The server now forbids that cache, the page bypasses it, and every result carries the frame size it ran.
- **The encoder is the phone's slow part:** ten times slower than on this desktop, where the front end is five times slower.
- **Two earlier runs that day** took 863 ms (greedy decoder) and 935 ms on four threads. They used the loading entries that give wrong output, so they timed the work without the model working; the 8-bit convolutions then took the front end from 435 ms to 354 ms.
- **Its GPU did not pay:** it ran the float front end in 299 ms, no better than the CPU does now. `frontend.onnx` stays as the float reference.
- **Since those runs** the decoder's work on the clip is done once per clip instead of at every token (16 ms to 8 ms on this desktop; it was 65 to 73 ms on the phone), and the page runs the model in a worker with face tracking beside it. Neither is measured on the phone yet.
- Not measured: an iPhone.

To check the page without a phone, run headless Chrome as its own unit and read the result file:

```bash
systemd-run --user --unit=lipreading-chrome-test --property=MemoryMax=8G --property=RuntimeMaxSec=600 \
  google-chrome --headless=new --no-sandbox --disable-gpu --password-store=basic --use-mock-keychain \
  --user-data-dir="$(mktemp -d)" 'http://127.0.0.1:8471/?auto'
```

Without `--password-store=basic` Chrome waits three minutes on this machine before it loads the page.

## Live page

`https://<machine's Tailscale name>:8453/live`, from the phone test's server; its name on the page is Lipreader. It reads lips with the exported model from the device's camera or from one face in a video file. The reading is done in the browser, and no sound is used: a video plays muted. Nothing leaves the device: the camera's picture, a video file, the mouth frames, the words and every number stay there, and the page fetches nothing but its own files ([as a public site](#as-a-public-site)).

- **Camera:** one button turns on the camera and loads the model (the same download and output checks as the speed test). Press Start and speak. Words appear in grey and turn black as they settle; a pause ends the paragraph. Stop ends the reading.
- **Video:** choose a file, or drop one anywhere on the page. A bar under the picture moves the video to any moment, by mouse, finger or arrow keys. Whenever the picture comes to rest (opened, moved, a reading over) the page marks every face in it; click one, and the video plays from there while that person's words are written beside it with the time they were said; a click on a paragraph's time moves the video back to that moment. A click on another face in the middle of a reading moves the reading to that face; a click on the face being read, or beside every face, stops it, as Stop does, and dragging the bar stops it and moves. The words so far always stay. The page knows the picked face from then on: when it leaves the picture, as at every cut to another shot, the video plays on with the reading at rest, and the reading goes on when that face is back, wherever in the picture it then is ([below](#one-person-through-a-whole-video)). The video waits whenever reading falls behind, so no frame is skipped on a slow device. The bar is the page's own because the video element's controls would lie under the layer the faces are clicked on.

Three threads share the work:

- **The page (`live.html`)** takes each picture the camera or the video shows and puts it on the model's grid of 25 frames a second: a picture fills every place up to the one nearest its time that the picture before did not, by the wall clock for a camera and by the video's own clock for a file. What the model reads is cut into stretches: a second without the face ends one, so its words settle at once and what follows is read afresh under its own time; a shorter gap is filled with the frame after it, so the words keep their pace. Until 2026-12-01 a picture's time was cut off to a place, not rounded; a video's times are not whole in milliseconds (frame 201 of a 25-a-second video is at 8039.999… ms), so one frame in fifty of such a video landed a place early, was dropped, and the next one filled two places.
- **The eyes (`eyes.js`, `mouth.js`, `person.js`), a worker,** find the face and cut the mouth out as `backend/preprocessing.py` does, with MediaPipe's face landmarks in place of FAN: on every third picture the eye corners and the point under the nose, averaged over the last four fixes, set the turn, scale and shift onto the average face; every picture is drawn through that onto the 88×88 square around the mouth, made grey, shrunk to the model's frame size the way `training.model.shrink` does, and normalized. The app averages landmarks over the next 12 frames; a live page cannot see ahead, so it averages the last 12. A face much smaller than the picture is looked for in a square three faces wide around where it was, because MediaPipe misses faces that fill little of what it is shown; for the same reason the faces to pick from are searched for in the whole picture and then in squares of it. A face a person picked in a video is always looked for in its square, whatever its size: the tracker gives one face, and of a whole picture with two large faces that was the other one, so the picked face was lost at once. The square is shown at the picture's own scale (enlarged to 256 pixels when smaller, shrunk to 768 when larger), so the points are as exact as from the whole picture. In a video the eyes also tell the picked face from every other, which the next section is about.
- **The model (`live.js`, `reading.js`), a worker,** reads the frames as they arrive.

**How it reads (`reading.js`).** The words are the CTC head's, not the decoder's: wherever the head's likeliest output is a piece and not the piece before. Each read runs the front end on the new frames and the encoder on everything not settled yet.

- **Nobody speaking:** the head is blank, nothing is written, and all but the last 20 frames are let go.
- **A pause** of 30 frames after the last piece ends the paragraph.
- **Settling:** a word stays unsettled, and is read again with all that follows, for as long as the device can afford; then everything up to the start of a word is settled and not read again, except as context. The unsettled span is 15 frames divided by the device's speed (seconds of work per second of video): 6 seconds on a desktop, about one on a phone.
- **Pace:** a read starts only when the video that arrived since the last one pays for it at 90% of real time, so a device never falls further behind; whatever it can afford beyond the unsettled frames goes to up to 3 seconds of settled frames before them, as context.
- **The last read,** at Stop or the video's end, takes all 3 seconds of context whatever arrived since the read before, because its words are final. Until 2026-12-01 it took only what the new frames paid for: when the end came just after a read, none, and it read the last 6 seconds again with nothing before them. On a 24-second test clip that lost the last 15 to 17 words in 4 of the 7 runs whose reads were logged (51 to 56 words where the others had 69 to 74); see the next point.
- **The model can read a stretch as blank that it reads well with more video before it.** On that clip, the last 6 seconds give 30 word pieces when the read begins 2 seconds or more before them, and 0 to 10 when it begins within a second and a half; the float files do the same (30 against 0), so it is the model and not the 8-bit conversion. Shifting the frames' brightness or contrast changes nothing, and frames of the same clip that differ by a re-encoding (0.06 of a grey level's spread) do not show it at all. So it depends on the exact frames and on where a read begins.
- **A read that loses speech the read before found is not believed** (since 2026-12-01). The blank reads are not only the last one's: that afternoon, with this machine busy, 6 of 16 readings of the clip in a fresh page gave 47 to 60 words where the others gave 68 to 74. In one whose reads were logged, the read of frames 200 to 384 held 36 words of the paragraph and the next, of frames 204 to 396, only 22: it read the four seconds after them as blank, which looked like a pause, so the paragraph was closed there and the words after it, found by the read before, were dropped. Now a read that has lost four or more of the pieces the read before left unsettled, and a quarter of them (not counting its last 20 frames, where pieces still come and go), changes nothing: the words stay as they were, and the next read, which takes all its context so that it begins elsewhere, decides. A second read that has lost them too is believed, so a real change still gets through one read later. After the change, 8 readings in fresh pages gave 70 to 74 words; the blank read came in 4 of them and was caught each time. On the held-out streams below the rule is all but silent and changes nothing at a desktop's or a phone's pace (1 read of 3,641 doubted, none of 1,023); at a laptop's it doubts 10 of 2,680 and leaves 21 fewer words out. **It cannot help a slow device much:** a phone reads most frames once, so when a read comes back blank on new frames there is no earlier read to hold it against, and it looks like a pause.

**Why not the decoder.** `LipReader.search` writes a sentence for any video. On 120 held-out clips (not among the 600 above; the decoder gets 36.7% of their words wrong, the CTC head 38.4%):

| Video | Decoder, as the page first read | CTC head |
| --- | --- | --- |
| The clip as it is | 36.7% | 38.4% |
| A still mouth for 2 s after it | 88.0%, a repeated phrase in 21 clips | 41.3%, none |
| A still mouth for 2 s before and after | 110.5%, in 28 clips | 42.5%, none |
| A still mouth alone, 4 s | 10 words a clip | no words |
| Every other frame missing (the first 60 of the clips, 32.4% and 35.9% as they are) | 53.1% | 53.0% |

- **Quiet video:** on the four local recordings of a quiet face (two still, two with the head moving) the decoder wrote 24 to 28 words each and the CTC head none; on the four of speech the head marks one stretch, from the first word to the last.
- **The price:** read whole, the CTC head gets 33.5% of words wrong on the 600 held-out clips where the decoder gets 31.5%.
- **Tried and not kept:** giving the decoder only the encoder's states where the head found speech (with a still mouth after the speech it runs on to its limit: 185%); scoring the decoder's candidates with the head while they grow (a few invented pieces cost little over many quiet frames: 77% with 2 s of still mouth after, where the plain search gets 80% on those 60 clips); reading each stretch of speech again by itself with the decoder (36.5% to 40.2% across the rows above, the best accuracy, but two reads of every frame); telling speech from quiet by how much the mouth frames change (camera noise changes them as much as lips do).

**What a device can afford** decides the rest. The phone above needs about 0.7 s for one read of a second of video, so it can read each frame once and little more. The page as first built read the whole utterance again at every pass and cut it only at 16 seconds. Cashel's phone run of it on 2026-11-30, a minute of talking without pressing Stop: each read of 16 seconds took 10 to 17 s (the encoder 8 to 9 s, the decoder up to 5 s on run-on text), the last words came 34 s after Stop, and the page's thread, busy with face tracking and cutting, handled only 9 to 14 camera pictures a second. That last number matters most for accuracy: see the table's last row.

Measured 2026-11-30 with `reading.js` itself in ONNX Runtime Web under Node, on the same 120 clips, the frames arriving at the pace of the video and every read taking as long as it would on the device (per second of video: 0.1 s for a desktop, 0.67 s for the phone, and 0.26 s as a laptop between them):

| Device | The clip by itself | Five clips with 1.8 s of still mouth between | Words appear after they are said | Work per second of video |
| --- | --- | --- | --- | --- |
| Desktop | 41.2% | 44.7% | 0.6 s (median) to 2.1 s | 0.4 to 0.5 s; 0.25 s when quiet |
| Laptop | 42.8% | 45.3% | 1.4 to 2.8 s | 0.8 s |
| Phone | 40.8% | 44.9% | 2.7 s to 7.1 s | 0.9 s, also when quiet |

- **No words on quiet video and no repeated phrases:** the 20 still-mouth streams and the four quiet recordings got no words on any device; at most one of the 120 clips had a phrase twice.
- **Reading as it arrives costs about 3 points** against the head's own 38.4% on whole clips, and 4 to 6 against the decoder's 36.7%, which only holds when nothing but the speech is in the video. An earlier rule that settled every word a second after it was said cost 5 to 15.
- **The phone stays busy** even when nobody speaks: it has nothing cheap to tell quiet from speech with, so it reads everything once. The app's speaking detector (Light-ASD) is the piece that would let a phone read only speech; it is not in the page.

### As a public site

Since 2026-12-02 the page is made to be put on a website as it is. It needs no server of its own and sends nothing.

**What comparable pages do.** Pages that run a model in the browser (Whisper with transformers.js, WebLLM) are plain files, fetch the model once and keep it in the browser's cache storage, show how far the download is, and never send what a person gives them. Pages on GitHub Pages that need several threads get them through a service worker (`coi-serviceworker`). The page does the same, with the model beside it instead of on a model host.

- **Nothing leaves the device.** No request carries anything: the page, its workers and its service worker only fetch the site's own files, and `tests/test_phone_test.py` holds every file of the site to that. The browser is held to it too: the page carries a Content-Security-Policy that allows nothing but the site's own files, because a host can add to a page on its way out ([published](#published)). Until then the page posted read times and the browser's name after each paragraph, and took links, which the server fetched with yt-dlp and converted. A page cannot read a video from another site unless that site allows it, and video sites do not, so every page that takes their links has a server download them; with everything on the device there are no links. The speed test still posts its numbers.
- **Plain files.** `build.py` writes the whole site to a folder: `index.html` (the live page), its scripts, the model, and the runtimes. 490 MB.

  ```bash
  python3 training/phone_test/build.py --model data/train/exports/flare-18-res48 --runtime data/train/ort-web --out data/train/site
  ```

- **No file over 100 MB.** GitHub takes none, and the encoder is 344 MB. The six large files (the model's four, face recognition, the video converter) are cut into parts of 48 MB, named after their contents (the first 20 hex digits of their SHA-256), and `files.json` lists each file's size and parts. `loader.js` puts a file together from its parts and keeps each part in the browser's cache storage. So a download that broke off goes on at the part it stopped in, and a new version of the page fetches only the parts that changed. Before, a file was kept under its date and size, which the page asked the server for each time; on a host of plain files every file's date changes with every publication, so each change to the page would have had everyone fetch the model again.
- **Several threads without the host's headers.** A browser gives a page several CPU threads only when its host sends `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`, and a host of plain files sends neither. `sw.js`, a service worker, passes on everything the page fetches with those two headers added; `isolate.js` sets it up on the first visit and loads the page once more to come through it. The phone test's server no longer sends the headers either, so it is this way that is tested. The service worker also asks the host for each file anew (`cache: 'no-cache'`), and the host answers "unchanged" when it is: left to itself a browser keeps a script as long as the host allows and would run a changed page with the old ones. A browser that gives a page no service worker (some private windows) reads on one thread.
- **What a person gets.** The picture's place says how to begin and how much the first use downloads, or that it is on the device already. Getting ready shows a bar with the megabytes. A camera can be chosen when there are several, and the space bar starts and stops. A video file can be dropped anywhere. The transcript has Copy, Save (a text file named after the video, written by the browser) and Clear, and stays at its newest words unless the person scrolled up. "On this device" at the foot says what the page keeps there, removes it on request, and shows the speed of the last reading. What fails is said in a person's words with a way to start over: a blocked camera, a browser too old. The palette is cashel.dev's, light or dark by the choice saved on that site, else by the device, and the layout fits a phone.

**Checked 2026-12-02** in headless Chrome 154 on this desktop, with mouse, touch and key events sent as a person's would be, on a public-domain video (a 1985 presidential radio address from Wikimedia Commons):

- **The built folder from a bare static server** (`python3 -m http.server`, no headers of its own) under `/lipreading/`: the page loads twice on the first visit and then has four threads; the model comes down in its parts (391 MB) and passes its output check; a camera reading fills 367 places with 367 pictures and loses none; an AVI is converted on the device and read to its end, 601 pictures on 601 places.
- **Chrome's own log of every request** over that visit: the 56 the page and its workers made are all `GET` to the site's host. (The browser's own services, its updater among them, made 71 more to Google; those are not the page's.)
- **Camera:** the space bar starts a reading and the button stops it; the words settle from grey to black.
- **Video:** a file dropped on the page opens; a click on the face reads it; at the cut to black the page says the face is out of the picture since 0:12 and reads on at 0:15 by itself; a click on a paragraph's time (0:15) moves the video to 15.05 s; Copy puts the five timed lines on the clipboard and Save writes the same text as `cut.txt`; Clear empties the panel.
- **Kinds of file:** H.264 opens at once; H.265, H.265 in HLG and FLV are converted or repackaged on the device; a sound file and a text file are refused with the reason, and the page is ready for another.
- **A phone-sized screen with touch** (390 wide, dark palette, an upright phone video): nothing is wider than the screen; a tap on the face reads it and a tap on it again stops.
- **The speed test** runs both turns through the same parts and service worker and posts its numbers. Its first run could not post them: the service worker passed on the server's empty answer (204) with a body, which a browser refuses.
- **Not checked:** a phone, Safari and Firefox. (GitHub Pages itself came later the same day: [published](#published).)

**What a public copy has to respect.** onnxruntime-web is MIT, MediaPipe and SFace Apache 2.0, and `@ffmpeg/core` GPL: the page's foot links each, and for ffmpeg the link is to its source. The model was trained on video from YouTube that carries no licence ([Data](#data)) to reproduce FLARE's encoder, so it is a research prototype, and the page says so. GitHub Pages allows a site of 1 GB and about 100 GB of traffic a month, which is some 250 first visits.

#### Published

Since 2026-12-02 the page is public at `https://cashel.dev/lipreader/`, under the name Lipreader. cashel.dev is GitHub Pages behind Cloudflare, and a repository named `X` there is served at `cashel.dev/X/`.

The site has a repository of its own, `CashelF/lipreader`, checked out at `~/projects/lipreader`; GitHub Pages serves its `main` branch as it is. It is not a branch of this repository because the model would make this one some 500 times larger for everyone who clones it, and models and built files stay out of this repository's Git. To publish a change, build into that checkout, commit and push:

```bash
python3 training/phone_test/build.py --model data/train/exports/flare-18-res48 --runtime data/train/ort-web --out ~/projects/lipreader
git -C ~/projects/lipreader add -A && git -C ~/projects/lipreader commit -m "<what changed>" && git -C ~/projects/lipreader push
```

GitHub builds the site in about a minute, and the host may serve the files from before for ten minutes more.

That repository's README is `.github/README.md`: GitHub shows it on the repository's front page, and `build.py`, which replaces everything else in the folder, leaves entries that start with a dot.

**What the host does that the test server did not.**

- **It adds a script to every page.** Cloudflare puts its visit statistics (`static.cloudflareinsights.com/beacon.min.js`) into each page of cashel.dev on the way out, and the script posts the page's address and load times to `/cdn-cgi/rum`. Chrome's log of the first visit there showed 3 fetches of it and 8 posts, on a page that says it sends nothing. So the page now tells the browser, in a `<meta>` Content-Security-Policy, to load and to ask for nothing that is not the site's own; the browser refuses the script and nothing is posted. The rest of cashel.dev keeps its statistics.
- **It lets a browser keep a script for four hours** (`max-age=14400`; the page itself ten minutes), where the test server allows no keeping at all. A fix would have reached a returning visitor's page before its scripts. Hence the service worker's asking anew, above.
- **It compresses what it sends:** a part of 48 MB arrives as about 37 MB.

**Checked there 2026-12-02**, headless Chrome 154 on this desktop, the same public-domain video:

- All 35 files arrive byte for byte as built.
- A first visit loads twice and then has four threads; the model comes down (391 MB) and passes its output check; a camera reading fills 225 places with 225 pictures and loses none; an AVI is converted on the device and read to its end, 601 pictures on 601 places; a visit after that downloads nothing.
- A phone-sized screen with touch, dark palette: nothing is wider than the screen; a tap on the face reads it and a tap on it again stops.
- Chrome's log of every request over such a visit: the 95 that the page, its workers and its service worker made are all `GET` to `cashel.dev`, and the browser reports Cloudflare's script as refused.
- **Not checked:** a phone, Safari and Firefox.

### One person through a whole video

Until 2026-12-02 a reading ended when the picked face left the picture, and a video's shots are short: Cashel's own try read 3.6 seconds of a 61-second video. Now the page knows the face it was shown and stays with that person to the end of the video: it waits while they are out of the picture and reads on when they are back, at whatever place and size.

**What comparable tools do.** The pipeline the talking-face datasets were built with (VoxCeleb, LRS), and what photo and video apps do to group pictures by person: find the cuts, follow each face within a shot, and compare shots with a face recognition model, which turns a face into a vector (here a print) that points the same way for two pictures of one person. The page does that as the video plays.

- **The model** is SFace from OpenCV's model zoo (`face_recognition_sface_2021dec.onnx`, 39 MB, Apache 2.0; a MobileFaceNet), run by ONNX Runtime Web on one thread inside the eyes' worker. It is downloaded with the first video and kept, as the lip model is; a camera never loads it. The face is turned and scaled so that the middles of the eyes, the tip of the nose and the corners of the mouth (MediaPipe's landmarks 33 and 133, 362 and 263, 1, 61, 291) lie where the model's makers put them on a 112×112 picture. The 8-bit file the zoo also has is four times smaller and four times slower (42 ms against 9 ms on one thread of this desktop), so the page uses the float one.
- **The print never leaves the device.** It lives in the worker's memory and is dropped when another face is picked or the page is closed; nothing about it is posted.
- **Three looks, not one.** One print against one print tells most people apart and not all (numbers below), so a face is the person's when the prints of three looks at it, added up, are at least 0.45 like everything known of them (the cosine: 1 for the same print, about 0 for two people). It gets those three looks when the first is at least 0.3 like them. The prints of a round that is at least 0.55 like them are added to what is known, so the page knows them better the longer it reads, and a face let through by a hair does not change whom it is looking for.
- **Not anyone seen beside them.** A face in one picture with the person's is someone else for certain. Its print is kept (up to 40, none much like one already kept), and a face that is more like one of those than like the person is never theirs. That is what tells two people apart whom the model finds alike, once they have shared a picture. A face beside the person that is 0.6 or more like them is not kept: it may be their own, in a mirror or on a screen.
- **When the looks happen:** when the following starts (the pick, and every return), every two seconds after (16 fixes), and at once when the video seems to have been cut. Two signs of a cut: the frame of the mouth, cut the same way as the frame before it, differs from that one by more than 0.65 on average (in the model's units; speech and a moving head stay under that, another scene does not); or the face a fix finds has moved more than half its width since the last fix, or changed size by a third. On every picture with a fix the mouth is therefore cut twice, before the fix for this comparison and after it for the model.
- **Frames wait for the looks.** Until a round of looks has said whose the face is, its frames are held on the page; they are read when it says the person's, so nothing is lost at a return, and dropped when it says someone else's, so nothing of another person is read. A round that fails on a face that was theirs, with no cut, gets one more round before the person counts as away: a profile for a moment costs nothing.
- **Away:** a face that is not found has no frames. On every fifth picture the place where it was and every face in the picture (the same search that marks the faces to pick from) are looked at until one may be theirs. A camera's face keeps its place for a second when it is not found; a picked face first did too, and after two of fifteen cuts in one test, where the wall behind was as grey as the mouth had been, most of a second of wall was read.
- **The words** of a stretch settle a second after the face left, with the time they were said; what the person says after a return starts a new paragraph under its own time. A gap shorter than a second does not break the paragraph.

Checked 2026-12-01 and 02 in headless Chrome 154 on this desktop, with its graphics card (WebGL through Vulkan; with software WebGL a fix takes six times as long).

- **The model in a browser is the model:** for one fixed input the browser's print and the native runtime's are the same (cosine 1.000000). A print takes 30 ms here on one thread.
- **Photographs:** on the usual benchmark, 6,000 pairs of news photographs (Labeled Faces in the Wild), through the page's own code (MediaPipe's landmarks, the alignment above, the model in the browser), one look against one look at the makers' figure of 0.363 is right on 99.58% of the pairs; the makers report 99.60%. A face was not found in 4 of the 7,701 photographs.
- **Videos, one look against one look.** Five public videos fetched with yt-dlp (a film scene, a talk show, two news anchors, a 360×640 podcast clip, a dark scene in a car): every face of five frames a second, grouped into shots and the shots into people, the people checked by eye. At 0.363 the same person in another shot is turned away in 1% to 7% of pairs, and another person is let in in none of the pairs of three videos, 0.8% in the podcast clip and 9% in the car scene. In the podcast clip two different men are 0.31 alike in the median and 0.363 or more in 14% of their pairs. So one look is not enough.
- **Three looks against a person known by ten:** at 0.45 the same person is turned away in 0% to 3% of cases and another person let in in none in four of the videos (the largest likeness of another person: 0.31 to 0.44), and in 1.9% in the car scene. Faces seen together in one picture, different people for certain, are at most 0.29 alike this way in the public videos; in Cashel's own video (61 s, many people, counted and not looked at) 5% of them reach 0.45 and none 0.5, which is what the prints of people seen beside the person are kept for.
- **The page itself.** One person picked at a moment where they show, by a mouse click on their face, and the video played to its end. "In the picture" is by the grouping above, which sees a face in five frames a second and loses a head turned to the side; the page's own tracking holds such a head, so it reads more than that, and what it read besides was looked at on strips of the frames: the picked person in profile.

| Video | Person picked | From | In the picture after that | Read of it | Read of someone else | Found again | Time taken |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Film scene, two people in turn | the visitor | 0:16 | 53 s | 100% | 0.0 s | 12 times | 126 s for 125 s |
|  | the woman at the desk | 0:13 | 26 s | 96% | 0.0 s | 15 times | 129 s for 129 s |
| Talk show, a wide shot of both and close shots | the guest | 0:18 | 111 s | 95% | 0.0 s | 29 times | 222 s for 222 s |
|  | the host | 0:15 | 54 s | 100% | 0.0 s | 34 times | 224 s for 224 s |
| Two news anchors at one desk, both in most pictures | the woman | 0:04 | 74 s | 98% | 0.0 s | 6 times | 140 s for 140 s |
|  | the man | 0:05 | 69 s | 100% | 0.0 s | 15 times | 139 s for 139 s |
| Podcast clip, 360×640, several people | a woman | 0:28 | 31 s | 100% | 0.0 s | 4 times | 61 s for 61 s |
|  | a man in profile | 0:00 | 15 s | 100% | 0.0 s | 6 times | 90 s for 90 s |
| Dark scene in a car, two men in turn | the passenger | 1:04 | 48 s | 98% | 3.0 s | 11 times | 175 s for 175 s |
|  | the driver | 1:10 | 50 s | 97% | 0.0 s | 16 times | 169 s for 169 s |
| Cashel's own video, many people (counts only) | a face at 0:01 | 0:01 | 8 s | 92% | 0.0 s | 7 times | 59 s for 59 s |
|  | a face at 0:22 | 0:22 | 7 s | 97% | 3.2 s of a face 0.50 like it, not looked at | 4 times | 39 s for 39 s |

- **A return is read from its start:** over the 95 returns after a second or more away in these runs, the first frame read lies 0.0 s (median) and 0.16 s (90th percentile) after the moment the offline look first sees the person; one took over a second. The frames wait for the three looks and are then read.
- **Someone else was read in one video only,** the dark car scene: the passenger was read for 98% of his 48 seconds in the picture, and for 3.0 seconds of the 175 the driver was read as him (four moments between 3:23 and 3:52). The two men never share a picture, so the page has nothing to tell them apart by but the prints, and in that light the prints are poor.
- **Cashel's own video** (numbers only; none of its pictures was looked at): before, a face picked at 0:05 was read until it left at 0:10. Now a face picked at 0:01 is read in six shots (at 0:01, 0:19, 0:21, 0:23, 0:47 and 0:51), each 0.84 to 0.96 like it in the offline look, and a face picked at 0:22 in three shots up to 0:30 and then in one at 0:53 that is 0.50 like it, which may or may not be that person. Its shots last one to five seconds, which gives the reader little to go on: six to eight words for the first face's eight seconds.
- **The video keeps its pace:** every run took as long as the video does. A fix takes 26 to 78 ms in the median here and 110 to 170 ms at the 95th percentile, looks and searches included.
- **Camera mode is as it was:** 500 pictures on 500 places, none lost, Stop answered in 0.6 s, and the mouth shows before Start.
- **Two faces side by side** (the same speaker twice, from two moments of the public-domain video): the left one read for 12 s without a break, 300 frames of 300; a click on the right one moves the reading there; a click beside both stops.
- **A cut to black and back** (the public-domain test video): the page says since when the face is out of the picture, and reads on by itself three seconds later, with the times 0:15 and after on what follows.
- **Found on the way, a file the browser cannot decode from every moment:** the film scene as fetched (YouTube's own encoding of it) plays, and Chrome's decoder fails when it is moved to 0:17 (`PIPELINE_ERROR_DECODE`); the picture then stood still with no word of it. The page now says that the browser cannot decode the video from there. Encoded again, as a link's copy is, the file has no such moment.
- **Found on the way, one canvas for the search:** the search for every face in a picture made a new canvas for each of its four looks. That was nothing for a picture at rest and became twenty canvases a second while a person is away; in two of thirteen runs, both with the person away for most of the video, the test browser's graphics process died and the page saw no face from there on. That the canvases were the cause is not shown; the search now keeps one canvas, and the five runs repeated after that (ten minutes of video) had no such death. A browser that loses its graphics context still leaves the page blind without a word; that is not handled.
- **Limits.** People the model finds alike who never share a picture can be taken for one another for a moment, most in dark or small pictures. A face has to be found at all: MediaPipe loses faces turned far to the side, and what is said then is not read. While the person is away the video still plays at its own pace. A short shot gives the reader little context, whoever is in it.
- **Not checked:** a phone and Safari. A look costs what one run of a 39 MB model costs; the lip model takes five times as long on the Android phone as here, so a look should take about 150 ms there, which the video would wait for.

### Videos of any kind

A browser plays few kinds of video (in Chrome on Windows or Linux: H.264, VP8, VP9 and AV1, and H.265 only where the graphics hardware decodes it). So:

- **A file the browser plays** is read straight from the device and goes nowhere.
- **A file it cannot play** is made into one it can on the device, by `convert.js`, a worker that runs ffmpeg built for the browser (`@ffmpeg/core`, 32 MB, downloaded when first needed and kept). "Cannot play" is an error from the video element, a video that loads without a picture (of an H.265 file Chrome plays the sound alone), or one whose length the browser cannot tell, which the bar could not move through (the WebM a browser's own recorder writes). The quick way first: when the pictures are ones a browser may decode (H.264, H.265, VP8, VP9, AV1) and are whole frames, they are repackaged as they are into MP4 or WebM, which takes a moment. When that does not apply, or the browser cannot play the result either, the pictures are converted: decoded and encoded again as H.264 in MP4, without the sound, at the model's 25 frames a second, at most 1280 pixels on the longer side (the size the page hands face tracking anyway). Until 2026-12-01 such a file was sent to the server for that, and until 2026-12-02 the page also took a link, which the server fetched with yt-dlp and copied the same way ([as a public site](#as-a-public-site)).

The copy is made to look as the original would in a player: a rotated phone video is turned upright, a camcorder's interlaced frames are joined, pixels that are not square are made square, and high-dynamic-range video (HLG or PQ, what newer phones record) is brought to ordinary brightness first. Without that last step its greys come out flat; with it, an ordinary clip converted to HLG and to PQ and copied back matches the clip itself (42.6 and 42.9 dB in colour, where a plain H.265 re-encoding of it gets 44.2 dB).

**Converting on the device,** checked 2026-12-01 in headless Chrome 154 on this desktop (a 32-core Threadripper; the converter uses one thread):

- **Why one thread:** the build of `@ffmpeg/core` that uses several (`core-mt`) stopped at the first frame of every conversion tried and never came back.
- **Every kind above through the page:** H.264, VP9 in MKV, AV1, H.264 in 4:4:4 and in 10 bits, 60 frames a second and the rotated file are read from the file itself. H.264 in FLV and in a transport stream, and the WebM without its length, are repackaged in 0.3 to 0.5 s (61 s of 1280×720 among them). H.265, MPEG-4 in AVI, WMV, FLV, interlaced MPEG-2 and motion JPEG with wide pixels are converted in 2.4 to 4.7 s for 24 s of 654×480; H.265 in HLG and in PQ take 20 to 26 s, the float arithmetic of their brightness being the slow part. 61 s of 1280×720 H.265 take 20 s, and ten minutes of it 3.3 minutes, with the whole browser at 1.6 GB at most. A sound file, a cut-off MP4 and a text file are refused with ffmpeg's reason.
- **The copies are a desktop ffmpeg's copies:** each converted file against the copy this machine's own ffmpeg (n8.1) makes of it with the same filters is 44 to 50 dB alike (PSNR), HLG, PQ, the interlaced and the wide-pixel one included, with the same size, 25 frames a second and no sound.
- **The encoder's setting** is x264's fastest (`ultrafast`), half the time of `veryfast` here, in a file four times as large (20 MB a minute at 1280×720) whose pictures are no further from the original (53.3 dB against 51.3 dB at the same quality number).
- **On a phone, an estimate, not a measurement:** the model takes 5 times as long on the Android phone as on this desktop (650 ms against 126 ms a second of video, four threads), so converting 1280×720 H.265 should take about one and a half times the video's length there, and repackaging a few seconds. A phone's own recordings play in its own browser and need neither.
- **Limits:** the copy is held in the browser's memory, so a long video that needs converting may be more than a phone has; the converter itself stops at 2 GB. Not tried: a video longer than ten minutes, a phone, Safari.
- **Licence:** `@ffmpeg/core` is GPL (it contains x264). The repository does not hold it; a public site that serves it has to offer its source, which is the ffmpeg.wasm project's.

The checks below are from 2026-12-01, when a link and, at first, a file the browser could not play went through the server, and the page posted numbers back. Neither happens since 2026-12-02.

Cashel's first try of the video mode, 2026-12-01 in Chrome 158 on Windows: an MP4 was refused twice with "this browser cannot play that file". The page did not record the browser's reason then; it does now (`cause` in the result file). His next try that afternoon gave it: `DEMUXER_ERROR_COULD_NOT_OPEN`, so Chrome could not open the file at all, where an H.265 file would have loaded without a picture. The server's copy of that 63 MB, 61-second file took 16 s.

Checked 2026-12-01 with a 24-second part of a public-domain talking-head video (a 1985 presidential radio address from Wikimedia Commons), re-encoded into each kind:

- **The server alone, 20 kinds of file** (then also what a file went through; now only links do)**:** H.264, H.265, H.265 in HLG and in PQ, MPEG-4 in AVI, WMV, VP9 in MKV, ProRes, interlaced MPEG-2 in a transport stream, H.264 in 4:4:4 and in 10 bits, FLV, a rotated phone video, AV1, motion JPEG with an odd size and wide pixels, 60 frames a second, and 2560 pixels wide all give a copy of 600 or 601 frames with the same greys as the plain file's; a sound file, a cut-off MP4 and a text file are refused. A copy takes 1 to 2 s, 5 s for the 2560-wide one.
- **The page in headless Chrome 154:** H.264, VP9 in MKV, AV1 and the rotated file are read straight from the file; H.265 (sound only in this Chrome) and AVI (`DEMUXER_ERROR_COULD_NOT_OPEN`) go through the server. Every frame fills one place (600 pictures, 600 places), and each kind gives 70 to 74 words.
- **Links:** a 5-minute WebM on Wikimedia Commons is fetched and copied in 4 s; it opens on a title, so the page says there is no face; moved to 1:00 (from the test's script) and the button the page then had for finding faces pressed, the face is marked and its words come with times from 1:00. A YouTube link (given without `https://`) is fetched in 2 s. A page with no video and a Vimeo link are refused with the reason shown, and the page is ready for another video.
- **Not checked:** a phone, and a real phone recording in HLG (the test files were converted to it).

**Moving through a video.** Until 2026-12-01 a person could not: the video element's own controls lay under the layer the faces are clicked on, so a mouse never reached them, and only the faces of the opening picture could be picked. The check above had moved the video from its script, not with a mouse. Checked the same day in headless Chrome 154 with mouse and touch events sent to the page as a person's would be, on parts of the same public-domain video:

- **The bar:** dragged, clicked, and moved with the arrow keys, the video follows and the faces of the picture it stops on are marked; a new picture shows 30 ms after a move (at most 70 ms) and its faces 0.2 s after (at most 0.3 s), in a file and in a server copy of 5 minutes alike. After a fast drag the faces marked are those of the last picture. A click on a face right after letting go, before its box is there, still reads it.
- **Reading from any moment:** paragraphs carry the video's time from where the reading began. Dragging the bar in the middle of a reading ends it with its words kept; the end of the bar says the video is over and offers no face.
- **Two faces side by side** (two parts of the video next to each other in a 980×360 picture, the faces 100 and 140 pixels wide): the left one read, a click on the right one in the middle of the reading moves the reading there, a click beside both stops. Before the change to the eyes the left, smaller face was lost at 0:00: its square was too large to count as small, and of the whole picture the tracker gave the right face.
- **A picked face's frames are the same as before:** one face filling the picture, read by the page before and after the eyes looked for it in its square, gives frames that correlate 0.998 with no shift (two readings by the new page: 0.998), and a fix takes 36 ms either way.
- **A cut to black** in the middle of a reading stopped it a second later with "Lost the face"; dragged on to the next shot, its face was marked and read to the end. (Since 2026-12-02 the page waits through the black and reads on by itself: [above](#one-person-through-a-whole-video).)
- **A video that opens on black** says there is no face; dragged to the person, the face is marked.
- **A WebM without its length** goes through the server and can then be moved through.
- **The copy of Cashel's own video** (61 s, many shots; counts only were taken, no picture or word): the hosted page marks faces at 10 of 13 moments along the bar, none to four of them, and a face picked at 0:05 is read until it leaves at 0:10.
- **A phone-sized screen with touch** (360 wide, emulated): the bar is 262 pixels wide and follows a finger; a tap on a face reads it and a tap on it again stops.
- **Not checked:** a real phone, and Safari.

Checked 2026-11-30 in headless Chrome 154 on this machine, four threads:

- **Camera,** fed a local recording of a quiet face, then one of speech, then quiet again: no words during the quiet, grey words once the speech starts, the paragraph closed at the pause, nothing after it, and Stop answered in 0.25 s. Face tracking takes 38 ms a fix in the worker and the cut 0.3 ms; no picture was lost.
- **Video,** a file with a still portrait and that speech recording side by side: both faces are marked; the speaking one gives its words at 0:02, where the speech starts, and the portrait gives none. The portrait's face is small in the picture, and MediaPipe did not find it before the squares.
- **`mouth.js` against the app's crops** (measured before the eyes moved to a worker; the cutting code is the same): on the eight local example recordings the page's frames are within 0.6% of the app's scale and half a pixel (of 48) of its position, and match them at 0.98 to 0.99 for speech and stillness, 0.92 to 0.94 when the head moves.
- **Not measured on a phone since the rebuild.** Open there: whether the camera now holds 25 pictures a second with the eyes in a worker, and what the cut costs (it reads pixels back from the GPU).

`tests/test_live_page.py` holds the page's frame shrinking and alignment to the Python they copy and the reader's rules on a made-up model; it needs Node. To run the page without a camera, give Chrome a `.y4m` file as one (add `--remote-debugging-port` to press its buttons):

```bash
google-chrome --headless=new --password-store=basic --use-mock-keychain --user-data-dir="$(mktemp -d)" \
  --use-fake-ui-for-media-stream --use-fake-device-for-media-stream --use-file-for-fake-video-capture=clip.y4m \
  http://127.0.0.1:8471/live
```
