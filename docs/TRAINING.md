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
3. **A cheaper front end** (`train_frontend.py`): the front end learns to work from 64×64 frames instead of 88×88.
4. **Stage 2** (`train.py --init`, optional): everything behind the front end is trained together, starting from stage 1, to give what FLARE's whole encoder gave while still reading text. With `--keep-layers` it does so with fewer encoder layers. It has not paid off yet ([results](#results-so-far)), so the phone model below skips it.
5. **Export** (`export.py`): the files a browser runs, with 8-bit weights, and their word error rate.
6. **Phone test** (`phone_test/`): a page that times the exported model in a phone's browser.

**What did not work** (2026-11-27 and 28; logs in `data/train/archive/`): training on text alone, with or without audio targets (dev WER never under 100% in 2,800 video-hours); a small encoder trained from scratch to copy FLARE's output (40M model, best dev WER 74%); FLARE's first six layers frozen with a Conformer above them (146M, best 67%); six layers picked evenly from the 18 and trained from FLARE's weights; a per-layer target for each kept layer in stage 2 (no better than the final output alone); training all 18 layers in stage 2 (after its 2,400 video-hours, 29.7% dev WER and 29.7% on the 600 held-out clips, against stage 1's 28.8% and 28.9%); a text side twice as wide in stage 1 (`--dim 512`, 100M parameters in place of 26M: 28.2% dev and 28.5% held-out, a gain inside the noise for 74M more parameters); re-ranking the model's 20 best candidate sentences with a small language model (SmolLM2 135M and 360M, GPT-2, DistilGPT-2: 28.6–28.9% on 600 held-out clips against 28.8% without, because the right sentence is rarely among the candidates). The two from-scratch encoder runs also collapsed after about 88,000 steps at a learning rate of 4e-4 or more: their losses jumped back to the untrained level.

## Results so far

Measured 2026-11-28. Held-out WER is on VoxCeleb2 speakers that nothing here trained on (`vox2-test-000000`), from raw video with beam 5 (beam 10 scores the same). Every model read the same clips: the first 600, or the 159 shortest of those, which are harder. Dev WER is greedy decoding from saved features on the dev shards of both sources (FLARE trained on those clips).

| Model | Size | Held-out WER, 600 clips | Held-out WER, 159 shortest | Dev WER |
| --- | --- | --- | --- | --- |
| FLARE with its 7B LLM, lip stream only, beam 30 | 7.6B parameters | 23.7% (22–26%) | 29.5% (25–34%) | — |
| Stage 1: FLARE's whole encoder + text side | 355M | 28.9% (27–31%) | 34.5% (31–39%) | 28.8% |
| **The phone model:** stage 1 with the [64×64 front end](#a-cheaper-front-end), [exported](#export-for-the-browser) with 8-bit weights | 355M, 391 MB to download | 30.4% (29–32%) | — | — |
| The same in 32-bit floats | 355M, 1.4 GB | 29.9% (28–32%) | 36.0% (32–40%) | — |
| Stage 2, 12 layers kept (0 1 5 6 7 9 11 12 13 14 15 17) | 250M | — | 43.5% (40–48%) | 38.6% |
| Stage 2, 9 layers kept (0 6 7 9 11 12 13 15 17) | 198M | — | 51.4% (47–56%) | 47.9% |

- **Taking out the language model costs about 5 points.** 28.9% against 23.7% on the same 600 clips is 22% more errors, in a model 20 times smaller. The FLARE paper reports the same relative gap between its own small decoder and the LLM (15.9% against 13.2% on LRS3).
- **The 64×64 front end costs 1 point and 8-bit weights half a point**, so the phone model is 6.7 points behind FLARE.
- **Dropping layers costs accuracy and saves little.** After a full 2,400-hour stage 2, 12 of the 18 layers score 43.5% where all 18 score 34.5%, and 9 score 51.4%. A layer is 17M parameters but about 3% of the compute.
- **Compute is in the front end.** Per second of video, in 32-bit floats through ONNX Runtime Web on one CPU thread of this machine: front end 508 ms at 88×88, 301 ms at 64×64, 204 ms at 48×48; one FLARE layer 19 ms; one text-side layer 2 ms. On the GPU the front end is 63% of the encoder side.
- **8-bit weights are required in a browser.** They run faster than floats (444 ms against 711 ms per second of video on one thread) and need 0.7 GB of memory where floats need 4 GB.
- **It runs in a browser faster than real time.** The phone model reads a second of video in 0.44 s on one CPU thread of this desktop and 0.18 s on four ([measured in Chrome](#export-for-the-browser)).
- **On a real phone it fits and is just faster than real time:** 0.86 s per second of video on four threads of an Android phone ([the phone test](#phone-test)). That leaves no room for face tracking beside it, so speed on the phone is the next thing to improve.

## Extract features

FLARE runs once over every clip and saves what training reads:

```bash
.venv-model/bin/python training/extract_features.py --output data/train/features \
  --shards "data/train/lips/avyt-talking-*.tar" "data/train/avyt/vox2/vox2-dev-*.tar"
```

- **Output:** one folder per clip shard, plus `encoder.pt` (FLARE's encoder weights, which every model starts from). For every video frame it holds FLARE's lip front-end output (`front.npy`, the small model's input) and FLARE's encoder output (`teacher.npy`, its target), each 768 values standardized per frame and stored as int8. `index.json` lists each clip's key, transcript and frame count. `frontend.pt` holds the front end's weights and frame size, which every trained checkpoint keeps.
- **With `--frontend data/train/frontends/res64/frontend.pt`** the stored input comes from that [cheaper front end](#a-cheaper-front-end) at its frame size, into a second features folder; the target is still FLARE's output at full size. Stage 2 on that folder trains the model behind the front end it will ship with.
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
.venv-model/bin/python training/train_frontend.py --resolution 64 --hours 600 --features data/train/features \
  --clips "data/train/lips/avyt-talking-*.tar" "data/train/avyt/vox2/vox2-dev-*.tar" \
  --dev data/train/lips/avyt-talking-000000.tar data/train/avyt/vox2/vox2-dev-000000.tar \
  --vocabulary data/train/vocabulary/unigram1000.model --output data/train/frontends/res64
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
| 64×64 (the phone model) | 30.4% (29–32%) | 184 ms | 105 ms |
| 48×48 | 32.1% (30–34%) | 151 ms | 75 ms |
| 40×40 | 35.1% (33–37%) | 130 ms | 54 ms |

So 48×48 buys 18% of the time for 1.7 points, and 40×40 costs too much. `data/train/exports/flare-18-res48` holds the 48×48 export for a phone that needs the time.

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
  --checkpoint data/train/runs/flare-18/best.pt --frontend data/train/frontends/res64/frontend.pt \
  --output data/train/exports/flare-18-res64 \
  --vocabulary data/train/vocabulary/unigram1000.model --shards data/train/avyt/vox2/vox2-test-000000.tar
```

The export packages live in a folder of their own: the app runs from the model environment, and nothing is added to its pinned packages.

- **`frontend-int8.ort`** (19 MB) and **`encoder-int8.ort`** (344 MB): what a phone's CPU runs. The first turns video at the front end's frame size into one feature vector per frame; the second turns those into the text side's states and CTC scores. Every product with a stored weight matrix runs in 8-bit integers (ONNX Runtime's dynamic quantization of `MatMul`); convolutions and attention's products of two activations stay in floats.
- **`frontend.onnx`** (57 MB): the front end in floats, for a browser GPU (WebGPU). It is over half of the CPU's work and all convolutions, so it is the part worth moving.
- **`decoder.onnx`** (28 MB): states and the tokens so far to the next token's scores.
- **`encoder.onnx`** (1.3 GB): the float reference the 8-bit encoder is checked against. Not for a phone.
- **`export.json`:** sizes and, with `--shards`, held-out WER through PyTorch, the float graphs and the 8-bit graphs. Measured for the model above with `--limit 600`: 29.9%, 29.9% and 30.4%.
- **Loading it:** the 8-bit files are already optimized and in ONNX Runtime's own format, so the browser can use their weights in place. Create each session with `graphOptimizationLevel: 'disabled'` and the session entries `use_ort_model_bytes_directly` and `use_ort_model_bytes_for_initializers` set to `'1'`, as `training/phone_test/index.html` does. That took memory from 1.0 GB to 0.7 GB.
- **Left to the app:** the graph takes frames already cut to the centre 88×88 of the mouth crop, resized to the front end's frame size and normalized (`training.data.prepare`, `training.model.shrink`), and the page decodes greedily where `evaluate.py` uses beam search.

Measured 2026-11-28 in Chrome 154 on this machine (ONNX Runtime Web 1.22.0, WebAssembly), for the phone model: front end, encoder, and the decoder keeping 3 candidates.

| CPU threads | Per second of video | Front end | Encoder | Decoder |
| --- | --- | --- | --- | --- |
| 2 | 277 ms | 142 ms | 107 ms | 28 ms |
| 4 | 184 ms | 105 ms | 62 ms | 17 ms |
| 8 | 161 ms | 94 ms | 49 ms | 18 ms |

On one thread it takes about 440 ms; in floats 711 ms and 4 GB of memory, so the 8-bit files are the only ones a phone can run.

**Why the front end gains so little from more threads.** Its depthwise convolutions run on one thread however many are available (39 ms for one of them at 100 frames, on one thread or four), and they are a third of the front end's time on four threads. Two rewrites were tried on 2026-11-28 and not kept:

- The patch convolutions written as matrix products: 9% faster on one thread, no faster on four.
- The depthwise convolutions in 8 bits, calibrated on dev clips: the front end 17% faster on four threads, but its features drift (cosine to the float front end 0.995, against 0.999 for the export as it is) and the export would need video to calibrate on.

A phone's GPU runs convolutions in parallel by nature, which is why `frontend.onnx` exists.

## Phone test

```bash
mkdir -p data/train/ort-web && (cd data/train/ort-web && for file in ort.webgpu.min.js ort-wasm-simd-threaded.jsep.mjs ort-wasm-simd-threaded.jsep.wasm; do
  curl -sSO "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/$file"; done)
systemd-run --user --unit=lipreading-phone-test --property=WorkingDirectory="$PWD" \
  python3 training/phone_test/server.py --model data/train/exports/flare-18-res64 --runtime data/train/ort-web
tailscale serve --bg --https=8453 http://127.0.0.1:8471
```

Open `https://<machine's Tailscale name>:8453` on a phone in the tailnet and press Start. The page downloads the exported model once and keeps it in the browser's storage, then reads four seconds of made-up video with 4, 2 and 8 CPU threads, reloading itself for each because the runtime fixes the thread count when it starts. Last, if the browser offers a real GPU, it times the float front end there. The decoder is timed keeping 3 candidates, as a phone would run it. It says whether the best combination was faster than real time and posts each timing back; the server appends them to `phone-results.jsonl` in the export folder. No camera is used and nothing but timings and the browser's name is recorded. `?threads=1` times one thread count only, and `?auto` starts without the button.

Measured 2026-11-28, the phone model, four CPU threads:

| Device | Per second of video | Loading the model |
| --- | --- | --- |
| An Android phone: Chrome 158, 8 cores, 8 GB of memory or more | 863 ms | 13 s |
| This desktop: Chrome 154 | 182 ms | 0.8 s |

The phone ran it without running out of memory and is 4.7 times slower than the desktop. That run was before the page tried other thread counts or the GPU. Not measured: an iPhone.

The GPU step has only been checked for correctness here: headless Chrome on this machine offers a software stand-in for a GPU, on which the front end gives the same features as on the CPU and takes 9.7 s per second of video. The page skips such stand-ins.

To check the page without a phone, run headless Chrome as its own unit and read the result file:

```bash
systemd-run --user --unit=lipreading-chrome-test --property=MemoryMax=8G --property=RuntimeMaxSec=600 \
  google-chrome --headless=new --no-sandbox --disable-gpu --password-store=basic --use-mock-keychain \
  --user-data-dir="$(mktemp -d)" 'http://127.0.0.1:8471/?auto'
```

Without `--password-store=basic` Chrome waits three minutes on this machine before it loads the page.
