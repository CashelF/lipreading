# Plan: a phone-sized lipreader

Status (2026-11-30): **done: the training pipeline works end to end and its output runs in real time in a phone browser beside face tracking.** It turns FLARE into a 355M-parameter model without the LLM, a 391 MB download. On 600 held-out clips FLARE gets 23.7% of words wrong and the phone model, which reads 48×48 frames, 32.0%; the same model reading 64×64 frames gets 30.6% and is kept for faster devices. An Android phone runs the phone model at 0.66 s per second of video on four CPU threads with face tracking keeping up beside it ([the phone test](TRAINING.md#phone-test)). Cashel called the pipeline done with that on 2026-11-30. A [test page](TRAINING.md#live-page) reads lips with it in the browser, from a camera or from a face in a video: a file of any kind, or a link. Open if the work resumes: an iPhone, the gap to FLARE, and putting it in the app. Nothing here is in the live app.

**What "usable" means here, and where it stands** (bar set 2026-11-28, since none was given):

| Requirement | Status |
| --- | --- |
| The whole pipeline trains from public clips on one GPU | Met: about 8 GPU-hours for 2,400 hours of video (`training/run_pilot.sh`) |
| Its output loads in a phone browser and computes correctly | Met on an Android phone with 8 GB: about 1.1 GB once loaded, output matching the reference at 0.998. Not tested on an iPhone |
| Faster than real time on a phone's CPU | Met on that phone, four threads, the decoder keeping 3 candidates: 0.77 s per second of video reading 64×64 frames, 0.64 s reading 48×48 |
| Keeps up with face tracking running beside it | Met on that phone with the 48×48 export: the model at 0.66 s per second of video while every frame is handled and the face is found 8 times a second. With the 64×64 export the model took 0.92 s with landmarks running on every frame, which is more than an app needs; under the lighter load it is not measured. Tried for speed there without gain: any thread count but four, its GPU for the front end, a runtime built with relaxed SIMD; its browser offers no WebNN |
| Accuracy | 32.0% for the phone model and 30.6% for the 64×64 one, against FLARE's 23.7%. Cashel chose on 2026-11-28 to stay at 2,400 hours of video, and on 2026-11-30 the 48×48 model for phones |

Goal: run lipreading in a phone browser in real time, with word accuracy equal to FLARE-LLM Large or slightly worse, measured on held-out video (see Phases).

## Approach

Take FLARE apart and cut it down ([TRAINING.md](TRAINING.md#how-it-learns)). Replace its 7B language model with a 26M text side trained on its encoder's output, then shrink the rest starting from FLARE's own weights: a front end that works from smaller frames, fewer encoder layers, 8-bit weights. Don't scale FLARE up, and don't train any part of the encoder from scratch.

- **From scratch was tried first and did not start.** Three runs on 2026-11-27 (text only; a long short-clip stage; audio targets) never got dev WER under 100% in up to 2,800 video-hours. FLARE's own encoder took 800,000 pretraining steps to learn to tell mouth shapes apart.
- **FLARE is a strong teacher on this data.** Lip stream only, it scored 31% WER on held-out VoxCeleb2 speakers and 10% on clips from its own training set (60 clips each, beam 5). The student sees the same video, so everything in the teacher's features is visible to it.
- **The LLM is left out.** About 95% of FLARE's parameters are its 7B Qwen decoder, which mostly supplies language knowledge. In the FLARE paper the same 342M visual model scores 15.9% LRS3 WER with a small 58M decoder and 13.2% with Qwen, so the LLM is worth under 3 points.
- **Labels come from audio**, already made for the pilot's data. For new video, Whisper transcribes the soundtrack. At run time the app still never uses audio.
- **FLARE can't label at scale.** It took 2.9 s of GPU time to decode a 4 s clip (beam 30), so labelling 10k hours with it would take about 7,200 GPU-hours. Its encoder features need no language-model decoding and cost about 1 GPU-hour per 1,000 hours of video.

Pipeline: video → mouth crops as FLARE's lip stream expects them (96×96, aligned as in `backend/preprocessing.py`) → Whisper labels → FLARE features, once → training from features → int8 export → WebGPU in the browser.

## Measured costs on this machine

All throughput numbers below come from this machine: an RTX PRO 6000 Blackwell (96 GB) and a 32-core Threadripper 9970X.

| Step | Measured | Per 10k hours of video |
| --- | --- | --- |
| Whisper large-v3 labels (batched, word timestamps) | 237× real time on 1 h of LibriSpeech audio | ~42 GPU-hours (~2 days locally) |
| MediaPipe face landmarks (CPU) | 150 fps per process; 1,620 fps with 32 processes | ~155 hours locally (~6.5 days) or ~1,700 vCPU-hours in the cloud (~$50–100) |
| FLARE features, once per clip (`extract_features.py`) | ~1,000× real time | ~10 GPU-hours |
| Training the 40M model from saved features | ~4,000 video-hours per GPU-hour, 4 GiB of GPU memory | ~2.5 GPU-hours per pass |
| Training the same model from video with FLARE in the loop (not used) | ~500 video-hours per GPU-hour | ~20 GPU-hours per pass |
| Storage of mouth clips | 46 MB per video-hour | ~0.4 TB |
| Storage of features | 131 MB per video-hour | ~1.3 TB |

See [Is this machine enough?](#is-this-machine-enough) for run lengths and rental cost.

**Browser compute:** the phone model, on the CPU through ONNX Runtime Web in Chrome on this desktop, needs 378 ms per second of video on one thread, 226 ms on two and 117 ms on four, and about 1.1 GB of memory ([details](TRAINING.md#export-for-the-browser)). An Android phone (8 cores, Adreno 7xx GPU, 8 GB or more) needs 769 ms on four threads: 333 ms front end, 396 ms encoder, 40 ms decoder ([the phone test](TRAINING.md#phone-test)). Not measured: an iPhone, where the browser's memory limit is the risk.

## Is this machine enough?

Yes, for everything up to and including a 10,000-hour run. Saving FLARE's features once is what changed this: a training pass no longer decodes video or runs a large model.

- **Pilot** (2,400 hours × 20 passes, about 48,000 video-hours): about 2.5 hours to extract features and about 12 hours to train, on this GPU.
- **One full-size run** (10,000 hours × 30 passes, about 300,000 video-hours): about 10 GPU-hours of extraction and about 75 of training. That is 3 to 4 days on this machine alone. Several runs in parallel fit on the one card, at 4 GiB each.
- **What a 10,000-hour run still needs:** the data. Downloading and cropping 7,600 more hours is CPU and network work (about 5 days of face tracking on this machine's 32 cores, by the MediaPipe measurement above). Their clips and features take about 1.35 TB, against about 1.3 TB free once the pilot's features are written, so finished clip shards have to move to object storage.
- **Rented GPUs** would only buy speed: 8 GPUs would cut a full-size run from days to hours, for a few hundred dollars. The earlier estimate of about 2,700 GPU-hours ($7k) was for training from scratch and no longer applies.

These figures are measured speeds. What accuracy the small model reaches is not known until the pilot finishes.

**Storage.** Never keep source video: convert each file as it downloads and delete it. The machine has a 4 TB disk; move finished clip shards to object storage once their features are extracted if free space drops below about 500 GB.

## Training data

Surveyed 2026-11-26. Hours are English speech unless noted. "Checked" means the files or links were opened from this machine that day.

### Ready to download (real video files)

| Source | Hours | What it is | Terms | Checked |
| --- | --- | --- | --- | --- |
| [AVYT](https://huggingface.co/datasets/nguyenvulebinh/AVYT) `avyt/talking-train` | ~1,450 | 96×96 colour mouth clips at 25 fps with audio and transcripts, cut from in-the-wild YouTube. FLARE trained on this set. | No license stated; source videos belong to their uploaders | Ungated; 544 GB; a shard opened and played |
| Same repo, `vox2/` | ~1,100–1,300 | VoxCeleb2 (celebrity interviews) English clips in the same format | As above | Ungated; 64 GB; a shard opened |
| [Seamless Interaction](https://huggingface.co/datasets/facebook/seamless-interaction) (Meta) | ~7,000 on camera, roughly half of it speech | 4,000+ recruited participants in two-person conversations. One 1080p–4K full-body video per person, with word-timed transcripts. Faces are 160–600 px wide. | CC BY-NC 4.0 | Ungated; video and transcript fetch per file; ~17 TB of video, so crop while streaming |
| [AVSpeech mirror](https://huggingface.co/datasets/ProgramComputer/avspeech-visual-audio) | ~1,550 (4,700 all languages) | YouTube clips, 3–10 s each; no transcripts | Gated (auto-approve); no license stated | Listing only; 2.9 TB |
| [LRS3 mirror](https://huggingface.co/datasets/TheNHz/ellipsis-lrs3-raw) | ~430 | TED talks with human transcripts. The official Oxford download is gone (page 404; the KAIST mirror says downloads ended). | Gated (auto-approve); unofficial and about 13% of clips missing | Listing only; 150 GB |

### YouTube lists (ids, timestamps and labels; the video must be fetched from YouTube)

| Source | Hours | Notes |
| --- | --- | --- |
| [MultiVSR](https://huggingface.co/datasets/sindhuhegde/multivsr) (Oxford, 2025) | 5,859 (12k all languages) | Full videos behind the AVSpeech ids, filtered to a visible, in-sync speaker, with Whisper large-v3 word timings. Annotations are MIT. 284 of 300 sampled English videos still exist (95%). Overlaps AVSpeech. |
| [VoxBlink2](https://voxblink2.github.io) | Part of 16,672 | 111k speakers in 18 languages, English the largest. No transcripts. CC BY-NC-SA. |
| [SpeakerVid-5M](https://huggingface.co/datasets/dorni/SpeakerVid-5M-Dataset) | Part of 8,743 | Interviews, news and talk shows, 83k speakers, Whisper transcripts. Many half-body and side views. Research only. |
| [TalkVerse](https://huggingface.co/datasets/zhenzhiwang/TalkVerse) | Part of 6,300 | Single-person clips with ASR text. Gated; license "other". |
| [YouTube-Commons](https://huggingface.co/datasets/PleIAs/YouTube-Commons) | Not measured | Links and transcripts for 3.2M CC BY videos, 71% English. The only source here whose videos carry a reuse license. The share showing a usable talking face is unknown; measure it on a sample first. |

Not usable: LRS2 (BBC agreement, academic research only) and the official VoxCeleb2 site (it no longer serves the links).

**Rights.** Nothing at this scale is cleared for commercial use. Every set is research-only, non-commercial or unlicensed, and bulk downloading from YouTube conflicts with its terms of service. A model trained on them is a research prototype. A public release needs either YouTube-Commons-style CC BY video or licensed recordings.

**Reaching 10k hours.** The ready-to-download rows give about 8,000 hours. MultiVSR adds about 4,300 more after its AVSpeech overlap.

### Is 10k hours enough?

It's enough to learn whether a phone-sized model can get close to FLARE. It probably isn't enough to match it.

Published lip-only LRS3 results, all as cited in the [FLARE paper](https://arxiv.org/abs/2610.19559), Table 2:

| Model | Parameters | Training hours | LRS3 WER |
| --- | --- | --- | --- |
| Auto-AVSR | 186M | 1,902 → 3,448 | 23.5% → 19.1% |
| FLARE Base, small decoder | 117M | 1,759 → 4,966 | 23.4% → 18.5% |
| FLARE Large, small decoder | 342M | 4,966 | 15.9% |
| FLARE Large + 7B Qwen (the live app) | 342M + 7B | 4,966 | 13.2% |
| ViT3D (Google) | 135M | 90,000 | 17.0% |
| LP-Conformer (Google) | 410M | 100,000 | 12.8% |

- Doubling data from about 2k to 4–5k hours cut 4–5 points. The curve flattens after that: 90k hours with a 135M model reached only 17.0%.
- FLARE's training method was worth more than data. It pretrains the lipreader to predict Whisper's audio features and feeds both face and lip crops. Its 117M model on 5k hours (18.5%) is close to Google's 135M model on 90k hours (17.0%). Copy that method.
- No published result exists for a 10–30M streaming model. Our estimate, not a measurement: 17–22% on LRS3 at 10k hours with FLARE-style pretraining, against FLARE-LLM's 13.2%.
- Out-of-domain video is harder. FLARE-LLM scores 34.3% on WildVSR (YouTube clips unlike its training data). Variety of speakers, cameras and lighting matters more for webcam accuracy than raw hours.

Train at 2.5k, 5k and 10k hours and plot the curve. Mine more data from YouTube-Commons only if the curve is still falling at 10k.

## Phases

1. **Baseline.** Score FLARE on public held-out video: WildVSR (5 hours of YouTube clips), the LRS3 test set, and speakers held out from Seamless Interaction. Webcam sentences recorded in the app ([EVALUATION.md](EVALUATION.md)) are an optional extra.
2. **Pilot, about 2,400 hours, local (done 2026-11-28).** FLARE distilled on the AVYT and VoxCeleb2 mouth clips, which need no cropping or labelling ([TRAINING.md](TRAINING.md)). All 18 of FLARE's encoder layers with a small text side work (28.9% on 600 held-out clips against FLARE's 23.7%); smaller encoders do not, whether trained from scratch (40M, 146M) or cut down from FLARE's layers (250M: 43.5% where all 18 score 34.5%).
3. **Make it fit a browser (done 2026-11-28).** A front end that reads smaller frames (64×64 for 1 point, 48×48 for 2.4), 8-bit arithmetic (0.7 points, a quarter of the size and of the memory), and an export that Chrome runs faster than real time on one CPU thread. The result is a 391 MB model at 32.0% for phones and 30.6% for faster devices.
4. **Make it faster on a phone (done for one Android phone, 2026-11-30).** It runs the 48×48 export at 0.66 s per second of video on four threads with face tracking keeping up beside it, and the 64×64 export at 0.77 s alone ([the phone test](TRAINING.md#phone-test)). What got it there: 8-bit weights and convolutions, the decoder's work on a clip done once, four threads exactly, and for the last step 48×48 frames at a cost of 1.4 points. Half the time is still the encoder's 8-bit matrix products, which nothing tried from a web page speeds up on that phone; more room than this means a native app that reaches the phone's neural processor, or a newer phone. Still to test: an iPhone. If memory is the limit there, the lever is 4-bit weights trained in (plain rounding to 4 bits breaks the model), not fewer layers.
5. **Close the gap to FLARE.** 5 of the points (8.3 for the phone model, 6.9 for the 64×64 one) come from replacing the LLM with a 26M text side. Tried without gain: training FLARE's layers along with the text side, and re-ranking with a small language model. A text side twice as wide gained 0.4 points, inside the noise (28.5% against 28.9%). Untried: more data. The text side has seen 2,400 hours; the published results above fall 4 to 5 points when data doubles at this scale. Decided 2026-11-28: stay at 2,400 hours for now. Add Seamless Interaction, then MultiVSR, and build the crop pipeline for them; the crops must match what FLARE's lip stream expects.
6. **Into the app.** Face tracking in the browser (MediaPipe), the front end run once per frame and kept, the encoder and decoder rerun on the growing utterance, and the app's speech checks kept in front of it.
