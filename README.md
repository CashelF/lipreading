# Lipreader

Reads lips from a camera or a video, with no sound.

**Try it at [cashel.dev/lipreader](https://cashel.dev/lipreader/).** It runs in your browser: the camera's picture, your videos and the words never leave your device.

[![Lipreader's opening screen](docs/lipreader.png)](https://cashel.dev/lipreader/)

This repository holds two readers, and the code that cut the small one out of the large one.

| | **Lipreader**, the public page | **Still**, the local app |
| --- | --- | --- |
| Runs on | The visitor's own device, in the browser | A computer with a large NVIDIA GPU, which the browser sends camera frames to |
| Model | FLARE without its language model: 355M parameters, a 391 MB download | [FLARE-LLM Large](https://github.com/jxzhanggg/FLARE): 7.6B parameters |
| Words wrong on the same 600 held-out clips | 32 in 100 | 24 in 100 |
| Reads | A camera, or one person in a video file | A camera |

Both read English only, and both make mistakes: many sounds look alike on the lips, and a webcam is harder than the test clips. Review any text that matters.

## Lipreader, in the browser

- **Camera:** turn it on, press **Start** and speak. The words appear as you say them and settle from grey to black.
- **Video:** drop a file anywhere on the page and click a face. The page stays with that person through cuts and waits while they are out of the picture. A click on a paragraph's time goes back to it.
- **Transcript:** **Copy** it, **Save** it as a text file, or **Clear** it.
- **The first visit downloads the model, 391 MB,** and keeps it on the device. Later visits download nothing.

MediaPipe finds the face and the mouth. The model reads 48×48 mouth frames with ONNX Runtime Web on four CPU threads. FFmpeg converts, on the device, the videos a browser cannot play. The page is plain files and sends nothing back, so any host of static files can serve it.

So far it is checked in Chrome on a desktop. An Android phone ran the same model in real time in an earlier test. iPhones, Safari and Firefox are untried.

To run or change the page, see [the live page](docs/TRAINING.md#live-page) and [how it is published](docs/TRAINING.md#published).

## How the small model was made

FLARE's 7B language model is replaced by a 26M text side trained on its encoder's output, its front end is retrained to read smaller frames, and the weights are stored in 8 bits. The result is 20 times smaller and gets 8 more words wrong in 100. It trains from public clips in about 8 hours on one GPU.

- [Training guide and results](docs/TRAINING.md)
- [Plan, and what did not work](docs/SMALL_MODEL_PLAN.md)

The training clips come from YouTube and carry no license, so the model is a research prototype.

## Still, the local app

A local web app that reads visible speech with **FLARE-LLM Large**. Turn on your camera, speak, and see revisable captions. No microphone or external video API.

### Get started

You need **Node.js 22+**, **Python 3.10**, and an NVIDIA CUDA GPU. The runtime checks for at least **28 GiB of free VRAM** before loading; long phrases can need more.

1. [Install the model runtime and download its weights](MODEL.md#install).
2. From the repository root, run:

   ```bash
   npm ci
   npm run build
   .venv-model/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
   ```

3. Open **http://localhost:8000** and wait for **Ready to read**.

For access from another computer, use [HTTPS over your tailnet](docs/OPERATIONS.md#access-from-another-computer).

### Use it

- Select **Enable camera**, then **Start reading**. Keep one face visible, well lit, and facing the camera; speak naturally in English.
- Allow a few seconds for the first words. Recent text can change as more video arrives. Pauses finish statements and separate them into paragraphs.
- Select **Stop reading** and keep facing the camera until it finishes. Use **Copy** or **Save** to export the transcript.
- **Settings** contains mirror view and the maximum phrase length: 30 seconds by default, or 60. Sessions can continue across many pauses.

If nothing appears, check the guidance over the camera or below the panels. Move closer when asked. “More than one face detected” can also come from faces on pictures or screens. **Help → Troubleshooting** contains timing diagnostics and an optional example recorder.

### Know the limits

Lip reading is ambiguous: captions can be wrong, and very subtle speech can be missed. Review important text. This wraps an offline model with repeated updates, so it is not instantaneous. The authors' benchmark accuracy has **not** been reproduced on webcam input here.

Ordinary reading keeps camera frames in bounded memory. Only **Record examples** saves video locally, with an explicit recording action. Those recordings, downloaded models, and environments are excluded from Git. Speech detection and visual-evidence checks are always enabled in the browser app.

### More detail

- [Development and tests](docs/DEVELOPMENT.md)
- [Hosting, service management, and troubleshooting](docs/OPERATIONS.md)
- [Model setup, preprocessing, and evaluation notes](MODEL.md)
- [Measuring word accuracy on webcam video](docs/EVALUATION.md)
- [Agent working guide](AGENTS.md)

## Built on

- **Still:** [FLARE](https://github.com/jxzhanggg/FLARE), [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-7B), [face-alignment](https://github.com/1adrianb/face-alignment), and [Light-ASD](https://github.com/Junhua-Liao/Light-ASD).
- **Lipreader:** FLARE's front end and encoder, the [AVYT](https://huggingface.co/datasets/nguyenvulebinh/AVYT) clips, [ONNX Runtime](https://onnxruntime.ai), [MediaPipe](https://ai.google.dev/edge/mediapipe), OpenCV's [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface), and [FFmpeg](https://github.com/ffmpegwasm/ffmpeg.wasm) (GPL).

Upstream source and model weights retain their respective licenses and terms.
