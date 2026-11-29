# Images and audio

Multimodal input arrives through the OpenAI chat format (`image_url` parts with a URL or a `data:` URI; `input_audio`
parts with base64 audio). The front end runs the checkpoint's own vision or audio encoder and hands the engine the
resulting embedding rows; the language model then treats them like any other prompt tokens, so prefix caching,
batching and drafting work across image turns too (images are cached by content).

| | Mac | DGX Spark |
|---|---|---|
| Images | Qwen3.5 / 3.6 / 3.8 (27B, 35B-A3B, dense), Flash-Next, Inkling 2 Mini, Muse Glimmer | Qwen3.8-27B, Flash-Next, Inkling 2 Mini |
| Audio | Gemma-4 12B unified (`input_audio`: wav / mp3 / flac, up to 30 s per part) | none |
| Start with | `VISION=1 ./run.sh start ...` on Macs up to 64 GB (reserves memory for the encoder); larger Macs size for it automatically | `VISION=1 MODEL=... ./run.sh` (the encoder runs on the GPU in the front-end container) |

<!-- RELEASE: confirm the Mac image list (DeepSeek / Gemma-4 31B adapters exist in frontend/vision.py) and audio on the
     frozen head. -->

Requests with media a model cannot take get a clean 400 naming the reason. Decoding limits (pixels, bytes, images per
request, decode timeouts) are listed by `python3 frontend/serve.py --help`.
