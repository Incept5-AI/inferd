# Images

Image input arrives through the OpenAI chat format (`image_url` parts with a URL or a `data:` URI). The front end runs
the checkpoint's own vision encoder and hands the engine the
resulting embedding rows; the language model then treats them like any other prompt tokens, so prefix caching,
batching and drafting work across image turns too (images are cached by content).

| | Mac | DGX Spark |
|---|---|---|
| Images | Qwen3.5 / 3.6 / 3.8 (27B, 35B-A3B, dense), Qwen4-35B-A3B, Flash-Next, Muse Glimmer, Inkling 2 Mini, DeepSeek V4.1 Flash | Qwen3.8-27B, Qwen4-35B-A3B, Flash-Next, Inkling 2 Mini, DeepSeek V4.1 Flash |
| Start with | `./run.sh start ...`: images are on by default (`VISION=0` opts out); on Macs up to 64 GB that reserves ~1 GiB for the encoder, larger Macs size for it automatically | `MODEL=... ./run.sh`: on by default when the checkpoint has a vision tower (`VISION=0` opts out; the encoder runs on the GPU in the front-end container) |

On the Mac, Gemma-4 takes text only (an image request gets a 400 naming the reason). Inkling 2 Mini sizes its own
engine (`ink_server`); its vision encoder (0.6 GB of weights, up to ~2 GiB while encoding) runs in the front end beside
it without a separate reserve.

Audio: the OpenAI `input_audio` request format is parsed and validated (other models return a clean 400); no
audio-capable model is servable in 0.5.0, with Gemma-4 12B unified support after 0.5.0.

Requests with media a model cannot take get a clean 400 naming the reason. Decoding limits (pixels, bytes, images per
request, decode timeouts) are listed by `python3 frontend/serve.py --help`.
