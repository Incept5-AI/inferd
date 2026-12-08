"""Vision dispatch for inferd-spark (2026-11-26): serve.py needs has_images() for every request and Vision(model_dir)
for image requests. The module is picked by the checkpoint's model_type: Qwen3.5/3.8 (vision_qwen.py), Inkling 2
(vision_ink.py), DeepSeek V4.1 Flash (vision_ds.py, 2026-12-08)."""
import json

from vision_common import has_images  # noqa: F401


def Vision(model_dir):
    mt = json.load(open(f"{model_dir}/config.json")).get("model_type", "")
    if mt.startswith(("qwen3_5", "qwen4_exp", "qwen4_moe")):  # 27B, Flash-Next, Qwen4-35B-A3B (out_hidden 2048): the same tower
        from vision_qwen import Vision as V
    elif mt.startswith("inkling"):
        from vision_ink import Vision as V
    elif mt == "deepseek_v41":
        from vision_ds import Vision as V
    else:
        raise ValueError(f"images are not supported for model_type {mt!r}")
    return V(model_dir)
