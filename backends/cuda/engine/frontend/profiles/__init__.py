"""Model-family front-end profiles for serve.py (from the Mac engine's branch inkling, 22 Nov 2026). select(model_dir) returns
the profile for the checkpoint's model_type, or None: serve.py then behaves exactly as before (Qwen / Gemma / GLM
templates with <think> reasoning)."""
import json
import os


def select(model_dir):
    try:
        c = json.load(open(os.path.join(model_dir, "config.json")))
    except (OSError, ValueError):
        return None
    mt = c.get("model_type") or (c.get("text_config") or {}).get("model_type")
    if mt in ("inkling2_loop", "inkling2"):
        from profiles.inkling import Inkling
        return Inkling()
    return None
