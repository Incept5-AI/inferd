"""Model-family front-end profiles for serve.py (branch inkling, 22 Nov 2026; for refactor L6). select(model_dir) returns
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
    if mt == "nemochonk":
        from profiles.nemochonk import NemoChonk
        return NemoChonk()
    if mt == "muse_glimmer":  # Muse Glimmer 1.0 / 1.5: ATEM channels (to=self / to=user / to=<tool>)
        from profiles.glimmer import Glimmer
        return Glimmer()
    return None


# The id /v1/models serves when --name is not given: the loaded checkpoint's, from config.json. model_type (top level,
# else text_config's) names the family; Qwen3.5-architecture dense models differ only by hidden size.
_SERVED_BY_TYPE = {
    "qwen4_exp": "qwen3.8-flash-next",
    "qwen4_moe": "qwen4-35b-a3b",
    "deepseek_v41": "deepseek-v4.1-flash",
    "inkling2_loop": "inkling-2-mini",
    "inkling2": "inkling-2-mini",
    "qwen3_5_moe": "qwen3.6-35b-a3b",
    "nemochonk": "nemochonk-nano-95b-a7b",
}
_QWEN35_DENSE_BY_HIDDEN = {5120: "qwen3.8-27b"}  # the small Qwen3.5 builds' names went with them after v0.7.2


def _dir_name(model_dir):
    """The directory's basename, lowercased; for a Hugging Face cache snapshot (.../models--org--name/snapshots/<rev>)
    the repo's name instead of the revision hash."""
    d = os.path.abspath(model_dir)
    parts = d.rstrip(os.sep).split(os.sep)
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return parts[-3].split("--")[-1].lower()
    return parts[-1].lower()


def served_name(model_dir):
    """Canonical served model id for a checkpoint directory; the directory's basename, lowercased, when the config is
    missing or the family unknown."""
    try:
        c = json.load(open(os.path.join(model_dir, "config.json")))
        if not isinstance(c, dict):
            raise ValueError
    except (OSError, ValueError):
        return _dir_name(model_dir)
    t = c.get("text_config") if isinstance(c.get("text_config"), dict) else {}
    mt = c.get("model_type") or t.get("model_type") or ""
    if mt.endswith("_text"):
        mt = mt[:-5]
    if mt in _SERVED_BY_TYPE:
        return _SERVED_BY_TYPE[mt]
    if mt == "muse_glimmer":  # 1.5 marks itself with the row-major vision positions (and a 1M context)
        v = c.get("vision_config") if isinstance(c.get("vision_config"), dict) else {}
        return "muse-glimmer-1.5-30b" if v.get("use_ij_pos_encoding") else "muse-glimmer-30b"
    if mt == "qwen3_5":
        hs = (t or c).get("hidden_size")
        if hs in _QWEN35_DENSE_BY_HIDDEN:
            return _QWEN35_DENSE_BY_HIDDEN[hs]
    return _dir_name(model_dir)
