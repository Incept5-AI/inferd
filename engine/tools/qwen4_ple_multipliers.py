#!/usr/bin/env python3
"""qwen4_ple_multipliers.py MODEL_DIR: add the n-gram layer multipliers that MLX conversions of Qwen4-35B-A3B leave out.

Qwen/Qwen4-35B-A3B hashes 2- and 3-grams into its per-layer n-gram embedding (PLE) with three int64 multipliers
(model.layers.1.ple.ple_embedding.layer_multipliers). mlx-community/Qwen4-35B-A3B-4bit (and the other mlx-lm
conversions we checked) drop that tensor, and without it inferd cannot compute the n-gram ids. This writes it, with the
values of the original release, as MODEL_DIR/inferd-ple-multipliers.safetensors (a 144-byte file). Stdlib only.
"""
import json, os, struct, sys

VALUES = [23703573157769, 20109073645365, 8052911324071]  # Qwen/Qwen4-35B-A3B, layer 1 (the only PLE layer)
NAME = "model.layers.1.ple.ple_embedding.layer_multipliers"


def main():
    if len(sys.argv) != 2 or not os.path.isfile(os.path.join(sys.argv[1], "config.json")):
        sys.exit("usage: qwen4_ple_multipliers.py MODEL_DIR   (a Qwen4-35B-A3B checkpoint directory)")
    d = sys.argv[1]
    cfg = json.load(open(os.path.join(d, "config.json")))
    mt = cfg.get("model_type") or cfg.get("text_config", {}).get("model_type")
    if mt != "qwen4_moe":
        sys.exit(f"{d}: model_type is {mt!r}, not qwen4_moe; nothing to do")
    out = os.path.join(d, "inferd-ple-multipliers.safetensors")
    h = json.dumps({NAME: {"dtype": "I64", "shape": [3], "data_offsets": [0, 24]}}).encode()
    h += b" " * (-len(h) % 8)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + struct.pack("<3q", *VALUES))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
