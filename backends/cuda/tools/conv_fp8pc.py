#!/usr/bin/env python3
"""Qwen/Qwen3.8-27B-FP8 (block FP8, 128x128 scales, sharded) -> the per-channel FP8 single-file layout inferd loads.

inferd's 27B loader (engine/src/model.cu) reads ONE model.safetensors laid out like unsloth/Qwen3.8-27B-NVFP4:
FP8 e4m3 linears with a per-output-channel bf16 `weight_scale` [N,1] (compressed-tensors W8A8, dynamic per-token
activations), and it falls back to that FP8 path for any MLP without `weight_packed`. So an all-FP8 8-bit 27B needs
no engine change, only this conversion:
  * every block-FP8 linear: dequantize q * s_block (s = weight_scale_inv, one bf16 per 128x128 tile), then
    requantize per row: s_row = bf16(amax_row / 448), q = e4m3(W / s_row)
  * lm_head (bf16 in Qwen's FP8 release, FP8 in the NVFP4 one): per-row FP8 the same way
  * the NVFP4 MLP groups (weight_packed + scales + global scales) are replaced by FP8 weight + weight_scale
  * k_scale / v_scale (only used with KV8=1) are copied from the NVFP4 checkpoint (same model, calibrated)
  * everything else (norms, GDN params, embed, vision tower) is copied byte-for-byte from Qwen's FP8 release
Tensor names, order and shapes follow the NVFP4 file, so the engine and the front end see the layout they expect.
Runs in the vLLM image (torch + safetensors), GPU optional:
  docker run --rm --gpus all --ipc=host -v ~/.cache/huggingface:/hf -v $PWD:/w --entrypoint python3 \
     vllm/vllm-openai:v0.32.0 /w/tools/conv_fp8pc.py /hf/converted/qwen3.8-27b-fp8-pc
"""
import glob, json, os, shutil, struct, sys, time
import torch
from safetensors import safe_open

OUT = sys.argv[1] if len(sys.argv) > 1 else "/hf/converted/qwen3.8-27b-fp8-pc"
FP8 = glob.glob("/hf/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/*/")[0]
NV = glob.glob("/hf/hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots/16b6615af3548b88e2d8e382457bc705b00479cf/")[0]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SZ = {"F8_E4M3": 1, "BF16": 2, "F32": 4, "U8": 1, "F16": 2, "I64": 8}


def header(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


nvh = header(NV + "model.safetensors")
src = {}                                          # name -> shard file in Qwen's FP8 release
for p in sorted(glob.glob(FP8 + "*.safetensors")):
    for k, v in header(p).items():
        src[k] = (p, v)

# ---- the plan: (name, dtype, shape, how) in the NVFP4 file's order -------------------------------------------
plan = []
for k in sorted(nvh):
    d = nvh[k]
    if k.endswith((".weight_global_scale", ".input_global_scale")):
        continue
    if k.endswith(".weight_packed"):              # NVFP4 MLP -> FP8 per-channel
        b = k[: -len(".weight_packed")]
        n, kk = src[b + ".weight"][1]["shape"]
        plan += [(b + ".weight", "F8_E4M3", [n, kk], ("q", b)), (b + ".weight_scale", "BF16", [n, 1], ("s", b))]
        continue
    if k.endswith(".weight_scale"):
        if d["dtype"] == "F8_E4M3":               # the NVFP4 block scales: dropped with their group
            continue
        plan.append((k, "BF16", d["shape"], ("s", k[: -len(".weight_scale")])))
        continue
    if d["dtype"] == "F8_E4M3" and k.endswith(".weight"):
        plan.append((k, "F8_E4M3", d["shape"], ("q", k[: -len(".weight")])))
        continue
    if k in src and src[k][1]["shape"] == d["shape"] and src[k][1]["dtype"] == d["dtype"]:
        plan.append((k, d["dtype"], d["shape"], ("copy_fp8", k)))
    else:
        plan.append((k, d["dtype"], d["shape"], ("copy_nv", k)))   # k_scale / v_scale (and anything Qwen lacks)

# ---- header ---------------------------------------------------------------------------------------------------
meta, off = {}, 0
for name, dt, shape, _ in plan:
    nb = SZ[dt]
    for s in shape:
        nb *= s
    meta[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nb]}
    off += nb
meta["__metadata__"] = {"format": "pt", "converted_from": "Qwen/Qwen3.8-27B-FP8 (block 128x128) -> per-channel FP8",
                        "layout": "unsloth/Qwen3.8-27B-NVFP4 (inferd)"}
hb = json.dumps(meta, separators=(",", ":")).encode()
hb += b" " * ((8 - len(hb) % 8) % 8)

handles = {}
def get(path, name):
    if path not in handles:
        handles[path] = safe_open(path, "pt", device="cpu")
    return handles[path].get_tensor(name)

def dequant(b):
    p, info = src[b + ".weight"]
    w = get(p, b + ".weight").to(DEV)
    if info["dtype"] == "F8_E4M3":
        s = get(src[b + ".weight_scale_inv"][0], b + ".weight_scale_inv").to(DEV).float()
        n, k = w.shape
        s = s.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
        return w.float() * s
    return w.float()                               # lm_head: bf16 in the FP8 release

cache, worst = {}, (0.0, "")
def conv(b):
    global worst
    if b not in cache:
        W = dequant(b)
        s = (W.abs().amax(1, keepdim=True) / 448.0).clamp_min(1e-12).to(torch.bfloat16)
        q = (W / s.float()).clamp(-448, 448).to(torch.float8_e4m3fn)
        err = ((q.float() * s.float() - W).norm() / W.norm().clamp_min(1e-30)).item()
        if err > worst[0]:
            worst = (err, b)
        cache[b] = (q, s)
    return cache[b]

def raw(t):
    t = t.contiguous().cpu()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.view(torch.int16)
    elif t.dtype == torch.float8_e4m3fn:
        t = t.view(torch.uint8)
    return t.numpy().tobytes()

os.makedirs(OUT, exist_ok=True)
tmp = OUT + "/model.safetensors.part"
t0 = time.time()
with open(tmp, "wb") as f:
    f.write(struct.pack("<Q", len(hb)))
    f.write(hb)
    for i, (name, dt, shape, (how, ref)) in enumerate(plan):
        if how == "q":
            t = conv(ref)[0]
        elif how == "s":
            t = conv(ref)[1]
            cache.pop(ref, None)                   # weight then scale: done with this linear
        elif how == "copy_fp8":
            t = get(src[ref][0], ref)
        else:
            t = get(NV + "model.safetensors", ref)
        b = raw(t)
        a, z = meta[name]["data_offsets"]
        assert len(b) == z - a, (name, len(b), z - a, t.dtype, t.shape)
        f.write(b)
        if i % 200 == 0:
            print(f"{i}/{len(plan)} {name} {dt} {shape}  {time.time()-t0:.0f}s", flush=True)
os.replace(tmp, OUT + "/model.safetensors")

# ---- the small files: tokenizer, template, processor configs from the NVFP4 snapshot; config.json says FP8 -----
for fn in os.listdir(NV):
    if fn.endswith((".json", ".jinja")) and not fn.startswith("model") and fn != "config.json":
        shutil.copy(NV + fn, OUT + "/" + fn)
cfg = json.load(open(NV + "config.json"))
qc = {"quant_method": "compressed-tensors", "format": "float-quantized",
      "note": "per-channel FP8 e4m3 weights (bf16 scale per output row), dynamic per-token FP8 activations; "
              "converted from Qwen/Qwen3.8-27B-FP8 block 128x128 by inferd-spark/tools/conv_fp8pc.py"}
if "quantization_config" in cfg:
    cfg["quantization_config"] = qc
else:
    cfg.setdefault("text_config", {})["quantization_config"] = qc
json.dump(cfg, open(OUT + "/config.json", "w"), indent=2)
print(f"done: {len(plan)} tensors, {off/2**30:.2f} GiB in {time.time()-t0:.0f}s; worst requant rel-err {worst[0]:.4%} ({worst[1]})")
