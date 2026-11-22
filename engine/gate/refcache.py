"""refcache.py: reference logits computed once, reused by every later gate run (refactor step P3; 03 section 4.2).

A reference for a 400 GiB model takes a lock window; an engine-only re-gate needs none of that. Entries live at

    $GATE_REFCACHE (default ~/inference/refcache) / <checkpoint id> / <tokens sha> / <kind> /
        meta.json          what made it: kind, adapter command, adapter file sha256, python package versions, host, date,
                           checkpoint fingerprint and path, tokens file sha256, seconds
        last.bin           kind "last:*": float32 [B, V] last-position logits (ref_logits.py compare-bin's format)
        s<b>.f32           kind "tail:*": float32 [T - P, V] per sequence (refs/ref_dump.py's layout)
        topk.npz           optional (gate.py refs pack): top-K indices / log-probs / tail mass of a tail entry, the form
                           in which big models' R0 is kept (criteria.coarse_kl)

<checkpoint id> is ckpt_id(): sha256 over config.json, the safetensors index and every *.safetensors file's size and
JSON header (names, dtypes, shapes, offsets), first 16 hex digits. It changes when any tensor's layout or the config
changes, not when bytes inside a tensor change at the same offsets: ckpt_id(full=True) hashes every byte (minutes on
big models) and is recorded in meta.json when asked for. <tokens sha> is the first 16 hex digits of the token file's
sha256.

Kinds and their adapters (the scripts under refs/, run unchanged in their own python, --py or GATE_PY):
    last:mlx_lm          refs/lastref.py: mlx_lm (or mlx-vlm's language model) whole-sequence, last position:
                         exactly what ref_logits.py compare computes inline
    last:glm[+dense]     refs/glm_ref.py ref [--dense]                  GLM-5.3 (mlx-lm git >= 4e9a1de6)
    last:glm_stream[+dense|+router_f32]   refs/glm_ref_stream.py        GLM-5.3, layer-streamed
    last:glm5f           refs/ref_glm5f.py logits                         GLM-5.3-Flash (oMLX 0.8.0)
    last:hy4             refs/ref_hy4.py logits                           Hy4-flash (torch fp32, HY4_REF_SRC)
    tail:r0              refs/ref_dump.py r0 (MLX_ENABLE_TF32=0)          fp32 oracle, every tail position
    tail:r1 / tail:r1c<N> / tail:r1tf0   refs/ref_dump.py r1 [chunk N]    mlx_lm as shipped (the band members)
DeepSeek's dsv41_ref.py writes an .npz of its own; `gate.py refs import` files any float32 [B, V] .bin under a kind.
"""
import datetime
import hashlib
import json
import os
import platform
import shutil
import socket
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = os.path.join(HERE, "refs")
ROOT = os.environ.get("GATE_REFCACHE", os.path.expanduser("~/inference/refcache"))


def sha256_file(p, n=None):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:n] if n else h.hexdigest()


def ckpt_id(model, full=False):
    """Checkpoint fingerprint (see the module doc). full=True also hashes every tensor byte."""
    h = hashlib.sha256()
    for name in ("config.json", "model.safetensors.index.json"):
        p = os.path.join(model, name)
        if os.path.exists(p):
            h.update(name.encode() + b"\0" + open(p, "rb").read())
    for fn in sorted(os.listdir(model)):
        if not fn.endswith(".safetensors"):
            continue
        p = os.path.join(model, fn)
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = f.read(n)
        h.update(f"{fn}\0{os.path.getsize(p)}\0".encode() + hdr)
        if full:
            h.update(sha256_file(p).encode())
    return h.hexdigest()[:16]


def tokens_id(toks):
    return sha256_file(toks, 16)


def entry_dir(model, toks, kind, cid=None):
    return os.path.join(ROOT, cid or ckpt_id(model), tokens_id(toks), kind.replace(":", "_").replace("+", "_"))


def lookup(model, toks, kind, cid=None):
    """The entry's directory if it is complete (meta.json written last), else None."""
    d = entry_dir(model, toks, kind, cid)
    return d if os.path.exists(os.path.join(d, "meta.json")) else None


def last_bin(model, toks, kind):
    d = lookup(model, toks, kind)
    return os.path.join(d, "last.bin") if d else None


def _versions(py):
    code = ("import json, importlib.metadata as m\nout = {}\n"
            "for p in ('mlx', 'mlx-lm', 'mlx-vlm', 'transformers', 'torch', 'numpy', 'omlx'):\n"
            "    try: out[p] = m.version(p)\n    except Exception: pass\nprint(json.dumps(out))")
    try:
        return json.loads(subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=60).stdout)
    except Exception as e:  # noqa: BLE001 (recorded, not fatal)
        return {"error": repr(e)}


def adapter_cmd(kind, model, toks, out, py, P=2048):
    """-> (argv, env additions, adapter script) for a kind; out is the entry directory being written."""
    base, _, var = kind.partition("+")
    if base == "last:mlx_lm":
        s = os.path.join(REFS, "lastref.py")
        return [py, s, model, toks, os.path.join(out, "last.bin")], {}, s
    if base == "last:r0q":  # fp32 oracle at the last position, quantized weights kept packed (lastref.py load_r0q)
        s = os.path.join(REFS, "lastref.py")
        return [py, s, model, toks, os.path.join(out, "last.bin")], {"LASTREF_MODE": "r0q", "MLX_ENABLE_TF32": "0"}, s
    if base == "last:glm":
        s = os.path.join(REFS, "glm_ref.py")
        return [py, s, "ref", model, toks, os.path.join(out, "last.bin")] + (["--dense"] if var == "dense" else []), {}, s
    if base == "last:glm_stream":
        s = os.path.join(REFS, "glm_ref_stream.py")
        extra = {"dense": ["--dense"], "router_f32": ["--router-f32"]}.get(var, [])
        return [py, s, model, toks, os.path.join(out, "last.bin")] + extra, {}, s
    if base == "last:glm5f":
        s = os.path.join(REFS, "ref_glm5f.py")
        return [py, s, "logits", model, toks, os.path.join(out, "last.bin")], {}, s
    if base == "last:hy4":
        s = os.path.join(REFS, "ref_hy4.py")
        return [py, s, "logits", model, toks, os.path.join(out, "last.bin")], {}, s
    if base.startswith("tail:"):
        s = os.path.join(REFS, "ref_dump.py")
        name = base[5:]
        if name == "r0":
            return [py, s, model, toks, out, "r0", "0", str(P)], {"MLX_ENABLE_TF32": "0"}, s
        if name == "r1":
            return [py, s, model, toks, out, "r1", "0", str(P)], {}, s
        if name == "r1tf0":
            return [py, s, model, toks, out, "r1", "0", str(P)], {"MLX_ENABLE_TF32": "0"}, s
        if name.startswith("r1c"):
            return [py, s, model, toks, out, "r1", name[3:], str(P)], {}, s
    raise SystemExit(f"refcache: unknown kind {kind}")


def make(model, toks, kind, py=None, P=2048, force=False, log=None, wrap=None, full_hash=False):
    """Compute (or reuse) an entry. wrap: argv prefix (e.g. tools/guard.sh LOG) for the model-loading process."""
    py = py or os.environ.get("GATE_PY", sys.executable)
    cid = ckpt_id(model)
    d = entry_dir(model, toks, kind, cid)
    if os.path.exists(os.path.join(d, "meta.json")) and not force:
        return d
    tmp = d + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    argv, env_add, script = adapter_cmd(kind, model, toks, tmp, py, P)
    env = dict(os.environ, **env_add)
    t0 = time.time()
    with open(log or os.path.join(tmp, "adapter.log"), "a") as lf:
        rc = subprocess.run((wrap or []) + argv, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise SystemExit(f"refcache: {kind} failed (rc {rc}); log in {log or os.path.join(tmp, 'adapter.log')}")
    meta = dict(kind=kind, ckpt_id=cid, model=os.path.abspath(model), tokens=os.path.abspath(toks),
                tokens_sha256=sha256_file(toks), P=P, adapter=os.path.relpath(script, HERE),
                adapter_sha256=sha256_file(script), argv=[os.path.basename(a) if a == script else a for a in argv],
                env=env_add, python=py, versions=_versions(py), host=socket.gethostname().split(".")[0],
                machine=platform.machine(), date=datetime.datetime.now().isoformat(timespec="seconds"),
                seconds=round(time.time() - t0, 1))
    if full_hash:
        meta["ckpt_sha256_full"] = ckpt_id(model, full=True)
    meta["files"] = {f: sha256_file(os.path.join(tmp, f)) for f in sorted(os.listdir(tmp))
                     if f.endswith((".bin", ".f32", ".npz"))}
    json.dump(meta, open(os.path.join(tmp, "meta.json"), "w"), indent=1)
    shutil.rmtree(d, ignore_errors=True)
    os.rename(tmp, d)
    return d


def import_bin(model, toks, kind, path, note=""):
    """File an existing float32 [B, V] last-position .bin (e.g. a 20 Nov reference) under a kind."""
    cid = ckpt_id(model)
    d = entry_dir(model, toks, kind, cid)
    os.makedirs(d, exist_ok=True)
    shutil.copyfile(path, os.path.join(d, "last.bin"))
    json.dump(dict(kind=kind, ckpt_id=cid, model=os.path.abspath(model), tokens=os.path.abspath(toks),
                   tokens_sha256=sha256_file(toks), imported_from=os.path.abspath(path), note=note,
                   date=datetime.datetime.now().isoformat(timespec="seconds"),
                   files={"last.bin": sha256_file(os.path.join(d, "last.bin"))}),
              open(os.path.join(d, "meta.json"), "w"), indent=1)
    return d


def verify(d):
    """Re-hash an entry's files against its meta.json. -> list of mismatching files."""
    meta = json.load(open(os.path.join(d, "meta.json")))
    return [f for f, h in meta.get("files", {}).items() if sha256_file(os.path.join(d, f)) != h]


def pack_topk(d, toks, K=1024, P=None):
    """Write topk.npz for a tail entry (R0 kept as top-K for big models)."""
    import numpy as np
    sys.path.insert(0, HERE)
    import criteria
    meta = json.load(open(os.path.join(d, "meta.json")))
    P = P or meta.get("P", 2048)
    B, T, _ = criteria.read_tokens(toks)
    out = {}
    for b in range(B):
        x = criteria.load_logits(d, b, T - P)
        if x is None:
            continue
        idx, lp, tail = criteria.topk_pack(x, K)
        out[f"idx{b}"], out[f"lp{b}"], out[f"tail{b}"] = idx, lp, tail
    np.savez_compressed(os.path.join(d, "topk.npz"), K=K, **out)
    return os.path.join(d, "topk.npz")
