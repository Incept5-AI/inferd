#!/usr/bin/env python3
"""gate.py: inferd's gate harness (refactor steps P3/P4; refactor/PLAN.md, 03 section 4, 04 section 2). See README.md.

  gate.py freeze     --model M --out DIR [--presets exact,fast] [--cb-split 0,16] [--chunks 1,24,256,1536] ...
                     run the engine's dump tools and store their sha256 (and, with --keep, the dumps) as a baseline
  gate.py check --bytes --baseline DIR --model M [--only SUBSTR]
                     re-run every recorded run and compare byte for byte; exit 1 on any difference. This is the gate
                     of every no-behaviour-change refactor step
  gate.py repeat     --model M --tokens T --out DIR [--n 3] [--chunks 1,24,256,1536] [--presets fast]
                     same-build byte repeats (every model, Flash-Next included: no model is exempt from byte gates)
  gate.py logits     --model M --tokens T [--chunks ...] [--kind last:mlx_lm] [--cb-split 0,16] [--preset fast]
                     the release gate's logits step against a CACHED reference (refcache; compare-bin thresholds)
  gate.py refs make|path|import|verify|pack ...       the reference cache (refcache.py)
  gate.py tokens     --model M --out T --set gate|qb [--B 4 --T 2048]
  gate.py quality run|score|summarize|reproduce-qb ... per-position quality (qdump + criteria.py; P4)
  gate.py quality positions --set NAME --arm base=DUMP [--arm x=DUMP ...] [--out DIR]   quality gate v2 (C1): many
                     teacher-forced positions vs the set's cached R0 top-K pack; D10 vs R1, EOT apart, paired CIs
  gate.py invariance run|gtest|batch ...              bit-identity scenarios, the spec-sampling G-test, batch band (P4)
  gate.py invariance batch --bytes --model M --tokens T [--groups 1,8] [--H 256 --R 1]   (C2)
                     a row alone == the same row in a batch, byte for byte (or --dirs A,B: any model's own dumps)
  gate.py overhead   --engine-ms X (--served-ms Y | --url U)   served ms/token <= 1.05 x engine ms/step (C2)

Engine binaries come from --engine (default: this tree's engine/, after ./build.sh and gate/tools/build.sh). Every
model-loading process can be wrapped in tools/guard.sh (--guard LOG). One model at a time: on a mini, run under the
queue runner (tools/fleet/); on a Studio, under studio_lock.sh.
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import criteria  # noqa: E402
import presets  # noqa: E402
import refcache  # noqa: E402

BASELINE_ROOT = os.environ.get("GATE_BASELINE", os.path.expanduser("~/inference/baseline"))


# ----------------------------------------------------------------------------------------------------------------------
# machine, build and environment identity

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def machine():
    chip = sh("sysctl -n machdep.cpu.brand_string")
    cores = sh("ioreg -rc AGXAccelerator | grep -o '\"gpu-core-count\" = [0-9]*' | grep -o '[0-9]*$' | head -1")
    ram = int(sh("sysctl -n hw.memsize") or 0) >> 30
    osv = sh("sw_vers -productVersion") + " (" + sh("sw_vers -buildVersion") + ")"
    cls = re.sub(r"[^A-Za-z0-9]+", "", chip.replace("Apple", "")) + f"-{cores}c-{ram}g"
    return dict(chip=chip, gpu_cores=cores, ram_gib=ram, os=osv, host=sh("hostname -s"), class_key=cls)


def build_info(engine):
    out = {}
    for f in ("build/core.metallib", "build/decode_test", "build/spec_test", "build/qdump", "build/inv_dump",
              "build/spec_gtest", "build/inferd"):
        p = os.path.join(engine, f)
        if os.path.exists(p):
            out[f] = refcache.sha256_file(p, 16)
    git = sh(f"cd {engine} && git rev-parse HEAD 2>/dev/null")
    if git:
        out["git"] = git + (" (dirty)" if sh(f"cd {engine} && git status --porcelain -uno 2>/dev/null") else "")
    bi = os.path.join(engine, "build", "BUILD-INFO")
    if os.path.exists(bi):
        out["BUILD-INFO"] = open(bi).read().strip()[:400]
    return out


_KNOBS = None


def engine_knobs(engine):
    """Every environment knob the engine's sources read (getenv / env_knob* with a literal name). The gate removes all
    of them from the child environment, so a run sees exactly the env it records and nothing from the caller's shell."""
    global _KNOBS
    if _KNOBS is None:
        names = set()
        pat = re.compile(r'(?:getenv|env_knob\w*|env_int|env_f)\(\s*"([A-Z][A-Z0-9_]*)"')
        for f in glob.glob(os.path.join(engine, "src", "**", "*.h"), recursive=True) + \
                glob.glob(os.path.join(engine, "tools", "*.mm")) + glob.glob(os.path.join(HERE, "tools", "*.mm")):
            names.update(pat.findall(open(f, errors="replace").read()))
        # Since P2 the engine reads knobs through src/core/config.h (knob::...(KN::NAME)): take every registered name
        # (X(NAME, ...)) and every KN::NAME as well, so the strip list stays complete.
        cfg = os.path.join(engine, "src", "core", "config.h")
        if os.path.exists(cfg):
            names.update(re.findall(r'^\s*X\(([A-Z][A-Z0-9_]*),', open(cfg, errors="replace").read(), re.M))
            names.update(re.findall(r' X\(([A-Z][A-Z0-9_]*), Frontend', open(cfg, errors="replace").read()))
        for f in glob.glob(os.path.join(engine, "src", "**", "*.h"), recursive=True) + \
                glob.glob(os.path.join(engine, "tools", "*.mm")):
            names.update(re.findall(r'\bKN::([A-Z][A-Z0-9_]*)', open(f, errors="replace").read()))
        names.update({"CB_SPLIT", "DRAFT", "MODEL", "INFERD_DEBUG", "INFERD_PRESET"})
        _KNOBS = sorted(names)
    return _KNOBS


_WARNED = set()


def extra_env(engine):
    """GATE_EXTRA_ENV="K=V ..." (refactor C2c, 22 Nov): engine knobs applied on top of every run's recorded env. The
    caller's own environment never reaches the engine (child_env strips every engine knob, so baselines stay clean),
    which made `KNOB=x gate.py ...` arms silently run the default build; this is the explicit way to run an arm.
    Unknown names are an error (a typo would otherwise be a silent no-op)."""
    raw = os.environ.get("GATE_EXTRA_ENV", "").split()
    if not raw:
        return {}
    knobs = set(engine_knobs(engine))
    out = {}
    for kv in raw:
        if "=" not in kv:
            raise SystemExit(f"gate: GATE_EXTRA_ENV entry {kv!r} is not K=V")
        k, v = kv.split("=", 1)
        if k not in knobs:
            raise SystemExit(f"gate: GATE_EXTRA_ENV names {k}, which is not an engine knob of {engine}")
        out[k] = v
    return out


def child_env(engine, env):
    knobs = set(engine_knobs(engine))
    dropped = sorted(k for k in os.environ if k in knobs and k not in env)
    extra = extra_env(engine)
    lost = [k for k in dropped if k not in extra]
    if lost and tuple(lost) not in _WARNED:
        _WARNED.add(tuple(lost))
        print(f"gate: WARNING: engine knobs in the caller's environment are NOT passed to the engine: {', '.join(lost)} "
              "(an arm must use GATE_EXTRA_ENV=\"K=V ...\")", file=sys.stderr)
    e = {k: v for k, v in os.environ.items() if k not in knobs}
    e.update(env)
    e.update(extra)
    return e


def guard_wrap(args, name):
    if not getattr(args, "guard", None):
        return []
    g = os.path.join(ENGINE, "tools", "guard.sh")
    return [g, f"{args.guard}.{name}.log"]


# ----------------------------------------------------------------------------------------------------------------------
# runs: one engine process each, outputs hashed

def tool_path(engine, t):
    p = os.path.join(engine, "build", t)
    if not os.path.exists(p):
        raise SystemExit(f"gate: {p} missing (./build.sh, then gate/tools/build.sh)")
    return p


def expand(argv, subs):
    return [subs.get(a, a) if not a.startswith("$TOK:") else subs[a] for a in argv]


def run_one(engine, run, subs, out, log, wrap=()):
    """Execute a recorded run with outputs into `out`. -> (rc, seconds)."""
    argv = expand(run["argv"], dict(subs, **{"$OUT": out, "$OUTDIR": out}))
    argv[0] = tool_path(engine, argv[0])
    env = child_env(engine, run["env"])
    if run["kind"] in ("qdump", "inv", "spec"):
        os.makedirs(out, exist_ok=True)
    if run["kind"] == "spec":
        env["SPEC_OUT"] = os.path.join(out, "spec_out.txt")
    t0 = time.time()
    with open(log, "w") as lf:
        lf.write(f"# {run['id']}\n# env {json.dumps(run['env'])}\n# argv {' '.join(argv)}\n")
        lf.flush()
        rc = subprocess.run(list(wrap) + argv, cwd=engine, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if run["kind"] == "spec" and rc in (0, 3):  # 3 = a divergence under SPEC_STRICT: still a deterministic output
        lines = [l for l in open(log) if l.startswith(("lossless", "  commit histogram"))]
        open(os.path.join(out, "spec_lines.txt"), "w").writelines(lines)
        rc = 0
    return rc, time.time() - t0


def hash_outputs(run, out):
    """{name: sha256} of a run's outputs (one file, or every data file of a directory)."""
    if run["kind"] == "check":
        return {"out.bin": refcache.sha256_file(out)}
    names = sorted(f for f in os.listdir(out) if f.endswith((".bf16", ".bin")) or f in ("spec_out.txt", "spec_lines.txt"))
    return {f: refcache.sha256_file(os.path.join(out, f)) for f in names}


def plan_runs(args):
    """The run list a freeze records. Ids: <preset>.cb<N>.<tool>.<tokens>.<path or chunk>."""
    runs = []
    for p in args.presets.split(","):
        env0 = presets.env_of(p)
        for cb in [int(x) for x in args.cb_split.split(",")]:
            env = dict(env0, CB_SPLIT=str(cb))
            for c in [x for x in args.chunks.split(",") if x]:
                runs.append(dict(id=f"{p}.cb{cb}.check.long.c{c}", kind="check", preset=p, cb_split=cb, env=env,
                                 argv=["decode_test", "check", "$MODEL", "$TOK:long", "$OUT", c]))
            for c in [x for x in args.short_chunks.split(",") if x]:
                runs.append(dict(id=f"{p}.cb{cb}.check.short.c{c}", kind="check", preset=p, cb_split=cb, env=env,
                                 argv=["decode_test", "check", "$MODEL", "$TOK:short", "$OUT", c]))
            for path in [x for x in args.qdump_paths.split(",") if x]:
                H, R, G, relm = presets.PATHS[path]
                e = dict(env, QD_RELM=str(relm), **({"QD_SEQS": args.qdump_seqs} if args.qdump_seqs else {}))
                runs.append(dict(id=f"{p}.cb{cb}.qdump.qb.{path}", kind="qdump", preset=p, cb_split=cb, env=e,
                                 argv=["qdump", "$MODEL", "$TOK:qb", "$OUTDIR", str(H), str(R), str(G), str(args.P)]))
            if args.inv:
                tk = "qb" if args.qb_tokens else "long"  # inv_dump needs T > P: the qb set (2,560) when given
                runs.append(dict(id=f"{p}.cb{cb}.inv.{tk}", kind="inv", preset=p, cb_split=cb, env=env,
                                 argv=["inv_dump", "$MODEL", f"$TOK:{tk}", "$OUTDIR"] + args.inv.split(",")))
            if args.draft:
                runs.append(dict(id=f"{p}.cb{cb}.spec.short", kind="spec", preset=p, cb_split=cb,
                                 env=dict(env, SPEC_STRICT="1"),
                                 argv=["spec_test", "$MODEL", "$DRAFT", "$TOK:short", str(args.spec_n)]))
    return runs


def cmd_freeze(args):
    if os.environ.get("GATE_EXTRA_ENV"):
        raise SystemExit("gate freeze: GATE_EXTRA_ENV is set; a baseline records only preset envs (unset it)")
    engine = os.path.abspath(args.engine)
    cid = refcache.ckpt_id(args.model)
    mach = machine()
    out = os.path.abspath(args.out or os.path.join(BASELINE_ROOT, f"{os.path.basename(args.model.rstrip('/'))}-{cid}",
                                                   mach["class_key"]))
    os.makedirs(os.path.join(out, "tokens"), exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    toks = {}
    for name, src in (("long", args.tokens), ("short", args.short), ("qb", args.qb_tokens)):
        if src:
            dst = os.path.join(out, "tokens", f"{name}.txt")
            if os.path.abspath(src) != dst:
                shutil.copyfile(src, dst)
            toks[name] = dict(file=f"tokens/{name}.txt", sha256=refcache.sha256_file(dst))
    runs = plan_runs(args)
    runs = [r for r in runs if all(t in toks for t in [a[5:] for a in r["argv"] if a.startswith("$TOK:")])]
    subs = {"$MODEL": os.path.abspath(args.model), "$DRAFT": os.path.abspath(args.draft) if args.draft else ""}
    subs.update({f"$TOK:{k}": os.path.join(out, v["file"]) for k, v in toks.items()})
    man = dict(gate=1, created=datetime.datetime.now().isoformat(timespec="seconds"), machine=mach,
               build=build_info(engine), model=dict(path=os.path.abspath(args.model), ckpt_id=cid),
               draft=dict(path=os.path.abspath(args.draft), ckpt_id=refcache.ckpt_id(args.draft)) if args.draft else None,
               tokens=toks, knobs_stripped=engine_knobs(engine), runs=[])
    for r in runs:
        tmp = os.path.join(out, "dumps", r["id"]) if args.keep else tempfile.mkdtemp(prefix="gate-")
        o = tmp if r["kind"] != "check" else (tmp + ".bin" if args.keep else os.path.join(tmp, "out.bin"))
        os.makedirs(os.path.dirname(o), exist_ok=True)
        rc, secs = run_one(engine, r, subs, o, os.path.join(out, "logs", r["id"] + ".log"), guard_wrap(args, r["id"]))
        if rc != 0:
            print(f"FAILED {r['id']} rc {rc} (log {out}/logs/{r['id']}.log)")
            r["error"] = rc
        else:
            r["sha256"] = hash_outputs(r, o)
        r["seconds"] = round(secs, 1)
        if args.keep:
            r["kept"] = os.path.relpath(o, out)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
        man["runs"].append(r)
        print(f"{r['id']:<44} {'rc ' + str(rc) if rc else 'ok':>6} {secs:6.1f} s  "
              f"{next(iter(r.get('sha256', {}).values()), '')[:16]}")
        json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    cb_pairs(man)
    print(f"baseline: {out}/manifest.json ({len(man['runs'])} runs)")
    return 1 if any("error" in r for r in man["runs"]) else 0


def cb_pairs(man, key="sha256"):
    """Report whether CB_SPLIT 0 and 16 gave the same bytes, per (preset, tool, tokens, path)."""
    by = {}
    for r in man["runs"]:
        if key in r:
            by.setdefault(re.sub(r"\.cb\d+\.", ".cb*.", r["id"]), {})[r["cb_split"]] = r[key]
    rows = [(k, v) for k, v in by.items() if len(v) > 1]
    if rows:
        same = sum(len({json.dumps(x, sort_keys=True) for x in v.values()}) == 1 for _, v in rows)
        print(f"CB_SPLIT settings byte-identical on {same}/{len(rows)} run pairs")
        for k, v in rows:
            if len({json.dumps(x, sort_keys=True) for x in v.values()}) > 1:
                print(f"  differs: {k}")


def first_diff(a, b, kind_bf16):
    """Where two dump files differ: (first differing row, max |diff|) for bf16 [rows, V] or float32 logits."""
    import numpy as np
    if kind_bf16:
        x = (np.fromfile(a, np.uint16).astype(np.uint32) << 16).view(np.float32)
        y = (np.fromfile(b, np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        x, y = np.fromfile(a, np.float32), np.fromfile(b, np.float32)
    if x.shape != y.shape:
        return f"size {x.size} vs {y.size}"
    d = np.nonzero(x != y)[0]
    return f"{len(d)} values differ, first at element {d[0] if len(d) else -1}, max |diff| {np.abs(x - y).max():.4g}"


def cmd_check(args):
    if not args.bytes:
        raise SystemExit("check: only --bytes is implemented (the band test is `gate.py quality`)")
    engine = os.path.abspath(args.engine)
    base = os.path.abspath(args.baseline)
    man = json.load(open(os.path.join(base, "manifest.json")))
    mach = machine()
    if mach["class_key"] != man["machine"]["class_key"]:
        print(f"WARNING: baseline machine class {man['machine']['class_key']}, this machine {mach['class_key']}: "
              "byte identity is only promised on the same class")
    if mach["os"] != man["machine"]["os"]:
        print(f"note: baseline OS {man['machine']['os']}, this one {mach['os']}")
    cid = refcache.ckpt_id(args.model)
    if cid != man["model"]["ckpt_id"]:
        raise SystemExit(f"check: checkpoint id {cid} != baseline's {man['model']['ckpt_id']}")
    for k, v in man["tokens"].items():
        if refcache.sha256_file(os.path.join(base, v["file"])) != v["sha256"]:
            raise SystemExit(f"check: baseline token file {k} changed")
    subs = {"$MODEL": os.path.abspath(args.model), "$DRAFT": os.path.abspath(args.draft) if args.draft else ""}
    subs.update({f"$TOK:{k}": os.path.join(base, v["file"]) for k, v in man["tokens"].items()})
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    logd = os.path.join(base, "checks", stamp)
    os.makedirs(logd, exist_ok=True)
    res = dict(baseline=base, date=stamp, machine=mach, build=build_info(engine), runs=[])
    bad = 0
    legacy_noted = False
    for r in man["runs"]:
        if args.only and not any(s in r["id"] for s in args.only.split(",")):
            continue
        if "sha256" not in r:
            continue
        if r["kind"] == "spec" and not args.draft:
            print(f"{r['id']:<44} skipped (no --draft)")
            continue
        if presets.legacy_env(r) != r.get("env", {}):  # a pre-21-Nov `fast` run: the old defaults = --preset legacy
            if not legacy_noted:
                print("note: runs frozen as `fast` without a preset (before 21 Nov) run under INFERD_PRESET=legacy")
                legacy_noted = True
            r = dict(r, env=presets.legacy_env(r))
        tmp = tempfile.mkdtemp(prefix="gate-")
        o = os.path.join(tmp, "out.bin") if r["kind"] == "check" else tmp
        rc, secs = run_one(engine, r, subs, o, os.path.join(logd, r["id"] + ".log"), guard_wrap(args, r["id"]))
        got = hash_outputs(r, o) if rc == 0 else {}
        same = got == r["sha256"]
        why = ""
        if not same and rc == 0 and "kept" in r:
            names = [n for n in got if got[n] != r["sha256"].get(n)]
            if names:
                kept = os.path.join(base, r["kept"])
                a = kept if r["kind"] == "check" else os.path.join(kept, names[0])
                b = o if r["kind"] == "check" else os.path.join(o, names[0])
                if os.path.exists(a) and os.path.exists(b) and names[0] != "spec_out.txt":
                    why = f"{names[0]}: " + first_diff(a, b, names[0].endswith(".bf16"))
        elif not same:
            why = f"rc {rc}" if rc else ", ".join(n for n in got if got[n] != r["sha256"].get(n))
        bad += not same
        res["runs"].append(dict(id=r["id"], identical=same, rc=rc, seconds=round(secs, 1), sha256=got, why=why))
        print(f"{r['id']:<44} {'identical' if same else 'DIFFERS':>9} {secs:6.1f} s  {why}")
        shutil.rmtree(tmp, ignore_errors=True)
    json.dump(res, open(os.path.join(logd, "check.json"), "w"), indent=1)
    n = len(res["runs"])
    print(f"check --bytes: {n - bad}/{n} runs byte-identical to {base} ({logd}/check.json)")
    return 1 if bad else 0


def cmd_repeat(args):
    """Same-build byte repeats: every decode_test check run (presets x CB_SPLIT x chunks) N times; exit 1 unless all N
    outputs of each run are identical. Added 2026-11-21 after Flash-Next was gated for a week as "not run-to-run
    deterministic" when the cause was a host bug (StepHost lost the n-gram context, P9a): a model is only excused from
    the byte gates by a failing repeat that has been explained, never by default."""
    engine = os.path.abspath(args.engine)
    args.short_chunks, args.qdump_paths, args.inv, args.draft, args.qb_tokens = "", "", "", None, None
    runs = [r for r in plan_runs(args) if r["kind"] == "check"]
    out = os.path.abspath(args.out)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    subs = {"$MODEL": os.path.abspath(args.model), "$TOK:long": os.path.abspath(args.tokens)}
    res = dict(date=datetime.datetime.now().isoformat(timespec="seconds"), machine=machine(), build=build_info(engine),
               model=os.path.abspath(args.model), tokens=refcache.sha256_file(args.tokens), n=args.n, runs=[])
    bad = 0
    for r in runs:
        hs = []
        for i in range(args.n):
            tmp = tempfile.mkdtemp(prefix="gate-")
            o = os.path.join(tmp, "out.bin")
            rc, secs = run_one(engine, r, subs, o, os.path.join(out, "logs", f"{r['id']}.r{i + 1}.log"),
                               guard_wrap(args, f"{r['id']}.r{i + 1}"))
            hs.append(refcache.sha256_file(o) if rc == 0 else f"rc {rc}")
            if rc == 0 and i == 0:  # keep the first repeat's logits (M gate: ref_logits.py compare-bin)
                shutil.copyfile(o, os.path.join(out, r["id"] + ".bin"))
            shutil.rmtree(tmp, ignore_errors=True)
        same = len(set(hs)) == 1 and not hs[0].startswith("rc")
        bad += not same
        res["runs"].append(dict(id=r["id"], identical=same, sha256=hs))
        print(f"{r['id']:<44} {'identical' if same else 'DIFFERS':>9}  {' '.join(h[:12] for h in hs)}", flush=True)
        json.dump(res, open(os.path.join(out, "repeat.json"), "w"), indent=1)
    print(f"repeat: {len(runs) - bad}/{len(runs)} runs byte-identical over {args.n} repeats ({out}/repeat.json)")
    return 1 if bad else 0


# ----------------------------------------------------------------------------------------------------------------------
# logits vs a cached reference (the release gate's step 2, with CB_SPLIT coverage)

def cmd_logits(args):
    engine = os.path.abspath(args.engine)
    py = args.py or os.environ.get("GATE_PY", sys.executable)
    ref = refcache.make(args.model, args.tokens, args.kind, py=args.ref_py or py, wrap=guard_wrap(args, "ref"))
    refbin = os.path.join(ref, "last.bin")
    bad = 0
    for cb in [int(x) for x in args.cb_split.split(",")]:
        for c in args.chunks.split(","):
            env = dict(presets.env_of(args.preset), CB_SPLIT=str(cb))
            # GATE_EXTRA_ENV="K=V ..." (22 Nov): knobs on top of the preset (child_env drops inherited engine knobs)
            env.update(dict(kv.split("=", 1) for kv in os.environ.get("GATE_EXTRA_ENV", "").split()))
            run = dict(id=f"{args.preset}.cb{cb}.c{c}", kind="check", env=env,
                       argv=["decode_test", "check", "$MODEL", args.tokens, "$OUT", c])
            tmp = tempfile.mkdtemp(prefix="gate-")
            o = os.path.join(tmp, "eng.bin")
            rc, secs = run_one(engine, run, {"$MODEL": os.path.abspath(args.model)}, o, os.path.join(tmp, "log"),
                               guard_wrap(args, run["id"]))
            if rc:
                print(f"{run['id']}: decode_test failed rc {rc}: {open(os.path.join(tmp, 'log')).read()[-400:]}")
                bad += 1
                continue
            p = subprocess.run([py, os.path.join(HERE, "refs", "ref_logits.py"), "compare-bin", args.tokens, refbin, o],
                               capture_output=True, text=True)
            print(f"== {run['id']} ({secs:.0f} s, sha256 {refcache.sha256_file(o, 16)}) vs {args.kind}")
            print(p.stdout.rstrip())
            bad += p.returncode != 0
            if os.environ.get("GATE_LOGITS_SAVE"):  # keep the engine's logits (compare-bin against other references later)
                sv = os.environ["GATE_LOGITS_SAVE"]
                os.makedirs(sv, exist_ok=True)
                shutil.copyfile(o, os.path.join(sv, run["id"] + ".bin"))
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"logits: {'PASS' if not bad else f'{bad} FAILED'}")
    return 1 if bad else 0


# ----------------------------------------------------------------------------------------------------------------------
# reference cache and tokens

def cmd_refs(args):
    if args.action == "make":
        d = refcache.make(args.model, args.tokens, args.kind, py=args.py, P=args.P, force=args.force,
                          wrap=guard_wrap(args, "ref-" + args.kind.replace(":", "_")), full_hash=args.full_hash)
        print(d)
    elif args.action == "path":
        print(refcache.lookup(args.model, args.tokens, args.kind) or "")
    elif args.action == "import":
        print(refcache.import_bin(args.model, args.tokens, args.kind, args.file, args.note or ""))
    elif args.action == "verify":
        d = refcache.lookup(args.model, args.tokens, args.kind)
        bad = refcache.verify(d)
        print(f"{d}: {'ok' if not bad else 'MISMATCH ' + ', '.join(bad)}")
        return 1 if bad else 0
    elif args.action == "pack":
        print(refcache.pack_topk(refcache.lookup(args.model, args.tokens, args.kind), args.tokens, args.K, args.P))
    return 0


def cmd_tokens(args):
    py = args.py or os.environ.get("GATE_PY", sys.executable)
    if args.set == "gate":
        argv = [py, os.path.join(HERE, "refs", "ref_logits.py"), "make", args.model, args.out, str(args.B), str(args.T)]
    else:
        argv = [py, os.path.join(HERE, "refs", "make_tokens.py"), args.model, args.out, str(args.T)]
    rc = subprocess.run(argv).returncode
    if rc == 0 and args.set == "qb" and not args.no_pin:
        pin_qb(args.out)
    return rc


# make_tokens.py reads seqs 3 and 4 from the running interpreter's stdlib (argparse.py, asyncio/base_events.py) and
# seq 5 from the installed mlx's ops.h, so those three depend on the Python patch level and the mlx version (cpython
# 3.13.18 gave a different seq 4 than 3.13.12/3.13.14 on 21 Nov). The stored sets in gate/tokens/qb/ are the pin:
# when every OTHER sequence of a fresh set equals a stored set's (same tokenizer and chat template), the stored file
# replaces it, so every machine scores identical tokens. A new tokenizer: add its make_tokens.py output there
# (gzip -9n FILE > NAME.txt.gz; NAME.txt.json beside it, model = the checkpoint's basename).
QB_PINNED = os.path.join(HERE, "tokens", "qb")
QB_ENV_SEQS = (3, 4, 5)


def read_token_text(text):
    lines = text.split("\n")
    B, T = map(int, lines[0].split())
    return [lines[1 + b].split() for b in range(B)], T


def pin_qb(out):
    import gzip
    fresh, T = read_token_text(open(out).read())
    for gz in sorted(glob.glob(os.path.join(QB_PINNED, "*.txt.gz"))):
        name = os.path.basename(gz)[:-len(".txt.gz")]
        text = gzip.open(gz, "rt").read()
        ref, rT = read_token_text(text)
        if rT != T or len(ref) != len(fresh):
            continue
        if all(ref[b] == fresh[b] for b in range(len(ref)) if b not in QB_ENV_SEQS):
            env = [b for b in QB_ENV_SEQS if b < len(ref) and ref[b] != fresh[b]]
            meta = json.load(open(gz[:-3] + ".json"))
            with open(out, "w") as f:
                f.write(text)
            json.dump(meta, open(out + ".json", "w"), indent=1)
            print(f"tokens: pinned to gate/tokens/qb/{name} (sha256 {meta['sha256'][:16]}); "
                  f"this interpreter's set differed in seqs {env or 'none'}")
            return name
    print("tokens: no stored qb set matches this tokenizer: the set is NOT pinned (seqs 3-5 depend on the Python "
          "patch level and the mlx version); store it in gate/tokens/qb/ before comparing across machines",
          file=sys.stderr)
    return None


# ----------------------------------------------------------------------------------------------------------------------
# quality (P4): qdump dumps scored per position against the cached R0 tail

def quality_paths(args):
    return [p for p in args.paths.split(",") if p]


def cfgs_for(args, p):
    over = dict(kv.split("=", 1) for kv in (args.cfgs or "").split(";") if kv)
    return (over.get(p) or presets.DEFAULT_CFGS.get(p, "exact fast")).split()


def cmd_quality(args):
    a = args.action
    if a == "reproduce-qb":
        return reproduce_qb(args.qb)
    if a == "positions":
        return quality_positions(args)
    engine = os.path.abspath(args.engine)
    out = os.path.abspath(args.out)
    data = os.path.abspath(args.data or os.path.join(out, "data"))
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    refs = [r for r in args.refs.split(",") if r]
    ref0 = refs[0]
    if a in ("run",):
        for r in refs:  # references into the cache (one model process each)
            d = refcache.make(args.model, args.tokens, "tail:" + r, py=args.py, P=args.P,
                              log=os.path.join(out, "logs", f"ref-{r}.log"), wrap=guard_wrap(args, "ref-" + r))
            print(f"ref {r}: {d}")
        subs = {"$MODEL": os.path.abspath(args.model), "$TOK:qb": os.path.abspath(args.tokens)}
        for p in quality_paths(args):
            H, R, G, relm = presets.PATHS[p]
            for c in cfgs_for(args, p):
                for rep in ([""] + (["-rep"] if f"{c}:{p}" in (args.repeat or "").split(",") else [])):
                    name = f"eng-{c}-{p}{rep}"
                    env = dict(presets.env_of(c), QD_RELM=str(relm), DISPATCH_HIST="1", CB_SPLIT=str(args.cb_split))
                    if args.seqs:
                        env["QD_SEQS"] = args.seqs
                    run = dict(id=name, kind="qdump", env=env,
                               argv=["qdump", "$MODEL", "$TOK:qb", "$OUTDIR", str(H), str(R), str(G), str(args.P)])
                    o = os.path.join(data, name)
                    if os.path.exists(o) and not args.force:
                        print(f"{name}: dump exists, kept")
                        continue
                    rc, secs = run_one(engine, run, subs, o, os.path.join(out, "logs", name + ".log"),
                                       guard_wrap(args, name))
                    print(f"{name}: rc {rc} {secs:.0f} s")
                    if rc:
                        return rc
    if a in ("run", "score"):
        r0dir = refcache.lookup(args.model, args.tokens, "tail:" + ref0)
        if not r0dir:
            raise SystemExit(f"quality: no cached tail:{ref0} for this model and token set (gate.py refs make)")
        dirs = {r: refcache.lookup(args.model, args.tokens, "tail:" + r) for r in refs[1:]}
        dirs = {k: v for k, v in dirs.items() if v}
        dirs.update({os.path.basename(d): d for d in sorted(glob.glob(os.path.join(data, "eng-*"))) if os.path.isdir(d)})
        for n, d in dirs.items():
            dst = os.path.join(out, f"{n}.vs{ref0}.npz")
            if os.path.exists(dst) and not args.force:
                continue
            z = criteria.score_dirs(args.tokens, r0dir, d, dst, args.P)
            kl = z["kl"]
            print(f"{n}: {len(kl)} positions, KL mean {kl.mean():.5f} median {criteria.np.median(kl):.6f}, "
                  f"missing {list(z['missing'])}")
            if args.drop_dumps and n.startswith("eng-"):
                hashes = {f: refcache.sha256_file(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".bf16")}
                json.dump(hashes, open(os.path.join(out, f"{n}.sha256.json"), "w"), indent=1)
                shutil.rmtree(d)
    return summarize_dir(out, args.meta or args.tokens + ".json", ref0, quality_paths(args), args.title or "")


def quality_positions(args):
    """C1: the many-position gate of a registered set (positions.py), arms NAME=DUMP; pass = D10 on every arm (sets
    with R1), else exit 0 after the report (an A/B: the CI decides)."""
    import positions
    if not args.set:
        raise SystemExit("quality positions: --set NAME (" + ", ".join(positions.SETS) + ")")
    arms = [a.split("=", 1) for a in args.arm]
    over = dict(model=args.model, toks=args.tokens, r0=args.r0, r1=args.r1, first_row=args.first_row, P=args.P_set)
    text, res = positions.run(args.set, arms, base=args.base, out=os.path.abspath(args.out), K=args.K, over=over)
    print(text)
    bad = [a for a, r in res["arms"].items() if "d10" in r and not r["d10"]["pass"]]
    if bad:
        print("D10 FAILS: " + ", ".join(bad))
    return 1 if bad else 0


def summarize_dir(out, meta_path, ref0, paths, title):
    """summary-<path>.md (the 20 Nov table + the P4 verdict section) and quality.json, from the .npz files in out."""
    V = f"vs{ref0}"
    L = lambda n: criteria.load_positions(os.path.join(out, f"{n}.{V}.npz"))
    have = lambda n: os.path.exists(os.path.join(out, f"{n}.{V}.npz"))
    meta = json.load(open(meta_path))
    r1n = "r1" if have("r1") else "r1c512"
    r1 = L(r1n)
    band = [(f"R1 {b[2:]}" if b.startswith("r1") else b, L(b)) for b in ("r1c512", "r1c2048", "r1c256", "r1tf0")
            if have(b) and b != r1n]
    allres = {}
    for p in paths:
        if not have(f"eng-exact-{p}"):
            continue
        names = sorted({os.path.basename(f)[4:].split(f"-{p}")[0] for f in glob.glob(os.path.join(out, f"eng-*-{p}.{V}.npz"))})
        order = [c for c in presets.CFG if c in names] + [c for c in names if c not in presets.CFG]
        runs = [(f"{p}:{c}", L(f"eng-{c}-{p}")) for c in order]
        runs += [(f"{p}:{c}-rep", L(f"eng-{c}-{p}-rep")) for c in order if have(f"eng-{c}-{p}-rep")]
        t = criteria.qb_table(meta, r1, band, {p: L(f"eng-exact-{p}")}, runs, f"{title}, path {p} ({V})")
        vt, ver = criteria.verdict_table(r1, band, runs)
        open(os.path.join(out, f"summary-{p}.md"), "w").write(t + "\n### Exact-pass verdicts (P4 rule)\n\n" + vt)
        allres[p] = {n: criteria.to_json(v) for n, v in ver}
        print(f"wrote {out}/summary-{p}.md")
    json.dump(dict(ref0=ref0, r1=r1n, band=[b for b, _ in band], rule=criteria.RULE, paths=allres),
              open(os.path.join(out, "quality.json"), "w"), indent=1)
    return 0


def reproduce_qb(qb):
    """The P4 gate on the laptop: re-derive results/quality-baseline-2026-11-20's four 27B tables from its stored
    per-position files and require them byte-identical; then print the P4 verdict tables for the same runs."""
    raw = os.path.join(qb, "raw")
    meta = json.load(open(os.path.join(raw, "toks27.txt.json")))
    L = lambda f: criteria.load_positions(os.path.join(raw, "27b", f + ".vsr0.npz"))
    bands = [("R1 chunk 512", L("r1c512")), ("R1 chunk 2048", L("r1c2048")), ("R1 TF32 off", L("r1tf0"))]
    ok = True
    for p in ("c1", "v8", "c256", "c2048"):
        runs = [(f"{p}:{c}", L(f"eng-{c}-{p}")) for c in ("exact", "fast", "kv8", "kv8iq", "w4a8", "qa8", "flip")
                if os.path.exists(os.path.join(raw, "27b", f"eng-{c}-{p}.vsr0.npz"))]
        t = criteria.qb_table(meta, L("r1"), bands, {p: L(f"eng-exact-{p}")}, runs, f"27B 4-bit, path {p}")
        same = t == open(os.path.join(raw, "27b", f"summary-{p}.md")).read()
        ok &= same
        print(f"summary-{p}.md: {'byte-identical' if same else 'DIFFERS'}")
    for p in ("c1", "v8", "c256", "c2048"):
        runs = [(f"{p}:{c}", L(f"eng-{c}-{p}")) for c in ("exact", "fast", "kv8", "kv8iq", "w4a8", "qa8", "flip",
                                                          "exact-c2048-rep") if os.path.exists(os.path.join(raw, "27b", f"eng-{c}-{p}.vsr0.npz"))]
        if p == "c2048":
            runs.append(("c2048:exact-rep", L("eng-exact-c2048-rep")))
        vt, _ = criteria.verdict_table(L("r1"), bands[:2], runs)
        print(f"\n### path {p}\n\n" + vt)
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------------------------
# invariance (P4)

def cmd_invariance(args):
    engine = os.path.abspath(args.engine)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    if args.action == "gtest":
        return gtest(engine, out, args.N, args.salt)
    if args.action == "batch":
        return batch_bytes(args, engine, out) if args.bytes or args.dirs else batch_band(args, engine, out)
    bad = 0
    res = []
    for p in args.presets.split(","):
        for cb in [int(x) for x in args.cb_split.split(",")]:
            name = f"inv-{p}-cb{cb}"
            run = dict(id=name, kind="inv", env=dict(presets.env_of(p), CB_SPLIT=str(cb),
                                                     INV_SPILL_DIR=os.path.join(out, "spill-" + name)),
                       argv=["inv_dump", "$MODEL", os.path.abspath(args.tokens), "$OUTDIR", str(args.seq), str(args.P),
                             str(args.H), str(args.R), str(args.N)])
            o = os.path.join(out, name)
            rc, secs = run_one(engine, run, {"$MODEL": os.path.abspath(args.model)}, o, os.path.join(out, name + ".log"),
                               guard_wrap(args, name))
            if rc:
                print(f"{name}: inv_dump failed rc {rc} (see {out}/{name}.log)")
                bad += 1
                continue
            h = {f[:-5]: refcache.sha256_file(os.path.join(o, f)) for f in os.listdir(o) if f.endswith(".bf16")}
            for s in sorted(h):
                if s == "base":
                    continue
                same = h[s] == h["base"]
                why = "" if same else first_diff(os.path.join(o, "base.bf16"), os.path.join(o, s + ".bf16"), True)
                bad += not same
                res.append(dict(preset=p, cb_split=cb, scenario=s, identical=same, why=why))
                print(f"{name:<18} {s:<9} {'bit-identical' if same else 'DIFFERS: ' + why}")
            res.append(dict(preset=p, cb_split=cb, scenario="base", sha256=h["base"], seconds=round(secs, 1)))
            if not args.keep:
                shutil.rmtree(o, ignore_errors=True)
            shutil.rmtree(os.path.join(out, "spill-" + name), ignore_errors=True)
    bases = {(r["preset"], r["cb_split"]): r["sha256"] for r in res if r["scenario"] == "base"}
    for p in args.presets.split(","):
        hs = {cb: h for (pp, cb), h in bases.items() if pp == p}
        if len(hs) > 1:
            print(f"{p}: base logits {'identical' if len(set(hs.values())) == 1 else 'DIFFER'} across CB_SPLIT {sorted(hs)}")
    json.dump(res, open(os.path.join(out, "invariance.json"), "w"), indent=1)
    print(f"invariance: {'PASS' if not bad else f'{bad} FAILED'} ({out}/invariance.json)")
    return 1 if bad else 0


def gtest(engine, out, N, salt):
    """Speculative sampling = the sampling contract: G-test per case at N draws (p > 0.01 passes; 04 section 2.1)."""
    from scipy.stats import chi2
    f = os.path.join(out, f"spec_gtest-{N}-{salt}.jsonl")
    with open(f, "w") as fo:
        rc = subprocess.run([tool_path(engine, "spec_gtest"), str(N), str(salt)], cwd=engine, stdout=fo).returncode
    if rc:
        raise SystemExit(f"spec_gtest failed rc {rc}")
    import math
    bad = 0
    rows = []
    for line in open(f):
        c = json.loads(line)
        p = {int(k): v for k, v in c["p"].items()}
        cnt = {int(k): v for k, v in c["count"].items()}
        n = c["N"]
        leak = c["invalid"] + c["host"] + sum(v for k, v in cnt.items() if k not in p)
        G, df, pe, po = 0.0, -1, 0.0, 0
        for t, pt in p.items():  # cells with expected < 5 pooled into one
            e, o = n * pt, cnt.get(t, 0)
            if e < 5:
                pe, po = pe + e, po + o
                continue
            G += 2 * o * math.log(o / e) if o else 0.0
            df += 1
        if pe >= 5:
            G += 2 * po * math.log(po / pe) if po else 0.0
            df += 1
        pv = float(chi2.sf(G, max(df, 1)))
        ok = leak == 0 and pv > 0.01
        bad += not ok
        rows.append(dict(case=c["case"], N=n, G=G, df=df, p=pv, leak=leak, ok=ok))
        print(f"{c['case']:<54} G {G:8.1f} df {df:3d} p {pv:.3f} {'ok' if ok else 'FAIL'}"
              + (f" ({leak} draws outside the support / to the host)" if leak else ""))
    json.dump(rows, open(os.path.join(out, f"spec_gtest-{N}-{salt}.json"), "w"), indent=1)
    print(f"G-test: {'PASS' if not bad else f'{bad} FAILED'} at N = {N} (p > 0.01 per case)")
    return 1 if bad else 0


def batch_band(args, engine, out):
    """Batch composition within the band: the c1-like path alone (G = 1) vs with G - 1 others in the same steps, each
    scored against the cached R0 tail and judged by the exact-pass rule; plus the pairwise KL(alone || batched)."""
    ref0 = refcache.lookup(args.model, args.tokens, "tail:r0")
    r1d = refcache.lookup(args.model, args.tokens, "tail:r1")
    if not ref0 or not r1d:
        raise SystemExit("batch: needs cached tail:r0 and tail:r1 for this token set (gate.py refs make)")
    subs = {"$MODEL": os.path.abspath(args.model), "$TOK:qb": os.path.abspath(args.tokens)}
    res = {}
    for G in [int(x) for x in args.groups.split(",")]:
        name = f"batch-{args.preset}-G{G}"
        env = dict(presets.env_of(args.preset), QD_RELM="0", CB_SPLIT=args.cb_split.split(",")[0])
        run = dict(id=name, kind="qdump", env=env,
                   argv=["qdump", "$MODEL", "$TOK:qb", "$OUTDIR", str(args.H), str(args.R), str(G), str(args.P)])
        o = os.path.join(out, name)
        if not os.path.exists(o) or args.force:
            rc, secs = run_one(engine, run, subs, o, os.path.join(out, name + ".log"), guard_wrap(args, name))
            if rc:
                raise SystemExit(f"{name}: qdump failed rc {rc}")
        res[G] = criteria.score_dirs(args.tokens, ref0, o, os.path.join(out, name + ".vsr0.npz"), args.P)
    r1 = criteria.score_dirs(args.tokens, ref0, r1d, os.path.join(out, "r1.vsr0.npz"), args.P)
    vt, ver = criteria.verdict_table(r1, [], [(f"G={G}", z) for G, z in res.items()])
    print(vt)
    Gs = sorted(res)
    lines = []
    for G in Gs[1:]:
        d = criteria.pair(res[G], res[Gs[0]], lambda q: q["kl"])[0]
        lines.append(f"G={G} vs G={Gs[0]}: KL(R0||x) difference mean {d.mean():+.6f}, median {criteria.np.median(d):+.2e}")
    print("\n".join(lines))
    open(os.path.join(out, "batch.md"), "w").write(vt + "\n" + "\n".join(lines) + "\n")
    ok = all(v["pass"] for _, v in ver)
    print(f"batch composition: {'within band' if ok else 'OUTSIDE the band'}")
    return 0 if ok else 1


def compare_dump_dirs(a, b):
    """Every dump file present in both directories, byte for byte: [(file, identical, why)]."""
    rows = []
    fa = {f for f in os.listdir(a) if f.endswith((".bf16", ".f32", ".bin"))}
    fb = {f for f in os.listdir(b) if f.endswith((".bf16", ".f32", ".bin"))}
    for f in sorted(fa & fb):
        same = refcache.sha256_file(os.path.join(a, f)) == refcache.sha256_file(os.path.join(b, f))
        why = "" if same else first_diff(os.path.join(a, f), os.path.join(b, f), f.endswith(".bf16"))
        rows.append((f, same, why))
    for f in sorted(fa ^ fb):
        rows.append((f, False, "only in " + (a if f in fa else b)))
    return rows


def batch_bytes(args, engine, out):
    """Batch invariance as bytes (C2): a sequence's logits run alone (G = first of --groups) equal the same sequence's
    logits run with G - 1 others in the same ragged steps, byte for byte (qdump s<b>.bf16 per sequence). No reference
    needed. --dirs A,B compares two dump directories made by any model's own tool (same file names) instead."""
    if args.dirs:
        a, b = [os.path.abspath(d) for d in args.dirs.split(",")]
        pairs = [(f"{os.path.basename(a)} vs {os.path.basename(b)}", compare_dump_dirs(a, b))]
    else:
        subs = {"$MODEL": os.path.abspath(args.model), "$TOK:qb": os.path.abspath(args.tokens)}
        Gs = [int(x) for x in args.groups.split(",")]
        dirs = {}
        for G in Gs:
            name = f"batchb-{args.preset}-H{args.H}-R{args.R}-G{G}"
            env = dict(presets.env_of(args.preset), QD_RELM="0", CB_SPLIT=args.cb_split.split(",")[0])
            run = dict(id=name, kind="qdump", env=env,
                       argv=["qdump", "$MODEL", "$TOK:qb", "$OUTDIR", str(args.H), str(args.R), str(G), str(args.P)])
            o = dirs[G] = os.path.join(out, name)
            if not os.path.exists(o) or args.force:
                rc, secs = run_one(engine, run, subs, o, os.path.join(out, name + ".log"), guard_wrap(args, name))
                if rc:
                    raise SystemExit(f"{name}: qdump failed rc {rc}")
        pairs = [(f"G={G} vs G={Gs[0]}", compare_dump_dirs(dirs[Gs[0]], dirs[G])) for G in Gs[1:]]
    bad = 0
    res = []
    for label, rows in pairs:
        for f, same, why in rows:
            bad += not same
            res.append(dict(pair=label, file=f, identical=same, why=why))
            print(f"{label}: {f:<12} {'bit-identical' if same else 'DIFFERS: ' + why}")
    json.dump(dict(preset=args.preset, H=args.H, R=args.R, P=args.P, rows=res),
              open(os.path.join(out, "batch-bytes.json"), "w"), indent=1)
    print(f"batch invariance (bytes): {'PASS' if not bad and res else 'FAIL' if bad else 'NOTHING COMPARED'}"
          f" ({len(res) - bad}/{len(res)} identical)")
    return 0 if res and not bad else 1


# ----------------------------------------------------------------------------------------------------------------------
# served overhead (C2): the server adds no more than 5% to the engine's own step time

def served_ms_per_token(url, model, prompt, n, timeout=600):
    """Greedy streamed completion through the OpenAI front end: ms between the first and last content chunk per
    token after the first (decode only; the prompt's prefill is in the first token's latency, which is excluded)."""
    import urllib.request
    body = json.dumps(dict(model=model, stream=True, max_tokens=n, temperature=0, ignore_eos=True,
                           stream_options={"include_usage": True},
                           messages=[dict(role="user", content=prompt)])).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    stamps, ntok = [], None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                ntok = ev["usage"].get("completion_tokens")
            if any((c.get("delta") or {}).get("content") for c in ev.get("choices", [])):
                stamps.append(time.perf_counter())
    n_after = (ntok or len(stamps)) - 1
    if len(stamps) < 2 or n_after < 1:
        raise SystemExit("overhead: fewer than 2 content chunks streamed")
    return 1000.0 * (stamps[-1] - stamps[0]) / n_after, ntok or len(stamps)


def overhead_verdict(served_ms, engine_ms, limit):
    r = served_ms / engine_ms
    return r, r <= limit


def cmd_overhead(args):
    if args.served_ms:
        served, n = args.served_ms, None
    else:
        if not args.url:
            raise SystemExit("overhead: --served-ms or --url")
        prompt = open(args.prompt_file).read() if args.prompt_file else "Count from 1 to 10000, one number a line."
        served, n = served_ms_per_token(args.url, args.served_model, prompt, args.n)
    r, ok = overhead_verdict(served, args.engine_ms, args.limit)
    print(f"served {served:.3f} ms/token" + (f" over {n} tokens" if n else "") + f", engine {args.engine_ms:.3f} ms/step: "
          f"x{r:.3f} (limit x{args.limit}): {'PASS' if ok else 'FAIL'}")
    if args.out:
        json.dump(dict(served_ms=served, engine_ms=args.engine_ms, ratio=r, limit=args.limit, tokens=n, ok=ok),
                  open(args.out, "w"), indent=1)
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------------------------
# licence notices (PLAN section 4 item 9): every kernel that says it copies third-party code is named in NOTICE

COPY = re.compile(r"(copied from|adapted from|adaptation of|vendored from|ported from)", re.I)
CITE = re.compile(r"(omlx|mlx-lm|mlx_lm|llama\.cpp|vllm|flashinfer|tensorfold|splash)", re.I)


def cmd_notice(args):
    engine = os.path.abspath(args.engine)
    notice = os.path.join(engine, "..", "NOTICE")
    kdir = os.path.join(engine, "kernels")
    if not os.path.exists(notice) or not os.path.isdir(kdir):
        print("notice: no checkout (NOTICE or kernels/ missing): skipped")
        return 0
    text = open(notice).read()
    bad = 0
    for f in sorted(glob.glob(os.path.join(kdir, "**", "*.metal"), recursive=True) + glob.glob(os.path.join(engine, "src", "**", "*.h"), recursive=True)):
        head = "".join(open(f, errors="replace").readlines()[:40])
        rel = os.path.relpath(f, os.path.join(engine, ".."))
        named = os.path.basename(f) in text or (os.path.basename(f).startswith("mlx_") and f.endswith(".metal"))
        third = CITE.search(head) or re.search(r"\b(MIT|Apache)\b", head)  # internal adaptations are not notices
        if COPY.search(head) and third and not named and "no code copied" not in head.lower():
            print(f"MISSING from NOTICE: {rel} ({COPY.search(head).group(0)})")
            bad += 1
        elif CITE.search(head) and not named and args.verbose:
            print(f"design credit: {rel} cites {CITE.search(head).group(0)} (no copied code stated; fine, not a notice)")
    print(f"notice: {'ok' if not bad else f'{bad} file(s) copy third-party code and are not named in NOTICE'}")
    return 1 if bad else 0


# ----------------------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=ENGINE, help="engine dir holding build/ (default: this tree)")
    ap.add_argument("--guard", default=None, help="wrap model processes in tools/guard.sh, logging to GUARD.<run>.log")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("freeze")
    f.add_argument("--model", required=True)
    f.add_argument("--out")
    f.add_argument("--tokens", help="long token file (decode_test check), e.g. 4 x 2048")
    f.add_argument("--short", help="short token file (check at short chunks; spec_test)")
    f.add_argument("--qb-tokens", help="per-position token file (qdump paths)")
    f.add_argument("--presets", default="exact,fast")
    f.add_argument("--cb-split", default="0,16")
    f.add_argument("--chunks", default="1,24,256,1536")
    f.add_argument("--short-chunks", default="1,24")
    f.add_argument("--qdump-paths", default="")
    f.add_argument("--qdump-seqs", default="")
    f.add_argument("--P", type=int, default=2048)
    f.add_argument("--inv", default="", help="inv_dump args 'seq,P,H,R,N' to include its scenarios")
    f.add_argument("--draft")
    f.add_argument("--spec-n", type=int, default=128)
    f.add_argument("--keep", action="store_true", help="also store the dumps (diagnosis of a later difference)")

    c = sub.add_parser("check")
    c.add_argument("--bytes", action="store_true")
    c.add_argument("--baseline", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--draft")
    c.add_argument("--only", default="")

    rp = sub.add_parser("repeat")
    rp.add_argument("--model", required=True)
    rp.add_argument("--tokens", required=True, help="token file (decode_test check), e.g. 4 x 2048")
    rp.add_argument("--out", required=True)
    rp.add_argument("--n", type=int, default=3)
    rp.add_argument("--presets", default="fast")
    rp.add_argument("--cb-split", default="0")
    rp.add_argument("--chunks", default="1,24,256,1536")

    lg = sub.add_parser("logits")
    lg.add_argument("--model", required=True)
    lg.add_argument("--tokens", required=True)
    lg.add_argument("--kind", default="last:mlx_lm")
    lg.add_argument("--chunks", default="1,24,256,1536")
    lg.add_argument("--cb-split", default="0,16")
    lg.add_argument("--preset", default="fast")
    lg.add_argument("--py")
    lg.add_argument("--ref-py")

    r = sub.add_parser("refs")
    r.add_argument("action", choices=("make", "path", "import", "verify", "pack"))
    r.add_argument("--model", required=True)
    r.add_argument("--tokens", required=True)
    r.add_argument("--kind", required=True)
    r.add_argument("--py")
    r.add_argument("--P", type=int, default=2048)
    r.add_argument("--K", type=int, default=1024)
    r.add_argument("--file")
    r.add_argument("--note")
    r.add_argument("--force", action="store_true")
    r.add_argument("--full-hash", action="store_true")

    t = sub.add_parser("tokens")
    t.add_argument("--model", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--set", choices=("gate", "qb"), default="gate")
    t.add_argument("--B", type=int, default=4)
    t.add_argument("--T", type=int, default=2048)
    t.add_argument("--py")
    t.add_argument("--no-pin", action="store_true", help="qb: keep this interpreter's set (no stored-set pin)")

    q = sub.add_parser("quality")
    q.add_argument("action", choices=("run", "score", "summarize", "reproduce-qb", "positions"))
    q.add_argument("--set", help="positions: a registered set (gate/positions.py SETS)")
    q.add_argument("--arm", action="append", default=[], help="positions: NAME=DUMP (repeat); the first is the base")
    q.add_argument("--base", help="positions: the arm the paired CIs are against (default: the first)")
    q.add_argument("--K", type=int, default=4096, help="positions: R0 top-K kept in the pack")
    q.add_argument("--r0")
    q.add_argument("--r1")
    q.add_argument("--first-row", type=int)
    q.add_argument("--P-set", type=int, help="positions, tail sets: the tail start")
    q.add_argument("--model")
    q.add_argument("--tokens", help="qb token file (make_tokens.py); its .json beside it gives the domains")
    q.add_argument("--meta")
    q.add_argument("--out", default=".")
    q.add_argument("--data")
    q.add_argument("--refs", default="r0,r1,r1c512", help="first = the oracle the runs are scored against")
    q.add_argument("--paths", default="c1,v8,c256,c2048")
    q.add_argument("--cfgs", default="", help="per path, e.g. 'v8=exact fast w4a8;c256=exact qa8'")
    q.add_argument("--repeat", default="", help="cfg:path pairs run twice (determinism)")
    q.add_argument("--seqs", default="")
    q.add_argument("--P", type=int, default=2048)
    q.add_argument("--cb-split", type=int, default=0)
    q.add_argument("--py")
    q.add_argument("--title")
    q.add_argument("--force", action="store_true")
    q.add_argument("--drop-dumps", action="store_true", help="after scoring keep only sha256 of the engine dumps")
    q.add_argument("--qb", help="reproduce-qb: results/quality-baseline-2026-11-20")

    i = sub.add_parser("invariance")
    i.add_argument("action", choices=("run", "gtest", "batch"))
    i.add_argument("--model")
    i.add_argument("--tokens")
    i.add_argument("--out", default="inv-out")
    i.add_argument("--presets", default="exact,fast")
    i.add_argument("--preset", default="exact")
    i.add_argument("--cb-split", default="0,16")
    i.add_argument("--seq", type=int, default=1)
    i.add_argument("--P", type=int, default=2048)
    i.add_argument("--H", type=int, default=256)
    i.add_argument("--R", type=int, default=1)
    i.add_argument("--N", type=int, default=100000)
    i.add_argument("--groups", default="1,8")
    i.add_argument("--salt", type=int, default=0)
    i.add_argument("--keep", action="store_true")
    i.add_argument("--force", action="store_true")
    i.add_argument("--bytes", action="store_true", help="batch: rows alone == the same rows in a batch, byte for byte")
    i.add_argument("--dirs", default="", help="batch --bytes: compare two existing dump dirs 'ALONE,BATCHED'")
    o = sub.add_parser("overhead")
    o.add_argument("--engine-ms", type=float, required=True, help="the engine's own ms/step at B=1 (its bench)")
    o.add_argument("--served-ms", type=float, help="served ms/token, measured elsewhere")
    o.add_argument("--url", help="a running front end (measures greedy streamed decode)")
    o.add_argument("--served-model", default="default")
    o.add_argument("--prompt-file")
    o.add_argument("--n", type=int, default=256)
    o.add_argument("--limit", type=float, default=1.05)
    o.add_argument("--out")
    n = sub.add_parser("notice")
    n.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "invariance" and a.action == "run" and a.N == 100000:
        a.N = 64  # tail rows for inv_dump (100000 is the G-test's draw count)
    return {"freeze": cmd_freeze, "check": cmd_check, "repeat": cmd_repeat, "logits": cmd_logits, "refs": cmd_refs, "tokens": cmd_tokens,
            "quality": cmd_quality, "invariance": cmd_invariance, "overhead": cmd_overhead, "notice": cmd_notice}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
