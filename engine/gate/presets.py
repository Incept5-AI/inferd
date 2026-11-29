"""presets.py: engine environments the gate runs under.

Knob names are the registry's (src/core/config.h); keep them in step with it. `exact` turns off every approximation
(04-quality.md section 1.2) explicitly, as the engine's default preset (since 21 Nov) also does. `fast` is the engine's
`--preset fast` (exact + KV8 + ATTN_IQ). `legacy` is the engine's `--preset legacy`: the defaults before 21 Nov (0.4.4's
set: KV8, ATTN_IQ, W4A8, QA8 and PF8 by their auto rules, MOE_QA8, the ANE split by its machine rule). Baselines frozen
before 21 Nov recorded their `fast` runs with no preset, i.e. those old defaults: `gate.py check` runs such a run under
`legacy` (see presets.legacy_env). PF8=0 in the single-option configs: QA8 and MOE_QA8 run only on flipped weights
(W4A8=1), hence the W4A8_MAX=3 controls (results/quality-baseline-2026-11-20 "Surprising" 5).
"""
EXACT = "KV8=0 ATTN_IQ=0 W4A8=0 QA8=0 PF8=0 MOE_QA8=0 ANE_UNITS=0"

CFG = {
    "exact": EXACT,
    "fast": "INFERD_PRESET=fast",  # exact + KV8 + ATTN_IQ (since 21 Nov)
    "legacy": "INFERD_PRESET=legacy",  # the pre-21-Nov defaults (old baselines' preset-less `fast`)
    "kv8": "KV8=1 ATTN_IQ=0 W4A8=0 QA8=0 PF8=0 MOE_QA8=0 ANE_UNITS=0",
    "kv8iq": "KV8=1 ATTN_IQ=1 W4A8=0 QA8=0 PF8=0 MOE_QA8=0 ANE_UNITS=0",
    "w4a8": "KV8=0 ATTN_IQ=0 W4A8=1 QA8=0 PF8=0 MOE_QA8=0 ANE_UNITS=0",
    "qa8": "KV8=0 ATTN_IQ=0 W4A8=1 W4A8_MAX=3 QA8=1 PF8=0 MOE_QA8=0 ANE_UNITS=0",
    "flip": "KV8=0 ATTN_IQ=0 W4A8=1 W4A8_MAX=3 QA8=0 PF8=0 MOE_QA8=0 ANE_UNITS=0",
    "moeqa8": "KV8=0 ATTN_IQ=0 W4A8=1 W4A8_MAX=3 QA8=1 QA8_MIN=1000000 PF8=0 MOE_QA8=1 ANE_UNITS=0",
    "ane": "KV8=0 ATTN_IQ=0 W4A8=0 QA8=0 PF8=0 MOE_QA8=0",
    "pf8": "KV8=0 ATTN_IQ=0 W4A8=1 W4A8_MAX=3 QA8=0 PF8=1 MOE_QA8=0 ANE_UNITS=0",
    "statebf16": EXACT + " STATE_BF16=1",
    "kv4": "KV8=0 KV4=1 ATTN_IQ=0 W4A8=0 QA8=0 PF8=0 MOE_QA8=0 ANE_UNITS=0",
    "fastkv8": "INFERD_PRESET=legacy KV8=1",  # the old defaults + 8-bit KV (Gemma, whose default is bf16 KV)
    # MoE: the per-row GEMV path at every size instead of the expert-sorted gathered qmm (the sorted-vs-unsorted
    # control, results/m4-35b-moe-fix-2026-11-21)
    "nosort": EXACT + " MOE_SORT_MIN=100000000",
    "fastnosort": "INFERD_PRESET=legacy MOE_SORT_MIN=100000000",  # the old defaults, per-row MoE
    # q27-single (21 Nov): wxa16 on every 1..16-row linear (decode row included), and on verify rows only (3..16)
    "wxa16": EXACT + " WXA16_MIN=1 WXA16_STAGE=8 WXA16_TN=64",
    "wxa16v": EXACT + " WXA16_MIN=3 WXA16_STAGE=8 WXA16_TN=64",
    "ri0": EXACT + " ROW_INV=0",  # exactspec: the pre-ROW_INV routes (the MoE class's exact default before 857caf4)
    "kv8ri0": "KV8=1 ATTN_IQ=0 W4A8=0 QA8=0 PF8=0 MOE_QA8=0 ANE_UNITS=0 ROW_INV=0",
    "tiled": EXACT + " WXA16_TILED=2",  # tile-major repack: wxa16t for 1..16 rows (decode row included), qmmt above
    "hl1": EXACT + " ATTN_HILO=1",  # HiLo P in attn_mpp / attn_shared (bf16 KV)
    "hl3": EXACT + " ATTN_HILO=3",  # HiLo P and q
    # q27-single session 5 (22 Nov): the Neural Engine FFN split with N of 34 units (prefill steps of >= 512 rows),
    # W8A16 (ANE_A8=0) or rotated W8A8 gate/up (ANE_A8=1, the knob's default)
    "ane32w": "KV8=0 ATTN_IQ=0 W4A8=0 QA8=0 PF8=0 MOE_QA8=0 ANE_UNITS=32 ANE_A8=0",
    "ane33w": "KV8=0 ATTN_IQ=0 W4A8=0 QA8=0 PF8=0 MOE_QA8=0 ANE_UNITS=33 ANE_A8=0",
    "ane": "INFERD_PRESET=ane",  # session 6: the named opt-in preset (= ane32)
    "ane12": "KV8=0 ATTN_IQ=0 W4A8=0 QA8=0 PF8=0 MOE_QA8=0 ANE_UNITS=12 ANE_A8=1",  # session 6: the M5 Pro's best count
    "ane16": "KV8=0 ATTN_IQ=0 W4A8=0 QA8=0 PF8=0 MOE_QA8=0 ANE_UNITS=16 ANE_A8=1",
    "ane32": "KV8=0 ATTN_IQ=0 W4A8=0 QA8=0 PF8=0 MOE_QA8=0 ANE_UNITS=32 ANE_A8=1",
}

# qdump paths: history [0, P) in H-row steps, scored tail [P, T) in R-row blocks, G sequences per step, RELM=1
# recomputes the scored rows' lm_head at M <= 2 (as served for a prompt's last row). See tools/qdump.mm.
PATHS = {
    "c1": (1, 1, 2, 0),        # pure decode (2 sequences per step: M = 2 stays on qmv4)
    "v8": (2048, 8, 1, 0),     # 8-row verify blocks after a 2,048-row prefill (in-step lm_head, as served)
    "v5": (2048, 5, 1, 0),     # 5-row verify blocks (the many-agent block size)
    "v4": (2048, 4, 1, 0),     # Flash-Next verify blocks
    "c256": (256, 256, 1, 1),  # 256-row prefill chunks
    "c2048": (2048, 512, 1, 1),  # one 2,048-row chunk, then a 512-row chunk
}

DEFAULT_CFGS = {
    "c1": "exact kv8 fast",
    "v8": "exact fast kv8 kv8iq w4a8",
    "v5": "exact fast kv8 kv8iq w4a8",
    "v4": "exact fast kv8 kv8iq w4a8",
    "c256": "exact fast kv8 qa8",
    "c2048": "exact fast kv8 qa8",
}


def env_of(cfg):
    """'A=1 B=2' -> {'A': '1', 'B': '2'}; unknown config names raise."""
    s = CFG[cfg]
    return dict(kv.split("=", 1) for kv in s.split())


def legacy_env(run):
    """A baseline run's env as frozen; a pre-21-Nov `fast` run (no INFERD_PRESET: the old defaults) gets the legacy preset."""
    env = dict(run.get("env", {}))
    if run.get("preset") in ("fast", "fastkv8") and "INFERD_PRESET" not in env:
        env["INFERD_PRESET"] = "legacy"
    return env
