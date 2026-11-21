"""presets.py: engine environments the gate runs under, until P2's config registry gives `--preset exact|fast`.

Knob names are inferd main's (CLAUDE.md "Env knobs"); P2 must keep them or update this file in the same commit.
`exact` turns off every default approximation (04-quality.md section 1.2); `fast` is the engine's defaults (0.4.4's set:
KV8, ATTN_IQ, W4A8, QA8, MOE_QA8, and the ANE split where it is on). PF8=0 everywhere: with W4A8 on and QA8 off the
tools auto-enable PF8. QA8 and MOE_QA8 run only on flipped weights (W4A8=1), hence the W4A8_MAX=3 controls
(results/quality-baseline-2026-11-20 "Surprising" 5).
"""
EXACT = "KV8=0 ATTN_IQ=0 W4A8=0 QA8=0 PF8=0 MOE_QA8=0 ANE_UNITS=0"

CFG = {
    "exact": EXACT,
    "fast": "",  # the engine's defaults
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
    "fastkv8": "KV8=1",  # defaults + 8-bit KV (Gemma, whose default is bf16 KV)
    # MoE: the per-row GEMV path at every size instead of the expert-sorted gathered qmm (the sorted-vs-unsorted
    # control, results/m4-35b-moe-fix-2026-11-21)
    "nosort": EXACT + " MOE_SORT_MIN=100000000",
    "fastnosort": "MOE_SORT_MIN=100000000",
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
