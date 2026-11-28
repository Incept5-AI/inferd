"""Host tests for the gate harness (no GPU, no model): python gate/tests/test_gate.py [-v]
GATE_QB=<results/quality-baseline-2026-11-20> also checks that the 20 Nov 27B tables re-derive byte for byte."""
import importlib
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GATE = os.path.dirname(HERE)
ENGINE = os.path.dirname(GATE)
sys.path.insert(0, GATE)
import criteria  # noqa: E402
import refcache  # noqa: E402


def rand_logits(n, V, seed, scale=3.0):
    r = np.random.default_rng(seed)
    return (r.standard_normal((n, V)) * scale).astype(np.float32)


class Metrics(unittest.TestCase):
    def test_score_block_matches_direct(self):
        x0, xc = rand_logits(5, 300, 1), rand_logits(5, 300, 2)
        nxt = np.array([3, 7, -1, 10, 299])
        m = criteria.score_block(x0, xc, nxt)
        for i in range(5):
            p = np.exp(x0[i].astype(np.float64) - x0[i].max()); p /= p.sum()
            q = np.exp(xc[i].astype(np.float64) - xc[i].max()); q /= q.sum()
            self.assertAlmostEqual(m["kl"][i], float((p * np.log(p / q)).sum()), places=10)
            if nxt[i] >= 0:
                self.assertAlmostEqual(m["nll0"][i], -np.log(p[nxt[i]]), places=10)
            else:
                self.assertTrue(np.isnan(m["nllc"][i]))
            self.assertAlmostEqual(m["margin"][i], float(x0[i, m["top0"][i]]) - float(x0[i, m["topc"][i]]), places=12)

    def test_identical_is_zero(self):
        x = rand_logits(4, 100, 3)
        m = criteria.score_block(x, x.copy(), np.array([1, 2, 3, -1]))
        self.assertTrue(np.allclose(m["kl"], 0, atol=1e-12))
        self.assertTrue((m["top0"] == m["topc"]).all())

    def test_coarse_kl_lower_bound(self):
        x0 = rand_logits(6, 2000, 4)
        xc = x0 + rand_logits(6, 2000, 5, 0.3)
        full = criteria.score_block(x0, xc, np.full(6, -1))["kl"]
        for K in (8, 64, 512):
            idx, lp, tail = criteria.topk_pack(x0, K)
            c = criteria.coarse_kl(idx, lp, tail, xc)
            self.assertTrue((c <= full + 1e-9).all(), (K, c, full))
            self.assertTrue((c >= -1e-12).all())
        idx, lp, tail = criteria.topk_pack(x0, 2000)  # K = V: the partition is the vocabulary
        self.assertTrue(np.allclose(criteria.coarse_kl(idx, lp, tail, xc), full, atol=1e-6))

    def test_bootstrap_reproducible_and_brackets(self):
        r = np.random.default_rng(0)
        d = r.standard_normal(1200) * 0.1 + 0.5
        s = np.repeat(np.arange(12), 100)
        a = criteria.boot(d, s, np.random.default_rng(0))
        b = criteria.boot(d, s, np.random.default_rng(0))
        self.assertEqual(a, b)
        self.assertLess(a[1], a[0])
        self.assertLess(a[0], a[2])

    def test_poisson_quantile(self):
        self.assertEqual(criteria.poisson_q(1.0, 0.99), 4)
        self.assertEqual(criteria.poisson_q(0.0, 0.99), 0)

    def _positions(self, kl, seed):
        r = np.random.default_rng(seed)
        n = len(kl)
        top0 = r.integers(0, 50, n)
        return dict(seq=np.repeat(np.arange(12), n // 12), pos=np.tile(np.arange(n // 12), 12), kl=kl, top0=top0,
                    topc=top0.copy(), margin=np.zeros(n), nll0=np.ones(n), nllc=np.ones(n), cos=np.ones(n))

    def test_verdict_separates(self):
        r = np.random.default_rng(1)
        base = np.exp(r.standard_normal(1200) * 2 - 9)
        r1 = self._positions(base, 1)
        same = self._positions(base * np.exp(r.standard_normal(1200) * 0.1), 2)
        worse = self._positions(base * 3.0, 3)
        tau = 1.0
        band = criteria.band_stats(r1, [], tau)
        self.assertTrue(criteria.verdict(same, r1, band, tau)["pass"])
        v = criteria.verdict(worse, r1, band, tau)
        self.assertFalse(v["pass"])
        self.assertFalse(v["checks"]["median"])

    def _small(self, kl, units):
        n = len(kl)
        top0 = np.zeros(n, np.int64)
        return dict(seq=np.arange(n) // (n // units), pos=np.arange(n), kl=kl, top0=top0, topc=top0.copy(),
                    margin=np.zeros(n), nll0=np.ones(n), nllc=np.ones(n), cos=np.ones(n))

    def test_median_floor(self):
        """ink8k0-like: 512 positions, half near-certain (KL ~1e-7), median ~5e-6. An arm with R1's distribution
        has a point ratio near 1 but a ratio upper bound > 1.25 (too few positions); the floor passes it. The same
        arm 2x worse at every position, still below the floor in absolute terms, fails; so does a near-R1 arm whose
        median sits above the floor."""
        r = np.random.default_rng(7)
        n, units = 512, 128
        conf = r.random(n) < 0.48
        base = np.where(conf, np.exp(r.standard_normal(n) - 15), np.exp(r.standard_normal(n) * 2.0 - 9.0))
        r1 = self._small(base, units)
        tau = 1.0
        band = criteria.band_stats(r1, [], tau)
        near = self._small(base * np.exp(r.standard_normal(n) * 1.0), units)
        v = criteria.verdict(near, r1, band, tau)
        self.assertGreater(v["median_ratio_hi"], 1.25)  # the old rule's failure
        self.assertLessEqual(v["median_ratio"], 1.25)
        self.assertLessEqual(v["kl_median_hi"], criteria.RULE["median_floor"])
        self.assertTrue(v["checks"]["median"])
        self.assertTrue(v["median_by_floor"])
        worse = criteria.verdict(self._small(near["kl"] * 2.0, units), r1, band, tau)
        self.assertLessEqual(worse["kl_median_hi"], criteria.RULE["median_floor"])
        self.assertGreater(worse["median_ratio"], 1.25)
        self.assertFalse(worse["checks"]["median"])
        self.assertFalse(worse["median_by_floor"])
        big = criteria.verdict(self._small(near["kl"] * 100.0, units), self._small(base * 100.0, units), band, tau)
        self.assertAlmostEqual(big["median_ratio"], v["median_ratio"], places=9)
        self.assertGreater(big["kl_median_hi"], criteria.RULE["median_floor"])
        self.assertFalse(big["checks"]["median"])
        r0like = self._small(r.standard_normal(n) * 1e-14, units)  # R1 == R0 (ink8k ran with --r1 = R0): no floor pass
        self.assertFalse(criteria.verdict(near, r0like, criteria.band_stats(r0like, [], tau), tau)["checks"]["median"])

    def test_floor_keeps_old_numbers(self):
        """The floor's bootstrap is drawn last: D, the median ratio and their intervals are those of the old rule."""
        r = np.random.default_rng(3)
        base = np.exp(r.standard_normal(1200) * 2 - 9)
        r1, x = self._positions(base, 1), self._positions(base * np.exp(r.standard_normal(1200) * 0.3), 2)
        band = criteria.band_stats(r1, [], 1.0)
        v = criteria.verdict(x, r1, band, 1.0)
        rng = np.random.default_rng(1)
        D, Dlo, Dhi = criteria.boot(*criteria.pair(x, r1, lambda q: q["kl"]), rng)
        mr = criteria.boot_stat(x, r1, lambda ix, iy: float(np.median(x["kl"][ix]) / np.median(r1["kl"][iy])), rng)
        self.assertEqual((v["D"], v["D_lo"], v["D_hi"]), (D, Dlo, Dhi))
        self.assertEqual((v["median_ratio"], v["median_ratio_lo"], v["median_ratio_hi"]), mr)


class QB(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("GATE_QB"), "set GATE_QB to results/quality-baseline-2026-11-20")
    def test_reproduces_tables(self):
        import gate
        self.assertEqual(gate.reproduce_qb(os.environ["GATE_QB"]), 0)


class Shims(unittest.TestCase):
    def test_import_is_moved_module(self):
        sys.path.insert(0, os.path.join(ENGINE, "tools"))
        for name in ("ref_logits", "tie_check"):
            sys.modules.pop(name, None)
            m = importlib.import_module(name)
            self.assertTrue(m.__file__.endswith(os.path.join("gate", "refs", name + ".py")), m.__file__)
        import ref_logits
        self.assertEqual(len(ref_logits.corpus()), 4)  # the checkout's texts found from the new location

    def test_script_runs_moved_file(self):
        p = subprocess.run([sys.executable, os.path.join(ENGINE, "tools", "ref_logits.py"), "--help"],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0)
        self.assertIn("compare-bin", p.stdout)


class Cache(unittest.TestCase):
    def test_ckpt_id_and_import(self):
        with tempfile.TemporaryDirectory() as d:
            m = os.path.join(d, "model")
            os.makedirs(m)
            json.dump({"model_type": "x"}, open(os.path.join(m, "config.json"), "w"))
            hdr = json.dumps({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
            with open(os.path.join(m, "model.safetensors"), "wb") as f:
                f.write(len(hdr).to_bytes(8, "little") + hdr + b"\0" * 8)
            cid = refcache.ckpt_id(m)
            self.assertEqual(len(cid), 16)
            toks = os.path.join(d, "t.txt")
            open(toks, "w").write("1 3\n1 2 3\n")
            ref = os.path.join(d, "ref.bin")
            np.zeros((1, 5), np.float32).tofile(ref)
            old = refcache.ROOT
            refcache.ROOT = os.path.join(d, "cache")
            try:
                e = refcache.import_bin(m, toks, "last:mlx_lm", ref)
                self.assertEqual(refcache.lookup(m, toks, "last:mlx_lm"), e)
                self.assertEqual(refcache.verify(e), [])
                open(os.path.join(e, "last.bin"), "ab").write(b"x")
                self.assertEqual(refcache.verify(e), ["last.bin"])
                json.dump({"model_type": "y"}, open(os.path.join(m, "config.json"), "w"))
                self.assertNotEqual(refcache.ckpt_id(m), cid)  # a changed config is a different checkpoint
            finally:
                refcache.ROOT = old


class C2(unittest.TestCase):
    """C2 tooling: batch bytes compare, served-overhead verdict, exact-kernel lint."""
    def test_batch_bytes_dirs(self):
        import gate
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a"), os.path.join(d, "b")
            os.makedirs(a), os.makedirs(b)
            x = rand_logits(3, 8, 1).view(np.uint32) >> 16
            x.astype(np.uint16).tofile(os.path.join(a, "s0.bf16"))
            x.astype(np.uint16).tofile(os.path.join(b, "s0.bf16"))
            y = x.copy()
            y[2, 5] ^= 1
            x.astype(np.uint16).tofile(os.path.join(a, "s1.bf16"))
            y.astype(np.uint16).tofile(os.path.join(b, "s1.bf16"))
            rows = {f: (same, why) for f, same, why in gate.compare_dump_dirs(a, b)}
            self.assertTrue(rows["s0.bf16"][0])
            self.assertFalse(rows["s1.bf16"][0])
            self.assertIn("first at element 21", rows["s1.bf16"][1])
            rc = gate.main(["invariance", "batch", "--dirs", f"{a},{a}", "--out", os.path.join(d, "o")])
            self.assertEqual(rc, 0)
            rc = gate.main(["invariance", "batch", "--dirs", f"{a},{b}", "--out", os.path.join(d, "o")])
            self.assertEqual(rc, 1)

    def test_overhead(self):
        import gate
        self.assertTrue(gate.overhead_verdict(10.4, 10.0, 1.05)[1])
        self.assertFalse(gate.overhead_verdict(10.6, 10.0, 1.05)[1])
        self.assertEqual(gate.main(["overhead", "--engine-ms", "20", "--served-ms", "20.9"]), 0)
        self.assertEqual(gate.main(["overhead", "--engine-ms", "20", "--served-ms", "21.2"]), 1)

    def test_exact_lint(self):
        sys.path.insert(0, os.path.join(ENGINE, "tools"))
        import exact_lint
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "kernels"))
            k = lambda n, t: open(os.path.join(d, "kernels", n), "w").write(t)
            k("a.metal", "kernel void f(device atomic_int* c) {}\n")
            k("b.metal", "threadgroup atomic_uint h[4]; // exact-lint: ok integer counts\n")
            k("c.metal", "threadgroup atomic_uint h[4];\n")
            k("d.metal", "kernel void g() {}\n")
            open(os.path.join(d, "build.sh"), "w").write(
                'EXACT=(-fno-fast-math -ffp-contract=off)\n'
                'xcrun metal -O3 "${EXACT[@]}" -c kernels/a.metal -o x\n'
                'xcrun metal -O3 "${EXACT[@]}" -c kernels/b.metal -o x\n'
                'xcrun metal -O3 -fno-fast-math -ffp-contract=off -c kernels/c.metal -o x\n'
                'xcrun metal -O3 -fno-fast-math -c kernels/d.metal -o x\n'
                'xcrun metal -O3 -c kernels/e.metal -o x\n')
            srcs, _, bad = exact_lint.lint(d)
            self.assertEqual(sorted(srcs), ["kernels/a.metal", "kernels/b.metal", "kernels/c.metal", "kernels/d.metal"])
            text = "\n".join(bad)
            self.assertIn("a.metal:1: device-scope", text)
            self.assertNotIn("b.metal", text)
            self.assertIn("c.metal:1: threadgroup atomic", text)
            self.assertIn("d.metal: built -fno-fast-math without -ffp-contract=off", text)
            self.assertEqual(len(bad), 3)
        self.assertEqual(exact_lint.lint(ENGINE)[2], [])  # this tree is clean

    def test_knob_lint(self):
        """knob registry Q1 (28 Nov): a getenv outside config.h, or an unregistered KN:: / setenv name, is a finding."""
        sys.path.insert(0, os.path.join(ENGINE, "tools"))
        import knob_lint
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "src", "core"))
            os.makedirs(os.path.join(d, "tools"))
            open(os.path.join(d, "src", "core", "config.h"), "w").write(
                '  X(KV8, Correctness, Approx, Flag, 1, "", 0, 1, "x") \\\n  const char* e = getenv(name);\n')
            open(os.path.join(d, "tools", "a.mm"), "w").write(
                'int a = knob::i(KN::KV8);\nconst char* b = getenv("KV8");\nint c = knob::i(KN::NOT_A_KNOB);\n'
                'void f() { setenv("ALSO_NOT", "1", 1); }\n// getenv("in a comment") is fine\n')
            text = "\n".join(knob_lint.lint(d))
            self.assertIn("tools/a.mm:2: getenv outside the registry", text)
            self.assertIn("tools/a.mm:3: NOT_A_KNOB is not a registered knob", text)
            self.assertIn("tools/a.mm:4: ALSO_NOT is not a registered knob", text)
            self.assertNotIn("src/core/config.h:", text)  # getenv inside the registry is allowed
            self.assertNotIn(":5:", text)
        self.assertEqual(knob_lint.lint(ENGINE), [])  # this tree is clean


class C1(unittest.TestCase):
    """quality gate v2 (gate.py quality positions) on a synthetic f32rows set: pack, cache, D10, EOT, paired CI."""
    def test_positions_synthetic(self):
        import positions
        with tempfile.TemporaryDirectory() as d:
            V, B, T, S = 64, 8, 40, 4
            m = os.path.join(d, "model")
            os.makedirs(m)
            json.dump({"eos_token_id": [7]}, open(os.path.join(m, "config.json"), "w"))
            r = np.random.default_rng(3)
            seqs = r.integers(0, V, (B, T))
            seqs[0, 4] = 7  # position 3 predicts an end-of-turn token
            toks = os.path.join(d, "t.txt")
            open(toks, "w").write(f"{B} {T}\n" + "\n".join(" ".join(map(str, q)) for q in seqs) + "\n")
            n = B * (T // S)
            r0 = rand_logits(n, V, 1)
            files = {}
            for seed, (name, scale) in enumerate((("r0", 0), ("r1", 0.05), ("base", 0.035), ("worse", 0.4))):
                x = r0 + scale * rand_logits(n, V, 10 + seed, 1.0)
                files[name] = os.path.join(d, name + ".bin")
                x.astype(np.float32).tofile(files[name])
            positions.SETS["synt"] = dict(model=m, toks=toks, form="f32rows", stride=S, r0=files["r0"], r1=files["r1"])
            old = refcache.ROOT
            refcache.ROOT = os.path.join(d, "cache")
            try:
                out = os.path.join(d, "out")
                text, res = positions.run("synt", [("base", files["base"]), ("worse", files["worse"])], out=out, K=16,
                                          log=lambda *a: None)
                self.assertEqual(res["rows"], n)
                self.assertEqual(res["eot_positions"] >= 1, True)
                # coarse KL at K=16 of V=64 vs the full KL: a lower bound, close
                full = criteria.score_block(r0, np.fromfile(files["base"], np.float32).reshape(n, V),
                                            np.full(n, -1))["kl"]
                self.assertLessEqual(res["arms"]["base"]["mean"], full.mean() + 1e-9)
                self.assertGreater(res["arms"]["base"]["mean"], 0.5 * full.mean())
                self.assertTrue(res["arms"]["base"]["d10"]["pass"], res["arms"]["base"]["d10"]["checks"])
                self.assertFalse(res["arms"]["worse"]["d10"]["pass"])
                self.assertGreater(res["arms"]["worse"]["ci95"][0], 0)  # worse than base, CI excludes 0
                self.assertIn("D10", text)
                # second run: pack and arm scores come from the caches
                os.remove(files["r0"])
                text2, res2 = positions.run("synt", [("base", files["base"])], out=out, K=16, log=lambda *a: None)
                self.assertEqual(res2["arms"]["base"]["mean"], res["arms"]["base"]["mean"])
            finally:
                refcache.ROOT = old
                positions.SETS.pop("synt", None)


class C2c(unittest.TestCase):
    """gate.py child_env (22 Nov, FN lane): the caller's engine knobs never reach the engine; GATE_EXTRA_ENV does, and an
    arm run through it changes the config the engine resolves (registry_test --print-config, host-only)."""
    def setUp(self):
        import gate
        self.g = gate
        self.saved = {k: os.environ.get(k) for k in ("GATE_EXTRA_ENV", "ADMIT_RESERVE")}

    def tearDown(self):
        for k, v in self.saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_child_env(self):
        os.environ.pop("GATE_EXTRA_ENV", None)
        os.environ["ADMIT_RESERVE"] = "77"
        self.assertNotIn("ADMIT_RESERVE", self.g.child_env(ENGINE, {"CB_SPLIT": "0"}))
        os.environ["GATE_EXTRA_ENV"] = "ADMIT_RESERVE=99"
        e = self.g.child_env(ENGINE, {"CB_SPLIT": "0"})
        self.assertEqual((e["ADMIT_RESERVE"], e["CB_SPLIT"]), ("99", "0"))
        os.environ["GATE_EXTRA_ENV"] = "NOT_A_KNOB_XYZ=1"
        with self.assertRaises(SystemExit):
            self.g.child_env(ENGINE, {})

    def test_arm_changes_resolved_config(self):
        tool = os.path.join(ENGINE, "build", "registry_test")
        if not os.path.exists(tool):
            self.skipTest("build/registry_test missing (./build.sh)")

        def resolved(extra):
            os.environ["ADMIT_RESERVE"] = "77"  # inherited: must be ignored
            if extra:
                os.environ["GATE_EXTRA_ENV"] = extra
            else:
                os.environ.pop("GATE_EXTRA_ENV", None)
            out = subprocess.run([tool, "--print-config"], env=self.g.child_env(ENGINE, {}), capture_output=True,
                                 text=True, check=True).stdout
            return next(l.split("\t")[1:3] for l in out.splitlines() if l.startswith("ADMIT_RESERVE\t"))
        self.assertEqual(resolved(""), ["512", "default"])
        v, src = resolved("ADMIT_RESERVE=99")
        self.assertEqual(v, "99")
        self.assertNotEqual(src, "default")


if __name__ == "__main__":
    unittest.main()
