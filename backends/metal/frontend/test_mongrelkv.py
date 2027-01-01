"""End-to-end FastAPI & unit tests for inferd's opt-in MongrelKV v1/v2 integration.

Exercises the real `serve.py` ASGI stack (Guard + FastAPI + Engine JSON-lines socket)
with stub tokenizer / FakeInferd alongside the canonical `mongrelkv` Python SDK.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]


def _conformance_dir() -> Path:
    env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
    if env:
        return Path(env)
    return REPO_ROOT.parent / "mongrelkv" / "conformance"


def _qwen4_conformance_config_dict() -> dict:
    """Checkpoint config.json matching conformance/positive/mhsp_*.mhsp geometry."""
    return {
        "model_type": "qwen4_moe",
        "eos_token_id": [2],
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "full_attention_interval": 2,
        "layer_types": ["full_attention", "linear_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "indexer_head_dim": 16,
        "indexer_compress_ratio": 2,
        "ple_layer_ids": [2],
        "ple_conv_kernel_size": 3,
        "ple_ngram": 2,
        "hc_count": 2,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "vocab_size": 1024,
    }


def _bolt_config_dict() -> dict:
    return {
        "model_type": "gemma4",
        "eos_token_id": [2],
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 2,
        "head_dim": 256,
        "global_head_dim": 512,
        "layer_types": ["full_attention" if i in (5, 11, 17, 23) else "sliding_attention" for i in range(24)],
    }


class _StubTok:
    def apply_chat_template(
        self, msgs, tools=None, add_generation_prompt=False, tokenize=False, **kw
    ):
        out = "".join(
            f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n"
            for m in msgs
        )
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + (
                "" if kw.get("enable_thinking", True) else "<think>\n\n</think>\n\n"
            )
        return out

    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)

    def convert_tokens_to_ids(self, t):
        return 7

    def get_vocab(self):
        return {"<|im_end|>": 2}


def _import_serve():
    model = tempfile.mkdtemp(prefix="inferd-mk-model-")
    (Path(model) / "config.json").write_text(json.dumps(_qwen4_conformance_config_dict()))
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda _path: _StubTok())
    sys.modules["transformers"] = tf
    sys.modules["vision"] = types.SimpleNamespace(has_images=lambda _msgs: False)
    argv, sys.argv = sys.argv, [
        "serve.py",
        "--model",
        model,
        "--name",
        "Qwen4-35B-A3B",
        "--socket",
        "/nonexistent.sock",
    ]
    os.environ.pop("INFERD_API_KEY", None)
    os.environ.pop("INFERD_MONGREL_KV_DIR", None)
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    try:
        import serve  # type: ignore
    finally:
        sys.argv = argv
    return serve, Path(model)


S, MODEL_DIR = _import_serve()
import httpx  # noqa: E402
import mongrel_kv_bridge as mk_mod  # noqa: E402


class _FakeInferd:
    def __init__(self, eng, reply_text: str = "ok"):
        self.eng = eng
        self.reader = asyncio.StreamReader()
        self.gens: list[dict] = []
        self.ops: list[dict] = []
        self.tokens = [ord(c) for c in reply_text]

    def write(self, data):
        for line in bytes(data).decode().splitlines():
            m = json.loads(line)
            self.ops.append(m)
            asyncio.get_running_loop().create_task(self.handle(m))

    async def drain(self):
        return None

    def is_closing(self):
        return False

    def send(self, ev):
        self.reader.feed_data((json.dumps(ev) + "\n").encode())

    async def handle(self, m):
        op, rid = m["op"], m["id"]
        if op == "gen":
            self.gens.append(m)
            for t in self.tokens[: m.get("max_tokens", 16)]:
                self.send({"id": rid, "t": [t]})
            self.send(
                {
                    "id": rid,
                    "done": "stop",
                    "p": len(m.get("tokens", [])) + int(m.get("mongrel_kv_prefix_tokens") or 0),
                    "c": len(self.tokens),
                    "cached": int(m.get("mongrel_kv_prefix_tokens") or 0),
                }
            )


def _fresh_engine(*, reply_text: str = "ok"):
    eng = S.Engine()
    fake = _FakeInferd(eng, reply_text=reply_text)
    eng.writer = fake
    eng.alive = True
    S.engine = eng
    S.contexts.clear()
    S._ctx_locks.clear()
    S._sessions.clear()
    S._ctx_pending.clear()
    S._ctx_new.clear()
    S._prep_sem = None
    eng.background(eng.pump(fake.reader))
    return eng, fake


def _client():
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=S.Guard(S.app)), base_url="http://t"
    )


class InferdMongrelKvTests(unittest.TestCase):
    def setUp(self):
        self.conf = _conformance_dir()
        if not self.conf.is_dir():
            self.skipTest(f"conformance dir missing: {self.conf}")
        try:
            import mongrelkv  # noqa: F401
        except ModuleNotFoundError:
            sibling_py = REPO_ROOT.parent / "mongrelkv" / "python"
            if sibling_py.is_dir() and str(sibling_py) not in sys.path:
                sys.path.insert(0, str(sibling_py))
            try:
                import mongrelkv  # noqa: F401
            except ModuleNotFoundError:
                self.skipTest("canonical mongrelkv Python package not available")
        self.vectors = json.loads((self.conf / "vectors.json").read_text())
        self._orig_cfg = S.MONGREL_KV
        self._orig_name = S.args.name
        self._orig_max_len = S.args.max_model_len
        self.bolt_tgt = mk_mod.ModelTargetConfig.from_config_dict(_bolt_config_dict())
        self.q4_tgt = mk_mod.ModelTargetConfig.from_config_dict(_qwen4_conformance_config_dict())
        self.chsp_tgt = mk_mod.ModelTargetConfig(kind="chsp", model_type="cascade3")

    def tearDown(self):
        S.MONGREL_KV = self._orig_cfg
        S.args.name = self._orig_name
        S.args.max_model_len = self._orig_max_len

    def _chat(self, page_spec, *, system: str | None = None, multi: bool = False):
        msgs = []
        if system is not None:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": "Hello"})
        key = "mongrel_kv_pages" if multi else "mongrel_kv_page"
        return {"model": "Qwen4-35B-A3B", "messages": msgs, key: page_spec}

    def test_e2e_disabled_zero_overhead_live_socket_and_limits(self):
        async def main():
            S.MONGREL_KV = mk_mod.MongrelKvConfig()
            S.args.name = "Qwen4-35B-A3B"
            _eng, fake = _fresh_engine()
            async with _client() as c:
                # 1. Standard request without MongrelKV succeeds with zero overhead & zero MK fields!
                r_std = await c.post(
                    "/v1/chat/completions",
                    json={"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(r_std.status_code, 200, r_std.text)
                self.assertEqual(len(fake.gens), 1)
                self.assertNotIn("mongrel_kv", fake.gens[0])

                # 2. Disabled by default: /v1/chat/completions, /v1/completions, /v1/contexts fail closed 400!
                for url, payload in (
                    ("/v1/chat/completions", self._chat("nonexistent.mhsp")),
                    ("/v1/completions", {"model": "Qwen4-35B-A3B", "prompt": "hi", "mongrel_kv_page": "x.mhsp"}),
                    ("/v1/contexts", {"name": "c1", "messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": "x.mhsp"}),
                ):
                    r = await c.post(url, json=payload)
                    self.assertEqual(r.status_code, 400)
                    self.assertEqual(r.json()["error"]["code"], "mongrel_kv_disabled")

                # 3. Enabled with real checkpoint config.json: /v1/completions & /v1/contexts reject;
                #    /v1/chat/completions forwards full validated page specs + salt + sys_sha live over socket!
                S.MONGREL_KV = mk_mod.MongrelKvConfig(allowed_dirs=(self.conf,), target=self.q4_tgt)
                for url, payload in (
                    ("/v1/completions", {"model": "Qwen4-35B-A3B", "prompt": "hi", "mongrel_kv_page": "positive/mhsp_v2_int8_g32.mhsp"}),
                    ("/v1/contexts", {"name": "c1", "messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": "positive/mhsp_v2_int8_g32.mhsp"}),
                ):
                    r = await c.post(url, json=payload)
                    self.assertEqual(r.status_code, 400)
                    self.assertEqual(r.json()["error"]["code"], "invalid_mongrel_kv_request")

                _eng2, fake2 = _fresh_engine()
                r_live = await c.post(
                    "/v1/chat/completions",
                    json=self._chat("positive/mhsp_v2_int8_g32.mhsp", system="You are helpful."),
                )
                self.assertEqual(r_live.status_code, 200, r_live.text)
                self.assertEqual(len(fake2.gens), 1)
                g = fake2.gens[0]
                self.assertEqual(g["no_cache"], 1)
                self.assertEqual(g["mongrel_kv"], 1)
                self.assertEqual(g["mongrel_kv_prefix_tokens"], 4)
                self.assertTrue(g["mongrel_kv_salt"].startswith("mongrelkv:"))
                self.assertEqual(len(g["mongrel_kv_sys_sha"]), 64)
                import zlib
                mhsp_raw = (self.conf / "positive/mhsp_v2_int8_g32.mhsp").read_bytes()
                self.assertEqual(
                    g["mongrel_kv_pages"],
                    [
                        {
                            "path": "positive/mhsp_v2_int8_g32.mhsp",
                            "expected_sha256": hashlib.sha256(mhsp_raw).hexdigest(),
                            "expected_crc32": zlib.crc32(mhsp_raw) & 0xFFFFFFFF,
                        }
                    ],
                )
                self.assertNotIn("session", g)
                self.assertNotIn("gen_snap", g)
                self.assertNotIn("snap_at", g)
                self.assertNotIn("_thinks", g)
                decoded_prompt = _StubTok().decode(g["tokens"])
                self.assertIn("<think>\n\n</think>", decoded_prompt)

                # 4. Effective prompt_tokens (suffix + mk_prefix.end_pos) enforced against max_context & LIM.prompt_tokens!
                suffix_len = len(g["tokens"])
                r_mc = await c.post(
                    "/v1/chat/completions",
                    json={
                        **self._chat("positive/mhsp_v2_int8_g32.mhsp", system="You are helpful."),
                        "max_context": suffix_len + 2,  # suffix fits alone, but suffix + 4 prefix tokens exceeds!
                    },
                )
                self.assertEqual(r_mc.status_code, 400)
                self.assertEqual(r_mc.json()["error"]["code"], "context_length_exceeded")

                # 5. structured_chat with MongrelKV: json_retries > 0 fails closed 400; omitted retries runs ONLY 1 attempt!
                r_jr = await c.post(
                    "/v1/chat/completions",
                    json={
                        **self._chat("positive/mhsp_v2_int8_g32.mhsp"),
                        "response_format": {"type": "json_object"},
                        "json_retries": 1,
                    },
                )
                self.assertEqual(r_jr.status_code, 400)
                self.assertEqual(r_jr.json()["error"]["code"], "invalid_mongrel_kv_request")

                _eng3, fake3 = _fresh_engine(reply_text="not-json")
                r_s1 = await c.post(
                    "/v1/chat/completions",
                    json={
                        **self._chat("positive/mhsp_v2_int8_g32.mhsp"),
                        "response_format": {"type": "json_object"},
                    },
                )
                self.assertEqual(r_s1.status_code, 422)
                self.assertEqual(len(fake3.gens), 1)  # NEVER retried with mutated transcript!

                # 6. Active model profile returning thinks()=True fails closed 400!
                fake_profile = SimpleNamespace(
                    template_kwargs=lambda kw: kw,
                    prompt=lambda text, _kw: text,
                    thinks=lambda _kw: True,
                )
                with mock.patch.object(S, "PROFILE", fake_profile):
                    r_pthink = await c.post(
                        "/v1/chat/completions",
                        json=self._chat("positive/mhsp_v2_int8_g32.mhsp"),
                    )
                    self.assertEqual(r_pthink.status_code, 400)
                    self.assertEqual(r_pthink.json()["error"]["code"], "invalid_mongrel_kv_request")

        asyncio.run(main())

    def test_all_11_positive_and_all_negative_conformance_vectors(self):
        cfg = mk_mod.MongrelKvConfig(allowed_dirs=(self.conf,), strict_bolt_geometry=True)
        tgt_for_fmt = {
            "MKKV": self.bolt_tgt,
            "MHSP": self.q4_tgt,
            "CHSP": self.chsp_tgt,
        }
        for vec in self.vectors["positive"]:
            with self.subTest(pos=vec["id"]):
                spec = {
                    "path": vec["path"],
                    "expected_crc32": vec["crc32"],
                    "expected_sha256": vec["sha256"],
                }
                prep = mk_mod.validate_chat_request(
                    cfg,
                    self._chat(spec),
                    max_model_len=262144,
                    target_override=tgt_for_fmt[vec["format"]],
                )
                self.assertIsNotNone(prep)
                self.assertEqual(prep.format, vec["format"])
                self.assertTrue(prep.isolation_key.startswith("mongrelkv:"))

        self.assertGreaterEqual(len(self.vectors["negative"]), 24)
        for vec in self.vectors["negative"]:
            with self.subTest(neg=vec["id"]):
                tgt = self.q4_tgt if vec["format"] == "MHSP" else self.bolt_tgt
                with self.assertRaises(mk_mod.MongrelKvHttpError):
                    mk_mod.validate_chat_request(
                        cfg, self._chat(vec["path"]), max_model_len=262144, target_override=tgt
                    )

    def test_security_confinement_hmac_key_file_manifest_and_hybrid(self):
        # 1. Symlinked allowlist root, explicit raw_path, symlink/FIFO/escape rejection, & HMAC key file (0600)!
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as ext:
            real_root = Path(td) / "real_pages"
            real_root.mkdir()
            link_root = Path(td) / "link_pages"
            os.symlink(real_root, link_root)

            outside = Path(ext) / "secret.mkkv"
            shutil.copyfile(self.conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv", outside)
            shutil.copyfile(outside, real_root / "ok.mkkv")
            os.symlink(outside, real_root / "evil_link.mkkv")
            os.mkfifo(real_root / "evil.fifo")

            key_file = Path(td) / "hmac.key"
            key_file.write_text("my-0600-hmac-secret\n")
            os.chmod(key_file, 0o600)
            cfg_kf = mk_mod.MongrelKvConfig.from_args(
                SimpleNamespace(
                    enable_mongrel_kv_dir=[str(link_root)],
                    mongrel_kv_hmac_key_file=str(key_file),
                ),
                model_dir=MODEL_DIR,
            )
            self.assertEqual(cfg_kf.hmac_key, b"my-0600-hmac-secret")

            # 0644 HMAC key file rejected!
            os.chmod(key_file, 0o644)
            with self.assertRaises(ValueError):
                mk_mod.MongrelKvConfig.from_args(
                    SimpleNamespace(
                        enable_mongrel_kv_dir=[str(link_root)],
                        mongrel_kv_hmac_key_file=str(key_file),
                    )
                )
            os.chmod(key_file, 0o600)
            # Symlinked HMAC key file rejected!
            key_link = Path(td) / "hmac_link.key"
            os.symlink(key_file, key_link)
            with self.assertRaises(ValueError):
                mk_mod.MongrelKvConfig.from_args(
                    SimpleNamespace(
                        enable_mongrel_kv_dir=[str(link_root)],
                        mongrel_kv_hmac_key_file=str(key_link),
                    )
                )
            # Mutual exclusion HMAC_KEY_ENV + HMAC_KEY_FILE rejected!
            with self.assertRaises(ValueError):
                mk_mod.MongrelKvConfig.from_args(
                    SimpleNamespace(
                        enable_mongrel_kv_dir=[str(link_root)],
                        mongrel_kv_hmac_key_env="FOO",
                        mongrel_kv_hmac_key_file=str(key_file),
                    )
                )

            cfg = mk_mod.MongrelKvConfig(allowed_dirs=(link_root,), target=self.bolt_tgt)
            prep = mk_mod.validate_chat_request(cfg, self._chat("ok.mkkv"), max_model_len=131072)
            self.assertEqual(prep.format, "MKKV")
            self.assertEqual(len(prep.unpopulated_swa_layers), 20)

            for bad in ("../outside.mkkv", "/etc/passwd", "evil_link.mkkv", "evil.fifo"):
                with self.subTest(bad_path=bad), self.assertRaises(mk_mod.MongrelKvHttpError) as ctx:
                    mk_mod.validate_chat_request(cfg, self._chat(bad), max_model_len=131072)
                self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

        # 2. Bound bundle (HMAC + .raw + system_prompt_sha256 + base_fingerprint), pretty-printed HMAC,
        #    and duplicate/unknown/unbound manifest rejections!
        bundle = self.vectors["security"]["bound_bundle"]
        bundle_sys_text = "You are a concise, faithful assistant answering from memory."
        self.assertEqual(
            hashlib.sha256(bundle_sys_text.encode("utf-8")).hexdigest(),
            bundle["expected_system_prompt_sha256"],
        )
        bfp_obj = json.loads((self.conf / bundle["base_fingerprint_path"]).read_text())
        hmac_cfg = mk_mod.MongrelKvConfig(
            allowed_dirs=(self.conf,),
            target=self.bolt_tgt,
            hmac_key=bundle["hmac_key_utf8"].encode("utf-8"),
            require_manifest=True,
            require_checksum=True,
            require_system_prompt_sha256=True,
            require_base_fingerprint=True,
            expected_base_fingerprint=bfp_obj["vo_basis_sha256"],
            expected_is_oscar_rv_folded=bfp_obj["is_oscar_rv_folded"],
        )
        ok_b = mk_mod.validate_chat_request(
            hmac_cfg,
            self._chat(
                {
                    "path": bundle["page_path"],
                    "manifest_path": bundle["manifest_path"],
                    "raw_path": bundle["raw_path"],
                },
                system=bundle_sys_text,
            ),
            max_model_len=131072,
        )
        self.assertEqual(ok_b.format, "MKKV")

        # Pretty-printed HMAC golden manifest parity (canonical JSON serialization)
        hg = self.vectors["security"]["hmac_golden"]
        import mongrelkv as mk_sdk

        pretty_m = mk_sdk.parse_strict_json_object((self.conf / hg["pretty_manifest_path"]).read_bytes())
        self.assertEqual(pretty_m.get("manifest_hmac_hex"), hg["expected_hmac_hex"])
        mk_sdk.verify_manifest_hmac(pretty_m, hg["hmac_key_utf8"].encode("utf-8"))

        for bad_m in ("security/duplicate_key_manifest.json", "security/unknown_field_manifest.json", "security/unbound_hmac_manifest.json"):
            if (self.conf / bad_m).exists():
                with self.subTest(bad_m=bad_m), self.assertRaises(mk_mod.MongrelKvHttpError) as ctx:
                    mk_mod.validate_chat_request(
                        hmac_cfg,
                        self._chat(
                            {"path": bundle["page_path"], "manifest_path": bad_m, "raw_path": bundle["raw_path"]},
                            system=bundle_sys_text,
                        ),
                        max_model_len=131072,
                    )
                self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

        # 3. Hybrid captured_token_origin != 0 & 4 envelope fingerprints!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copyfile(self.conf / "positive/mhsp_v1.mhsp", root / "h.mhsp")
            (root / "bad_origin.manifest.json").write_text('{"captured_token_origin": 4}')
            cfg_h = mk_mod.MongrelKvConfig(allowed_dirs=(root,), target=self.q4_tgt)
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx:
                mk_mod.validate_chat_request(
                    cfg_h,
                    self._chat({"path": "h.mhsp", "manifest_path": "bad_origin.manifest.json"}),
                    max_model_len=262144,
                )
            self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

            ok_h = mk_mod.validate_chat_request(cfg_h, self._chat("h.mhsp"), max_model_len=262144)
            env = ok_h.decoded_pages[0].envelope
            all4 = mk_mod.MongrelKvConfig(
                allowed_dirs=(root,),
                target=self.q4_tgt,
                expected_model_fingerprint=env.model_fingerprint.hex(),
                expected_tokenizer_fingerprint=env.tokenizer_fingerprint.hex(),
                expected_adapter_fingerprint=env.adapter_fingerprint.hex(),
                expected_prefix_token_sha256=env.prefix_token_sha256.hex(),
            )
            self.assertEqual(
                mk_mod.validate_chat_request(all4, self._chat("h.mhsp"), max_model_len=262144).format,
                "MHSP",
            )
            bad_adp = "f" * 64 if env.adapter_fingerprint.hex() != "f" * 64 else "0" * 64
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx:
                mk_mod.validate_chat_request(
                    mk_mod.MongrelKvConfig(allowed_dirs=(root,), target=self.q4_tgt, expected_adapter_fingerprint=bad_adp),
                    self._chat("h.mhsp"),
                    max_model_len=262144,
                )
            self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

    def test_thinking_bypasses_config_geometry_preset_and_salt_matrix(self):
        cfg = mk_mod.MongrelKvConfig(allowed_dirs=(self.conf,), target=self.bolt_tgt)
        base = self._chat("positive/mkkv_v1_bf16.mkkv")

        # All thinking/reasoning/effort/budget/shadowing/n/best_of/policy/multimodal bypasses MUST fail closed!
        for extra in (
            {"enable_thinking": True},
            {"enable_thinking": "true"},
            {"enable_thinking": True, "inferd": {"enable_thinking": False}},  # P1-1 shadowing!
            {"thinking_budget": 1024, "inferd": {"thinking_budget": 0}},       # P1-1 shadowing!
            {"effort": "high", "inferd": {"effort": "none"}},                  # P1-1 shadowing!
            {"inferd": {"reasoning_effort": "high"}},                          # P1-1 inferd!
            {"inferd": {"thinking": {"type": "enabled"}}},                     # P1-1 inferd!
            {"thinking": {"type": "disabled", "enabled": True}},               # P1-1 extra active key!
            {"reasoning": {"effort": "none", "enabled": True}},                # P1-1 extra active key!
            {"chat_template_kwargs": {"effort": "high"}},                      # P1-1 ctk effort!
            {"preserve_thinking": True},
            {"reasoning_effort": "high"},
            {"thinking": True},
            {"thinking": {}},
            {"thinking": "enabled"},
            {"thinking": {"type": "enabled"}},
            {"thinking": {"type": "disabled", "budget_tokens": 1024}},
            {"reasoning": {}},
            {"reasoning": {"effort": "high"}},
            {"reasoning": {"summary": "auto"}},
            {"output_config": {"effort": "high"}},
            {"output_config": {"effort": 123}},
            {"thinking_budget": 1024},
            {"thinking_token_budget": 512},
            {"reasoning_max_tokens": 512},
            {"max_thinking_tokens": 64},
            {"inferd": {"effort": "low"}},
            {"inferd": {"thinking_budget": 256}},
            {"inferd": {"context": "ctx-1"}},
            {"inferd": {"session": "sess-1"}},
            {"inferd": {"cache": "keep"}},
            {"chat_template_kwargs": {"enable_thinking": True}},
            {"chat_template_kwargs": {"reasoning_effort": "high"}},
            {"chat_template_kwargs": {"thinking_mode": "enabled"}},
            {"chat_template_kwargs": "bad_string"},
            {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "image_url": {"url": "http://x"}}]}]},
            {"n": 2},
            {"n": True},
            {"best_of": 4},
            {"json_retries": 1},
            {"continue_final_message": True},
            {"truncate_prompt_tokens": 16},
        ):
            with self.subTest(extra=extra), self.assertRaises(mk_mod.MongrelKvHttpError) as ctx:
                mk_mod.validate_chat_request(cfg, {**base, **extra}, max_model_len=131072)
            self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_request")

        # Case-sensitive canonical escape_standard_cache_salt + normative §5 salt parity!
        self.assertEqual(mk_mod.escape_standard_cache_salt("mongrelkv:ab"), "standard:mongrelkv:ab")
        self.assertEqual(mk_mod.escape_standard_cache_salt("MONGRELKV:ab"), "MONGRELKV:ab")
        import mongrelkv as mk_sdk

        csg = self.vectors["security"].get("cache_salt_golden")
        if csg is not None:
            got = mk_sdk.compute_prefix_cache_isolation_salt(
                csg["tenant_id"],
                csg["page_sha256s"],
                system_prompt_sha256=csg["system_prompt_sha256"],
                base_fingerprint=csg["base_fingerprint"],
                pos_offset=csg["pos_offset"],
            )
            self.assertEqual(got, csg["expected_salt"])

        # Checkpoint config.json architecture & geometry enforcement (P0-4):
        # 1. Dense Qwen3 / Qwen3.5 / Qwen3.8 / looped Qwen4 / 40L Qwen4-35B-A3B ALL reject synthetic 2L MHSP!
        for bad_cfg in (
            {"model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36, "vocab_size": 151936},
            {"model_type": "qwen3_5", "hidden_size": 5120, "num_hidden_layers": 64, "vocab_size": 248320},
            {**_qwen4_conformance_config_dict(), "hidden_size": 2048, "num_hidden_layers": 40},  # real 35B != 2L fixture
        ):
            tgt = mk_mod.ModelTargetConfig.from_config_dict(bad_cfg)
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx:
                mk_mod.validate_chat_request(
                    mk_mod.MongrelKvConfig(allowed_dirs=(self.conf,), target=tgt),
                    self._chat("positive/mhsp_v2_int8_g32.mhsp"),
                    max_model_len=262144,
                )
            self.assertEqual(ctx.exception.code, "unsupported_mongrel_kv_architecture")

        # Looped Qwen4 -> Unsupported!
        self.assertEqual(
            mk_mod.ModelTargetConfig.from_config_dict(_qwen4_conformance_config_dict(), looped=True).kind,
            "unsupported",
        )

        # 2. 60-layer Gemma-4-31B config rejects 24-layer Bolt E4B page!
        g31_cfg = {
            "model_type": "gemma4",
            "num_hidden_layers": 60,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "layer_types": ["full_attention" if i % 6 == 5 else "sliding_attention" for i in range(60)],
        }
        g31_tgt = mk_mod.ModelTargetConfig.from_config_dict(g31_cfg)
        self.assertEqual(g31_tgt.num_layers, 60)
        with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx:
            mk_mod.validate_chat_request(
                mk_mod.MongrelKvConfig(allowed_dirs=(self.conf,), target=g31_tgt),
                self._chat("positive/mkkv_v1_bf16.mkkv"),
                max_model_len=131072,
            )
        self.assertEqual(ctx.exception.code, "unsupported_mongrel_kv_architecture")

        # 3. --preset fast / INFERD_PRESET=fast on Qwen4 auto-detects state_bf16=True -> fails closed!
        with mock.patch.dict(os.environ, {"INFERD_PRESET": "fast"}, clear=False):
            os.environ.pop("STATE_BF16", None)
            fast_cfg = mk_mod.MongrelKvConfig.from_args(
                SimpleNamespace(enable_mongrel_kv_dir=[str(self.conf)]), model_dir=MODEL_DIR
            )
            self.assertTrue(fast_cfg.state_bf16)
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx:
                mk_mod.validate_chat_request(
                    fast_cfg, self._chat("positive/mhsp_v2_int8_g32.mhsp"), max_model_len=262144
                )
            self.assertEqual(ctx.exception.code, "unsupported_mongrel_kv_runtime")

        # 4. Composed MKKV pages with mismatched layer sets (fa_5_11_17_23 + fa_plus_22) fail closed (P2-1)!
        with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx:
            mk_mod.validate_chat_request(
                cfg,
                self._chat(["positive/mkkv_v1_bf16.mkkv", "positive/mkkv_v1_fa_plus_22_int4.mkkv"], multi=True),
                max_model_len=131072,
            )
        self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_page")

        # 4b. Pre-stream HTTP 400 for non-zero pos_offset and Metal sparse-SWA (allow_sparse_swa=False)!
        with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx:
            mk_mod.validate_chat_request(
                cfg,
                self._chat({"path": "positive/mkkv_v1_bf16.mkkv", "pos_offset": 16}),
                max_model_len=131072,
            )
        self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_page")
        with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx:
            mk_mod.validate_chat_request(
                mk_mod.MongrelKvConfig(allowed_dirs=(self.conf,), target=self.bolt_tgt, allow_sparse_swa=False),
                self._chat("positive/mkkv_v1_bf16.mkkv"),
                max_model_len=131072,
            )
        self.assertEqual(ctx.exception.code, "unsupported_mongrel_kv_runtime")

        # 5. Symlinked mindfall_base_fingerprint.json & bound manifest missing .raw fail closed!
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as ext:
            root = Path(td)
            outside = Path(ext) / "fp.json"
            outside.write_text(json.dumps({"schema": "mindfall.base_vo_fingerprint.v1", "vo_basis_sha256": "a" * 64}))
            os.symlink(outside, root / "mindfall_base_fingerprint.json")
            with self.assertRaises(ValueError):
                mk_mod.MongrelKvConfig.from_args(
                    SimpleNamespace(enable_mongrel_kv_dir=[str(self.conf)]), model_dir=root
                )
            shutil.copyfile(self.conf / "positive/mkkv_v1_bf16.mkkv", root / "bound.mkkv")
            (root / "bound.manifest.json").write_text(json.dumps({"content_hash": "1" * 64, "checksum": "2" * 64}))
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx:
                mk_mod.validate_chat_request(
                    mk_mod.MongrelKvConfig(allowed_dirs=(root,), target=self.bolt_tgt),
                    self._chat("bound.mkkv"),
                    max_model_len=131072,
                )
            self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

    def test_props_page_cache_put_delete_and_multi_swa_and_hybrid_guards(self):
        import base64
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mkkv_bytes = (self.conf / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()
            swa_bytes = (self.conf / "positive" / "mkkv_v1_fa_plus_22_int4.mkkv").read_bytes()
            (root / "swa.mkkv").write_bytes(swa_bytes)

            cfg_dis = mk_mod.MongrelKvConfig(allowed_dirs=(), target=self.bolt_tgt)
            p_dis = mk_mod.props_payload(cfg_dis, None, model_id="bolt-e4b")
            self.assertFalse(p_dis["supports_mongrel_kv"])
            self.assertEqual(p_dis["mongrel_kv_format"], "none")

            store = mk_mod.MongrelKvPageStore(materialize_root=root)
            cfg = mk_mod.MongrelKvConfig(allowed_dirs=(root,), target=self.bolt_tgt, allow_sparse_swa=True)
            p_en = mk_mod.props_payload(cfg, store, model_id="bolt-e4b")
            self.assertTrue(p_en["supports_mongrel_kv"])
            self.assertTrue(p_en["supports_mongrel_kv_v2"])
            self.assertTrue(p_en["supports_mongrel_kv_page_cache"])
            self.assertTrue(p_en["supports_mongrel_kv_binary_put"])
            self.assertTrue(p_en["supports_mongrel_kv_kv_min_pos"])
            self.assertEqual(p_en["mongrel_kv_format"], "mkkv")

            # Binary PUT under tenant-a
            res_bin = mk_mod.put_page_request(
                cfg,
                store,
                mkkv_bytes,
                content_type="application/octet-stream",
                headers={"X-Tenant-Id": "tenant-a", "X-MongrelKV-Handle": "h-bin"},
            )
            self.assertTrue(res_bin["stored"])
            self.assertEqual(res_bin["page_handle"], "h-bin")
            self.assertEqual(res_bin["format"], "mkkv")

            # Hydrate via page_handle as tenant-a -> succeeds (and materializes confined file for C++/CUDA!)
            prep = mk_mod.validate_chat_request(
                cfg,
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "mongrel_kv_page": {"page_handle": "h-bin", "tenant_id": "tenant-a"},
                },
                max_model_len=131072,
                page_store=store,
            )
            self.assertIsNotNone(prep)
            self.assertEqual(prep.total_tokens, 4)
            self.assertTrue(prep.specs[0].path.startswith(".mongrelkv_cache/"))

            # Cross-tenant lookup -> fails closed!
            with self.assertRaises(mk_mod.MongrelKvHttpError):
                mk_mod.validate_chat_request(
                    cfg,
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv_page": {"page_handle": "h-bin", "tenant_id": "tenant-b"},
                    },
                    max_model_len=131072,
                    page_store=store,
                )

            # JSON PUT under tenant-b
            json_payload = json.dumps({
                "page_handle": "h-json",
                "tenant_id": "tenant-b",
                "mongrel_kv_v2_b64": base64.b64encode(mkkv_bytes).decode("ascii"),
            }).encode("utf-8")
            res_json = mk_mod.put_page_request(
                cfg, store, json_payload, content_type="application/json", headers={}
            )
            self.assertTrue(res_json["stored"])
            self.assertEqual(res_json["page_handle"], "h-json")

            # Cross-tenant DELETE -> 404; owning-tenant DELETE -> 200 and cleans up materialized file!
            code_bad, _ = mk_mod.delete_page_request(cfg, store, "h-bin", headers={"X-Tenant-Id": "tenant-b"})
            self.assertEqual(code_bad, 404)
            code_ok, del_ok = mk_mod.delete_page_request(cfg, store, "h-bin", headers={"X-Tenant-Id": "tenant-a"})
            self.assertEqual(code_ok, 200)
            self.assertTrue(del_ok["deleted"])

            # Multi-page stacking with local SWA layers (fa_plus_22) MUST fail closed!
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_swa:
                mk_mod.validate_chat_request(
                    cfg,
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv_pages": ["swa.mkkv", "swa.mkkv"],
                    },
                    max_model_len=131072,
                )
            self.assertEqual(ctx_swa.exception.code, "invalid_mongrel_kv_page")

            # Concurrent puts of the same (tenant, handle, payload) must not collide on temp file or leak .tmp files!
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(
                        mk_mod.put_page_request,
                        cfg,
                        store,
                        mkkv_bytes,
                        content_type="application/octet-stream",
                        headers={"X-Tenant-Id": "tenant-c", "X-MongrelKV-Handle": "h-race"},
                    )
                    for _ in range(8)
                ]
                for f in futs:
                    self.assertTrue(f.result()["stored"])
            cache_dir = root / ".mongrelkv_cache"
            self.assertEqual(list(cache_dir.glob("*.tmp")), [])
            store.clear()
            self.assertEqual(list(cache_dir.glob("*.mkkv")), [])

            # Pass 2: expired & future manifests fail closed by default; valid_to_ts=0 passes; <leaf>.raw accepted; extra_body thinking rejected!
            import mongrelkv as _mk_sdk
            raw_bytes = b"pass2-raw-sidecar"
            (root / "win.mkkv").write_bytes(mkkv_bytes)
            (root / "win.mkkv.raw").write_bytes(raw_bytes)
            content_hash = hashlib.sha256(raw_bytes).hexdigest()
            checksum = _mk_sdk.compute_combined_page_checksum(raw_bytes, mkkv_bytes)
            base_man = {
                "memory_id": 1,
                "revision_id": 1,
                "parent_id": None,
                "lineage_id": 1,
                "principal_scope": [1, 1],
                "policy_generation": 1,
                "transaction_generation": 1,
                "valid_from_ts": 1,
                "valid_to_ts": 2,
                "content_hash": content_hash,
                "source_byte_ranges": [[0, len(raw_bytes)]],
                "tokenizer_fingerprint": "tok",
                "token_ids": [1, 2, 3, 4],
                "byte_token_map": [[0, 0]],
                "embedder_fingerprint": "none",
                "representation_kind": "mongrel_kv",
                "model_fingerprint": "mod",
                "adapter_fingerprint": None,
                "layer_set": [5, 11, 17, 23],
                "shape": [4, 4, 2],
                "dtype": "mixed_v2",
                "quantization": "mixed_v2",
                "position_contract": "rope_delta",
                "payload_reference": "win.mkkv",
                "checksum": checksum,
                "enable_thinking": False,
                "captured_token_origin": 0,
            }
            (root / "win.mkkv.manifest.json").write_text(json.dumps(base_man), encoding="utf-8")
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_exp:
                mk_mod.validate_chat_request(
                    cfg,
                    {"messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": "win.mkkv"},
                    max_model_len=131072,
                )
            self.assertEqual(ctx_exp.exception.code, "mongrel_kv_security_error")

            future_man = {**base_man, "valid_from_ts": 9_999_999_999, "valid_to_ts": 0}
            (root / "win.mkkv.manifest.json").write_text(json.dumps(future_man), encoding="utf-8")
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_fut:
                mk_mod.validate_chat_request(
                    cfg,
                    {"messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": "win.mkkv"},
                    max_model_len=131072,
                )
            self.assertEqual(ctx_fut.exception.code, "mongrel_kv_security_error")

            ok_man = {**base_man, "valid_from_ts": 1, "valid_to_ts": 0}
            (root / "win.mkkv.manifest.json").write_text(json.dumps(ok_man), encoding="utf-8")
            ok_prep = mk_mod.validate_chat_request(
                cfg,
                {"messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": "win.mkkv"},
                max_model_len=131072,
            )
            self.assertEqual(ok_prep.total_tokens, 4)

            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_eb:
                mk_mod.validate_chat_request(
                    cfg,
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv_page": "win.mkkv",
                        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
                    },
                    max_model_len=131072,
                )
            self.assertEqual(ctx_eb.exception.code, "invalid_mongrel_kv_request")

    def test_auto_handle_collision_anonymous_vs_default_tenant_and_conflicting_headers(self):
        mkkv_a = (self.conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()
        mkkv_b = (self.conf / "positive/mkkv_v1_bf16.mkkv").read_bytes()
        sha_a = hashlib.sha256(mkkv_a).hexdigest()
        sha_b = hashlib.sha256(mkkv_b).hexdigest()
        self.assertNotEqual(sha_a, sha_b)

        with tempfile.TemporaryDirectory(prefix="inferd-mk-coll-") as td:
            root = Path(td)
            cfg = mk_mod.MongrelKvConfig(allowed_dirs=(root,), target=self.bolt_tgt, allow_sparse_swa=True)
            store = mk_mod.MongrelKvPageStore(materialize_root=root)

            # 1. Explicit handle matching Blob B's auto-handle prefix must NEVER be overwritten by auto upload of Blob B!
            collide_h = f"mk_{sha_b[:24]}"
            r_exp = mk_mod.put_page_request(
                cfg,
                store,
                mkkv_a,
                content_type="application/octet-stream",
                headers={"X-Tenant-Id": "t1", "X-MongrelKV-Handle": collide_h},
            )
            self.assertEqual(r_exp["page_handle"], collide_h)
            self.assertEqual(r_exp["sha256"], sha_a)

            r_auto_b = mk_mod.put_page_request(
                cfg,
                store,
                mkkv_b,
                content_type="application/octet-stream",
                headers={"X-Tenant-Id": "t1"},
            )
            self.assertNotEqual(r_auto_b["page_handle"], collide_h)
            self.assertEqual(r_auto_b["page_handle"], f"{collide_h}_1")
            self.assertEqual(store.get("t1", collide_h).sha256, sha_a)
            self.assertEqual(store.get("t1", r_auto_b["page_handle"]).sha256, sha_b)

            # 2. Auto upload of SAME sha256 as an explicit handle must NOT alias the explicit handle!
            same_h = f"mk_{sha_a[:24]}"
            mk_mod.put_page_request(
                cfg,
                store,
                mkkv_a,
                content_type="application/octet-stream",
                headers={"X-Tenant-Id": "t1", "X-MongrelKV-Handle": same_h},
            )
            r_auto_a1 = mk_mod.put_page_request(
                cfg,
                store,
                mkkv_a,
                content_type="application/octet-stream",
                headers={"X-Tenant-Id": "t1"},
            )
            self.assertEqual(r_auto_a1["page_handle"], f"{same_h}_1")
            # Repeated auto upload of same blob idempotently reuses the non-explicit auto handle!
            r_auto_a2 = mk_mod.put_page_request(
                cfg,
                store,
                mkkv_a,
                content_type="application/octet-stream",
                headers={"X-Tenant-Id": "t1"},
            )
            self.assertEqual(r_auto_a2["page_handle"], f"{same_h}_1")
            # Deleting the auto handle MUST leave the explicit handle & its materialized file intact!
            exp_mat = store.get("t1", same_h).materialized_path
            self.assertIsNotNone(exp_mat)
            self.assertTrue(exp_mat.exists())
            code_del, _ = mk_mod.delete_page_request(cfg, store, f"{same_h}_1", headers={"X-Tenant-Id": "t1"})
            self.assertEqual(code_del, 200)
            self.assertEqual(store.get("t1", same_h).sha256, sha_a)
            self.assertTrue(exp_mat.exists())

            # 3. Anonymous (omitted X-Tenant-Id -> "") MUST be isolated from explicit tenant "default"!
            mk_mod.put_page_request(
                cfg,
                store,
                mkkv_a,
                content_type="application/octet-stream",
                headers={"X-MongrelKV-Handle": "shared-h"},
            )
            mk_mod.put_page_request(
                cfg,
                store,
                mkkv_b,
                content_type="application/octet-stream",
                headers={"X-Tenant-Id": "default", "X-MongrelKV-Handle": "shared-h"},
            )
            p_anon = mk_mod.validate_chat_request(
                cfg,
                {"messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": {"page_handle": "shared-h"}},
                max_model_len=131072,
                page_store=store,
            )
            p_def = mk_mod.validate_chat_request(
                cfg,
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "mongrel_kv_page": {"page_handle": "shared-h", "tenant_id": "default"},
                },
                max_model_len=131072,
                page_store=store,
            )
            self.assertEqual(p_anon.page_sha256s, (sha_a,))
            self.assertEqual(p_def.page_sha256s, (sha_b,))
            self.assertNotEqual(p_anon.isolation_key, p_def.isolation_key)
            # Deleting anonymous handle leaves explicit "default" intact!
            c_del_anon, _ = mk_mod.delete_page_request(cfg, store, "shared-h", headers={})
            self.assertEqual(c_del_anon, 200)
            self.assertEqual(store.get("default", "shared-h").sha256, sha_b)
            with self.assertRaises(mk_mod.MongrelKvHttpError):
                store.get(None, "shared-h")

            # 4. Duplicate conflicting headers, empty headers, and header-vs-body mismatches fail closed 400!
            class _MultiHdr:
                def __init__(self, pairs):
                    self._pairs = list(pairs)

                def multi_items(self):
                    return list(self._pairs)

            # Duplicate conflicting X-Tenant-Id on POST, DELETE, and chat
            dup_t = _MultiHdr([("X-Tenant-Id", "t1"), ("X-Tenant-Id", "t2")])
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_dup_p:
                mk_mod.put_page_request(cfg, store, mkkv_a, content_type="application/octet-stream", headers=dup_t)
            self.assertEqual(ctx_dup_p.exception.status, 400)
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_dup_d:
                mk_mod.delete_page_request(cfg, store, "shared-h", headers=dup_t)
            self.assertEqual(ctx_dup_d.exception.status, 400)
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_dup_c:
                mk_mod.validate_chat_request(
                    cfg,
                    {"messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": {"page_handle": "shared-h"}},
                    max_model_len=131072,
                    page_store=store,
                    headers=dup_t,
                )
            self.assertEqual(ctx_dup_c.exception.status, 400)

            # Conflicting handle aliases X-MongrelKV-Handle vs X-MongrelKV-Page-Id
            dup_h = _MultiHdr([("X-MongrelKV-Handle", "h1"), ("X-MongrelKV-Page-Id", "h2")])
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_dup_h:
                mk_mod.put_page_request(cfg, store, mkkv_a, content_type="application/octet-stream", headers=dup_h)
            self.assertEqual(ctx_dup_h.exception.status, 400)

            # Empty X-Tenant-Id header rejected fail-closed
            with self.assertRaises(mk_mod.MongrelKvHttpError):
                mk_mod.put_page_request(
                    cfg, store, mkkv_a, content_type="application/octet-stream", headers={"X-Tenant-Id": "   "}
                )

            # Header vs JSON body conflict (tenant_id & page_handle) rejected fail-closed
            import base64
            jbody_t = json.dumps({"page_b64": base64.b64encode(mkkv_a).decode(), "tenant_id": "t2"}).encode()
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_jt:
                mk_mod.put_page_request(
                    cfg, store, jbody_t, content_type="application/json", headers={"X-Tenant-Id": "t1"}
                )
            self.assertEqual(ctx_jt.exception.code, "mongrel_kv_security_error")

            jbody_h = json.dumps({"page_b64": base64.b64encode(mkkv_a).decode(), "page_handle": "h2"}).encode()
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_jh:
                mk_mod.put_page_request(
                    cfg, store, jbody_h, content_type="application/json", headers={"X-MongrelKV-Handle": "h1"}
                )
            self.assertEqual(ctx_jh.exception.status, 400)

            # Chat X-Tenant-Id header conflict vs body tenant_id fails closed; matching/propagated header succeeds!
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_ct:
                mk_mod.validate_chat_request(
                    cfg,
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv_page": {"page_handle": "shared-h", "tenant_id": "default"},
                    },
                    max_model_len=131072,
                    page_store=store,
                    headers={"X-Tenant-Id": "t1"},
                )
            self.assertEqual(ctx_ct.exception.code, "mongrel_kv_security_error")
            p_hdr_ok = mk_mod.validate_chat_request(
                cfg,
                {"messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": {"page_handle": "shared-h"}},
                max_model_len=131072,
                page_store=store,
                headers={"X-Tenant-Id": "default"},
            )
            self.assertEqual(p_hdr_ok.page_sha256s, (sha_b,))
            store.clear()

    def test_fast_mkkv_wire_validation_and_warm_handle_cache_parity(self):
        import hashlib
        import struct
        import zlib
        from unittest import mock

        import mongrelkv as mk
        import numpy as np

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = mk_mod.MongrelKvConfig(allowed_dirs=(root,), target=mk_mod.ModelTargetConfig.bolt_e4b())
            store = mk_mod.MongrelKvPageStore(materialize_root=root)

            # Build mixed MKKV v2 page covering BF16 (L5), INT8_G32 (L11), INT4_G32 (L17, L23).
            n_tok = 4
            layers_kv = {}
            quants = {
                5: mk.KvQuantKind.BF16,
                11: mk.KvQuantKind.INT8_G32,
                17: mk.KvQuantKind.INT4_G32,
                23: mk.KvQuantKind.INT8_G32,
            }
            for lid in (5, 11, 17, 23):
                k = np.full((n_tok, 2, 512), 0.25, dtype=np.float32)
                v = np.full((n_tok, 2, 512), -0.125, dtype=np.float32)
                layers_kv[lid] = (k, v)
            good_blob = mk.encode_mkkv_v2(
                scope="fa_5_11_17_23",
                n_tokens=n_tok,
                layers_kv=layers_kv,
                layer_quants=quants,
                n_kv_heads=2,
                strict_bolt_geometry=True,
            )
            good_sha = hashlib.sha256(good_blob).hexdigest()
            good_crc = zlib.crc32(good_blob) & 0xFFFFFFFF

            # Locate layer offsets to synthesize wire corruptions that MUST fail closed without FP32 decode.
            pos = mk.MKKV_HEADER_BYTES
            l_offs = {}
            for _ in range(4):
                lid, _hd, _lq, _lgs, _r0, _r1, kl, vl, ksl, vsl = struct.unpack_from("<HHBBBBIIII", good_blob, pos)
                pos += mk.MKKV_V2_LAYER_DESC_BYTES
                l_offs[lid] = (pos, kl, pos + kl, vl, pos + kl + vl, ksl, pos + kl + vl + ksl, vsl)
                pos += kl + vl + ksl + vsl

            corruptions: list[tuple[str, bytes]] = []
            # 1. BF16 NaN & +Inf in layer 5
            b = bytearray(good_blob)
            b[l_offs[5][0] : l_offs[5][0] + 2] = b"\xc0\x7f"
            corruptions.append(("bf16_nan", bytes(b)))
            b = bytearray(good_blob)
            b[l_offs[5][2] : l_offs[5][2] + 2] = b"\x80\x7f"
            corruptions.append(("bf16_inf", bytes(b)))
            # 2. INT8_G32 negative scale (-1.0 = 0xBC00), -0.0 scale (0x8000), -128 (0x80), zero-scale nonzero-q
            b = bytearray(good_blob)
            b[l_offs[11][4] : l_offs[11][4] + 2] = b"\x00\xbc"
            corruptions.append(("int8_neg_scale", bytes(b)))
            b = bytearray(good_blob)
            b[l_offs[11][4] : l_offs[11][4] + 2] = b"\x00\x80"
            corruptions.append(("int8_neg_zero_scale", bytes(b)))
            b = bytearray(good_blob)
            b[l_offs[11][0]] = 0x80
            corruptions.append(("int8_minus128", bytes(b)))
            b = bytearray(good_blob)
            b[l_offs[11][4] : l_offs[11][4] + 2] = b"\x00\x00"
            b[l_offs[11][0]] = 1
            corruptions.append(("int8_zero_scale_nonzero_q", bytes(b)))
            # 3. INT4_G32 non-finite FP16 scale (0x7C00) & trailing byte
            b = bytearray(good_blob)
            b[l_offs[17][4] : l_offs[17][4] + 2] = b"\x00\x7c"
            corruptions.append(("int4_inf_scale", bytes(b)))
            corruptions.append(("trailing_byte", good_blob + b"\x00"))

            for name, bad in corruptions:
                with self.subTest(corruption=name):
                    with self.assertRaises(mk.MongrelKVValidationError):
                        mk.parse_mkkv(bad)
                    with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx:
                        mk_mod.put_page_request(
                            cfg, store, bad, content_type="application/octet-stream", headers={"X-Tenant-Id": "t1"}
                        )
                    self.assertEqual(ctx.exception.status, 400)
                    self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_page")

            # Verify zero FP32 dequantize on PUT and cold disk validate_chat_request!
            (root / "ok.mkkv").write_bytes(good_blob)
            with mock.patch.object(mk, "dequantize_mkkv_tensor", side_effect=AssertionError("unexpected FP32 unpack")):
                res1 = mk_mod.put_page_request(
                    cfg,
                    store,
                    good_blob,
                    content_type="application/octet-stream",
                    headers={"X-Tenant-Id": "t1", "X-MongrelKV-Handle": "h-fast"},
                )
                self.assertEqual(res1["sha256"], good_sha)
                # Idempotent re-PUT reuses materialized file inode without rewriting disk!
                mat_path = store.get("t1", "h-fast").materialized_path
                self.assertIsNotNone(mat_path)
                ino1 = mat_path.stat().st_ino
                mk_mod.put_page_request(
                    cfg,
                    store,
                    good_blob,
                    content_type="application/octet-stream",
                    headers={"X-Tenant-Id": "t1", "X-MongrelKV-Handle": "h-fast"},
                )
                self.assertEqual(mat_path.stat().st_ino, ino1)

                prep_disk = mk_mod.validate_chat_request(
                    cfg,
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv_page": {"path": "ok.mkkv", "expected_sha256": good_sha, "expected_crc32": good_crc},
                    },
                    max_model_len=8192,
                    page_store=store,
                )
                self.assertEqual(prep_disk.page_sha256s, (good_sha,))

            # Warm handle hit MUST skip re-parse and CRC32 when expected_crc32 is omitted!
            with (
                mock.patch.object(mk_mod, "_parse_mongrelkv_page_fast", side_effect=AssertionError("re-parsed warm handle")),
                mock.patch.object(mk_mod.zlib, "crc32", side_effect=AssertionError("unrequested crc32 on warm hit")),
            ):
                prep_warm = mk_mod.validate_chat_request(
                    cfg,
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv_page": {"page_handle": "h-fast", "tenant_id": "t1", "expected_sha256": good_sha},
                    },
                    max_model_len=8192,
                    page_store=store,
                )
                self.assertEqual(prep_warm.page_sha256s, (good_sha,))

            # Warm handle hit STILL enforces expected_crc32 (caching on demand), expected_sha256, manifest_required, tenant_id!
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_crc:
                mk_mod.validate_chat_request(
                    cfg,
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv_page": {"page_handle": "h-fast", "tenant_id": "t1", "expected_crc32": good_crc ^ 1},
                    },
                    max_model_len=8192,
                    page_store=store,
                )
            self.assertEqual(ctx_crc.exception.code, "mongrel_kv_security_error")
            # Now CRC32 is cached on the entry; second hit with matching expected_crc32 skips zlib.crc32!
            with mock.patch.object(mk_mod.zlib, "crc32", side_effect=AssertionError("recomputed cached crc32")):
                prep_crc_ok = mk_mod.validate_chat_request(
                    cfg,
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv_page": {"page_handle": "h-fast", "tenant_id": "t1", "expected_crc32": good_crc},
                    },
                    max_model_len=8192,
                    page_store=store,
                )
                self.assertEqual(prep_crc_ok.page_sha256s, (good_sha,))

            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_sha:
                mk_mod.validate_chat_request(
                    cfg,
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv_page": {"page_handle": "h-fast", "tenant_id": "t1", "expected_sha256": "0" * 64},
                    },
                    max_model_len=8192,
                    page_store=store,
                )
            self.assertEqual(ctx_sha.exception.code, "mongrel_kv_security_error")

            cfg_req_man = mk_mod.MongrelKvConfig(
                allowed_dirs=(root,), target=mk_mod.ModelTargetConfig.bolt_e4b(), require_manifest=True
            )
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_man:
                mk_mod.validate_chat_request(
                    cfg_req_man,
                    {"messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": {"page_handle": "h-fast", "tenant_id": "t1"}},
                    max_model_len=8192,
                    page_store=store,
                )
            self.assertEqual(ctx_man.exception.code, "mongrel_kv_security_error")

            # Strict Bolt geometry upgrade on warm cached handle with non-Bolt head_dim=128 fails closed!
            non_bolt_layers = {
                lid: (np.full((n_tok, 2, 128), 0.25, dtype=np.float32), np.full((n_tok, 2, 128), -0.125, dtype=np.float32))
                for lid in (5, 11, 17, 23)
            }
            non_bolt_blob = mk.encode_mkkv_v1(
                scope="fa_5_11_17_23", quant="bf16", n_tokens=n_tok, layers_kv=non_bolt_layers, n_kv_heads=2
            )
            cfg_loose = mk_mod.MongrelKvConfig(
                allowed_dirs=(root,), target=mk_mod.ModelTargetConfig.bolt_e4b(), strict_bolt_geometry=False
            )
            cfg_strict = mk_mod.MongrelKvConfig(
                allowed_dirs=(root,), target=mk_mod.ModelTargetConfig.bolt_e4b(), strict_bolt_geometry=True
            )
            mk_mod.put_page_request(
                cfg_loose,
                store,
                non_bolt_blob,
                content_type="application/octet-stream",
                headers={"X-Tenant-Id": "t1", "X-MongrelKV-Handle": "h-nonbolt"},
            )
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_sb:
                mk_mod.validate_chat_request(
                    cfg_strict,
                    {"messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": {"page_handle": "h-nonbolt", "tenant_id": "t1"}},
                    max_model_len=8192,
                    page_store=store,
                )
            self.assertEqual(ctx_sb.exception.code, "invalid_mongrel_kv_page")
            store.clear()

    def test_wave2_ipc_pins_scope8_zero_fp32_mhsp_and_f5_accounting(self):
        """Wave 2: IPC (sha256, crc32) pins, scope_id=8 30L/E2B coverage, zero CPU FP32 MHSP decode, F5 accounting."""
        import numpy as np
        import zlib
        import mongrelkv as mk
        import mongrel_kv_bridge as mk_mod

        mk_mod._DIGEST_META_CACHE.clear()
        conf = _conformance_dir()
        mhsp_src = conf / "positive" / "mhsp_v2_int8_g32.mhsp"
        self.assertTrue(mhsp_src.is_file())
        mhsp_bytes = mhsp_src.read_bytes()
        mhsp_sha = hashlib.sha256(mhsp_bytes).hexdigest()
        mhsp_crc = zlib.crc32(mhsp_bytes) & 0xFFFFFFFF

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "q4.mhsp").write_bytes(mhsp_bytes)

            # 1. I6 + I3: Zero Python CPU FP32 recurrent decode on MHSP + pinned (sha256, crc32) on IPC PageSpec!
            cfg_q4 = mk_mod.MongrelKvConfig(
                allowed_dirs=(root,),
                target=mk_mod.ModelTargetConfig.from_config_dict(_qwen4_conformance_config_dict()),
            )
            with (
                mock.patch.object(mk, "dequantize_recurrent_state", side_effect=AssertionError("CPU FP32 MHSP decode called")),
                mock.patch.object(mk, "dequantize_mkkv_tensor", side_effect=AssertionError("CPU FP32 MKKV decode called")),
            ):
                prep1 = mk_mod.validate_chat_request(
                    cfg_q4,
                    {"messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": "q4.mhsp"},
                    max_model_len=8192,
                )
                self.assertIsNotNone(prep1)
                assert prep1 is not None
                wire = prep1.to_engine_fields()
                self.assertEqual(len(wire["mongrel_kv_pages"]), 1)
                self.assertEqual(wire["mongrel_kv_pages"][0]["expected_sha256"], mhsp_sha)
                self.assertEqual(wire["mongrel_kv_pages"][0]["expected_crc32"], mhsp_crc)
                self.assertFalse(prep1.decoded_pages[0].tensors_decoded)

                # Second disk request hits TOCTOU-safe digest cache!
                hits_before = mk_mod._DIGEST_META_CACHE.hits
                prep2 = mk_mod.validate_chat_request(
                    cfg_q4,
                    {"messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": "q4.mhsp"},
                    max_model_len=8192,
                )
                self.assertIsNotNone(prep2)
                self.assertEqual(mk_mod._DIGEST_META_CACHE.hits, hits_before + 1)

            # 2. scope_id=8 ('generic_global') on Gemma 4 30L & E2B + complete global coverage validation!
            cfg_30l_dict = {
                "model_type": "gemma4",
                "num_hidden_layers": 30,
                "num_key_value_heads": 4,
                "num_global_key_value_heads": 2,
                "head_dim": 256,
                "global_head_dim": 512,
                "layer_types": ["full_attention" if i in (5, 11, 17, 23, 29) else "sliding_attention" for i in range(30)],
            }
            cfg_e2b_dict = {
                "model_type": "gemma4",
                "num_hidden_layers": 35,
                "num_kv_shared_layers": 20,
                "num_key_value_heads": 4,
                "num_global_key_value_heads": 1,
                "head_dim": 256,
                "global_head_dim": 512,
                "layer_types": ["full_attention" if (i % 5 == 4) else "sliding_attention" for i in range(35)],
            }
            tgt_30l = mk_mod.ModelTargetConfig.from_config_dict(cfg_30l_dict)
            tgt_e2b = mk_mod.ModelTargetConfig.from_config_dict(cfg_e2b_dict)
            self.assertEqual(tgt_30l.global_layers, frozenset({5, 11, 17, 23, 29}))
            self.assertEqual(tgt_e2b.num_layers, 15)
            self.assertEqual(tgt_e2b.global_layers, frozenset({4, 9, 14}))

            s8_30l_layers = {
                lid: (np.full((4, 2, 512), 0.25, dtype=np.float32), np.full((4, 2, 512), -0.25, dtype=np.float32))
                for lid in (5, 11, 17, 23, 29)
            }
            s8_30l_blob = mk.encode_mkkv_v2(
                scope="generic_global",
                n_tokens=4,
                layers_kv=s8_30l_layers,
                layer_quants={lid: ("int8_g32" if lid == 29 else "bf16") for lid in (5, 11, 17, 23, 29)},
                n_kv_heads=2,
            )
            (root / "g30_s8.mkkv").write_bytes(s8_30l_blob)

            # 24L page missing layer 29 MUST fail closed on 30L target!
            p24_blob = mk.encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant="bf16",
                n_tokens=4,
                layers_kv={lid: s8_30l_layers[lid] for lid in (5, 11, 17, 23)},
                n_kv_heads=2,
            )
            (root / "g24_partial.mkkv").write_bytes(p24_blob)

            cfg_30l = mk_mod.MongrelKvConfig(allowed_dirs=(root,), target=tgt_30l)
            prep_30 = mk_mod.validate_chat_request(
                cfg_30l,
                {"messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": "g30_s8.mkkv"},
                max_model_len=8192,
            )
            self.assertIsNotNone(prep_30)
            assert prep_30 is not None
            wire30 = prep_30.to_engine_fields()
            self.assertEqual(wire30["mongrel_kv_pages"][0]["expected_sha256"], hashlib.sha256(s8_30l_blob).hexdigest())
            self.assertEqual(wire30["mongrel_kv_pages"][0]["expected_crc32"], zlib.crc32(s8_30l_blob) & 0xFFFFFFFF)

            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_part:
                mk_mod.validate_chat_request(
                    cfg_30l,
                    {"messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": "g24_partial.mkkv"},
                    max_model_len=8192,
                )
            self.assertEqual(ctx_part.exception.code, "unsupported_mongrel_kv_architecture")

            cfg_30l_strict = mk_mod.MongrelKvConfig(allowed_dirs=(root,), target=tgt_30l, strict_bolt_geometry=True)
            with self.assertRaises(mk_mod.MongrelKvHttpError) as ctx_s8_strict:
                mk_mod.validate_chat_request(
                    cfg_30l_strict,
                    {"messages": [{"role": "user", "content": "hi"}], "mongrel_kv_page": "g30_s8.mkkv"},
                    max_model_len=8192,
                )
            self.assertEqual(ctx_s8_strict.exception.code, "invalid_mongrel_kv_page")

            # 3. F5: MongrelKvPageStore accounts expanded parsed_page array bytes in _total_bytes!
            decoded_full = mk.parse_mongrelkv_page(mhsp_bytes, decode_tensors=True, decode_recurrent_states=True)
            exp_full = mk.estimate_parsed_page_expanded_bytes(decoded_full)
            self.assertGreater(exp_full, 0)
            store = mk_mod.MongrelKvPageStore(max_entries=4, max_total_bytes=len(mhsp_bytes) + exp_full + 4096)
            ent = store.put(
                "t1",
                "mhsp-full",
                mhsp_bytes,
                fmt="mhsp",
                n_tokens=decoded_full.envelope.n_pos,
                n_layers=len(decoded_full.layers),
                parsed_page=decoded_full,
            )
            self.assertEqual(ent.expanded_bytes, exp_full)
            self.assertEqual(store.total_bytes, len(mhsp_bytes) + exp_full)
            # Tight budget smaller than blob + expanded MUST reject fail-closed!
            tight_store = mk_mod.MongrelKvPageStore(max_entries=4, max_total_bytes=len(mhsp_bytes) + max(0, exp_full - 1))
            with self.assertRaises(mk_mod.MongrelKvHttpError):
                tight_store.put(
                    "t1",
                    "mhsp-too-big",
                    mhsp_bytes,
                    fmt="mhsp",
                    n_tokens=decoded_full.envelope.n_pos,
                    n_layers=len(decoded_full.layers),
                    parsed_page=decoded_full,
                )
            self.assertTrue(store.delete("t1", "mhsp-full"))
            self.assertEqual(store.total_bytes, 0)
            store.clear()


if __name__ == "__main__":
    unittest.main()
