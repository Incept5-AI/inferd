# The default served model id (/v1/models, when --name is not given) from the checkpoint's config.json: profiles.served_name
# on fake model directories holding a minimal config.json. stdlib unittest; no engine, no model.
#   python3 frontend/test_served_name.py
import json, os, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profiles  # noqa: E402


class ServedName(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def name(self, dirname, cfg, *under):
        d = os.path.join(self.tmp.name, *under, dirname)
        os.makedirs(d)
        if cfg is not None:
            with open(os.path.join(d, "config.json"), "w") as f:
                f.write(cfg if isinstance(cfg, str) else json.dumps(cfg))
        return profiles.served_name(d)

    def test_families_by_model_type(self):
        for mt, want in [("qwen4_exp", "qwen3.8-flash-next"), ("glm5_next", "glm-5.3-flash"), ("glm_moe_dsa", "glm-5.3"),
                         ("deepseek_v41", "deepseek-v4.1-flash"), ("hy_v4_flash", "hy4-flash"),
                         ("inkling2_loop", "inkling-2-mini"), ("qwen3_5_moe", "qwen3.6-35b-a3b")]:
            with self.subTest(mt):
                self.assertEqual(self.name("any-" + mt, {"model_type": mt}), want)

    def test_model_type_only_in_text_config(self):
        self.assertEqual(self.name("x", {"text_config": {"model_type": "qwen4_exp_text"}}), "qwen3.8-flash-next")
        self.assertEqual(self.name("y", {"text_config": {"model_type": "glm5_next"}}), "glm-5.3-flash")

    def test_qwen35_dense_by_hidden_size(self):
        for hs, want in [(5120, "qwen3.8-27b"), (4096, "qwen3.5-9b"), (2560, "qwen3.5-4b"), (2048, "qwen3.5-2b"),
                         (1024, "qwen3.5-0.8b")]:
            with self.subTest(hs):
                cfg = {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "hidden_size": hs}}
                self.assertEqual(self.name(f"m{hs}", cfg), want)

    def test_27b_8bit_and_4bit_share_an_id(self):
        cfg = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
               "text_config": {"model_type": "qwen3_5_text", "hidden_size": 5120, "num_hidden_layers": 64}}
        self.assertEqual(self.name("Qwen3.8-27B-8bit", cfg), "qwen3.8-27b")

    def test_unknown_family_or_size_falls_back_to_lowercased_basename(self):
        self.assertEqual(self.name("Gemma-4-12B-IT-4bit", {"model_type": "gemma4"}), "gemma-4-12b-it-4bit")
        self.assertEqual(self.name("Odd-Qwen", {"model_type": "qwen3_5", "text_config": {"hidden_size": 3333}}), "odd-qwen")

    def test_missing_or_bad_config_falls_back(self):
        self.assertEqual(self.name("No-Config", None), "no-config")
        self.assertEqual(self.name("Bad-Json", "{nope"), "bad-json")
        self.assertEqual(self.name("List-Json", "[1, 2]"), "list-json")

    def test_hf_cache_snapshot_uses_repo_name(self):
        d = self.name("0123abcd", {"model_type": "gemma4"}, "models--org--Some-Repo-4bit", "snapshots")
        self.assertEqual(d, "some-repo-4bit")

    def test_serve_py_wires_it_and_explicit_name_wins(self):
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "serve.py")).read()
        self.assertIn('ap.add_argument("--name", default=None', src)
        self.assertIn('or [profiles.served_name(args.model)]', src)  # only when no --name entry is non-empty
        self.assertNotIn('or ["qwen3.8-27b"]', src)


if __name__ == "__main__":
    unittest.main()
