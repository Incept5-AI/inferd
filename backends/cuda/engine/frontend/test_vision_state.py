# The vision tower's load state in the Spark front end (0.7.4): a failed load is retried with back-off, logged, shown by
# GET /health, and an image request meanwhile gets HTTP 503 with Retry-After that says when the next attempt is.
# Imports the real serve.py with a stub tokenizer and a stub vision module (no GPU, no torch, no model).
#   python3 frontend/test_vision_state.py      (needs fastapi, uvicorn, jinja2: the front end's environment)
import json, os, sys, tempfile, threading, time, types, unittest

HERE = os.path.dirname(os.path.abspath(__file__))


class StubTok:
    chat_template = ""

    def __len__(self):
        return 1000

    def apply_chat_template(self, msgs, **kw):
        return "".join(str(m.get("content")) for m in msgs)

    def __call__(self, s, **kw):
        return {"input_ids": [ord(c) for c in s]}

    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)

    def convert_tokens_to_ids(self, t):
        return 7

    def get_vocab(self):
        return {"<|im_end|>": 2}


class FakeVision:
    """Vision(model_dir): fails while FAILS[0] > 0 (counting down), then loads."""
    FAILS = [0]
    MADE = [0]

    def __init__(self, model_dir):
        if FakeVision.FAILS[0] > 0:
            FakeVision.FAILS[0] -= 1
            raise RuntimeError("CUDA error: out of memory")
        FakeVision.MADE[0] += 1


def _import_serve():
    model = tempfile.mkdtemp(prefix="inferd-test-model-")
    json.dump({"eos_token_id": [2], "model_type": "qwen4_moe"}, open(os.path.join(model, "config.json"), "w"))
    json.dump({"weight_map": {"model.visual.patch_embed.proj.weight": "a.safetensors"}},
              open(os.path.join(model, "model.safetensors.index.json"), "w"))
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda path, **kw: StubTok())
    sys.modules["transformers"] = tf
    sys.modules["vision"] = types.SimpleNamespace(has_images=lambda msgs: True, Vision=FakeVision)
    argv, sys.argv = sys.argv, ["serve.py", "--model", model, "--socket", "/nonexistent.sock"]
    os.environ.pop("INFERD_API_KEY", None)
    sys.path.insert(0, HERE)
    try:
        import serve
    finally:
        sys.argv = argv
    return serve


S = _import_serve()


def reset(fails, backoff=(0.2, 0.2, 0.2)):
    S._vision = None
    S.TOWER = S._Tower()
    S._VISION_BACKOFF = backoff
    FakeVision.FAILS[0], FakeVision.MADE[0] = fails, 0
    os.environ["VISION_FREE_GIB"] = "0"  # no memory touched in tests


class TowerState(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("VISION", None)
        os.environ.pop("VISION_RETRY_S", None)

    def test_startup_failure_retries_with_backoff_and_recovers(self):
        reset(fails=2)
        os.environ["VISION"] = "1"
        t = threading.Thread(target=S.TOWER.loop, daemon=True)
        t.start()
        deadline = time.time() + 5
        while S.TOWER.attempts < 1 and time.time() < deadline:
            time.sleep(0.01)
        v = S.TOWER.view()
        self.assertEqual(v["state"], "retrying")
        self.assertIn("out of memory", v["last_error"])
        self.assertIn("next_attempt_in_s", v)
        with self.assertRaises(S.ApiError) as cm:
            S.vision()
        self.assertEqual(cm.exception.status, 503)
        self.assertIn("next load attempt is in", cm.exception.message)
        self.assertIn("text requests are unaffected", cm.exception.message)
        self.assertGreaterEqual(cm.exception.retry_after, 1)
        r = cm.exception.response()
        self.assertEqual(r.status_code, 503)
        self.assertIn("retry-after", {k.lower() for k in r.headers})
        t.join(5)
        self.assertEqual(S.TOWER.state, "ready")
        self.assertEqual(S.TOWER.attempts, 0)
        self.assertIsInstance(S.vision(), FakeVision)
        self.assertEqual(FakeVision.MADE[0], 1)

    def test_backoff_schedule_capped_by_retry_s(self):
        reset(fails=0, backoff=S._Tower.__init__.__globals__["_VISION_BACKOFF"])
        os.environ["VISION_RETRY_S"] = "45"
        got = []
        for k in range(1, 8):
            S.TOWER.attempts = k
            got.append(S.TOWER.delay())
        self.assertEqual(got, [10, 30, 45, 45, 45, 45, 45])
        os.environ["VISION_RETRY_S"] = "300"
        S.TOWER.attempts = 7
        self.assertEqual(S.TOWER.delay(), 300)

    def test_request_during_load_waits_for_it(self):
        reset(fails=0)
        os.environ["VISION"] = "1"
        slow = threading.Event()
        orig = S._load_vision

        def slow_load():
            slow.wait(2)
            return orig()
        S._load_vision = slow_load
        try:
            t = threading.Thread(target=S.TOWER.loop, daemon=True)
            t.start()
            while S.TOWER.state != "loading":
                time.sleep(0.01)
            threading.Timer(0.2, slow.set).start()
            self.assertIsInstance(S.vision(), FakeVision)  # waited, as before 0.7.4, instead of a 503
        finally:
            S._load_vision = orig

    def test_no_tower_is_unsupported_400(self):
        reset(fails=0)
        os.environ["VISION"] = "1"
        orig = S._load_vision

        def none():
            raise ValueError("this checkpoint has no vision tower; images are not supported")
        S._load_vision = none
        try:
            S.TOWER.loop()
            self.assertEqual(S.TOWER.view()["state"], "unsupported")
            with self.assertRaises(ValueError):
                S.vision()
        finally:
            S._load_vision = orig

    def test_deepseek_tower_loads(self):
        # DeepSeek V4.1's tower (vision.* + aligner.*) is run since ds-vision (vision_ds.py): it loads like the others
        reset(fails=0)
        idx = os.path.join(S.args.model, "model.safetensors.index.json")
        saved = open(idx).read()
        json.dump({"weight_map": {"vision.blocks.0.attn.wqkv.weight": "a", "aligner.w1.weight": "a"}}, open(idx, "w"))
        try:
            self.assertIsInstance(S.vision(), FakeVision)
        finally:
            open(idx, "w").write(saved)

    def test_no_tower_keys_is_unsupported(self):
        reset(fails=0)
        idx = os.path.join(S.args.model, "model.safetensors.index.json")
        saved = open(idx).read()
        json.dump({"weight_map": {"model.layers.0.mlp.gate.weight": "a"}}, open(idx, "w"))
        try:
            with self.assertRaises(ValueError) as cm:
                S.vision()
            self.assertIn("no vision tower weights", str(cm.exception))
        finally:
            open(idx, "w").write(saved)

    def test_lazy_load_without_vision_env(self):
        reset(fails=1)
        with self.assertRaises(S.ApiError) as cm:
            S.vision()  # the first image request makes the attempt; it fails
        self.assertEqual(cm.exception.status, 503)
        with self.assertRaises(S.ApiError):
            S.vision()  # inside the back-off: no new attempt
        self.assertEqual(FakeVision.MADE[0], 0)
        time.sleep(0.25)
        self.assertIsInstance(S.vision(), FakeVision)  # past it: loads

    def test_make_room_off_and_no_room(self):
        os.environ["VISION_FREE_GIB"] = "0"
        S._make_room()  # off: nothing
        os.environ["VISION_FREE_GIB"] = "4"
        orig = S._meminfo
        S._meminfo = lambda: {"MemFree": 1 << 30, "MemAvailable": 3 << 30}  # under the 4 GiB floor: refuses
        try:
            S._make_room()
        finally:
            S._meminfo = orig
            os.environ["VISION_FREE_GIB"] = "0"

    def test_health_reports_vision(self):
        reset(fails=0)
        import asyncio
        S.engine.alive = True
        body = asyncio.run(S.health())
        self.assertEqual(body["vision"]["state"], "off")


if __name__ == "__main__":
    unittest.main(verbosity=2)
