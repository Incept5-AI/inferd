# Image identity keys and input limits in vision.py (Codex review 2026-11-02, S06). No model needed, but vision.py
# imports mlx / mlx_vlm / transformers / PIL at module level, so run it in the front end's environment:
#   python3 frontend/test_vision.py
import base64, io, os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vision
from PIL import Image

VOCAB = 248320


def png(w, h, color):
    b = io.BytesIO()
    Image.new("RGB", (w, h), color).save(b, "PNG")
    return b.getvalue()


def data_url(raw):
    return "data:image/png;base64," + base64.b64encode(raw).decode()


class Keys(unittest.TestCase):
    def test_range_and_determinism(self):
        k = vision.image_keys(b"\x01" * 32, 300, VOCAB)
        self.assertEqual(len(k), 300)
        self.assertTrue(all(VOCAB <= t < VOCAB + (1 << 24) for t in k))
        self.assertEqual(k, vision.image_keys(b"\x01" * 32, 300, VOCAB))

    def test_every_digest_bit_matters(self):
        base = vision.image_keys(bytes(32), 11, VOCAB)
        for bit in range(256):
            d = bytearray(32)
            d[bit // 8] ^= 1 << (bit % 8)
            self.assertNotEqual(base, vision.image_keys(bytes(d), 11, VOCAB))

    def test_old_residue_collision_now_distinct(self):
        # The old scheme: vocab + (h + i * c) mod 2^24 with h a 48-bit hash, so any two images whose h agreed mod 2^24
        # got identical keys. Two identities equal in their low 24 bits now give unrelated keys.
        a, b = (1).to_bytes(32, "little"), (1 + (1 << 24)).to_bytes(32, "little")
        old = lambda d, n: [VOCAB + (int.from_bytes(d[:6], "little") + i * 2654435761) % (1 << 24) for i in range(n)]
        self.assertEqual(old(a, 64), old(b, 64))
        self.assertNotEqual(vision.image_keys(a, 64, VOCAB), vision.image_keys(b, 64, VOCAB))

    def test_identity_covers_pixels_size_grid_and_prep(self):
        img = Image.new("RGB", (32, 32), (1, 2, 3))
        base = vision.image_identity(img, [1, 2, 2], b"p")
        self.assertNotEqual(base, vision.image_identity(Image.new("RGB", (32, 32), (1, 2, 4)), [1, 2, 2], b"p"))
        self.assertNotEqual(base, vision.image_identity(Image.new("RGB", (16, 64), (1, 2, 3)), [1, 2, 2], b"p"))
        self.assertNotEqual(base, vision.image_identity(img, [1, 4, 1], b"p"))
        self.assertNotEqual(base, vision.image_identity(img, [1, 2, 2], b"q"))
        self.assertEqual(len(base), 32)


class Limits(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(vision.load_image(data_url(png(8, 8, "red")), vision.Budget()).size, (8, 8))

    def test_oversize_base64_rejected_before_decode(self):
        calls = []
        orig = vision.base64.b64decode
        vision.base64.b64decode = lambda *a, **k: calls.append(1) or orig(*a, **k)
        try:
            with self.assertRaisesRegex(ValueError, "larger than"):
                vision.load_image("data:image/png;base64," + "A" * (vision.MAX_IMAGE_BYTES // 3 * 4 + 8192))
        finally:
            vision.base64.b64decode = orig
        self.assertEqual(calls, [])

    def test_bad_base64_and_non_base64(self):
        with self.assertRaisesRegex(ValueError, "invalid base64"):
            vision.load_image("data:image/png;base64,@@@@")
        with self.assertRaisesRegex(ValueError, "base64-encoded"):
            vision.load_image("data:image/png,rawbytes")
        with self.assertRaisesRegex(ValueError, "unreadable"):
            vision.load_image("data:image/png;base64," + base64.b64encode(b"not an image").decode())

    def test_request_budgets(self):
        b = vision.Budget()
        b.max_count = 2
        u = data_url(png(8, 8, "blue"))
        vision.load_image(u, b), vision.load_image(u, b)
        with self.assertRaisesRegex(ValueError, "too many images"):
            vision.load_image(u, b)
        b = vision.Budget()
        b.max_pixels = 100
        with self.assertRaisesRegex(ValueError, "pixels"):
            vision.load_image(data_url(png(20, 20, "blue")), b)
        raw = png(64, 64, "green")
        b = vision.Budget()
        b.max_bytes = len(raw) + 10
        vision.load_image(data_url(raw), b)
        with self.assertRaisesRegex(ValueError, "per-request budget"):
            vision.load_image(data_url(raw), b)

    def test_pixel_limit(self):
        orig = vision.MAX_IMAGE_PIXELS
        vision.MAX_IMAGE_PIXELS = 100
        try:
            with self.assertRaisesRegex(ValueError, "pixels"):
                vision.load_image(data_url(png(20, 20, "blue")))
        finally:
            vision.MAX_IMAGE_PIXELS = orig

    def test_formats_allowlist(self):  # Codex review 2026-11-04, R01 (decoder details: test_image_decode.py)
        for fmt in ("PNG", "JPEG", "WEBP", "GIF"):
            b = io.BytesIO()
            Image.new("RGB", (40, 24), (200, 10, 10)).save(b, fmt)
            img = vision.load_image(data_url(b.getvalue()), vision.Budget())
            self.assertEqual((img.mode, img.size), ("RGB", (40, 24)), fmt)
        b = io.BytesIO()
        Image.new("RGB", (16, 16), "red").save(b, "BMP")
        with self.assertRaisesRegex(ValueError, "unreadable"):
            vision.load_image(data_url(b.getvalue()), vision.Budget())

    def test_ocr_samples(self):  # the examples/ocr-agents documents (JPEG), as that demo sends them
        sd = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../examples/ocr-agents/samples")
        files = sorted(f for f in os.listdir(sd) if f.endswith(".jpg")) if os.path.isdir(sd) else []
        for f in files:
            with open(os.path.join(sd, f), "rb") as fh:
                raw = fh.read()
            img = vision.load_image("data:image/jpeg;base64," + base64.b64encode(raw).decode(), vision.Budget())
            self.assertEqual(img.size, Image.open(io.BytesIO(raw)).size, f)

    def test_urls_and_files_off_by_default(self):
        os.environ.pop("INFERD_IMAGE_URLS", None), os.environ.pop("INFERD_IMAGE_FILES", None)
        with self.assertRaisesRegex(ValueError, "disabled"):
            vision.load_image("http://169.254.169.254/x")
        with self.assertRaisesRegex(ValueError, "disabled"):
            vision.load_image("/etc/passwd")


class Adapters(unittest.TestCase):
    """load_vision refuses, with a reason, what it cannot serve (no weights are read for these)."""

    def _dir(self, cfg):
        import json, tempfile
        d = tempfile.mkdtemp()
        json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
        json.dump({"weight_map": {"model.embed_tokens.weight": "a.safetensors"}}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
        return d

    def test_text_only(self):
        with self.assertRaisesRegex(ValueError, "no vision tower"):
            vision.load_vision(self._dir({"model_type": "glm_moe_dsa"}))

    def test_qwen_without_tower(self):
        with self.assertRaisesRegex(ValueError, "no vision tower"):
            vision.load_vision(self._dir({"model_type": "qwen3_5", "vision_config": {"depth": 1}}))

    def test_unsupported_family(self):
        for mt in ("gemma4", "glm5_next", "hy_v4_flash"):
            with self.assertRaisesRegex(ValueError, "not supported for " + mt):
                vision.load_vision(self._dir({"model_type": mt, "vision_config": {"x": 1}}))

    def test_inkling_without_tower(self):  # inkling-vision: Inkling has an adapter; a folder without the tower refuses
        with self.assertRaisesRegex(ValueError, "no vision tower"):
            vision.load_vision(self._dir({"model_type": "inkling2_loop", "vision_config": {
                "native_patch_size": 20, "adapter_merge_size": 2, "hidden_size": 1024, "num_attention_heads": 16,
                "layer_norm_eps": 1e-5, "posemb_grid_size": 32, "num_hidden_layers": 23},
                "text_config": {"vocab_size": 201024}}))


class InklingPrep(unittest.TestCase):
    """Inkling's pixels and prompt (no weights): 40 px cells, -1 padding, vLLM's rounding, token-then-2x2 patch order;
    each pad becomes one content key per cell from the padded vocabulary, the per-image rows come back as chunks."""

    def _v(self):
        v = vision.InklingVision.__new__(vision.InklingVision)
        v.p, v.m = 20, 2
        return v

    def test_grid_and_padding(self):
        v = self._v()
        img = Image.new("RGB", (50, 30), (255, 255, 255))
        self.assertEqual(v.grid(img), (1, 2))  # rows (height), cols (width)
        x, rows, cols = v.patches(img)
        self.assertEqual((rows, cols, tuple(x.shape)), (1, 2, (8, 1200)))
        import numpy as np
        a = np.array(x.astype(vision.mx.float32)).reshape(1, 2, 2, 2, 20, 20, 3)  # [rows, cols, my, mx, py, px, c]
        self.assertAlmostEqual(float(a[0, 0, 0, 0, 0, 0, 0]), 1.0, places=2)    # white pixel -> ~1
        self.assertLess(float(a[0, 1, 0, 1, 0, 19, 0]), -1.0)                    # x = 79: padding (-1 on 0..255) < -1
        self.assertAlmostEqual(float(a[0, 1, 0, 0, 0, 9, 1]), 1.0, places=2)     # x = 49: last real column
        self.assertLess(float(a[0, 1, 0, 0, 0, 10, 1]), -1.0)                    # x = 50: padding

    def test_prepare_expands_pads(self):
        import collections, threading
        v = self._v()
        v.vocab, v.prep_digest, v.fcap = 201024, b"d" * 32, 1 << 20
        v.fcache, v.fbytes, v.lock = collections.OrderedDict(), 0, threading.Lock()
        v.encode_text = lambda text: [7, v.PAD_ID, 8, v.PAD_ID, 9]
        v._encode_one = lambda img: (vision.mx.zeros((v.grid(img)[0] * v.grid(img)[1], 2304), vision.mx.bfloat16), v.grid(img))
        url = lambda img: "data:image/png;base64," + base64.b64encode((lambda b: (img.save(b, "PNG"), b.getvalue())[1])(io.BytesIO())).decode()
        a, b = Image.new("RGB", (80, 40), (255, 0, 0)), Image.new("RGB", (40, 120), (0, 0, 255))
        msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url(a)}},
                                             {"type": "image_url", "image_url": {"url": url(b)}},
                                             {"type": "text", "text": "x"}]}]
        tokens, parts, mrope, delta = v.prepare(msgs, render=lambda m: "")
        self.assertEqual((mrope, delta), (None, 0))
        self.assertEqual(len(tokens), 3 + 2 + 3)  # 80x40: 1x2 cells; 40x120: 3x1
        self.assertEqual((tokens[0], tokens[3], tokens[7]), (7, 8, 9))
        self.assertTrue(all(201024 <= t < 201024 + 2 ** 24 for t in tokens[1:3] + tokens[4:7]))
        self.assertEqual([len(p) for p in parts], [2 * 2304 * 2, 3 * 2304 * 2])
        tokens2, _, _, _ = v.prepare(msgs, render=lambda m: "")  # the same images: the same keys (prefix cache)
        self.assertEqual(tokens, tokens2)
        msgs[0]["content"] = msgs[0]["content"][:1] + [{"type": "text", "text": "x"}]
        with self.assertRaisesRegex(ValueError, "2 image placeholders for 1 images"):
            v.prepare(msgs, render=lambda m: "")


class ProcessorLoad(unittest.TestCase):
    """vision._load_processor on a Qwen4-35B-A3B processor folder (toy tokenizer, Qwen's preprocessor settings, no
    weights): it must return an image-capable processor that needs no PyTorch. transformers 5.26 maps qwen4_moe to its
    own Qwen3VLProcessor, whose video processor needs torchvision: without the fallback every Qwen4 image request fails."""

    def setUp(self):
        import json, tempfile
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        name = pre_tokenizers.ByteLevel.alphabet()
        specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
                    "<|image_pad|>", "<|video_pad|>"]
        tk = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(sorted(name))}, merges=[]))
        tk.pre_tokenizer, tk.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
        tk.add_special_tokens(specials)
        tk.save(os.path.join(d, "tokenizer.json"))
        self.image_pad = tk.token_to_id("<|image_pad|>")

        def dump(f, obj):
            with open(os.path.join(d, f), "w") as o:
                json.dump(obj, o)
        dump("tokenizer_config.json", {"tokenizer_class": "TokenizersBackend", "backend": "tokenizers", "eos_token": "<|im_end|>",
                                       "pad_token": "<|endoftext|>", "extra_special_tokens": {
                                           "image_token": "<|image_pad|>", "video_token": "<|video_pad|>",
                                           "vision_bos_token": "<|vision_start|>", "vision_eos_token": "<|vision_end|>"}})
        pc = {"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2,
              "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}
        dump("preprocessor_config.json", {**pc, "image_processor_type": "Qwen2VLImageProcessorFast"})
        dump("video_preprocessor_config.json", {**pc, "size": {"longest_edge": 25165824, "shortest_edge": 4096},
                                                "video_processor_type": "Qwen3VLVideoProcessor"})
        dump("config.json", {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"],
                             "image_token_id": self.image_pad})

    def tearDown(self):
        self.tmp.cleanup()

    def test_qwen4_moe_processor_without_pytorch(self):
        import numpy as np
        self.assertNotIn("torch", sys.modules)
        proc = vision._load_processor(self.tmp.name)
        self.assertTrue(hasattr(proc, "image_processor"))
        enc = proc(text=["<|vision_start|><|image_pad|><|vision_end|>red?"], images=[Image.new("RGB", (64, 64), (255, 0, 0))],
                   return_tensors="np")
        ids = np.asarray(enc["input_ids"])[0].tolist()
        self.assertEqual(ids.count(self.image_pad), 64)  # 64 x 64 pixels -> a 16 x 16 patch grid... merged 2 x 2: 8 x 8
        self.assertEqual(np.asarray(enc["image_grid_thw"]).tolist(), [[1, 16, 16]])
        self.assertNotIn("torch", sys.modules)


class Audio(unittest.TestCase):
    """input_audio decoding (vision.load_audio): base64 WAV -> mono float32 at the model's rate."""

    def _wav(self, rate, n, ch=1):
        import wave, numpy as np
        b = io.BytesIO()
        with wave.open(b, "wb") as w:
            w.setnchannels(ch); w.setsampwidth(2); w.setframerate(rate)
            t = np.arange(n) / rate
            x = (np.sin(2 * np.pi * 440 * t) * 8000).astype("<i2")
            w.writeframes(np.repeat(x, ch).tobytes())
        return base64.b64encode(b.getvalue()).decode()

    def test_wav_16k(self):
        a = vision.load_audio({"type": "input_audio", "input_audio": {"data": self._wav(16000, 16000), "format": "wav"}}, 16000)
        self.assertEqual(a.ndim, 1)
        self.assertEqual(len(a), 16000)

    def test_resample_and_downmix(self):
        a = vision.load_audio({"type": "input_audio", "input_audio": {"data": self._wav(48000, 48000, 2), "format": "wav"}}, 16000)
        self.assertEqual(a.ndim, 1)
        self.assertLess(abs(len(a) - 16000), 4)

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            vision.load_audio({"type": "input_audio", "input_audio": {"data": "not-audio!", "format": "wav"}}, 16000)
        with self.assertRaises(ValueError):
            vision.load_audio({"type": "input_audio", "input_audio": {}}, 16000)

    def test_has_audio(self):
        self.assertTrue(vision.has_audio([{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]))
        self.assertFalse(vision.has_audio([{"role": "user", "content": "hi"}]))



class GlimmerIJ(unittest.TestCase):
    """Muse Glimmer 1.5 (vision_config.use_ij_pos_encoding): the patch embedder gets (t, w, h) so its own 1.0 swap
    yields the row-major order; 1.0 configs and mlx_vlm builds that read the flag themselves are left alone."""

    def _model(self, native=False):
        seen = []

        class PE:
            def _position_embeddings(self, grid):
                seen.append([tuple(g) for g in grid])
                return "pos"
        pe = PE()
        if native:
            pe.use_ij_pos_encoding = False
        return type("M", (), {"vision_tower": type("V", (), {"patch_embedder": pe})()})(), pe, seen

    def test_swapped_for_15(self):
        m, pe, seen = self._model()
        self.assertTrue(vision.glimmer_ij(m, {"use_ij_pos_encoding": True}))
        self.assertEqual(pe._position_embeddings([[1, 20, 140], (1, 48, 48)]), "pos")
        self.assertEqual(seen, [[(1, 140, 20), (1, 48, 48)]])

    def test_untouched_for_10(self):
        m, pe, seen = self._model()
        self.assertFalse(vision.glimmer_ij(m, {}))
        pe._position_embeddings([[1, 20, 140]])
        self.assertEqual(seen, [[(1, 20, 140)]])

    def test_native_flag_used(self):
        m, pe, seen = self._model(native=True)
        self.assertTrue(vision.glimmer_ij(m, {"use_ij_pos_encoding": True}))
        self.assertTrue(pe.use_ij_pos_encoding)
        pe._position_embeddings([[1, 20, 140]])
        self.assertEqual(seen, [[(1, 20, 140)]])  # not swapped twice

if __name__ == "__main__":
    unittest.main(verbosity=2)
