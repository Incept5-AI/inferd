# vision_torch.py (the front end's image path without MLX, lane nc-spark) must not drift from vision.py: every definition
# it copies is compared here with vision.py's by AST (formatting-insensitive, docstrings included). Runs anywhere (no MLX,
# no torch, no GPU): python3 -I frontend/test_vision_torch.py
import ast, os, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = ["MAX_IMAGE_BYTES", "MAX_IMAGE_PIXELS", "_env_int", "Budget", "_decode_data_url", "_read_image_data",
          "_decode_image", "load_image", "image_keys", "_collect_images"]
METHODS = ("NemoChonkVision", "NemoChonkVisionTorch", ["grid", "_rgb", "pixels"])


def defs(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    out = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out[n.name] = n
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            out[n.targets[0].id] = n
    return out


class Sync(unittest.TestCase):
    def test_shared(self):
        a, b = defs(os.path.join(HERE, "vision.py")), defs(os.path.join(HERE, "vision_torch.py"))
        for k in SHARED:
            self.assertIn(k, b, k)
            self.assertEqual(ast.dump(a[k]), ast.dump(b[k]), f"{k} differs from vision.py")

    def test_methods(self):
        a, b = defs(os.path.join(HERE, "vision.py")), defs(os.path.join(HERE, "vision_torch.py"))
        ca, cb, names = METHODS
        ma = {n.name: n for n in a[ca].body if isinstance(n, ast.FunctionDef)}
        mb = {n.name: n for n in b[cb].body if isinstance(n, ast.FunctionDef)}
        for k in names:
            self.assertEqual(ast.dump(ma[k]), ast.dump(mb[k]), f"{ca}.{k} differs")
        for k in ("IMG", "BREAK", "END", "MEAN", "STD"):
            va = [ast.dump(n) for n in a[ca].body if isinstance(n, ast.Assign) and k in [getattr(t, "id", None) for t in getattr(n.targets[0], "elts", n.targets)]]
            vb = [ast.dump(n) for n in b[cb].body if isinstance(n, ast.Assign) and k in [getattr(t, "id", None) for t in getattr(n.targets[0], "elts", n.targets)]]
            self.assertEqual(va, vb, k)


if __name__ == "__main__":
    unittest.main()
