#!/usr/bin/env python3
"""Tests for pkg_check.py (standard library only): python3 tools/test_pkg_check.py"""
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkg_check  # noqa: E402


def write(root, rel, text=""):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)


class PyClosure(unittest.TestCase):
    def setUp(self):
        self.src, self.dst = tempfile.mkdtemp(), tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.src)
        self.addCleanup(shutil.rmtree, self.dst)
        files = {
            "serve.py": "import os, json\nimport structured\nfrom profiles import nemochonk\n"
                        "def f():\n    import tokview\n"
                        "try:\n    from vision import load\nexcept ImportError:\n    from vision_torch import load\n",
            "structured.py": "import re\n",
            "tokview.py": "",
            "vision.py": "import mlx.core\n",
            "vision_torch.py": "import os\nSRC = open(os.path.join(os.path.dirname(__file__), 'vision.py')).read()\n",
            "profiles/__init__.py": "def get():\n    from profiles.inkling import Inkling\n",
            "profiles/inkling.py": "",
            "profiles/nemochonk.py": "from profiles.inkling import _Call\nT = 'templates/nemochonk.jinja'\n",
            "templates/nemochonk.jinja": "",
        }
        for rel, text in files.items():
            write(self.src, rel, text)
            write(self.dst, rel, text)

    def gaps(self, **kw):
        return pkg_check.check_py(self.dst, self.src, kw.get("optional", set()))

    def test_complete(self):
        self.assertEqual(self.gaps(), ([], []))

    def test_top_level_import(self):
        os.remove(os.path.join(self.dst, "structured.py"))
        missing, _ = self.gaps()
        self.assertEqual(len(missing), 1)
        self.assertIn("structured.py (needed by serve.py:2", missing[0])

    def test_lazy_import_in_function(self):
        os.remove(os.path.join(self.dst, "tokview.py"))
        self.assertIn("tokview.py", self.gaps()[0][0])

    def test_text_read_of_a_sibling(self):  # the 0.8.0 frontend_nc bug: vision_torch.py reads vision.py as text
        os.remove(os.path.join(self.dst, "vision.py"))
        missing, notes = self.gaps()
        self.assertEqual(len(missing), 1)
        self.assertIn('vision.py (needed by vision_torch.py:2, "vision.py")', missing[0])

    def test_optional_import_is_a_note(self):
        os.remove(os.path.join(self.dst, "vision_torch.py"))
        missing, notes = self.gaps()
        self.assertEqual(missing, [])
        self.assertEqual(len(notes), 1)
        self.assertIn("vision_torch.py", notes[0])

    def test_package_submodule_and_template(self):
        os.remove(os.path.join(self.dst, "profiles/inkling.py"))
        os.remove(os.path.join(self.dst, "templates/nemochonk.jinja"))
        missing = " ".join(self.gaps()[0])
        self.assertIn("profiles/inkling.py", missing)
        self.assertIn("templates/nemochonk.jinja", missing)

    def test_third_party_is_ignored(self):
        write(self.dst, "extra.py", "import numpy\nimport torch\nfrom transformers import AutoTokenizer\n")
        self.assertEqual(self.gaps(), ([], []))


class Paths(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        write(self.root, "run.sh", '# build/only_in_a_comment\nexec build/inferd "$E/frontend/serve.py" '
                                   'tools/x_$Y.py build/*.metallib data/gen.bin\n')
        write(self.root, "build/inferd")
        write(self.root, "frontend/serve.py")

    def test_missing_and_allow(self):
        self.assertEqual(pkg_check.check_paths(self.root, ["run.sh"], set()), ["data/gen.bin (named by run.sh:2)"])
        self.assertEqual(pkg_check.check_paths(self.root, ["run.sh"], {"data/gen.bin"}), [])

    def test_variable_prefix_counts(self):
        os.remove(os.path.join(self.root, "frontend/serve.py"))
        self.assertIn("frontend/serve.py (named by run.sh:2)", pkg_check.check_paths(self.root, ["run.sh"], {"data/gen.bin"}))


if __name__ == "__main__":
    unittest.main()
