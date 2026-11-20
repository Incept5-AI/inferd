# Moved to engine/gate/refs/ (refactor step P3, 20 Nov 2026). This shim keeps the old path working for scripts and
# imports: run as a script it runs the moved file; imported, it IS the moved module (same object in sys.modules).
import importlib.util as _u, os as _os, sys as _sys
_F = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "gate", "refs", _os.path.basename(__file__))
if __name__ == "__main__":
    import runpy as _r
    _sys.argv[0] = _F
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(_F)))
    _r.run_path(_F, run_name="__main__")
else:
    _s = _u.spec_from_file_location(__name__, _F)
    _m = _u.module_from_spec(_s)
    _sys.modules[__name__] = _m
    _s.loader.exec_module(_m)
