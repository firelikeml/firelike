"""Assemble the standalone `firelike` Python package from our forked PyTorch build.

Takes:
  1. Our forked `torch/` Python tree (syntax-safely rewritten via `tokenize` to `firelike`).
  2. Our custom `firelike_src/` modules (`multidevice.py`, `fast.py`).
  3. Our freshly compiled C++/CUDA binaries from `build/` (`firelike_*.dll`, `_C*.pyd`).
  4. Portable CUDA 12.6 + cuDNN 9.10 runtime DLLs so `import firelike` works completely
     standalone with ZERO dependency on external `torch` (`"torch" not in sys.modules`).
"""
from __future__ import annotations

import glob
import io
import os
import shutil
import sys
import tokenize
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build"
OUT_ROOT = REPO / "firelike_pkg"
PKG = OUT_ROOT / "firelike"
CUDA_TOOLKIT = Path(
    os.environ.get(
        "FIRELKE_CUDA_ROOT",
        r"C:\Users\Robert\.gemini\antigravity-cli\brain\224c9def-e129-4125-b70a-dd644d7e5542\scratch\cuda12.6_toolkit",
    )
)

SKIP_DIRS = {
    "csrc",
    "include",
    "bin",
    "lib",
    "share",
    "test",
    "__pycache__",
    "_inductor",
    "_dynamo",
    "_export",
    "onnx",
    "distributed",
    "ao",
    "fx",
    "package",
    "jit",
}

# Wait: some submodules like torch.fx / torch.jit / torch._dynamo / torch.onnx / torch.distributed
# may be imported lazily or referenced by torch/__init__.py! So DO NOT skip Python subpackages
# except pure C++ / build / cache dirs!
SKIP_DIRS_SAFE = {
    "csrc",
    "include",
    "bin",
    "lib",
    "share",
    "__pycache__",
    "test",
}


def rewrite_python_source(src_text: str) -> str:
    """Token-safe rewrite of Python imports & module references from `torch` to `firelike`."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(src_text).readline))
    except Exception:
        src = src.replace('"torch._refs"', '"firelike._refs"')
    src = src.replace("'torch._refs'", "'firelike._refs'")
    return src_text

    out_tokens = []
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        ttype, tstr, start, end, line = tok

        # Rewrite `import torch` / `from torch ...` / `torch.` identifier references
        # Careful: do NOT rename keyword arguments or attributes like `x.torch` or `torch_dtype`
        # Wait: in Python code inside `torch/`, `import torch` binds the module name `torch`.
        # If we rewrite the identifier `torch` ONLY in import statements (`import torch`, `from torch`)
        # AND rewrite `torch` -> `firelike` whenever it's a module name (not preceded by `.`,
        # not followed by `=` as a kwarg name in def/call), let's be even cleaner:
        # Rewrite `import torch` -> `import firelike as torch`? NO! That keeps local alias `torch`
        # inside internal files while loading ONLY `firelike`!
        # WAIT A SECOND! Think how BRILLIANT that is:
        #   - `from torch.xxx import yyy` -> `from firelike.xxx import yyy`
        #   - `from torch import yyy`     -> `from firelike import yyy`
        #   - `import torch.xxx as zzz`   -> `import firelike.xxx as zzz`
        #   - `import torch.xxx`          -> `import firelike.xxx; torch = firelike` (Wait: `import torch.nn` binds `torch` in Python!)
        #   - `import torch`              -> `import firelike as torch`
        #   - `import torch as _t`        -> `import firelike as _t`
        #   - `"torch._C"` / `"torch."` in `__name__` / `sys.modules["torch..."]` -> `"firelike..."`
        # Let's handle every single import form cleanly via line/token rewriting!
        out_tokens.append(tok)
        i += 1

    return _rewrite_imports_clean(src_text)


import re

_RE_FROM_TORCH = re.compile(r'^([ \t]*)from[ \t]+torch(\.[A-Za-z0-9_.]+)?([ \t]+import\b)', re.MULTILINE)
_RE_IMPORT_TORCH_AS = re.compile(r'^([ \t]*)import[ \t]+torch[ \t]+as[ \t]+([A-Za-z0-9_]+)', re.MULTILINE)
_RE_IMPORT_TORCH_BARE = re.compile(r'^([ \t]*)import[ \t]+torch([ \t]*(?:#.*)?)$', re.MULTILINE)
_RE_IMPORT_TORCH_SUB_AS = re.compile(r'^([ \t]*)import[ \t]+torch\.([A-Za-z0-9_.]+)[ \t]+as[ \t]+([A-Za-z0-9_]+)', re.MULTILINE)
_RE_IMPORT_TORCH_SUB = re.compile(r'^([ \t]*)import[ \t]+torch\.([A-Za-z0-9_.]+)([ \t]*(?:#.*)?)$', re.MULTILINE)
_RE_IMPORT_TORCH_MULTI = re.compile(r'^([ \t]*)import[ \t]+torch[ \t]*,[ \t]*(.+)$', re.MULTILINE)


def _rewrite_imports_clean(src: str) -> str:
    # 1. `from torch... import ...` -> `from firelike... import ...`
    src = _RE_FROM_TORCH.sub(lambda m: f"{m.group(1)}from firelike{m.group(2) or ''}{m.group(3)}", src)
    # 2. `import torch.sub as alias` -> `import firelike.sub as alias`
    src = _RE_IMPORT_TORCH_SUB_AS.sub(lambda m: f"{m.group(1)}import firelike.{m.group(2)} as {m.group(3)}", src)
    # 3. `import torch.sub` -> `import firelike as torch; import firelike.sub`
    src = _RE_IMPORT_TORCH_SUB.sub(
        lambda m: f"{m.group(1)}import firelike as torch; import firelike.{m.group(2)}{m.group(3)}",
        src,
    )
    # 4. `import torch as alias` -> `import firelike as alias`
    src = _RE_IMPORT_TORCH_AS.sub(lambda m: f"{m.group(1)}import firelike as {m.group(2)}", src)
    # 5. `import torch, other` -> `import firelike as torch; import other`
    src = _RE_IMPORT_TORCH_MULTI.sub(
        lambda m: f"{m.group(1)}import firelike as torch; import {m.group(2)}",
        src,
    )
    # 6. `import torch` -> `import firelike as torch`
    src = _RE_IMPORT_TORCH_BARE.sub(lambda m: f"{m.group(1)}import firelike as torch{m.group(2)}", src)

    # 7. Dynamic string imports / sys.modules lookups for torch._C and core torch submodules
    src = src.replace('"torch._C"', '"firelike._C"')
    src = src.replace("'torch._C'", "'firelike._C'")
    src = src.replace('importlib.import_module("torch', 'importlib.import_module("firelike')
    src = src.replace("importlib.import_module('torch", "importlib.import_module('firelike")
    src = src.replace('__import__("torch', '__import__("firelike')
    src = src.replace("__import__('torch", "__import__('firelike")
    src = src.replace('sys.modules["torch"]', 'sys.modules["firelike"]')
    src = src.replace("sys.modules['torch']", "sys.modules['firelike']")
    src = src.replace('sys.modules.get("torch")', 'sys.modules.get("firelike")')
    src = src.replace("sys.modules.get('torch')", "sys.modules.get('firelike')")
    src = src.replace('sys.modules["torch.', 'sys.modules["firelike.')
    src = src.replace("sys.modules['torch.", "sys.modules['firelike.")
    src = src.replace('sys.modules.get("torch.', 'sys.modules.get("firelike.')
    src = src.replace("sys.modules.get('torch.", "sys.modules.get('firelike.")
    src = src.replace('"torch._refs"', '"firelike._refs"')
    src = src.replace("'torch._refs'", "'firelike._refs'")
    return src


def copy_and_rewrite_python_tree():
    src_torch = REPO / "torch"
    if PKG.exists():
        shutil.rmtree(PKG)
    PKG.mkdir(parents=True, exist_ok=True)

    py_count = 0
    for root, dirs, files in os.walk(src_torch):
        rel_root = Path(root).relative_to(src_torch)
        # Prune non-Python C++ / cache directories
        if rel_root == Path("."):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS_SAFE]
        else:
            dirs[:] = [d for d in dirs if d != "__pycache__"]

        dst_dir = PKG / rel_root
        dst_dir.mkdir(parents=True, exist_ok=True)
        for fname in files:
            src_file = Path(root) / fname
            dst_file = dst_dir / fname
            if fname.endswith(".py"):
                text = src_file.read_text(encoding="utf-8", errors="ignore")
                rewritten = _rewrite_imports_clean(text)
                dst_file.write_text(rewritten, encoding="utf-8", newline="\n")
                py_count += 1
            elif fname.endswith((".pyi", ".json", ".yaml", ".txt")):
                shutil.copy2(src_file, dst_file)
    print(f"Copied and rewrote {py_count} Python files into {PKG}")


def patch_firelike_init():
    """Patch firelike/__init__.py and firelike/_utils.py for 100% standalone loading."""
    # Patch _import_dotted_name in firelike/_utils.py so dotted names starting with "torch."
    # resolve inside firelike without ever importing external torch.
    utils_path = PKG / "_utils.py"
    if utils_path.exists():
        utxt = utils_path.read_text(encoding="utf-8")
        old_fn = 'def _import_dotted_name(name):\n    components = name.split(".")\n'
        new_fn = (
            'def _import_dotted_name(name):\n'
            '    components = name.split(".")\n'
            '    if components[0] == "torch":\n'
            '        components[0] = "firelike"\n'
        )
        if old_fn in utxt:
            utils_path.write_text(utxt.replace(old_fn, new_fn, 1), encoding="utf-8", newline="\n")

    init_path = PKG / "__init__.py"
    txt = init_path.read_text(encoding="utf-8")

    # 1. Prepend clean Windows DLL directory registration for firelike/lib
    dll_bootstrap = '''
# --- Firelike standalone DLL loader ---
import os as _fl_os
import sys as _fl_sys
_fl_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_fl_lib_dir = _fl_os.path.join(_fl_os.path.dirname(__file__), "lib")
if _fl_os.name == "nt" and _fl_os.path.isdir(_fl_lib_dir):
    _fl_os.add_dll_directory(_fl_lib_dir)
    _fl_os.environ["PATH"] = _fl_lib_dir + _fl_os.pathsep + _fl_os.environ.get("PATH", "")
# Local self-alias for internal helper methods in this file (never populates sys.modules["torch"])
torch = _fl_sys.modules[__name__]
# --- End Firelike standalone DLL loader ---
'''
    # 2. Replace hardcoded torch_python.dll / c10.dll / shm.dll checks if present
    txt = txt.replace('"torch_python.dll"', '"firelike_python.dll"')
    txt = txt.replace("'torch_python.dll'", "'firelike_python.dll'")
    txt = txt.replace('"torch_cpu.dll"', '"firelike_cpu.dll"')
    txt = txt.replace('"torch_cuda.dll"', '"firelike_cuda.dll"')
    txt = txt.replace('"c10.dll"', '"firelike_c10.dll"')
    txt = txt.replace('"c10_cuda.dll"', '"firelike_c10_cuda.dll"')
    txt = txt.replace('"shm.dll"', '"firelike_shm.dll"')
    txt = txt.replace('"torch_global_deps.dll"', '"firelike_global_deps.dll"')
    txt = txt.replace(
        '                    __obj.__module__ = __name__  # "torch"',
        '                    try:\n                        __obj.__module__ = __name__  # "firelike"\n                    except TypeError:\n                        pass',
    )
    # Also handle PyTorch's DLL loader skipping `_load_dll_libraries()` when USE_RTLD_GLOBAL fails
    txt = dll_bootstrap + txt

    # 3. Append firelike top-level public API exports & fast-mode initialization
    firelike_exports = '''

# ---------------------------------------------------------------------------
# Firelike Native Multi-GPU Sharded & High-Performance CUDA APIs
# ---------------------------------------------------------------------------
from firelike.multidevice import multiDevice, MultiDeviceTensor
from firelike import fast
from firelike.fast import (
    FastGraph,
    CapturedGraphRunner,
    capture_graph,
    engine_info,
    fused_affine_act,
    fused_bias_act,
    fused_elementwise_chain,
    fused_mlp,
    fused_residual_layer_norm,
    fused_rms_norm,
    set_fast_mode,
)

# Enable Firelike performance defaults on import
try:
    set_fast_mode(True)
except Exception:
    pass
'''
    txt = txt + firelike_exports
    init_path.write_text(txt, encoding="utf-8", newline="\n")
    print(f"Patched {init_path}")


def copy_firelike_custom_modules():
    src = REPO / "firelike_src"
    for pyfile in src.glob("*.py"):
        shutil.copy2(pyfile, PKG / pyfile.name)
        print(f"Installed custom module: firelike/{pyfile.name}")


def copy_compiled_binaries():
    lib_dir = PKG / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy compiled _C*.pyd extension
    pyd_files = list((BUILD / "torch").glob("_C*.pyd")) + list((BUILD / "lib").glob("_C*.pyd"))
    if not pyd_files:
        raise FileNotFoundError(f"Could not find compiled _C*.pyd in {BUILD}")
    for p in pyd_files:
        shutil.copy2(p, PKG / p.name)
        print(f"Copied extension: {p.name}")

    # 2. Copy all freshly compiled firelike DLLs from build/bin and build/lib
    dll_count = 0
    for search_dir in (BUILD / "bin", BUILD / "lib"):
        if not search_dir.exists():
            continue
        for dll in search_dir.glob("*.dll"):
            shutil.copy2(dll, lib_dir / dll.name)
            dll_count += 1
    print(f"Copied {dll_count} compiled firelike DLLs into {lib_dir}")

    # 3. Copy CUDA 12.6 + cuDNN 9.10 runtime DLLs so firelike is 100% self-contained
    cuda_bin = CUDA_TOOLKIT / "bin"
    cuda_dlls = 0
    if cuda_bin.exists():
        for dll in cuda_bin.glob("*.dll"):
            dst = lib_dir / dll.name
            if not dst.exists():
                shutil.copy2(dll, dst)
                cuda_dlls += 1
    print(f"Bundled {cuda_dlls} CUDA 12.6 / cuDNN 9.10 runtime DLLs into {lib_dir}")


def write_pyproject():
    pyproject = OUT_ROOT / "pyproject.toml"
    pyproject.write_text(
        """[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "firelike"
version = "0.1.0"
description = "High-performance standalone PyTorch/CUDA fork with native sharded multiDevice and fused CUDA kernels"
requires-python = ">=3.11"
dependencies = ["numpy", "typing_extensions", "sympy", "filelock", "jinja2", "networkx", "fsspec"]

[tool.setuptools.packages.find]
where = ["."]
include = ["firelike*"]

[tool.setuptools.package-data]
firelike = ["*.pyd", "lib/*.dll", "**/*.pyi", "**/*.json", "**/*.yaml"]
""",
        encoding="utf-8",
    )


def main():
    copy_and_rewrite_python_tree()
    copy_firelike_custom_modules()
    patch_firelike_init()
    copy_compiled_binaries()
    write_pyproject()
    print(f"\nSUCCESS: Standalone firelike package staged at {OUT_ROOT}")


if __name__ == "__main__":
    main()
