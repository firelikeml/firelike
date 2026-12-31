"""Build `dist/firelike-0.1.0-cp311-cp311-win_amd64.whl` and `dist/firelike-0.1.0.tar.gz`.

Produces:
  - A valid PEP 427 platform wheel (`cp311-cp311-win_amd64`) bundling the compiled
    `firelike` C++/CUDA extension (`_C.cp311-win_amd64.pyd`), `firelike_*.dll`,
    and CUDA 12.6 + cuDNN 9.10 runtime DLLs.
  - A clean PEP 625 source distribution tarball (`firelike-0.1.0.tar.gz`).
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import tarfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PKG_SRC = REPO / "firelike_pkg" / "firelike"
PYPROJECT = REPO / "firelike_pkg" / "pyproject.toml"
README = REPO / "FIRELKE_README.md"
DIST = REPO / "dist"

NAME = "firelike"
VERSION = "0.1.0"
WHEEL_TAG = "cp311-cp311-win_amd64"
WHEEL_NAME = f"{NAME}-{VERSION}-{WHEEL_TAG}.whl"
SDIST_NAME = f"{NAME}-{VERSION}.tar.gz"
DIST_INFO = f"{NAME}-{VERSION}.dist-info"


def make_metadata() -> str:
    readme_text = README.read_text(encoding="utf-8") if README.exists() else ""
    return (
        "Metadata-Version: 2.1\n"
        f"Name: {NAME}\n"
        f"Version: {VERSION}\n"
        "Summary: High-performance standalone PyTorch/CUDA fork with native sharded multiDevice and fused CUDA kernels\n"
        "Home-page: https://github.com/firelikeml/firelike\n"
        "Requires-Python: >=3.11\n"
        "Requires-Dist: numpy\n"
        "Requires-Dist: typing-extensions\n"
        "Requires-Dist: sympy\n"
        "Requires-Dist: filelock\n"
        "Requires-Dist: jinja2\n"
        "Requires-Dist: networkx\n"
        "Requires-Dist: fsspec\n"
        "Description-Content-Type: text/markdown\n"
        "\n"
        f"{readme_text}"
    )


def make_wheel_meta() -> str:
    return (
        "Wheel-Version: 1.0\n"
        "Generator: firelike-build-dist (0.1.0)\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {WHEEL_TAG}\n"
    )


def _record_entry(arcname: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={b64},{len(data)}"


def _hash_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    b64 = base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode("ascii")
    return b64, size


def build_sdist() -> Path:
    DIST.mkdir(parents=True, exist_ok=True)
    out = DIST / SDIST_NAME
    root_prefix = f"{NAME}-{VERSION}"
    print(f"Building source tarball: {out} ...", flush=True)

    meta_bytes = make_metadata().encode("utf-8")

    with tarfile.open(out, "w:gz", compresslevel=6) as tf:
        # PKG-INFO
        ti = tarfile.TarInfo(f"{root_prefix}/PKG-INFO")
        ti.size = len(meta_bytes)
        tf.addfile(ti, io.BytesIO(meta_bytes))

        # pyproject.toml & README.md
        if PYPROJECT.exists():
            tf.add(PYPROJECT, arcname=f"{root_prefix}/pyproject.toml")
        if README.exists():
            tf.add(README, arcname=f"{root_prefix}/README.md")

        # Pure Python + metadata files from firelike_pkg/firelike (skip compiled binaries)
        count = 0
        for root, dirs, files in os.walk(PKG_SRC):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", "lib")]
            for fname in files:
                if fname.endswith((".pyc", ".pyd", ".dll", ".lib", ".pdb")):
                    continue
                fpath = Path(root) / fname
                rel = fpath.relative_to(PKG_SRC.parent).as_posix()
                tf.add(fpath, arcname=f"{root_prefix}/{rel}")
                count += 1

        # Also include native C++/CUDA fork sources so the tarball is self-documenting
        extra_files = [
            "aten/src/ATen/native/cuda/FirelikeKernels.h",
            "aten/src/ATen/native/cuda/FirelikeKernels.cu",
            "torch/csrc/firelike/FirelikeModule.h",
            "torch/csrc/firelike/FirelikeModule.cpp",
            "tools/build_firelike_pkg.py",
            "tools/firelike_rebrand_cpp.py",
            "firelike_tests/test_firelike.py",
            "firelike_benchmarks/benchmark_vs_pytorch.py",
        ]
        for rel in extra_files:
            p = REPO / rel
            if p.exists():
                tf.add(p, arcname=f"{root_prefix}/{rel}")
                count += 1

    mb = out.stat().st_size / (1024 * 1024)
    print(f"Done sdist: {out.name} ({mb:.2f} MB, {count} files)", flush=True)
    return out


def build_wheel() -> Path:
    DIST.mkdir(parents=True, exist_ok=True)
    out = DIST / WHEEL_NAME
    print(f"Building binary wheel: {out} ...", flush=True)

    records: list[str] = []
    file_count = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
        for root, dirs, files in os.walk(PKG_SRC):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for fname in files:
                if fname.endswith(".pyc"):
                    continue
                fpath = Path(root) / fname
                arcname = fpath.relative_to(PKG_SRC.parent).as_posix()
                b64, sz = _hash_file(fpath)
                zf.write(fpath, arcname=arcname)
                records.append(f"{arcname},sha256={b64},{sz}")
                file_count += 1

        meta_bytes = make_metadata().encode("utf-8")
        wheel_bytes = make_wheel_meta().encode("utf-8")
        top_level_bytes = f"{NAME}\n".encode("utf-8")

        for rel, content in [
            (f"{DIST_INFO}/METADATA", meta_bytes),
            (f"{DIST_INFO}/WHEEL", wheel_bytes),
            (f"{DIST_INFO}/top_level.txt", top_level_bytes),
        ]:
            zf.writestr(rel, content)
            records.append(_record_entry(rel, content))

        record_path = f"{DIST_INFO}/RECORD"
        records.append(f"{record_path},,")
        zf.writestr(record_path, ("\n".join(records) + "\n").encode("utf-8"))

    mb = out.stat().st_size / (1024 * 1024)
    print(f"Done wheel: {out.name} ({mb:.2f} MB, {file_count} files)", flush=True)
    return out


def main():
    if not PKG_SRC.exists():
        raise FileNotFoundError(f"Missing staged package at {PKG_SRC}")
    build_sdist()
    build_wheel()
    print("\ndist/ contents:")
    for f in sorted(DIST.iterdir()):
        print(f"  {f.name} ({f.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
