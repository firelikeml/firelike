"""Rebrand C++ Python-module import strings from 'torch' to 'firelike'.

Leaves all C++ namespaces, #includes, and ATen operator schemas untouched so the
entire PyTorch C++/CUDA codebase compiles cleanly while binding directly to the
standalone `firelike` Python package (zero runtime dependency on `torch`).
"""
import os
import re

TARGETS = [
    "torch/csrc",
    "tools/autograd/templates",
]

REPLACEMENTS = [
    # PyImport_ImportModule("torch") / PyImport_ImportModule("torch.xyz")
    (
        re.compile(r'(PyImport_ImportModule\(\s*)"torch(\.[^"]*)?"(\s*\))'),
        lambda m: f'{m.group(1)}"firelike{m.group(2) or ""}"{m.group(3)}',
    ),
    # PyImport_AddModule("torch...")
    (
        re.compile(r'(PyImport_AddModule\(\s*)"torch(\.[^"]*)?"(\s*\))'),
        lambda m: f'{m.group(1)}"firelike{m.group(2) or ""}"{m.group(3)}',
    ),
    # PyModule_New("torch._C...")
    (
        re.compile(r'(PyModule_New\(\s*)"torch(\.[^"]*)?"(\s*\))'),
        lambda m: f'{m.group(1)}"firelike{m.group(2) or ""}"{m.group(3)}',
    ),
    # py::module::import("torch...") / py::module_::import("torch...")
    (
        re.compile(r'(py::module_?::import\(\s*)"torch(\.[^"]*)?"(\s*\))'),
        lambda m: f'{m.group(1)}"firelike{m.group(2) or ""}"{m.group(3)}',
    ),
    # "torch._C" and "torch._C.xyz" module names / tp_names
    (
        re.compile(r'"torch\._C(\.[^"]*)?"'),
        lambda m: f'"firelike._C{m.group(1) or ""}"',
    ),
]


def main():
    files_changed = 0
    total_subs = 0
    for base in TARGETS:
        for root, _, files in os.walk(base):
            for fname in files:
                if not fname.endswith((".cpp", ".h", ".c", ".hpp")):
                    continue
                path = os.path.join(root, fname)
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    orig = f.read()
                updated = orig
                file_subs = 0
                for pat, repl in REPLACEMENTS:
                    updated, n = pat.subn(repl, updated)
                    file_subs += n
                if file_subs > 0 and updated != orig:
                    with open(path, "w", encoding="utf-8", newline="") as f:
                        f.write(updated)
                    files_changed += 1
                    total_subs += file_subs
    print(f"Rebranded {total_subs} C++ Python-module references across {files_changed} files.")


if __name__ == "__main__":
    main()
