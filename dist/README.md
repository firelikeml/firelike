# `firelike` Distribution Artifacts

- **`firelike-0.1.0.tar.gz`** (`10.53 MB`) — Source distribution archive (included directly in this repository).
- **`firelike-0.1.0-cp311-cp311-win_amd64.whl`** (`~1.91 GB`) — Self-contained Windows Python 3.11 + CUDA 12.6 + cuDNN 9.10 binary wheel (`_C.cp311-win_amd64.pyd` + `firelike_*.dll` + CUDA/cuDNN runtime DLLs). Because GitHub enforces a 100 MB per-file limit on Git commits, the binary wheel is built locally in `dist/` via `python tools/build_dist.py` and should be attached to a GitHub Release.
