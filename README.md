# GMFSS_Fortuna
The All-In-One GMFSS: Dedicated for Anime Video Frame Interpolation, based on https://github.com/98mxr/GMFSS_Fortuna.


## Dependencies
The package provides two optional dependency groups:

- **CUDA (without TensorRT):** PyTorch and CuPy with CUDA support.
- **TensorRT:** PyTorch, CuPy, TensorRT, and Torch-TensorRT. This option is for use with `trt=True`.

NumPy and VapourSynth are installed as regular project dependencies. Installing either optional group automatically installs its required PyTorch packages. PyTorch and Torch-TensorRT wheels are platform-, CUDA-, and version-sensitive, so pip selects compatible packages available from the configured package indexes. Nightly or vendor-specific builds may require an additional package index or manual version selection.

Install the CUDA extra directly from the `ryandash/vs-gmfss_fortuna` GitHub repository:

```bash
pip install "vsgmfss_fortuna[cuda] @ git+https://github.com/ryandash/vs-gmfss_fortuna.git@master"
```

For TensorRT mode:

```bash
pip install "vsgmfss_fortuna[tensorrt] @ git+https://github.com/ryandash/vs-gmfss_fortuna.git@master"
```

If installing from a local Git checkout, use `pip install ".[cuda]"` or `pip install ".[tensorrt]"` from the repository directory.

The TensorRT extra installs both the Python TensorRT package and Torch-TensorRT. Their versions must be compatible with the installed PyTorch and CUDA runtime. If you use nightly or vendor-specific builds, check the resolver's proposed changes before accepting an installation; pip may replace an existing build to satisfy the declared dependencies.

There is no CPU-only mode: GMFSS_Fortuna requires CUDA even when called with `trt=False`. The `trt` parameter only selects whether TensorRT compilation is used.

For ease of installation on Windows, you can download the 7z file on [Releases](https://github.com/HolyWu/vs-gmfss_fortuna/releases) which contains required runtime libraries and Python wheel file. Unzip the file to the location that you chose. Add `<unzippath>/bin` to your system `PATH`. Additionally, add `<unzippath>` to `CUDA_PATH` environment variable because CuPy relies on it.


## Installation
For the standard CUDA path:

```bash
pip install -U "vsgmfss_fortuna[cuda] @ git+https://github.com/ryandash/vs-gmfss_fortuna.git@master"
```

For the TensorRT path:

```bash
pip install -U "vsgmfss_fortuna[tensorrt] @ git+https://github.com/ryandash/vs-gmfss_fortuna.git@master"
```


## Usage

The following example uses CUDA PyTorch without TensorRT by default. To enable TensorRT, set `trt=True` as shown in the inline comment. See `__init__.py` for descriptions of the parameters.

```python
import os
import tempfile

from vsgmfss_fortuna import gmfss_fortuna

clip = gmfss_fortuna(
    clip,
    trt=False,  # Set trt=True to enable TensorRT. See __init__.py for parameter descriptions.
    model=1,
    scale=1.0,
    sc=False,
    sc_threshold=0.15,
    trt_max_workspace_size=4 * 1024**3,
    trt_optimization_level=5,
    trt_cache_dir=os.path.join(tempfile.gettempdir(), "GMFSS_Fortuna", "TensorRT"),
    fast_static=True,
    similarity_threshold=0.98,
    similarity_tolerance=0.02,
    detection_stride=8,
)
```

The TensorRT cache path above uses the system temporary directory. Temporary files may be removed by Windows or by cleanup utilities, in which case TensorRT artifacts will need to be compiled again. For a cache that should persist between sessions, use a stable directory instead (or leave `trt_cache_dir` unset to use the default cache location).

### Persistent TensorRT model artifacts

When `trt=True`, GMFSS Fortuna uses Torch-TensorRT's ahead-of-time (AOT) Dynamo compiler. The model is exported and compiled when `gmfss_fortuna()` is called, before video encoding begins, then serialized as `gmfss_fortuna.ep`. Later runs with matching settings load that artifact instead of compiling the model again.

The artifact is specific to the model type and weights, padded input resolution, precision, GPU compute capability, PyTorch/Torch-TensorRT/TensorRT/CUDA versions, workspace size, optimization level, scale, and ensemble setting. Different configurations receive separate directories. The CuPy soft-splat kernel is registered as an opaque inference custom operator so the surrounding model can be exported; it executes through the existing CuPy implementation at runtime.

By default, artifacts are stored in the current user's cache directory:

- **Windows:** `%LOCALAPPDATA%\\GMFSS_Fortuna\\TensorRT`
- **Linux/macOS:** `~/.cache/GMFSS_Fortuna/TensorRT` (or `$XDG_CACHE_HOME/GMFSS_Fortuna/TensorRT` when set)

Set `GMFSS_FORTUNA_TRT_CACHE_DIR` to choose a different cache root, or pass `trt_cache_dir` to `gmfss_fortuna()`. The default maximum TensorRT engine-cache size is 10 GiB; change it with `trt_cache_size` (bytes).

AOT compilation requires a fixed padded resolution and successful `torch.export` tracing. If an operation in the model cannot be exported or compiled, the call fails with a diagnostic log at `%TEMP%\\gmfss_fortuna_tensorrt_error.txt` on Windows (or the system temporary directory on other platforms). The CUDA PyTorch path with `trt=False` is unchanged.
