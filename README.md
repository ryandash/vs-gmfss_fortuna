# GMFSS_Fortuna
The All-In-One GMFSS: Dedicated for Anime Video Frame Interpolation, based on https://github.com/98mxr/GMFSS_Fortuna.


## Dependencies

The package provides two optional dependency groups:

- **CUDA (without TensorRT):** CuPy with the CUDA 12.x runtime.
- **TensorRT:** CuPy and TensorRT. This option is for use with `trt=True`.

NumPy and VapourSynth are installed as regular project dependencies. PyTorch and Torch-TensorRT are intentionally installed separately because their wheels must match each other and the CUDA/TensorRT runtime on your system. In particular, nightly or vendor-specific builds may need their own package index.

Install a compatible CUDA-enabled [PyTorch](https://pytorch.org/get-started) build first. Then install the project with one of these extras:

```bash
pip install "vsgmfss_fortuna[cuda]"
```

For TensorRT mode, install compatible [TensorRT](https://developer.nvidia.com/tensorrt) and [Torch-TensorRT](https://pytorch.org/TensorRT/) builds, then use:

```bash
pip install "vsgmfss_fortuna[tensorrt]"
```

If installing from a Git checkout, replace the package name above with `.` (for example, `pip install ".[cuda]"` or `pip install ".[tensorrt]"`).

The extras do not install or upgrade PyTorch or Torch-TensorRT. This avoids pip replacing a working CUDA/nightly build with a different wheel. The TensorRT extra installs the Python TensorRT package, but you must still install a Torch-TensorRT build compatible with your installed PyTorch and TensorRT versions.

There is no CPU-only mode: GMFSS_Fortuna requires CUDA even when called with `trt=False`. The `trt` parameter only selects whether TensorRT compilation is used.

For ease of installation on Windows, you can download the 7z file on [Releases](https://github.com/HolyWu/vs-gmfss_fortuna/releases) which contains required runtime libraries and Python wheel file. Unzip the file to the location that you chose. Add `<unzippath>/bin` to your system `PATH`. Additionally, add `<unzippath>` to `CUDA_PATH` environment variable because CuPy relies on it.


## Installation

For the standard CUDA path:

```bash
pip install -U "vsgmfss_fortuna[cuda]"
```

For the TensorRT path:

```bash
pip install -U "vsgmfss_fortuna[tensorrt]"
```


## Usage
```python
from vsgmfss_fortuna import gmfss_fortuna

ret = gmfss_fortuna(clip)
```

Set `trt=True` to enable TensorRT. See `__init__.py` for the description of the parameters.

### Persistent TensorRT model artifacts

When `trt=True`, GMFSS Fortuna uses Torch-TensorRT's ahead-of-time (AOT) Dynamo compiler. The model is exported and compiled when `gmfss_fortuna()` is called, before video encoding begins, then serialized as `gmfss_fortuna.ep`. Later runs with matching settings load that artifact instead of compiling the model again.

The artifact is specific to the model type and weights, padded input resolution, precision, GPU compute capability, PyTorch/Torch-TensorRT/TensorRT/CUDA versions, workspace size, optimization level, scale, and ensemble setting. Different configurations receive separate directories. The CuPy soft-splat kernel is registered as an opaque inference custom operator so the surrounding model can be exported; it executes through the existing CuPy implementation at runtime.

By default, artifacts are stored in the current user's cache directory:

- **Windows:** `%LOCALAPPDATA%\\GMFSS_Fortuna\\TensorRT`
- **Linux/macOS:** `~/.cache/GMFSS_Fortuna/TensorRT` (or `$XDG_CACHE_HOME/GMFSS_Fortuna/TensorRT` when set)

Set `GMFSS_FORTUNA_TRT_CACHE_DIR` to choose a different cache root, or pass `trt_cache_dir` to `gmfss_fortuna()`. The default maximum TensorRT engine-cache size is 10 GiB; change it with `trt_cache_size` (bytes).

AOT compilation requires a fixed padded resolution and successful `torch.export` tracing. If an operation in the model cannot be exported or compiled, the call fails with a diagnostic log at `%TEMP%\\gmfss_fortuna_tensorrt_error.txt` on Windows (or the system temporary directory on other platforms). The CUDA PyTorch path with `trt=False` is unchanged.
