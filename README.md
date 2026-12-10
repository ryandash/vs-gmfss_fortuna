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

### Persistent TensorRT engine cache

When `trt=True`, compiled TensorRT engines are saved to disk and reused on later runs. The first run for a particular model, resolution, precision, GPU, and compilation configuration still builds the engines; subsequent runs with matching settings load the cached engines instead of rebuilding them. PyTorch still performs its graph capture and partitioning work when a process starts, but a cache hit skips the expensive TensorRT engine build. Engine weights are kept refittable so Torch-TensorRT can restore the current model weights when it loads a cached engine.

By default, the cache is stored in the current user's cache directory:

- **Windows:** `%LOCALAPPDATA%\GMFSS_Fortuna\TensorRT`
- **Linux/macOS:** `~/.cache/GMFSS_Fortuna/TensorRT` (or `$XDG_CACHE_HOME/GMFSS_Fortuna/TensorRT` when set)

Set the `GMFSS_FORTUNA_TRT_CACHE_DIR` environment variable to choose a different cache root, or pass `trt_cache_dir` to `gmfss_fortuna()`. The cache is separated by model, resolution, precision, GPU compute capability, and relevant software versions/settings. The default maximum cache size is 10 GiB; change it with `trt_cache_size` (bytes).

The disk engine cache only applies to `trt=True`. With `trt=False`, inference runs through CUDA PyTorch and there are no TensorRT engines to persist.
