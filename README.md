# GMFSS_Fortuna

The All-In-One GMFSS: Dedicated for Anime Video Frame Interpolation, based on [98mxr/GMFSS_Fortuna](https://github.com/98mxr/GMFSS_Fortuna).

## Dependencies

- [CuPy (CUDA 12.x)](https://docs.cupy.dev/en/stable/install.html#installing-cupy-from-pypi)
- [NumPy](https://numpy.org/install)
- [PyTorch](https://pytorch.org/get-started/locally/)
- [VapourSynth](https://github.com/vapoursynth/vapoursynth/releases)

The default inference path uses PyTorch with CUDA acceleration. Standard NVIDIA TensorRT (through Torch-TensorRT) is optional and is only required when `trt=True` is requested.

## Installation

Run the following commands using the Python interpreter bundled with your VapourSynth portable installation.

### PyTorch (install this first)

The recommended setup is a CUDA-enabled PyTorch wheel. The wheel is selected by its package index, not by changing the Python package name.

For an RTX 50-series / Blackwell system, use a current CUDA 13.x build supported by your driver and the other packages. For example:

```powershell
python -m pip install -U torch --index-url https://download.pytorch.org/whl/cu132
```

Check the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) for the current recommended CUDA build and version compatibility. Install PyTorch into the same Python environment used by VapourSynth, before installing this plugin.

Users who intentionally want CPU-only PyTorch can instead install:

```powershell
python -m pip install -U torch --index-url https://download.pytorch.org/whl/cpu
```

The plugin's `torch` dependency does not force a CPU build; pip keeps an already-installed compatible CUDA build.

Install CuPy for CUDA 12.x:

```powershell
python -m pip install -U "cupy-cuda12x[ctk]"
```

Standard installation:

```powershell
python -m pip install -U "vsgmfss-fortuna @ git+https://github.com/ryandash/vs-gmfss_fortuna.git@tensorrt-standard"
```

With standard TensorRT, first install a **matching CUDA/PyTorch/TensorRT stack**. For the CUDA 13.2 + PyTorch 2.15 Windows wheels, Torch-TensorRT publishes its matching wheel on the PyTorch package index; its release notes list TensorRT 11.4 as the matching TensorRT version:

```powershell
python -m pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu132
python -m pip install -U torch-tensorrt --extra-index-url https://download.pytorch.org/whl/torch-tensorrt
python -m pip install -U tensorrt-cu13==11.4.0.106
```

Then install the plugin **without asking pip to resolve the TensorRT stack again**:

```powershell
python -m pip install -U "vsgmfss-fortuna[tensorrt] @ git+https://github.com/ryandash/vs-gmfss_fortuna.git@tensorrt-standard"
```

The `[tensorrt]` extra is deliberately empty: it marks the optional backend but does not install or replace PyTorch, Torch-TensorRT, or TensorRT. This prevents pip from silently replacing a CUDA-enabled PyTorch build with an incompatible wheel. For other CUDA/PyTorch versions, select the corresponding compatible Torch-TensorRT and TensorRT versions from the [official installation guide](https://docs.pytorch.org/TensorRT/getting_started/installation.html).

```powershell
python -m pip install -U "vsgmfss-fortuna[tensorrt] @ git+https://github.com/ryandash/vs-gmfss_fortuna.git@tensorrt-standard"
```

**Important:** Torch-TensorRT, TensorRT, CUDA, PyTorch, and Python versions must be mutually compatible. Install the standard Torch-TensorRT package and follow the [official installation guide](https://docs.pytorch.org/TensorRT/getting_started/installation.html). Verify the supported GPU architecture and CUDA/PyTorch versions before installing.

Use the official Torch-TensorRT installation instructions for your CUDA and PyTorch versions. Avoid copying a nightly install command from another environment.


## Usage

```python
from vsgmfss_fortuna import gmfss_fortuna

clip = gmfss_fortuna(
    clip,
    trt=False,
    model=1,
    scale=1.0,
    ensemble=False,
    num_streams=1,
    trt_optimization_level=3,
)
```

Set `trt=True` to use standard TensorRT through Torch-TensorRT. The standard TensorRT extra is optional; users who only want CUDA PyTorch can use the standard installation command.

Set `ensemble=True` to enable bidirectional IFNet ensemble when using the union model (`model=1`). It is disabled by default to preserve the original performance profile.

See `vsgmfss_fortuna/__init__.py` for all available parameters.
