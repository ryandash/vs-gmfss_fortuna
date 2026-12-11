# GMFSS_Fortuna
The All-In-One GMFSS: Dedicated for Anime Video Frame Interpolation, based on https://github.com/98mxr/GMFSS_Fortuna.


## Dependencies
The package provides two optional dependency groups:

- **CUDA (without TensorRT):** PyTorch and CuPy with CUDA support.
- **TensorRT:** PyTorch, CuPy, TensorRT, and Torch-TensorRT. This option is for use with `trt=True`.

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
    fast_static=True, # Set fast_static=True to use a simple interpolation when minimal movement or static content is on screen to avoid warping and other artifacts
    similarity_threshold=0.98,
    similarity_tolerance=0.02,
    detection_stride=8,
)
```

