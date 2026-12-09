# GMFSS_Fortuna
The All-In-One GMFSS: Dedicated for Anime Video Frame Interpolation, based on https://github.com/98mxr/GMFSS_Fortuna.


## Dependencies
Install these packages separately using versions compatible with your environment:
- [CuPy](https://docs.cupy.dev/en/stable/install.html) (select the wheel matching your CUDA runtime)
- [NumPy](https://numpy.org/install)
- [PyTorch](https://pytorch.org/get-started)
- [VapourSynth](http://www.vapoursynth.com/) R55+

When using `trt=True`, also install CUDA, cuDNN, [TensorRT](https://developer.nvidia.com/tensorrt), and a compatible [Torch-TensorRT](https://pytorch.org/TensorRT/) build.

These runtime dependencies are intentionally not installed or upgraded automatically by pip. CUDA, PyTorch, CuPy, and TensorRT wheels are tightly coupled to the local environment, and automatically selecting replacements can break an existing VapourSynth setup.

For ease of installation on Windows, you can download the 7z file on [Releases](https://github.com/HolyWu/vs-gmfss_fortuna/releases) which contains required runtime libraries and Python wheel file. Unzip the file to the location that you chose. Add `<unzippath>/bin` to your system `PATH`. Additionally, add `<unzippath>` to `CUDA_PATH` environment variable because CuPy relies on it. Finally pip install the Python wheel file.


## Installation
```
pip install -U vsgmfss-fortuna
```


## Usage
```python
from vsgmfss_fortuna import gmfss_fortuna

ret = gmfss_fortuna(clip)
```

See `__init__.py` for the description of the parameters.
