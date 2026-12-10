from __future__ import annotations

import hashlib
import math
import os
import traceback
from fractions import Fraction
from threading import Lock

import numpy as np
import torch
import torch.nn.functional as F
import vapoursynth as vs

from .GMFSS import GMFSS

__version__ = "1.0.0"

os.environ["CUDA_MODULE_LOADING"] = "LAZY"

model_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "models")


def _default_trt_cache_dir() -> str:
    """Return a writable, persistent per-user cache directory."""
    override = os.environ.get("GMFSS_FORTUNA_TRT_CACHE_DIR")
    if override:
        return os.path.abspath(os.path.expandvars(os.path.expanduser(override)))

    if os.name == "nt":
        base_dir = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        base_dir = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")

    return os.path.join(base_dir, "GMFSS_Fortuna", "TensorRT")


def _write_tensorrt_error_log(exc: BaseException) -> str:
    log_dir = os.environ.get("TEMP", os.getcwd())
    log_path = os.path.join(log_dir, "gmfss_fortuna_tensorrt_error.txt")
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write(f"Original exception: {type(exc).__name__}: {exc!r}\\n\\n")
        log_file.write(traceback.format_exc())
    return log_path


def _model_weights_fingerprint(model_type: str) -> str:
    weight_names = [
        "flownet.pkl",
        f"metric_{model_type}.pkl",
        f"feat_{model_type}.pkl",
        f"fusionnet_{model_type}.pkl",
    ]
    if model_type == "union":
        weight_names.append("rife.pkl")

    fingerprint = []
    for name in weight_names:
        path = os.path.join(model_dir, name)
        stat = os.stat(path)
        fingerprint.append(f"{name}:{stat.st_size}:{stat.st_mtime_ns}")
    return hashlib.sha256("|".join(fingerprint).encode("utf-8")).hexdigest()[:16]


def _load_or_compile_tensorrt_model(
    module: torch.nn.Module,
    example_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    model_path: str,
    engine_cache_dir: str,
    trt_max_workspace_size: int,
    trt_optimization_level: int,
    trt_cache_size: int,
) -> torch.nn.Module:
    import torch_tensorrt

    if os.path.isfile(model_path):
        try:
            return torch_tensorrt.load(model_path).module()
        except Exception:
            # A stale or incomplete artifact should not prevent rebuilding it.
            pass

    os.makedirs(engine_cache_dir, exist_ok=True)
    timing_cache_path = os.path.join(engine_cache_dir, "timing_cache.bin")

    try:
        # Torch-TensorRT's mapped-file guard assumes every non-meta, non-wrapper
        # tensor exposes a real storage pointer. Recent PyTorch export builds can
        # pass FakeTensor and FunctionalTensor values into this guard, for which
        # untyped_storage().data_ptr() is intentionally unavailable. These
        # synthetic tensors cannot refer to mmap-backed checkpoint storage, so
        # exclude them while retaining the original check for real tensors.
        from torch._subclasses.fake_tensor import is_fake
        from torch_tensorrt.dynamo.tools import weight_mapping
        from torch_tensorrt.dynamo.lowering.passes import _aten_lowering_pass

        original_weight_check = weight_mapping.raise_if_mapped_files_changed
        original_lowering_check = _aten_lowering_pass.raise_if_mapped_files_changed

        def _check_real_mapped_weights(tensors):
            return original_weight_check(
                tensor
                for tensor in tensors
                if not is_fake(tensor) and not torch._is_functional_tensor(tensor)
            )

        weight_mapping.raise_if_mapped_files_changed = _check_real_mapped_weights
        _aten_lowering_pass.raise_if_mapped_files_changed = _check_real_mapped_weights
        try:
            compiled = torch_tensorrt.compile(
                module,
                ir="dynamo",
                arg_inputs=example_inputs,
                workspace_size=trt_max_workspace_size,
                optimization_level=trt_optimization_level,
                min_block_size=5,
                immutable_weights=False,
                cache_built_engines=False,
                reuse_cached_engines=False,
                engine_cache_dir=engine_cache_dir,
                engine_cache_size=trt_cache_size,
                timing_cache_path=timing_cache_path,
            )
        finally:
            weight_mapping.raise_if_mapped_files_changed = original_weight_check
            _aten_lowering_pass.raise_if_mapped_files_changed = original_lowering_check

        # Large TensorRT engines can contain serialized constants larger than 4 GiB.
        # Pickle protocol 2 (the torch.export default in this environment) cannot
        # encode those strings; protocol 4 supports 64-bit lengths.
        temporary_path = model_path + ".tmp.pt2"
        torch_tensorrt.save(
            compiled,
            temporary_path,
            arg_inputs=example_inputs,
            pickle_protocol=4,
        )
        os.replace(temporary_path, model_path)
        return compiled
    except BaseException as exc:
        log_path = _write_tensorrt_error_log(exc)
        raise RuntimeError(
            "GMFSS Fortuna AOT TensorRT compilation/serialization failed. "
            f"See diagnostic log: {log_path}"
        ) from exc


def gmfss_fortuna(
    clip: vs.VideoNode,
    device_index: int | None = None,
    num_streams: int = 1,
    trt: bool = False,
    trt_max_workspace_size: int = 1 << 30,
    trt_optimization_level: int = 3,
    trt_cache_dir: str | None = None,
    trt_cache_size: int = 10 * 1024**3,
    model: int = 0,
    factor_num: int = 2,
    factor_den: int = 1,
    fps_num: int | None = None,
    fps_den: int | None = None,
    scale: float = 1.0,
    ensemble: bool = False,
    sc: bool = True,
    sc_threshold: float | None = None,
    fast_static: bool = True,
    similarity_threshold: float = 0.98,
    similarity_tolerance: float = 0.02,
    detection_stride: int = 8,
) -> vs.VideoNode:
    """The All-In-One GMFSS: Dedicated for Anime Video Frame Interpolation

    :param clip:                    Clip to process. Only RGBH and RGBS formats are supported.
                                    RGBH performs inference in FP16 mode while RGBS performs inference in FP32 mode.
    :param device_index:            Device ordinal of the GPU.
    :param num_streams:             Number of CUDA streams to enqueue the kernels.
    :param trt:                     Use TensorRT for high-performance inference.
    :param trt_max_workspace_size:  Maximum workspace size for TensorRT engine.
    :param trt_optimization_level:  TensorRT builder optimization level (0-5).
    :param trt_cache_dir:           Directory for serialized TensorRT model artifacts. Defaults to the per-user cache directory;
                                    GMFSS_FORTUNA_TRT_CACHE_DIR can override it.
    :param trt_cache_size:          Maximum TensorRT engine-cache size in bytes (default: 10 GiB).
    :param model:                   Model to use.
                                    0 = base model
                                    1 = union model
    :param factor_num:              Numerator of factor for target frame rate.
                                    For example `factor_num=5, factor_den=2` will multiply the frame rate by 2.5.
    :param factor_den:              Denominator of factor for target frame rate.
    :param fps_num:                 Numerator of target frame rate. Override `factor_num` and `factor_den` if specified.
    :param fps_den:                 Denominator of target frame rate.
    :param scale:                   Control the process resolution for optical flow model. Try scale=0.5 for 4K video.
                                    Must be 0.25, 0.5, 1.0, 2.0, or 4.0.
    :param ensemble:                Smooth predictions in areas where the estimation is uncertain.
    :param sc:                      Avoid interpolating frames over scene changes.
    :param sc_threshold:            Threshold for scene change detection. Must be between 0.0 and 1.0.
                                    Leave it None if the clip already has _SceneChangeNext properly set.
    :param fast_static:             Use CPU frame blending instead of GMFSS when frames are nearly identical.
    :param similarity_threshold:   Fraction of sampled pixels that must be within similarity_tolerance (0.0-1.0).
    :param similarity_tolerance:   Maximum per-pixel RGB difference for a pixel to count as similar (0.0-1.0).
    :param detection_stride:        Sample every Nth pixel in each dimension for similarity detection.
    """
    if not isinstance(clip, vs.VideoNode):
        raise vs.Error("gmfss_fortuna: this is not a clip")

    if clip.format.id not in [vs.RGBH, vs.RGBS]:
        raise vs.Error("gmfss_fortuna: only RGBH and RGBS formats are supported")

    if clip.num_frames < 2:
        raise vs.Error("gmfss_fortuna: clip's number of frames must be at least 2")

    if not torch.cuda.is_available():
        raise vs.Error("gmfss_fortuna: CUDA is not available")

    if trt_optimization_level not in range(6):
        raise vs.Error("gmfss_fortuna: trt_optimization_level must be between 0 and 5")

    if trt_cache_size < 1:
        raise vs.Error("gmfss_fortuna: trt_cache_size must be at least 1 byte")

    if num_streams < 1:
        raise vs.Error("gmfss_fortuna: num_streams must be at least 1")

    if num_streams > vs.core.num_threads:
        raise vs.Error("gmfss_fortuna: setting num_streams greater than `core.num_threads` is useless")

    if model not in range(2):
        raise vs.Error("gmfss_fortuna: model must be 0 or 1")

    if factor_num < 1:
        raise vs.Error("gmfss_fortuna: factor_num must be at least 1")

    if factor_den < 1:
        raise vs.Error("gmfss_fortuna: factor_den must be at least 1")

    if fps_num is not None and fps_num < 1:
        raise vs.Error("gmfss_fortuna: fps_num must be at least 1")

    if fps_den is not None and fps_den < 1:
        raise vs.Error("gmfss_fortuna: fps_den must be at least 1")

    if fps_num is not None and fps_den is not None and clip.fps == 0:
        raise vs.Error(
            "gmfss_fortuna: clip does not have a valid frame rate and hence fps_num and fps_den cannot be used"
        )

    if scale not in [0.25, 0.5, 1.0, 2.0, 4.0]:
        raise vs.Error("gmfss_fortuna: scale must be 0.25, 0.5, 1.0, 2.0, or 4.0")

    if not 0.0 <= similarity_threshold <= 1.0:
        raise vs.Error("gmfss_fortuna: similarity_threshold must be between 0.0 and 1.0")

    if not 0.0 <= similarity_tolerance <= 1.0:
        raise vs.Error("gmfss_fortuna: similarity_tolerance must be between 0.0 and 1.0")

    if detection_stride < 1:
        raise vs.Error("gmfss_fortuna: detection_stride must be at least 1")

    torch.set_float32_matmul_precision("high")

    fp16 = clip.format.bits_per_sample == 16
    dtype = torch.half if fp16 else torch.float

    device = torch.device("cuda", device_index)

    stream = [torch.cuda.Stream(device=device) for _ in range(num_streams)]
    stream_lock = [Lock() for _ in range(num_streams)]

    model_type = "base" if model == 0 else "union"

    module = GMFSS(model_dir, model_type, scale, ensemble)
    module.eval().to(device, memory_format=torch.channels_last)
    if fp16:
        module.half()

    tmp = max(64, int(64 / scale))
    pw = math.ceil(clip.width / tmp) * tmp
    ph = math.ceil(clip.height / tmp) * tmp

    if trt:
        import tensorrt
        import torch_tensorrt

        device_name = torch.cuda.get_device_name(device)
        safe_device_name = "".join(
            char if char.isalnum() or char in "._-" else "_" for char in device_name
        )
        compute_capability = "".join(str(value) for value in torch.cuda.get_device_capability(device))
        dimensions = f"{pw}x{ph}"
        precision = "fp16" if fp16 else "fp32"
        cache_root = os.path.abspath(
            os.path.expandvars(os.path.expanduser(trt_cache_dir or _default_trt_cache_dir()))
        )
        cache_name = (
            f"gmfss_fortuna-{model_type}"
            + f"_{safe_device_name}"
            + f"_cc-{compute_capability}"
            + f"_torch-{torch.__version__}"
            + f"_torchtrt-{torch_tensorrt.__version__}"
            + f"_trt-{tensorrt.__version__}"
            + f"_cuda-{torch.version.cuda or 'unknown'}"
            + f"_{dimensions}"
            + f"_{precision}"
            + f"_workspace-{trt_max_workspace_size}"
            + f"_optimization-{trt_optimization_level}"
            + f"_scale-{scale}"
            + f"_ensemble-{ensemble}"
            + f"_weights-{_model_weights_fingerprint(model_type)}"
        )
        artifact_dir = os.path.join(cache_root, cache_name)
        engine_cache_dir = os.path.join(artifact_dir, "engines")
        model_path = os.path.join(artifact_dir, "gmfss_fortuna.ep")
        os.makedirs(artifact_dir, exist_ok=True)

        # AOT compilation is explicit: build and serialize the fixed-shape
        # model now, rather than waiting for the first encoded frame.
        example_img = torch.zeros(
            (1, 3, ph, pw), device=device, dtype=dtype
        ).contiguous(memory_format=torch.channels_last)
        example_timestep = torch.zeros((1,), device=device, dtype=dtype)
        module = _load_or_compile_tensorrt_model(
            module,
            (example_img, example_img, example_timestep),
            model_path,
            engine_cache_dir,
            trt_max_workspace_size,
            trt_optimization_level,
            trt_cache_size,
        )

    if fps_num is not None and fps_den is not None:
        factor = Fraction(fps_num, fps_den) / clip.fps
        factor_num, factor_den = factor.as_integer_ratio()

    if sc_threshold is not None:
        clip = sc_detect(clip, sc_threshold)

    index = -1
    index_lock = Lock()
    # VapourSynth can call ModifyFrame concurrently. Keep all NumPy access to
    # VapourSynth-owned frame planes in the fast-static path serialized.
    static_lock = Lock()

    @torch.inference_mode()
    def inference(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        remainder = n * factor_den % factor_num

        if remainder == 0 or (sc and f[0].props.get("_SceneChangeNext")):
            return f[0]

        if fast_static:
            with static_lock:
                if frames_are_similar(
                    f[0], f[1], similarity_threshold, similarity_tolerance, detection_stride
                ):
                    return blend_frames(f[0], f[1], remainder / factor_num)

        nonlocal index
        with index_lock:
            index = (index + 1) % num_streams
            local_index = index

        with stream_lock[local_index], torch.cuda.stream(stream[local_index]):
            img0 = frame_to_tensor(f[0], device)
            img1 = frame_to_tensor(f[1], device)
            img0 = F.interpolate(img0, (ph, pw), mode="bilinear")
            img1 = F.interpolate(img1, (ph, pw), mode="bilinear")

            timestep = torch.tensor([remainder / factor_num], dtype=dtype, device=device)

            output = module(img0, img1, timestep)

            output = F.interpolate(output, (clip.height, clip.width), mode="bilinear")
            return tensor_to_frame(output, f[0].copy())

    clip0 = vs.core.std.Interleave([clip] * factor_num)
    if factor_den > 1:
        clip0 = clip0.std.SelectEvery(cycle=factor_den, offsets=0)

    clip1 = clip.std.DuplicateFrames(frames=clip.num_frames - 1).std.Trim(first=1)
    clip1 = vs.core.std.Interleave([clip1] * factor_num)
    if factor_den > 1:
        clip1 = clip1.std.SelectEvery(cycle=factor_den, offsets=0)

    return clip0.std.FrameEval(lambda n: clip0.std.ModifyFrame([clip0, clip1], inference), clip_src=[clip0, clip1])


def frames_are_similar(
    frame0: vs.VideoFrame,
    frame1: vs.VideoFrame,
    threshold: float,
    tolerance: float,
    stride: int,
) -> bool:
    """Compare sampled RGB pixels in bounded row chunks to limit temporary memory."""
    planes0 = [np.asarray(frame0[plane]) for plane in range(3)]
    planes1 = [np.asarray(frame1[plane]) for plane in range(3)]

    height = planes0[0].shape[0]
    width = planes0[0].shape[1]
    sampled_width = (width + stride - 1) // stride
    sampled_height = (height + stride - 1) // stride
    total_pixels = sampled_width * sampled_height
    if total_pixels == 0:
        return False

    similar_pixels = 0
    chunk_rows = 64
    for y in range(0, height, stride * chunk_rows):
        y_end = min(y + stride * chunk_rows, height)
        sample0 = planes0[0][y:y_end:stride, ::stride]
        sample1 = planes1[0][y:y_end:stride, ::stride]
        similar = np.less_equal(np.abs(sample0.astype(np.float32) - sample1.astype(np.float32)), tolerance)

        for plane in (1, 2):
            sample0 = planes0[plane][y:y_end:stride, ::stride]
            sample1 = planes1[plane][y:y_end:stride, ::stride]
            np.logical_and(
                similar,
                np.less_equal(
                    np.abs(sample0.astype(np.float32) - sample1.astype(np.float32)),
                    tolerance,
                ),
                out=similar,
            )

        similar_pixels += np.count_nonzero(similar)

    return similar_pixels / total_pixels >= threshold


def blend_frames(
    frame0: vs.VideoFrame,
    frame1: vs.VideoFrame,
    timestep: float,
) -> vs.VideoFrame:
    """Blend frames in bounded row chunks; caller holds the per-filter static lock."""
    output = frame0.copy()
    weight0 = 1.0 - timestep
    weight1 = timestep
    chunk_rows = 64

    for plane in range(3):
        source0 = np.asarray(frame0[plane])
        source1 = np.asarray(frame1[plane])
        destination = np.asarray(output[plane])

        for y in range(0, source0.shape[0], chunk_rows):
            y_end = min(y + chunk_rows, source0.shape[0])
            blended = source0[y:y_end].astype(np.float32)
            blended *= weight0
            blended += source1[y:y_end].astype(np.float32) * weight1
            np.copyto(destination[y:y_end], blended, casting="unsafe")

    return output


def sc_detect(clip: vs.VideoNode, threshold: float) -> vs.VideoNode:
    def copy_property(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
        fout = f[0].copy()
        fout.props["_SceneChangePrev"] = f[1].props["_SceneChangePrev"]
        fout.props["_SceneChangeNext"] = f[1].props["_SceneChangeNext"]
        return fout

    sc_clip = clip.resize.Bicubic(format=vs.GRAY8, matrix_s="709").misc.SCDetect(threshold)
    return clip.std.FrameEval(lambda n: clip.std.ModifyFrame([clip, sc_clip], copy_property), clip_src=[clip, sc_clip])


def frame_to_tensor(frame: vs.VideoFrame, device: torch.device) -> torch.Tensor:
    # Copy VapourSynth's pageable frame planes directly into pinned host memory.
    # This avoids the intermediate np.stack allocation and permits an asynchronous
    # host-to-device transfer on the inference stream.
    planes = [np.asarray(frame[plane]) for plane in range(frame.format.num_planes)]
    host = torch.empty(
        (1, frame.format.num_planes, frame.height, frame.width),
        dtype=torch.from_numpy(planes[0]).dtype,
        pin_memory=True,
    )
    for plane, source in enumerate(planes):
        np.copyto(host[0, plane].numpy(), source)

    return host.to(
        device,
        non_blocking=True,
        memory_format=torch.channels_last,
    ).clamp_(0.0, 1.0)


def tensor_to_frame(tensor: torch.Tensor, frame: vs.VideoFrame) -> vs.VideoFrame:
    # Stage the result in pinned memory so the device-to-host copy can be queued
    # asynchronously, then synchronize before VapourSynth reads the CPU buffer.
    host = torch.empty(
        tensor.shape,
        dtype=tensor.dtype,
        device="cpu",
        pin_memory=True,
    )
    host.copy_(tensor.detach(), non_blocking=True)
    torch.cuda.current_stream(tensor.device).synchronize()
    array = host.squeeze(0).numpy()
    for plane in range(frame.format.num_planes):
        np.copyto(np.asarray(frame[plane]), array[plane, :, :])
    return frame
