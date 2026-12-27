"""Local Diffusers inference and cancellable MP4 export."""

from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .hardware import accelerator_kind
from .models import VIDEO_PIPELINES, validate_model_directory

Progress = Callable[[int, str], None]


class VideoError(RuntimeError):
    """A video dependency, inference, or export operation failed."""


@dataclass(frozen=True)
class _Adapter:
    label: str
    width: int
    height: int
    frames: int
    max_frames: int
    fps: int
    size_multiple: int = 16
    frame_step: int = 4
    text_conditioning: bool = True


_ADAPTERS = {
    "wan": _Adapter("Wan", 832, 480, 17, 257, 16),
    "cogvideox": _Adapter("CogVideoX", 720, 480, 17, 49, 8),
    "stable-video-diffusion": _Adapter(
        "Stable Video Diffusion",
        1024,
        576,
        14,
        25,
        7,
        size_multiple=8,
        frame_step=1,
        text_conditioning=False,
    ),
}


@dataclass(frozen=True)
class _Options:
    adapter: _Adapter
    class_name: str
    family: str
    model: Path
    image: Path | None
    output: Path
    prompt: str
    negative_prompt: str
    width: int
    height: int
    frames: int
    fps: int
    steps: int
    seed: int
    device: str
    offload: str


def _check_cancel(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise CancelledError("Video generation cancelled")


def _integer(
    request: dict[str, Any], name: str, default: int, maximum: int, *, minimum: int = 1
) -> int:
    value = request.get(name, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def _string(request: dict[str, Any], name: str, default: str = "") -> str:
    value = request.get(name, default)
    if not isinstance(value, str):
        raise TypeError(f"{name} must be text")
    return value


def _path(request: dict[str, Any], name: str) -> Path:
    value = request.get(name)
    if isinstance(value, Path):
        return value.expanduser().absolute()
    if isinstance(value, str) and value.strip():
        return Path(value).expanduser().absolute()
    raise ValueError(f"Provide a local {name} path")


def _options(request: dict[str, Any]) -> _Options:
    mode = request.get("mode")
    if mode not in ("txt2vid", "img2vid"):
        raise ValueError("Video mode must be txt2vid or img2vid")

    model = _path(request, "model")
    if not model.is_dir():
        raise ValueError("Select a local Diffusers video model directory")
    index = validate_model_directory(model)
    class_name = index["_class_name"]
    if class_name not in VIDEO_PIPELINES:
        raise ValueError(f"Unsupported video pipeline: {class_name}")
    family, supported_mode = VIDEO_PIPELINES[class_name]
    if mode != supported_mode:
        raise ValueError(f"{class_name} supports {supported_mode}")
    adapter = _ADAPTERS[family]

    image = _path(request, "image") if mode == "img2vid" else None
    if image is not None and not image.is_file():
        raise ValueError("Select an existing local input image")
    output = _path(request, "output")
    if output.suffix.lower() != ".mp4":
        raise ValueError("Video output path must end in .mp4")
    if os.path.lexists(output):
        raise FileExistsError(f"Video output already exists: {output}")

    prompt = _string(request, "prompt")
    negative_prompt = _string(request, "negative_prompt")
    if mode == "txt2vid" and not prompt.strip():
        raise ValueError("Provide a prompt for text-to-video generation")
    if not adapter.text_conditioning and (prompt.strip() or negative_prompt.strip()):
        raise ValueError(f"{adapter.label} accepts an image without text prompts")
    if any(request.get(key) for key in ("mask", "lora", "vae")):
        raise ValueError("Video generation does not support masks, LoRA, or VAE overrides")

    width = _integer(request, "width", adapter.width, 2048, minimum=64)
    height = _integer(request, "height", adapter.height, 2048, minimum=64)
    if width % adapter.size_multiple or height % adapter.size_multiple:
        raise ValueError(f"Width and height must be multiples of {adapter.size_multiple}")
    frames = _integer(
        request,
        "frames",
        adapter.frames,
        adapter.max_frames,
        minimum=adapter.frame_step + 1,
    )
    if (frames - 1) % adapter.frame_step:
        raise ValueError(f"{adapter.label} frame count must fit {adapter.frame_step}n + 1")

    device = _string(request, "device", "auto")
    if device not in ("auto", "cpu", "cuda", "rocm"):
        raise ValueError("device must be auto, cpu, cuda, or rocm")
    offload = request.get("offload", "auto")
    if isinstance(offload, bool):
        offload = "model" if offload else "none"
    if offload not in ("auto", "none", "model", "sequential"):
        raise ValueError("offload must be auto, none, model, sequential, or a boolean")

    seed = _integer(request, "seed", -1, 2**32 - 1, minimum=-1)
    return _Options(
        adapter=adapter,
        class_name=class_name,
        family=family,
        model=model,
        image=image,
        output=output,
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        frames=frames,
        fps=_integer(request, "fps", adapter.fps, 60),
        steps=_integer(request, "steps", 30, 200),
        seed=secrets.randbits(32) if seed == -1 else seed,
        device=device,
        offload=offload,
    )


def _resolve_device(torch: Any, preference: str) -> str:
    if preference == "cpu":
        return "cpu"
    kind = accelerator_kind(torch)
    if preference != "auto" and preference != kind:
        raise VideoError(f"{preference} is unavailable in the installed PyTorch runtime")
    return kind or "cpu"


def _read_source(path: Path) -> Any:
    from PIL import Image, ImageOps

    try:
        with Image.open(path, formats=("PNG", "JPEG", "WEBP")) as image:
            if image.mode == "I":
                raise VideoError("Signed 32-bit input images are unsupported")
            if getattr(image, "is_animated", False):
                raise VideoError("Use a still PNG, JPEG, or WebP image")
            if image.width * image.height > 16_777_216:
                raise VideoError("Input image exceeds 16 megapixels")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise VideoError(f"Could not read the input image: {exc}") from exc


def _load_pipeline(diffusers: Any, torch: Any, options: _Options, device: str) -> Any:
    pipeline_class = getattr(diffusers, options.class_name, None)
    if pipeline_class is None:
        raise VideoError(
            f"Installed Diffusers lacks {options.class_name}; use Diffusers 0.35.1 or newer"
        )

    if device == "cpu":
        dtype = torch.float32
    elif options.family != "stable-video-diffusion" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    else:
        dtype = torch.float16
    load_options = {
        "torch_dtype": dtype,
        "local_files_only": True,
        "use_safetensors": True,
    }
    if options.family == "wan" and dtype != torch.float32:
        load_options["vae"] = diffusers.AutoencoderKLWan.from_pretrained(
            str(options.model / "vae"),
            torch_dtype=torch.float32,
            local_files_only=True,
            use_safetensors=True,
        )

    pipeline = pipeline_class.from_pretrained(str(options.model), **load_options)
    if options.offload in ("auto", "model") and device == "cuda":
        pipeline.enable_model_cpu_offload()
    elif options.offload == "sequential" and device == "cuda":
        pipeline.enable_sequential_cpu_offload()
    else:
        pipeline.to(device)

    for method in ("enable_slicing", "enable_tiling"):
        enable = getattr(pipeline.vae, method, None)
        if callable(enable):
            enable()
    return pipeline


def _infer(options: _Options, progress: Progress, cancel: threading.Event) -> Sequence[Any]:
    try:
        import diffusers
        import torch
    except (ImportError, RuntimeError, OSError) as exc:
        raise VideoError(f"Video inference requires PyTorch and Diffusers: {exc}") from exc

    backend = _resolve_device(torch, options.device)
    device = "cpu" if backend == "cpu" else "cuda"
    source = _read_source(options.image) if options.image is not None else None
    _check_cancel(cancel)
    device_label = "ROCm" if backend == "rocm" else backend.upper()
    progress(5, f"Loading {options.adapter.label} on {device_label}")

    pipeline = _load_pipeline(diffusers, torch, options, device)
    _check_cancel(cancel)
    progress(15, f"Generating {options.frames} frames with seed {options.seed}")

    def on_step(_pipeline: Any, step: int, _timestep: Any, state: dict) -> dict:
        _check_cancel(cancel)
        complete = min(step + 1, options.steps)
        progress(15 + 65 * complete // options.steps, f"Step {complete} of {options.steps}")
        return state

    arguments = {
        "width": options.width,
        "height": options.height,
        "num_frames": options.frames,
        "num_inference_steps": options.steps,
        "generator": torch.Generator(device="cpu").manual_seed(options.seed),
        "callback_on_step_end": on_step,
        "output_type": "pil",
    }
    if source is not None:
        arguments["image"] = source
    if options.adapter.text_conditioning:
        arguments.update(prompt=options.prompt, negative_prompt=options.negative_prompt)
    else:
        arguments.update(fps=options.fps, decode_chunk_size=4)
    with torch.inference_mode():
        result = pipeline(**arguments)
    _check_cancel(cancel)
    if len(result.frames) != 1 or len(result.frames[0]) != options.frames:
        raise VideoError("The video model returned an unexpected frame count")
    return result.frames[0]


def _encoder() -> str:
    executable = shutil.which("ffmpeg")
    if not executable:
        raise VideoError("Install FFmpeg with the libx264 encoder to export MP4")
    executable = os.path.abspath(executable)
    try:
        result = subprocess.run(
            [executable, "-hide_banner", "-encoders"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise VideoError(f"Could not check FFmpeg encoders: {exc}") from exc
    if not any(line.split()[1:2] == ["libx264"] for line in result.stdout.splitlines()):
        raise VideoError("The installed FFmpeg does not have the libx264 encoder")
    return executable


def _stop(process: subprocess.Popen) -> None:
    with suppress(ProcessLookupError):
        process.terminate()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            process.kill()
        process.wait()


def _encode(executable: str, folder: Path, fps: int, cancel: threading.Event) -> Path:
    _check_cancel(cancel)
    result = folder / "video.mp4"
    arguments = [
        executable,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-filter_threads",
        "1",
        "-framerate",
        str(fps),
        "-start_number",
        "0",
        "-i",
        "frame-%06d.png",
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        result.name,
    ]
    with (
        tempfile.TemporaryFile() as diagnostics,
        subprocess.Popen(
            arguments,
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=diagnostics,
        ) as process,
    ):
        try:
            while process.poll() is None:
                if cancel.wait(0.1):
                    _check_cancel(cancel)
        finally:
            if process.poll() is None:
                _stop(process)
        _check_cancel(cancel)
        if process.returncode != 0:
            end = diagnostics.seek(0, os.SEEK_END)
            diagnostics.seek(max(0, end - 4096))
            error = diagnostics.read().decode("utf-8", errors="replace").strip()
            raise VideoError(f"FFmpeg failed: {error or process.returncode}")
    if not result.is_file() or result.stat().st_size == 0:
        raise VideoError("FFmpeg did not produce an MP4 file")
    return result


def _export(
    options: _Options,
    frames: Sequence[Any],
    executable: str,
    progress: Progress,
    cancel: threading.Event,
) -> str:
    _check_cancel(cancel)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".visualgendock-", dir=options.output.parent) as work:
        folder = Path(work)
        progress(82, "Preparing frames for encoding")
        for index, frame in enumerate(frames):
            _check_cancel(cancel)
            if frame.size != (options.width, options.height):
                raise VideoError("The video model returned unexpected frame dimensions")
            frame.convert("RGB").save(folder / f"frame-{index:06d}.png", compress_level=1)

        progress(94, "Encoding MP4")
        result = _encode(executable, folder, options.fps, cancel)
        _check_cancel(cancel)
        try:
            os.link(result, options.output)
        except FileExistsError as exc:
            raise FileExistsError(f"Video output already exists: {options.output}") from exc

    progress(100, "Video saved")
    return str(options.output)


def generate(request: dict[str, Any], progress: Progress, cancel: threading.Event) -> str:
    """Generate a local, silent H.264 MP4 using an allowlisted Diffusers pipeline."""
    _check_cancel(cancel)
    progress(1, "Validating video request")
    options = _options(request)
    executable = _encoder()
    _check_cancel(cancel)
    try:
        frames = _infer(options, progress, cancel)
    except (MemoryError, RuntimeError) as exc:
        if not isinstance(exc, MemoryError) and "out of memory" not in str(exc).lower():
            raise
        raise VideoError(
            "Video inference ran out of memory. Reduce dimensions or frames, or use sequential offload."
        ) from exc
    return _export(options, frames, executable, progress, cancel)
