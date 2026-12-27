"""Offline Diffusers adapters for local image generation."""

from __future__ import annotations

import inspect
import json
import math
import os
import secrets
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any

from . import hardware, models

_MODES = frozenset({"txt2img", "img2img", "inpaint"})
_IMAGE_FORMATS = ("PNG", "JPEG", "WEBP", "TIFF", "BMP")
_METADATA_KEY = "visualgendock"
Progress = Callable[[int, str], None]


class ImageError(ValueError):
    """Invalid input or an unavailable image generation operation."""


@dataclass(frozen=True)
class _ImageRequest:
    mode: str
    model: Path
    config: Path | None
    output: Path
    image: Path | None
    mask: Path | None
    lora: Path | None
    vae: Path | None
    prompt: str
    negative_prompt: str
    width: int
    height: int
    steps: int
    seed: int
    strength: float | None
    guidance_scale: float | None
    lora_scale: float
    offload: bool


def _text(request: Mapping[str, Any], key: str) -> str:
    value = request.get(key, "")
    if not isinstance(value, str):
        raise ImageError(f"{key} must be text")
    return value


def _path(request: Mapping[str, Any], key: str, *, required: bool = False) -> Path | None:
    value = request.get(key)
    if value is None or value == "":
        if required:
            raise ImageError(f"{key} is required")
        return None
    if not isinstance(value, (str, os.PathLike)):
        raise ImageError(f"{key} must be a local path")
    file = os.fspath(value)
    if not isinstance(file, str) or not file.strip() or "\x00" in file or "://" in file:
        raise ImageError(f"{key} must be a local path")
    return Path(file).expanduser()


def _int(request: Mapping[str, Any], key: str, default: int, minimum: int, maximum: int) -> int:
    value = request.get(key, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ImageError(f"{key} must be an integer from {minimum} to {maximum}")
    return value


def _number(
    request: Mapping[str, Any],
    key: str,
    default: float | None,
    minimum: float,
    maximum: float,
) -> float | None:
    value = request.get(key, default)
    if value is None and default is None:
        return None
    if type(value) not in {int, float} or not minimum <= value <= maximum:
        raise ImageError(f"{key} must be a number from {minimum:g} to {maximum:g}")
    return float(value)


def _destination(path: Path) -> Path:
    if path.suffix.lower() != ".png":
        raise ImageError("Image output must have a .png extension")
    if not path.parent.is_dir():
        raise ImageError("The output directory does not exist")
    if path.exists() or path.is_symlink():
        raise ImageError("The output file already exists")
    return path.parent.resolve() / path.name


def _parse_request(request: Mapping[str, Any]) -> _ImageRequest:
    mode = _text(request, "mode")
    if mode not in _MODES:
        raise ImageError("Image mode must be txt2img, img2img, or inpaint")
    prompt = _text(request, "prompt")
    if not prompt.strip():
        raise ImageError("A prompt is required")
    offload = request.get("offload", False)
    if type(offload) is not bool:
        raise ImageError("offload must be a boolean")
    width = _int(request, "width", 512, 64, 4096)
    height = _int(request, "height", 512, 64, 4096)
    if width % 8 or height % 8:
        raise ImageError("Image dimensions must be multiples of 8")
    steps = _int(request, "steps", 30, 1, 150)
    seed = _int(request, "seed", -1, -1, 2**63 - 1)
    strength = None
    if mode != "txt2img":
        strength = _number(request, "strength", 0.75, 0.0, 1.0)
        if strength is None or math.floor(strength * steps) < 1:
            raise ImageError("strength and steps must schedule at least one denoising step")
    model = _path(request, "model", required=True)
    output = _path(request, "output", required=True)
    lora_scale = _number(request, "lora_scale", 1.0, 0.0, 2.0)
    assert model is not None and output is not None and lora_scale is not None
    return _ImageRequest(
        mode=mode,
        model=model,
        config=_path(request, "config"),
        output=_destination(output),
        image=_path(request, "image", required=True) if mode != "txt2img" else None,
        mask=_path(request, "mask", required=True) if mode == "inpaint" else None,
        lora=_path(request, "lora"),
        vae=_path(request, "vae"),
        prompt=prompt,
        negative_prompt=_text(request, "negative_prompt"),
        width=width,
        height=height,
        steps=steps,
        seed=secrets.randbits(63) if seed == -1 else seed,
        strength=strength,
        guidance_scale=_number(request, "guidance_scale", None, 0.0, 30.0),
        lora_scale=lora_scale,
        offload=offload,
    )


def _check_cancel(cancel: Event) -> None:
    if cancel.is_set():
        raise InterruptedError("Image generation cancelled")


def _image_input(path: Path, size: tuple[int, int], *, mask: bool = False) -> Any:
    from PIL import Image, ImageOps

    if not path.is_file():
        raise ImageError(f"Missing local {'mask' if mask else 'image'} file: {path.name}")
    try:
        with Image.open(path, formats=list(_IMAGE_FORMATS)) as opened:
            if opened.mode == "I":
                raise ImageError("Signed 32-bit input images are unsupported")
            if opened.width * opened.height > 4096**2:
                raise ImageError("The source image exceeds the 16-megapixel input limit")
            if getattr(opened, "n_frames", 1) != 1:
                raise ImageError("Use a single-frame input image")
            source = ImageOps.exif_transpose(opened)
            color, resample = (
                ("L", Image.Resampling.NEAREST) if mask else ("RGB", Image.Resampling.LANCZOS)
            )
            return source.convert(color).resize(size, resample)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ImageError(f"Cannot read {path.name} as an image: {exc}") from exc


def _inference_modules() -> tuple[Any, Any]:
    try:
        import diffusers
        import torch
    except ImportError as exc:
        raise ImageError("Image inference requires PyTorch and the Diffusers dependencies") from exc
    return diffusers, torch


def _load_vae(diffusers: Any, vae: Path, directory: bool, config: Path, dtype: Any) -> Any:
    options = {"local_files_only": True, "use_safetensors": True, "torch_dtype": dtype}
    if directory:
        return diffusers.AutoencoderKL.from_pretrained(str(vae), **options)
    return diffusers.AutoencoderKL.from_single_file(str(vae), config=str(config / "vae"), **options)


def _load_pipeline(
    diffusers: Any,
    request: _ImageRequest,
    model: Path,
    config: Path,
    family: str,
    dtype: Any,
) -> Any:
    class_name = models.IMAGE_PIPELINES[family][request.mode]
    pipeline_class = getattr(diffusers, class_name, None)
    if pipeline_class is None:
        raise ImageError(f"The installed Diffusers build is missing {class_name}")
    options: dict[str, Any] = {
        "local_files_only": True,
        "use_safetensors": True,
        "torch_dtype": dtype,
    }
    if request.vae:
        options["vae"] = _load_vae(
            diffusers, request.vae.resolve(), request.vae.is_dir(), config, dtype
        )
    if model.is_dir():
        pipeline = pipeline_class.from_pretrained(str(model), **options)
    else:
        pipeline = pipeline_class.from_single_file(str(model), config=str(config), **options)
    if request.lora:
        lora = request.lora.resolve()
        pipeline.load_lora_weights(
            str(lora.parent),
            weight_name=lora.name,
            local_files_only=True,
            use_safetensors=True,
            adapter_name="visualgendock",
        )
        pipeline.set_adapters(["visualgendock"], adapter_weights=[request.lora_scale])
    return pipeline


def _inference_arguments(
    request: _ImageRequest, pipeline: Any, family: str, generator: Any
) -> dict[str, Any]:
    parameters = inspect.signature(pipeline.__call__).parameters
    kwargs = {
        "prompt": request.prompt,
        "num_inference_steps": request.steps,
        "generator": generator,
    }
    if request.mode != "img2img" or {"width", "height"} <= parameters.keys():
        kwargs.update(width=request.width, height=request.height)
    if request.negative_prompt:
        if family == "flux":
            if "negative_prompt" not in parameters or "true_cfg_scale" not in parameters:
                raise ImageError(
                    "This FLUX pipeline version does not support negative prompts in this mode"
                )
            kwargs["true_cfg_scale"] = 2.0
        kwargs["negative_prompt"] = request.negative_prompt
    if request.guidance_scale is not None:
        kwargs["guidance_scale"] = request.guidance_scale
    return kwargs


def _save_output(
    image: Any,
    request: _ImageRequest,
    model: Path,
    family: str,
    device: str,
    cancel: Event,
) -> None:
    from PIL.PngImagePlugin import PngInfo

    metadata = {
        "version": 1,
        "engine": "diffusers",
        "model": model.name,
        "family": family,
        "mode": request.mode,
        "prompt": request.prompt,
        "negative_prompt": request.negative_prompt,
        "width": request.width,
        "height": request.height,
        "steps": request.steps,
        "seed": request.seed,
        "strength": request.strength,
        "guidance_scale": request.guidance_scale,
        "offload": device == "cuda" and request.offload,
        "lora": request.lora.name if request.lora else None,
        "lora_scale": request.lora_scale if request.lora else None,
        "vae": request.vae.name if request.vae else None,
    }
    png_info = PngInfo()
    png_info.add_itxt(_METADATA_KEY, json.dumps(metadata, ensure_ascii=False))
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=request.output.parent, suffix=".png", prefix=".vgen-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            image.save(stream, format="PNG", pnginfo=png_info)
        _check_cancel(cancel)
        # A same-directory hard link publishes the finished file without an overwrite race.
        os.link(temporary, request.output)
    except FileExistsError as exc:
        raise ImageError("The output file already exists") from exc
    except OSError as exc:
        raise ImageError(f"Cannot save the PNG: {exc}") from exc
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def generate(request: dict[str, Any], progress: Progress, cancel: Event) -> str:
    """Generate one local image and return the absolute path to its PNG."""
    _check_cancel(cancel)
    settings = _parse_request(request)
    progress(0, "Checking local image model")
    model, config, family, modes = models.image_model(settings.model, settings.config)
    if settings.mode not in modes:
        raise ImageError(f"This model supports {', '.join(modes)}")
    if family == "flux" and (settings.width % 16 or settings.height % 16):
        raise ImageError("FLUX dimensions must be multiples of 16")
    if settings.lora:
        models.read_safetensors_header(settings.lora)
    if settings.vae:
        if settings.vae.is_dir():
            models.validate_vae_directory(settings.vae)
        else:
            models.read_safetensors_header(settings.vae)
            if not (config / "vae" / "config.json").is_file():
                raise ImageError("A single-file VAE needs the pipeline's local VAE configuration")
    size = (settings.width, settings.height)
    inputs: dict[str, Any] = {}
    if settings.image:
        inputs.update(image=_image_input(settings.image, size), strength=settings.strength)
    if settings.mask:
        inputs["mask_image"] = _image_input(settings.mask, size, mask=True)
    _check_cancel(cancel)

    diffusers, torch = _inference_modules()
    accelerator = hardware.accelerator_kind(torch)
    device = "cuda" if accelerator else "cpu"
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.float16
        if family == "flux" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
    progress(10, f"Loading {family.upper()} model for {(accelerator or device).upper()}")
    pipeline = _load_pipeline(diffusers, settings, model, config, family, dtype)
    _check_cancel(cancel)
    if device == "cuda" and settings.offload:
        pipeline.enable_model_cpu_offload()
    else:
        pipeline.to(device)
    vae = getattr(pipeline, "vae", None)
    if max(settings.width, settings.height) >= 1024 and callable(
        getattr(vae, "enable_tiling", None)
    ):
        vae.enable_tiling()

    generator = torch.Generator(device="cpu").manual_seed(settings.seed)
    kwargs = _inference_arguments(settings, pipeline, family, generator) | inputs
    _check_cancel(cancel)
    progress(25, "Generating image")

    def on_step(pipe: Any, step: int, _timestep: Any, tensors: dict[str, Any]) -> dict[str, Any]:
        _check_cancel(cancel)
        total = getattr(pipe, "num_timesteps", settings.steps)
        if type(total) is not int or total <= 0:
            total = settings.steps
        progress(25 + 69 * min(step + 1, total) // total, f"Denoising step {step + 1} / {total}")
        return tensors

    try:
        with torch.inference_mode():
            result = pipeline(**kwargs, callback_on_step_end=on_step)
    except RuntimeError as exc:
        if "out of memory" in str(exc).casefold():
            raise ImageError(
                "The model ran out of memory. Use CPU offload or smaller dimensions."
            ) from exc
        raise
    _check_cancel(cancel)
    if not getattr(result, "images", None):
        raise ImageError("The pipeline returned no image")
    progress(96, "Saving PNG")
    _check_cancel(cancel)
    _save_output(result.images[0], settings, model, family, device, cancel)
    progress(100, "Image saved")
    return str(settings.output)
