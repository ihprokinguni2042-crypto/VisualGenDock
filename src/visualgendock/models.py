"""Local model registry and validation for built-in Diffusers pipelines."""

from __future__ import annotations

import json
import math
import os
import stat
from pathlib import Path
from typing import Any

IMAGE_PIPELINES = {
    "sd": {
        "txt2img": "StableDiffusionPipeline",
        "img2img": "StableDiffusionImg2ImgPipeline",
        "inpaint": "StableDiffusionInpaintPipeline",
    },
    "sdxl": {
        "txt2img": "StableDiffusionXLPipeline",
        "img2img": "StableDiffusionXLImg2ImgPipeline",
        "inpaint": "StableDiffusionXLInpaintPipeline",
    },
    "flux": {
        "txt2img": "FluxPipeline",
        "img2img": "FluxImg2ImgPipeline",
        "inpaint": "FluxInpaintPipeline",
    },
}

VIDEO_PIPELINES = {
    "WanPipeline": ("wan", "txt2vid"),
    "WanImageToVideoPipeline": ("wan", "img2vid"),
    "CogVideoXPipeline": ("cogvideox", "txt2vid"),
    "CogVideoXImageToVideoPipeline": ("cogvideox", "img2vid"),
    "StableVideoDiffusionPipeline": ("stable-video-diffusion", "img2vid"),
}
_IMAGE_FAMILIES = {
    class_name: family for family, modes in IMAGE_PIPELINES.items() for class_name in modes.values()
}
_REQUIRED_COMPONENTS = {
    "sd": {"vae", "text_encoder", "tokenizer", "unet", "scheduler"},
    "sdxl": {"vae", "text_encoder_2", "tokenizer_2", "unet", "scheduler"},
    "flux": {
        "vae",
        "text_encoder",
        "text_encoder_2",
        "tokenizer",
        "tokenizer_2",
        "transformer",
        "scheduler",
    },
    "wan": {"vae", "text_encoder", "tokenizer", "transformer", "scheduler"},
    "cogvideox": {"vae", "text_encoder", "tokenizer", "transformer", "scheduler"},
    "stable-video-diffusion": {"vae", "image_encoder", "unet", "scheduler", "feature_extractor"},
}

# Every loadable model_index entry must resolve to an installed, built-in class.
_DIFFUSERS_MODELS = frozenset(
    {
        "AutoencoderKL",
        "AutoencoderKLCogVideoX",
        "AutoencoderKLTemporalDecoder",
        "AutoencoderKLWan",
        "CogVideoXTransformer3DModel",
        "FluxTransformer2DModel",
        "UNet2DConditionModel",
        "UNetSpatioTemporalConditionModel",
        "WanTransformer3DModel",
    }
)
_TRANSFORMER_MODELS = frozenset(
    {
        "CLIPTextModel",
        "CLIPTextModelWithProjection",
        "CLIPVisionModel",
        "CLIPVisionModelWithProjection",
        "T5EncoderModel",
        "UMT5EncoderModel",
    }
)
_PROCESSORS = frozenset({"CLIPFeatureExtractor", "CLIPImageProcessor"})
_TOKENIZERS = frozenset({"CLIPTokenizer", "CLIPTokenizerFast", "T5Tokenizer", "T5TokenizerFast"})
_COMPONENTS = {
    "diffusers": _DIFFUSERS_MODELS
    | {
        "CogVideoXDDIMScheduler",
        "CogVideoXDPMScheduler",
        "DDIMScheduler",
        "DDPMScheduler",
        "DEISMultistepScheduler",
        "DPMSolverMultistepScheduler",
        "DPMSolverSinglestepScheduler",
        "EDMEulerScheduler",
        "EulerAncestralDiscreteScheduler",
        "EulerDiscreteScheduler",
        "FlowMatchEulerDiscreteScheduler",
        "HeunDiscreteScheduler",
        "KDPM2AncestralDiscreteScheduler",
        "KDPM2DiscreteScheduler",
        "LCMScheduler",
        "LMSDiscreteScheduler",
        "PNDMScheduler",
        "UniPCMultistepScheduler",
    },
    "transformers": _TRANSFORMER_MODELS | _PROCESSORS | _TOKENIZERS,
    "stable_diffusion": frozenset({"StableDiffusionSafetyChecker"}),
    "diffusers.pipelines.stable_diffusion": frozenset({"StableDiffusionSafetyChecker"}),
}
_WEIGHTED_COMPONENTS = _DIFFUSERS_MODELS | _TRANSFORMER_MODELS | {"StableDiffusionSafetyChecker"}
_UNSAFE_SUFFIXES = frozenset(
    {
        ".bin",
        ".ckpt",
        ".dill",
        ".dll",
        ".joblib",
        ".msgpack",
        ".pickle",
        ".pkl",
        ".pt",
        ".pth",
        ".py",
        ".pyc",
        ".pyd",
        ".pyo",
        ".so",
    }
)
_CONFIG_FILE_NAMES = frozenset(
    {
        "config.json",
        "model_index.json",
        "preprocessor_config.json",
        "processor_config.json",
        "scheduler_config.json",
        "tokenizer_config.json",
    }
)
_DYNAMIC_CONFIG_KEYS = frozenset(
    {"auto_map", "custom_pipeline", "custom_pipelines", "trust_remote_code"}
)
_JSON_LIMIT = 16 * 1024 * 1024
_DTYPE_BITS = {
    "BOOL": 8,
    "I8": 8,
    "U8": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "I64": 64,
    "U64": 64,
    "F64": 64,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
    "F8_E8M0": 8,
    "C64": 64,
}


class ModelError(ValueError):
    """A model is missing, unsupported, or violates the local loading policy."""


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON number: {value}")


def _decode_json(data: bytes, path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_object_without_duplicates,
            parse_constant=_invalid_constant,
        )
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ModelError(f"Invalid JSON in {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ModelError(f"Expected a JSON object in {path.name}")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    try:
        _require_regular_file(path)
        with path.open("rb") as stream:
            data = stream.read(_JSON_LIMIT + 1)
    except OSError as exc:
        raise ModelError(f"Cannot read {path.name}: {exc}") from exc
    if len(data) > _JSON_LIMIT:
        raise ModelError(f"Configuration exceeds the size limit: {path.name}")
    return _decode_json(data, path)


def _require_regular_file(path: Path) -> None:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ModelError(f"Expected a regular local file: {path.name}")


def _local_directory(path: str | Path) -> Path:
    folder = Path(path).expanduser()
    if folder.is_symlink() or not folder.is_dir():
        raise ModelError(f"Expected a regular local model directory: {folder.name}")
    return folder.resolve()


def read_safetensors_header(path: str | Path) -> dict[str, Any]:
    """Validate the entire tensor layout by reading only the bounded header."""
    file = Path(path).expanduser()
    if file.suffix.lower() != ".safetensors":
        raise ModelError("Only SafeTensors weight files are supported")
    try:
        _require_regular_file(file)
        with file.open("rb") as stream:
            file_size = os.fstat(stream.fileno()).st_size
            prefix = stream.read(8)
            length = int.from_bytes(prefix, "little")
            if len(prefix) != 8 or not 2 <= length <= min(_JSON_LIMIT, file_size - 8):
                raise ModelError(f"Invalid SafeTensors header length: {file.name}")
            data = stream.read(length)
    except OSError as exc:
        raise ModelError(f"Cannot read {file.name}: {exc}") from exc

    if not data.startswith(b"{"):
        raise ModelError(f"Invalid SafeTensors header: {file.name}")
    header = _decode_json(data, file)
    metadata = header.get("__metadata__", {})
    if not isinstance(metadata, dict) or any(
        not isinstance(value, str) for value in metadata.values()
    ):
        raise ModelError(f"Invalid SafeTensors metadata: {file.name}")

    available = file_size - 8 - length
    spans = [
        _tensor_span(name, value, available)
        for name, value in header.items()
        if name != "__metadata__"
    ]
    end = 0
    for start, stop in sorted(spans):
        if start != end:
            raise ModelError(f"SafeTensors data overlaps or contains gaps: {file.name}")
        end = stop
    if not spans or end != available:
        raise ModelError(f"SafeTensors payload does not match its header: {file.name}")
    return header


def _tensor_span(name: str, tensor: Any, available: int) -> tuple[int, int]:
    if not name or not isinstance(tensor, dict):
        raise ModelError("Invalid SafeTensors tensor entry")
    dtype = tensor.get("dtype")
    dimensions = tensor.get("shape")
    offsets = tensor.get("data_offsets")
    if (
        not isinstance(dtype, str)
        or dtype not in _DTYPE_BITS
        or not isinstance(dimensions, list)
        or len(dimensions) > 64
        or any(type(size) is not int or not 0 <= size < 2**63 for size in dimensions)
        or not isinstance(offsets, list)
        or len(offsets) != 2
        or any(type(offset) is not int for offset in offsets)
    ):
        raise ModelError(f"Invalid SafeTensors tensor description: {name}")
    start, stop = offsets
    if not 0 <= start <= stop <= available:
        raise ModelError(f"Invalid SafeTensors data offsets: {name}")
    if (stop - start) * 8 != math.prod(dimensions) * _DTYPE_BITS[dtype]:
        raise ModelError(f"SafeTensors byte length does not match the tensor shape: {name}")
    return start, stop


def _reject_dynamic_loading(data: dict[str, Any], path: Path) -> None:
    pending: list[Any] = [data]
    while pending:
        entry = pending.pop()
        if isinstance(entry, dict):
            for key, value in entry.items():
                if key in _DYNAMIC_CONFIG_KEYS and value:
                    raise ModelError(f"Custom model code is unsupported: {path.name}")
                pending.append(value)
        elif isinstance(entry, list):
            pending.extend(entry)


def _reject_walk_error(error: OSError) -> None:
    raise ModelError(f"Cannot read model directory: {error}") from error


def _audit_files(folder: Path) -> set[Path]:
    weight_files: set[Path] = set()
    shard_indices: list[Path] = []
    for directory, children, files in os.walk(folder, onerror=_reject_walk_error):
        base = Path(directory)
        for name in children:
            if (base / name).is_symlink():
                raise ModelError(f"Symbolic links are unsupported inside a model: {name}")
        for name in files:
            path = base / name
            try:
                _require_regular_file(path)
            except OSError as exc:
                raise ModelError(f"Cannot inspect model file {name}: {exc}") from exc
            suffix = path.suffix.lower()
            if suffix in _UNSAFE_SUFFIXES or name.lower().endswith(".bin.index.json"):
                raise ModelError(f"Unsupported model file: {name}")
            if suffix == ".safetensors":
                read_safetensors_header(path)
                weight_files.add(path)
            elif name.lower().endswith(".safetensors.index.json"):
                shard_indices.append(path)
            elif name in _CONFIG_FILE_NAMES:
                _reject_dynamic_loading(_read_json(path), path)

    for index in shard_indices:
        weight_map = _read_json(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ModelError(f"Invalid SafeTensors shard index: {index.name}")
        for shard in weight_map.values():
            if (
                not isinstance(shard, str)
                or Path(shard).name != shard
                or "\\" in shard
                or index.parent / shard not in weight_files
            ):
                raise ModelError(f"Invalid or missing shard in {index.name}")
    return weight_files


def _check_tokenizer(component: Path, class_name: str) -> None:
    if class_name == "CLIPTokenizer":
        sources = (("vocab.json", "merges.txt"),)
    elif class_name == "CLIPTokenizerFast":
        sources = (("tokenizer.json",), ("vocab.json", "merges.txt"))
    elif class_name == "T5Tokenizer":
        sources = (("spiece.model",),)
    else:
        sources = (("tokenizer.json",), ("spiece.model",))
    if not any(all((component / name).is_file() for name in source) for source in sources):
        raise ModelError(f"Missing local tokenizer data for {component.name}")


def validate_model_directory(path: str | Path, *, require_weights: bool = True) -> dict[str, Any]:
    """Validate a local built-in pipeline and return its model_index contents."""
    folder = _local_directory(path)
    index = _read_json(folder / "model_index.json")
    class_name = index.get("_class_name")
    if not isinstance(class_name, str) or (
        class_name not in _IMAGE_FAMILIES and class_name not in VIDEO_PIPELINES
    ):
        raise ModelError(f"Unsupported built-in Diffusers pipeline: {class_name!r}")
    family = (
        _IMAGE_FAMILIES[class_name]
        if class_name in _IMAGE_FAMILIES
        else (VIDEO_PIPELINES[class_name][0])
    )
    _reject_dynamic_loading(index, folder / "model_index.json")
    components: dict[str, str] = {}
    for name, entry in index.items():
        if name.startswith("_") or not isinstance(entry, (list, dict)):
            continue
        if entry == [None, None]:
            continue
        if not name.isidentifier() or not isinstance(entry, list) or len(entry) != 2:
            raise ModelError(f"Invalid model component: {name}")
        library, component_class = entry
        if (
            not isinstance(library, str)
            or not isinstance(component_class, str)
            or component_class not in _COMPONENTS.get(library, ())
        ):
            raise ModelError(f"Unsupported built-in model component: {name}")
        components[name] = component_class
    missing_components = _REQUIRED_COMPONENTS[family].difference(components)
    if missing_components:
        raise ModelError(f"Missing model components: {', '.join(sorted(missing_components))}")

    weights = _audit_files(folder)
    for name, component_class in components.items():
        component = folder / name
        if not component.is_dir():
            raise ModelError(f"Missing local model component: {name}")
        if component_class in _WEIGHTED_COMPONENTS:
            component_weights = any(weight.parent == component for weight in weights)
            # A FLUX single-file checkpoint holds only its transformer. It still needs
            # the two local text encoders and the local VAE.
            weights_needed = (
                require_weights
                or (family == "flux" and name in {"vae", "text_encoder", "text_encoder_2"})
                or component_class == "StableDiffusionSafetyChecker"
            )
            if not (component / "config.json").is_file() or (
                weights_needed and not component_weights
            ):
                raise ModelError(f"Missing SafeTensors weights or configuration for {name}")
        elif component_class in _TOKENIZERS:
            _check_tokenizer(component, component_class)
        elif component_class in _PROCESSORS:
            if not (component / "preprocessor_config.json").is_file():
                raise ModelError(f"Missing local processor configuration for {name}")
        elif not (component / "scheduler_config.json").is_file():
            raise ModelError(f"Missing local scheduler configuration for {name}")

    if require_weights and not weights:
        raise ModelError("A local Diffusers model needs SafeTensors weights")
    return index


def validate_vae_directory(path: str | Path) -> Path:
    """Validate a standalone local Diffusers AutoencoderKL."""
    folder = _local_directory(path)
    if _read_json(folder / "config.json").get("_class_name") != "AutoencoderKL":
        raise ModelError("The VAE directory must contain an AutoencoderKL configuration")
    if not any(weight.parent == folder for weight in _audit_files(folder)):
        raise ModelError("The VAE directory has no SafeTensors weights")
    return folder


def _image_modes(folder: Path, index: dict[str, Any], family: str) -> list[str]:
    if family in {"sd", "sdxl"}:
        if (folder / "unet" / "config.json").is_file():
            input_channels = _read_json(folder / "unet" / "config.json").get("in_channels")
            if input_channels == 9:
                return ["inpaint"]
        if index["_class_name"] == "StableDiffusionXLImg2ImgPipeline" and (
            index.get("text_encoder") in (None, [None, None])
            or index.get("tokenizer") in (None, [None, None])
        ):
            return ["img2img"]
    return list(IMAGE_PIPELINES[family])


def _classify_file(header: dict[str, Any]) -> tuple[str, str]:
    metadata = header.get("__metadata__", {})
    architecture = metadata.get(
        "modelspec.architecture", metadata.get("ss_base_model_version", "")
    ).lower()
    family = "unknown"
    if "flux" in architecture:
        family = "flux"
    elif "sdxl" in architecture or "stable-diffusion-xl" in architecture:
        family = "sdxl"
    elif "stable-diffusion" in architecture:
        family = "sd"

    names = [name for name in header if name != "__metadata__"]
    if "lora" in architecture or any(
        name.startswith(("lora_", "lycoris_")) or ".lora" in name for name in names
    ):
        return family, "lora"

    if (
        "double_blocks.0.img_attn.qkv.weight" in header
        or "model.diffusion_model.double_blocks.0.img_attn.qkv.weight" in header
    ):
        return "flux", "checkpoint"
    if "model.diffusion_model.input_blocks.0.0.weight" in header:
        if any(name.startswith("conditioner.embedders.") for name in names):
            return "sdxl", "checkpoint"
        return "sd", "checkpoint"
    vae_tensors = ("encoder.conv_in.weight", "decoder.conv_in.weight")
    if all(name in header or f"first_stage_model.{name}" in header for name in vae_tensors):
        return family, "vae"
    return family, "checkpoint"


def single_file_configuration(
    path: Path, config: str | Path | None = None
) -> tuple[Path, dict[str, Any]]:
    """Get an audited, explicitly local Diffusers configuration for a checkpoint."""
    candidates = (
        (Path(config).expanduser(),)
        if config
        else (path.with_suffix(".diffusers"), path.parent / "diffusers-config")
    )
    for candidate in candidates:
        if candidate.exists() or candidate.is_symlink():
            folder = _local_directory(candidate)
            index = validate_model_directory(folder, require_weights=False)
            if index["_class_name"] not in _IMAGE_FAMILIES:
                raise ModelError("The checkpoint needs a compatible image pipeline configuration")
            return folder, index
    raise ModelError(
        "Supply a local Diffusers config directory for this checkpoint, or place it beside "
        "the checkpoint as <checkpoint stem>.diffusers or diffusers-config"
    )


def _checkpoint_configuration(
    checkpoint: Path,
    header: dict[str, Any],
    file_family: str,
    config: str | Path | None = None,
) -> tuple[Path, str, list[str]]:
    folder, index = single_file_configuration(checkpoint, config)
    family = _IMAGE_FAMILIES[index["_class_name"]]
    if file_family == "unknown" or file_family != family:
        raise ModelError("The checkpoint family does not match the local configuration")
    modes = _image_modes(folder, index, family)
    tensor = header.get("model.diffusion_model.input_blocks.0.0.weight", {})
    shape = tensor.get("shape", [])
    if len(shape) > 1 and shape[1] == 9:
        modes = ["inpaint"]
    return folder, family, modes


def image_model(
    path: str | Path, config: str | Path | None = None
) -> tuple[Path, Path, str, list[str]]:
    """Return audited paths, family, and valid modes for image generation."""
    checkpoint = Path(path).expanduser()
    if checkpoint.is_dir():
        folder = _local_directory(checkpoint)
        index = validate_model_directory(folder)
        family = _IMAGE_FAMILIES.get(index["_class_name"])
        if not family:
            raise ModelError("Select a supported local image model")
        return folder, folder, family, _image_modes(folder, index, family)

    header = read_safetensors_header(checkpoint)
    checkpoint = checkpoint.resolve()
    file_family, kind = _classify_file(header)
    if kind != "checkpoint":
        raise ModelError("Select a model checkpoint rather than a LoRA or VAE")
    folder, family, modes = _checkpoint_configuration(checkpoint, header, file_family, config)
    return checkpoint, folder, family, modes


def _record(
    path: Path, family: str, kind: str, modes: list[str] | None = None, **fields: Any
) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "name": path.stem if path.is_file() else path.name,
        "family": family,
        "kind": kind,
        "modes": modes or [],
        **fields,
    }


def _file_record(path: Path) -> dict[str, Any]:
    header = read_safetensors_header(path)
    family, kind = _classify_file(header)
    if kind != "checkpoint":
        return _record(path, family, kind)
    try:
        folder, family, modes = _checkpoint_configuration(path, header, family)
        return _record(path, family, "image", modes, config=str(folder))
    except ModelError:
        return _record(path, family, kind)


def discover(root: str) -> list[dict[str, Any]]:
    """List eligible local image/video models and SafeTensors assets."""
    if not root:
        return []
    folder = Path(root).expanduser()
    if folder.is_symlink():
        return []
    if folder.is_file():
        try:
            return [_file_record(folder)]
        except ModelError:
            return []
    if not folder.is_dir():
        return []

    records = []
    for directory, children, files in os.walk(folder):
        base = Path(directory)
        children[:] = sorted(
            name for name in children if not name.startswith(".") and not (base / name).is_symlink()
        )
        if "model_index.json" in files:
            children.clear()
            try:
                index = validate_model_directory(base)
                class_name = index["_class_name"]
                if class_name in VIDEO_PIPELINES:
                    family, mode = VIDEO_PIPELINES[class_name]
                    records.append(_record(base, family, "video", [mode]))
                else:
                    family = _IMAGE_FAMILIES[class_name]
                    records.append(
                        _record(base, family, "image", _image_modes(base, index, family))
                    )
            except ModelError:
                continue
            continue
        if "config.json" in files:
            try:
                vae = validate_vae_directory(base)
            except ModelError:
                pass
            else:
                children.clear()
                records.append(_record(vae, "unknown", "vae"))
                continue
        for name in sorted(files):
            if name.startswith(".") or Path(name).suffix.lower() != ".safetensors":
                continue
            try:
                records.append(_file_record(base / name))
            except ModelError:
                continue
    return sorted(
        records, key=lambda record: (record["kind"], record["name"].casefold(), record["path"])
    )
