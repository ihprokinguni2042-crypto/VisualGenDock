"""Tests for the local registry and image inference contract."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from visualgendock import images, models


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_tensor(
    path: Path, name: str = "weight", shape: tuple[int, ...] = (1,), **metadata: str
) -> None:
    size = 4
    for dimension in shape:
        size *= dimension
    header = {
        name: {"dtype": "F32", "shape": list(shape), "data_offsets": [0, size]},
    }
    if metadata:
        header["__metadata__"] = metadata
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(size))


def make_model(
    folder: Path,
    class_name: str = "StableDiffusionPipeline",
    *,
    weights: bool = True,
    input_channels: int = 4,
) -> Path:
    """Build the structure of a model directory with one tensor per weight file."""
    folder.mkdir(parents=True)
    components = {
        "vae": ("diffusers", "AutoencoderKL"),
        "text_encoder": ("transformers", "CLIPTextModel"),
        "tokenizer": ("transformers", "CLIPTokenizer"),
        "unet": ("diffusers", "UNet2DConditionModel"),
        "scheduler": ("diffusers", "DDIMScheduler"),
    }
    if class_name.startswith(("StableDiffusionXL", "Flux")):
        components.update(
            text_encoder_2=(
                "transformers",
                "T5EncoderModel"
                if class_name.startswith("Flux")
                else "CLIPTextModelWithProjection",
            ),
            tokenizer_2=(
                "transformers",
                "T5TokenizerFast" if class_name.startswith("Flux") else "CLIPTokenizer",
            ),
        )
    if class_name.startswith(("Flux", "Wan")):
        del components["unet"]
        components["transformer"] = (
            "diffusers",
            "FluxTransformer2DModel" if class_name.startswith("Flux") else "WanTransformer3DModel",
        )
        components["scheduler"] = ("diffusers", "FlowMatchEulerDiscreteScheduler")
    if class_name.startswith("Wan"):
        components["vae"] = ("diffusers", "AutoencoderKLWan")
        components["text_encoder"] = ("transformers", "UMT5EncoderModel")
        components["tokenizer"] = ("transformers", "T5TokenizerFast")
    _write_json(folder / "model_index.json", {"_class_name": class_name, **components})
    for name in components:
        component = folder / name
        component.mkdir()
        if name.startswith("tokenizer"):
            _write_json(component / "tokenizer_config.json", {})
            if components[name][1] == "T5TokenizerFast":
                _write_json(component / "tokenizer.json", {})
            else:
                _write_json(component / "vocab.json", {})
                (component / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        elif name == "scheduler":
            _write_json(component / "scheduler_config.json", {})
        else:
            _write_json(
                component / "config.json", {"in_channels": input_channels} if name == "unet" else {}
            )
            if weights:
                _write_tensor(component / "model.safetensors")
    return folder


class RegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_discovers_images_video_and_adapters(self) -> None:
        make_model(self.root / "sd")
        make_model(self.root / "xl", "StableDiffusionXLInpaintPipeline", input_channels=9)
        make_model(self.root / "flux", "FluxPipeline")
        make_model(self.root / "wan", "WanImageToVideoPipeline")
        _write_tensor(self.root / "adapter.safetensors", "lora_unet_0.weight")
        _write_tensor(self.root / "unknown.safetensors")
        (self.root / "malformed.safetensors").write_bytes(b"not a tensor")
        vae = self.root / "vae"
        vae.mkdir()
        _write_json(vae / "config.json", {"_class_name": "AutoencoderKL"})
        _write_tensor(vae / "diffusion_pytorch_model.safetensors")
        with patch.dict("sys.modules", {"diffusers": None, "torch": None}):
            records = {record["name"]: record for record in models.discover(str(self.root))}
        self.assertEqual(set(records), {"sd", "xl", "flux", "wan", "adapter", "vae", "unknown"})
        self.assertEqual(records["sd"]["modes"], ["txt2img", "img2img", "inpaint"])
        self.assertEqual(records["xl"]["modes"], ["inpaint"])
        self.assertEqual(records["flux"]["family"], "flux")
        self.assertEqual(records["wan"]["kind"], "video")
        self.assertEqual(records["wan"]["modes"], ["img2vid"])
        self.assertEqual(records["unknown"]["kind"], "checkpoint")
        self.assertEqual(records["adapter"]["kind"], "lora")
        self.assertEqual(records["vae"]["kind"], "vae")
        self.assertEqual(records["sd"]["path"], str(self.root / "sd"))

    def test_single_file_requires_matching_local_configuration(self) -> None:
        path = self.root / "checkpoint.safetensors"
        _write_tensor(path, "model.diffusion_model.input_blocks.0.0.weight", (1, 4, 1, 1))
        self.assertEqual(models.discover(str(path))[0]["kind"], "checkpoint")
        with self.assertRaisesRegex(models.ModelError, "local Diffusers config"):
            models.image_model(path)
        wrong = make_model(self.root / "wrong-model", "StableDiffusionXLPipeline", weights=False)
        with self.assertRaisesRegex(models.ModelError, "family does not match"):
            models.image_model(path, wrong)
        config = make_model(self.root / "checkpoint.diffusers", weights=False)
        record = models.discover(str(path))[0]
        self.assertEqual((record["kind"], record["family"]), ("image", "sd"))
        self.assertEqual(record["config"], str(config))
        self.assertEqual(models.image_model(path)[:3], (path, config, "sd"))

    def test_rejects_unsafe_files_and_custom_model_configuration(self) -> None:
        folder = make_model(self.root / "model")
        unsafe = folder / "unet" / "pytorch_model.bin"
        unsafe.touch()
        with self.assertRaisesRegex(models.ModelError, "Unsupported model file"):
            models.validate_model_directory(folder)
        unsafe.unlink()

        config = folder / "text_encoder" / "config.json"
        _write_json(config, {"auto_map": {"AutoModel": "custom.Model"}})
        with self.assertRaisesRegex(models.ModelError, "Custom model code"):
            models.validate_model_directory(folder)
        _write_json(config, {})
        index = folder / "model_index.json"
        record = json.loads(index.read_text())
        record["text_encoder"] = ["external_library", "CLIPTextModel"]
        _write_json(index, record)
        with self.assertRaisesRegex(models.ModelError, "Unsupported built-in model component"):
            models.validate_model_directory(folder)
        self.assertEqual(models.discover(str(self.root)), [])

    def test_requires_local_components_and_does_not_follow_symlinks(self) -> None:
        folder = make_model(self.root / "model")
        model_weight = folder / "unet" / "model.safetensors"
        model_weight.unlink()
        with self.assertRaisesRegex(models.ModelError, "Missing SafeTensors weights"):
            models.validate_model_directory(folder)
        outside = self.root / "outside.safetensors"
        _write_tensor(outside)
        model_weight.symlink_to(outside)
        with self.assertRaisesRegex(models.ModelError, "regular local file"):
            models.validate_model_directory(folder)

    def test_validates_safe_tensor_shard_paths(self) -> None:
        folder = make_model(self.root / "model")
        components = folder / "text_encoder"
        shard = components / "model-00001-of-00002.safetensors"
        (components / "model.safetensors").rename(shard)
        second = components / "model-00002-of-00002.safetensors"
        _write_tensor(second)
        index = components / "model.safetensors.index.json"
        _write_json(index, {"weight_map": {"weight_a": shard.name, "weight_b": second.name}})
        self.assertEqual(
            models.validate_model_directory(folder)["_class_name"], "StableDiffusionPipeline"
        )
        _write_json(index, {"weight_map": {"weight": "missing.safetensors"}})
        with self.assertRaisesRegex(models.ModelError, "missing shard"):
            models.validate_model_directory(folder)
        _write_json(index, {"weight_map": {"weight": "../vae/model.safetensors"}})
        with self.assertRaisesRegex(models.ModelError, "Invalid or missing shard"):
            models.validate_model_directory(folder)

    def test_validates_safetensors_size_and_duplicate_metadata(self) -> None:
        path = self.root / "weights.safetensors"
        _write_tensor(path, shape=(2, 3))
        content = path.read_bytes()
        self.assertEqual(models.read_safetensors_header(path)["weight"]["shape"], [2, 3])
        path.write_bytes(content[:-1])
        with self.assertRaisesRegex(models.ModelError, "data offsets"):
            models.read_safetensors_header(path)
        raw = b'{"__metadata__":{"label":"one","label":"two"}}'
        path.write_bytes(len(raw).to_bytes(8, "little") + raw)
        with self.assertRaisesRegex(models.ModelError, "Duplicate JSON key"):
            models.read_safetensors_header(path)


class FakePipeline:
    def __init__(self):
        self.calls: list[tuple[str, object]] = []

    def to(self, device):
        self.calls.append(("device", device))

    def enable_model_cpu_offload(self):
        self.calls.append(("offload", True))

    def load_lora_weights(self, path, **options):
        self.calls.append(("lora", (path, options)))

    def set_adapters(self, names, *, adapter_weights):
        self.calls.append(("adapters", (names, adapter_weights)))

    def __call__(
        self, *, callback_on_step_end, negative_prompt=None, true_cfg_scale=None, **options
    ):
        self.calls.append(
            (
                "inference",
                options
                | {
                    "negative_prompt": negative_prompt,
                    "true_cfg_scale": true_cfg_scale,
                },
            )
        )
        self.num_timesteps = options["num_inference_steps"]
        for step in range(self.num_timesteps):
            callback_on_step_end(self, step, 1, {})
        return SimpleNamespace(
            images=[Image.new("RGB", (options["width"], options["height"]), "purple")]
        )


class ImageGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.pipeline = FakePipeline()
        self.diffusers = SimpleNamespace(
            StableDiffusionPipeline=SimpleNamespace(
                from_pretrained=self.load_directory,
                from_single_file=self.load_checkpoint,
            ),
            StableDiffusionXLPipeline=SimpleNamespace(from_pretrained=self.load_directory),
            StableDiffusionImg2ImgPipeline=SimpleNamespace(from_pretrained=self.load_directory),
            StableDiffusionInpaintPipeline=SimpleNamespace(from_pretrained=self.load_directory),
            FluxPipeline=SimpleNamespace(from_pretrained=self.load_directory),
            AutoencoderKL=SimpleNamespace(from_single_file=self.load_vae),
        )
        self.torch = SimpleNamespace(
            float32="fp32",
            float16="fp16",
            bfloat16="bf16",
            cuda=SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: True),
            version=SimpleNamespace(hip=None),
            Generator=lambda **_kwargs: SimpleNamespace(manual_seed=lambda seed: seed),
            inference_mode=nullcontext,
        )
        self.backend = patch(
            "visualgendock.images._inference_modules", return_value=(self.diffusers, self.torch)
        )
        self.modules = self.backend.start()
        self.addCleanup(self.backend.stop)
        self.request = {
            "mode": "txt2img",
            "model": str(make_model(self.root / "model")),
            "prompt": "Tidal pool · silver",
            "negative_prompt": "mist",
            "width": 64,
            "height": 64,
            "steps": 2,
            "seed": 17,
            "output": str(self.root / "out.png"),
        }

    def load_directory(self, path, **options):
        self.pipeline.calls.append(("directory", (path, options)))
        return self.pipeline

    def load_checkpoint(self, path, **options):
        self.pipeline.calls.append(("checkpoint", (path, options)))
        return self.pipeline

    def load_vae(self, path, **options):
        self.pipeline.calls.append(("vae", (path, options)))
        return "local vae"

    def test_rejects_signed_integer_sources_and_masks(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "integer.tiff"
            Image.new("I", (4, 4), 42).save(source)
            for mask in (True, False):
                with self.assertRaisesRegex(images.ImageError, "Signed 32-bit"):
                    images._image_input(source, (4, 4), mask=mask)

    def test_saves_png_and_reproducibility_metadata(self) -> None:
        updates = []
        output = images.generate(self.request, lambda percent, _: updates.append(percent), Event())
        self.assertEqual(output, self.request["output"])
        self.assertEqual(updates, sorted(updates))
        self.assertEqual((updates[0], updates[-1]), (0, 100))
        with Image.open(output) as saved:
            self.assertEqual(saved.size, (64, 64))
            self.assertEqual(saved.getpixel((0, 0)), (128, 0, 128))
            data = json.loads(saved.info["visualgendock"])
        self.assertEqual(data["seed"], 17)
        self.assertEqual(data["prompt"], self.request["prompt"])
        self.assertEqual(data["model"], "model")
        self.assertNotIn(str(self.root), json.dumps(data))
        options = self.pipeline.calls[0][1][1]
        self.assertIs(options["local_files_only"], True)
        self.assertIs(options["use_safetensors"], True)
        self.assertEqual(options["torch_dtype"], "fp32")

    def test_uses_explicit_local_checkpoint_config(self) -> None:
        checkpoint = self.root / "file.safetensors"
        _write_tensor(checkpoint, "model.diffusion_model.input_blocks.0.0.weight", (1, 4, 1, 1))
        config = make_model(self.root / "separate-config", weights=False)
        images.generate(
            self.request | {"model": str(checkpoint), "config": str(config)},
            lambda *_: None,
            Event(),
        )
        options = dict(self.pipeline.calls)["checkpoint"][1]
        self.assertEqual(options["config"], str(config))
        self.assertIs(options["local_files_only"], True)
        self.assertIs(options["use_safetensors"], True)

    def test_inpaint_passes_resized_mask_and_loads_local_adapters(self) -> None:
        source = self.root / "source.png"
        mask = self.root / "mask.png"
        Image.new("RGB", (128, 80), "orange").save(source)
        Image.new("RGB", (100, 100), "white").save(mask)
        lora, vae = self.root / "adapter.safetensors", self.root / "encoder.safetensors"
        _write_tensor(lora, "lora_unet_0.weight")
        _write_tensor(vae, "encoder.conv_in.weight")
        request = self.request | {
            "mode": "inpaint",
            "image": str(source),
            "mask": str(mask),
            "lora": str(lora),
            "vae": str(vae),
            "lora_scale": 0.4,
        }
        images.generate(request, lambda *_: None, Event())
        calls = dict(self.pipeline.calls)
        self.assertEqual(calls["inference"]["image"].size, (64, 64))
        self.assertEqual(calls["inference"]["mask_image"].mode, "L")
        self.assertEqual(calls["inference"]["mask_image"].getpixel((0, 0)), 255)
        self.assertEqual(calls["inference"]["strength"], 0.75)
        self.assertEqual(calls["adapters"], (["visualgendock"], [0.4]))
        self.assertEqual(calls["directory"][1]["vae"], "local vae")
        self.assertEqual(calls["lora"][1]["weight_name"], lora.name)
        self.assertIs(calls["lora"][1]["use_safetensors"], True)

    def test_img2img_uses_image_dimensions_without_unsupported_parameters(self) -> None:
        class ImageOnlyPipeline(FakePipeline):
            def __call__(
                self,
                *,
                image,
                prompt,
                strength,
                num_inference_steps,
                generator,
                negative_prompt,
                callback_on_step_end,
            ):
                return super().__call__(
                    image=image,
                    width=image.width,
                    height=image.height,
                    prompt=prompt,
                    strength=strength,
                    num_inference_steps=num_inference_steps,
                    generator=generator,
                    negative_prompt=negative_prompt,
                    callback_on_step_end=callback_on_step_end,
                )

        self.pipeline = ImageOnlyPipeline()
        source = self.root / "source.png"
        Image.new("RGB", (128, 80), "orange").save(source)
        request = self.request | {"mode": "img2img", "image": str(source)}
        images.generate(request, lambda *_: None, Event())
        image = dict(self.pipeline.calls)["inference"]["image"]
        self.assertEqual(image.size, (64, 64))

    def test_flux_bfloat16_offload_and_true_guidance(self) -> None:
        self.torch.cuda.is_available = lambda: True
        self.torch.version.hip = "6"
        request = self.request | {
            "model": str(make_model(self.root / "flux", "FluxPipeline")),
            "offload": True,
        }
        images.generate(request, lambda *_: None, Event())
        options = dict(self.pipeline.calls)
        self.assertEqual(options["directory"][1]["torch_dtype"], "bf16")
        self.assertIs(options["offload"], True)
        self.assertEqual(options["inference"]["true_cfg_scale"], 2.0)

    def test_cancels_during_denoising_without_output(self) -> None:
        cancel = Event()

        def progress(_: int, message: str) -> None:
            if message.startswith("Denoising"):
                cancel.set()

        with self.assertRaises(InterruptedError):
            images.generate(self.request, progress, cancel)
        self.assertFalse(Path(self.request["output"]).exists())
        self.assertEqual(list(self.root.glob(".vgen-*")), [])

    def test_concurrent_output_creation_preserves_existing_file(self) -> None:
        output = Path(self.request["output"])

        def progress(percent: int, _: str) -> None:
            if percent == 96:
                output.write_bytes(b"existing")

        with self.assertRaisesRegex(images.ImageError, "already exists"):
            images.generate(self.request, progress, Event())
        self.assertEqual(output.read_bytes(), b"existing")
        self.assertEqual(list(self.root.glob(".vgen-*")), [])

    def test_invalid_requests_do_not_load_inference_dependencies(self) -> None:
        for updates in [
            {"width": 65},
            {"seed": -7},
            {"steps": 151},
            {"mode": "inpaint", "image": str(self.root / "source.png")},
            {"output": str(self.root / "image.jpg")},
            {"model": "https://example.invalid/repo"},
        ]:
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                images.generate(self.request | updates, lambda *_: None, Event())
        self.modules.assert_not_called()
