import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from visualgendock import video
from visualgendock.models import ModelError, discover

try:
    from PIL import Image
except ImportError:
    Image = None


def write_model(folder, class_name):
    if class_name.startswith("Wan"):
        weighted = {
            "vae": ("diffusers", "AutoencoderKLWan"),
            "transformer": ("diffusers", "WanTransformer3DModel"),
            "text_encoder": ("transformers", "UMT5EncoderModel"),
        }
        assets = {
            "scheduler": (
                "diffusers",
                "UniPCMultistepScheduler",
                "scheduler_config.json",
            ),
            "tokenizer": ("transformers", "T5Tokenizer", "spiece.model"),
        }
    elif class_name.startswith("CogVideoX"):
        weighted = {
            "vae": ("diffusers", "AutoencoderKLCogVideoX"),
            "transformer": ("diffusers", "CogVideoXTransformer3DModel"),
            "text_encoder": ("transformers", "T5EncoderModel"),
        }
        assets = {
            "scheduler": (
                "diffusers",
                "CogVideoXDDIMScheduler",
                "scheduler_config.json",
            ),
            "tokenizer": ("transformers", "T5Tokenizer", "spiece.model"),
        }
    else:
        weighted = {
            "vae": ("diffusers", "AutoencoderKLTemporalDecoder"),
            "unet": ("diffusers", "UNetSpatioTemporalConditionModel"),
            "image_encoder": ("transformers", "CLIPVisionModelWithProjection"),
        }
        assets = {
            "scheduler": (
                "diffusers",
                "EulerDiscreteScheduler",
                "scheduler_config.json",
            ),
            "feature_extractor": (
                "transformers",
                "CLIPImageProcessor",
                "preprocessor_config.json",
            ),
        }

    folder.mkdir()
    index = {"_class_name": class_name, **weighted}
    header = b'{"test":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
    for name in weighted:
        component = folder / name
        component.mkdir()
        (component / "config.json").write_text("{}", encoding="utf-8")
        (component / "diffusion_pytorch_model.safetensors").write_bytes(
            len(header).to_bytes(8, "little") + header + bytes([0])
        )
    for name, (library, component_class, filename) in assets.items():
        index[name] = (library, component_class)
        component = folder / name
        component.mkdir()
        (component / filename).write_text("{}", encoding="utf-8")
    (folder / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
    return folder


def fake_runtime(class_name, *, hip=None):
    pipeline = Mock()

    def infer(**arguments):
        for step in range(arguments["num_inference_steps"]):
            state = {"latents": object()}
            returned = arguments["callback_on_step_end"](pipeline, step, 0, state)
            if returned is not state:
                raise AssertionError("The Diffusers step callback must preserve its state")
        size = (arguments["width"], arguments["height"])
        frames = [
            Image.new("RGB", size, (index * 13, 30, 50)) for index in range(arguments["num_frames"])
        ]
        return SimpleNamespace(frames=[frames])

    pipeline.side_effect = infer
    constructor = Mock(return_value=pipeline)
    vae_loader = Mock()
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: hip is not None, is_bf16_supported=lambda: True),
        version=SimpleNamespace(hip=hip),
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        Generator=Mock(),
        inference_mode=nullcontext,
    )
    diffusers = SimpleNamespace(
        **{class_name: SimpleNamespace(from_pretrained=constructor)},
        AutoencoderKLWan=SimpleNamespace(from_pretrained=vae_loader),
    )
    return {"torch": torch, "diffusers": diffusers}, constructor, pipeline, vae_loader


class VideoValidationTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.folder = Path(workspace.name)
        self.model = write_model(self.folder / "model", "WanPipeline")
        self.request = {
            "mode": "txt2vid",
            "model": self.model,
            "output": self.folder / "result.mp4",
            "prompt": "Slow clouds over an empty lake.",
        }

    def test_local_registry_mode_and_constraints(self):
        records = discover(str(self.folder))
        self.assertEqual(
            [(entry["family"], entry["modes"]) for entry in records],
            [("wan", ["txt2vid"])],
        )
        for key, value, reason in (
            ("mode", "img2vid", "supports txt2vid"),
            ("model", "https://example.invalid/model", "local Diffusers"),
            ("prompt", "  ", "Provide a prompt"),
            ("width", 65, "multiples of 16"),
            ("frames", 8, "frame count"),
            ("output", self.folder / "result.mov", "must end in .mp4"),
            ("fps", 0, "fps must be"),
            ("seed", 2**32, "seed must be"),
            ("offload", "unknown", "offload must be"),
            ("lora", "/local/weights.safetensors", "does not support"),
        ):
            with (
                self.subTest(key=key, value=value),
                patch.object(video, "_encoder") as encoder,
            ):
                with self.assertRaisesRegex(ValueError, reason):
                    video.generate({**self.request, key: value}, Mock(), threading.Event())
                encoder.assert_not_called()

    def test_unsafe_model_and_existing_output_are_rejected_before_loading(self):
        unsafe = self.model / "foreign.py"
        unsafe.write_text("raise AssertionError('model code ran')\n", encoding="utf-8")
        with patch.object(video, "_encoder") as encoder:
            with self.assertRaises(ModelError):
                video.generate(self.request, Mock(), threading.Event())
            unsafe.unlink()
            self.request["output"].write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                video.generate(self.request, Mock(), threading.Event())
            encoder.assert_not_called()
        self.assertEqual(self.request["output"].read_bytes(), b"existing")

    def test_missing_encoder_stops_before_inference(self):
        with (
            patch.object(video.shutil, "which", return_value=None),
            patch.object(video, "_infer") as infer,
            self.assertRaisesRegex(video.VideoError, "libx264"),
        ):
            video.generate(self.request, Mock(), threading.Event())
        infer.assert_not_called()

    def test_cancel_before_validation(self):
        flag = threading.Event()
        flag.set()
        with self.assertRaises(CancelledError):
            video.generate({}, Mock(), flag)


@unittest.skipIf(Image is None, "Pillow is required for video inference tests")
class VideoInferenceTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.folder = Path(workspace.name)
        self.source = self.folder / "source.png"
        Image.new("RGBA", (80, 80), (10, 20, 30, 40)).save(self.source)

    def request(self, class_name, mode, **overrides):
        model = write_model(self.folder / class_name, class_name)
        return {
            "mode": mode,
            "model": model,
            "prompt": "Synthetic shapes" if class_name != "StableVideoDiffusionPipeline" else "",
            "image": self.source,
            "output": self.folder / "video % sample.mp4",
            "width": 64,
            "height": 64,
            "frames": 5,
            "fps": 9,
            "steps": 3,
            "seed": 42,
            **overrides,
        }

    def test_allowlisted_classes_send_their_specific_inference_arguments(self):
        for class_name, mode in (
            ("WanPipeline", "txt2vid"),
            ("WanImageToVideoPipeline", "img2vid"),
            ("CogVideoXPipeline", "txt2vid"),
            ("CogVideoXImageToVideoPipeline", "img2vid"),
            ("StableVideoDiffusionPipeline", "img2vid"),
        ):
            with self.subTest(class_name=class_name):
                request = self.request(class_name, mode)
                modules, constructor, pipeline, _ = fake_runtime(class_name)
                progress = Mock()
                with patch.dict(sys.modules, modules):
                    result = video._infer(video._options(request), progress, threading.Event())

                self.assertEqual(len(result), 5)
                constructor.assert_called_once_with(
                    str(request["model"]),
                    torch_dtype="float32",
                    local_files_only=True,
                    use_safetensors=True,
                )
                modules["torch"].Generator.assert_called_once_with(device="cpu")
                modules["torch"].Generator.return_value.manual_seed.assert_called_once_with(42)
                pipeline.to.assert_called_once_with("cpu")
                arguments = pipeline.call_args.kwargs
                self.assertEqual(arguments["num_frames"], 5)
                self.assertEqual(arguments["width"], 64)
                self.assertEqual(arguments["num_inference_steps"], 3)
                if mode == "img2vid":
                    self.assertEqual(arguments["image"].mode, "RGB")
                else:
                    self.assertNotIn("image", arguments)

                if class_name == "StableVideoDiffusionPipeline":
                    self.assertNotIn("prompt", arguments)
                    self.assertNotIn("negative_prompt", arguments)
                    self.assertEqual(arguments["fps"], 9)
                    self.assertEqual(arguments["decode_chunk_size"], 4)
                else:
                    self.assertEqual(arguments["prompt"], "Synthetic shapes")
                percentages = [call.args[0] for call in progress.call_args_list]
                self.assertEqual(percentages, sorted(percentages))
                self.assertEqual(percentages[-1], 80)

    def test_rocm_sequential_offload_keeps_wan_vae_in_float32(self):
        class_name = "WanPipeline"
        request = self.request(class_name, "txt2vid", device="rocm", offload="sequential")
        modules, constructor, pipeline, vae_loader = fake_runtime(class_name, hip="6.3")
        with patch.dict(sys.modules, modules):
            video._infer(video._options(request), Mock(), threading.Event())
        vae_loader.assert_called_once_with(
            str(request["model"] / "vae"),
            torch_dtype="float32",
            local_files_only=True,
            use_safetensors=True,
        )
        self.assertIs(constructor.call_args.kwargs["vae"], vae_loader.return_value)
        self.assertEqual(constructor.call_args.kwargs["torch_dtype"], "bfloat16")
        pipeline.enable_sequential_cpu_offload.assert_called_once()
        pipeline.to.assert_not_called()

    def test_cancellation_during_denoising_does_not_export(self):
        class_name = "CogVideoXPipeline"
        request = self.request(class_name, "txt2vid")
        modules, _, _, _ = fake_runtime(class_name)
        cancel = threading.Event()

        def progress(percent, message):
            if message.startswith("Step 1"):
                cancel.set()

        with (
            patch.dict(sys.modules, modules),
            patch.object(video, "_encoder"),
            patch.object(video, "_export") as export,
            self.assertRaises(CancelledError),
        ):
            video.generate(request, progress, cancel)
        export.assert_not_called()
        self.assertFalse(request["output"].exists())


@unittest.skipUnless(
    Image is not None and shutil.which("ffmpeg") and shutil.which("ffprobe"),
    "Pillow, FFmpeg, and FFprobe are required for encoder tests",
)
class VideoExportTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.folder = Path(workspace.name)
        try:
            self.executable = video._encoder()
        except video.VideoError as exc:
            self.skipTest(str(exc))
        self.model = write_model(self.folder / "model", "CogVideoXPipeline")
        self.request = {
            "mode": "txt2vid",
            "model": self.model,
            "prompt": "Colored test frames",
            "width": 64,
            "height": 64,
            "frames": 5,
            "fps": 9,
            "steps": 2,
            "output": self.folder / "clip with % and ;.mp4",
        }

    def test_generate_writes_decodable_silent_h264_mp4(self):
        modules, _, _, _ = fake_runtime("CogVideoXPipeline")
        progress = Mock()
        with patch.dict(sys.modules, modules):
            output = video.generate(self.request, progress, threading.Event())
        self.assertEqual(output, str(self.request["output"]))
        self.assertEqual(progress.call_args.args[0], 100)
        inspected = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,codec_type,width,height,r_frame_rate,nb_read_frames",
                "-of",
                "json",
                output,
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(
            json.loads(inspected.stdout)["streams"],
            [
                {
                    "codec_name": "h264",
                    "codec_type": "video",
                    "width": 64,
                    "height": 64,
                    "r_frame_rate": "9/1",
                    "nb_read_frames": "5",
                }
            ],
        )
        self.assertEqual(list(self.folder.glob(".visualgendock-*")), [])

    def test_destination_created_during_encoding_is_preserved(self):
        modules, _, _, _ = fake_runtime("CogVideoXPipeline")

        def progress(percent, _message):
            if percent == 94:
                self.request["output"].write_bytes(b"another job wrote this")

        with patch.dict(sys.modules, modules), self.assertRaises(FileExistsError):
            video.generate(self.request, progress, threading.Event())
        self.assertEqual(self.request["output"].read_bytes(), b"another job wrote this")
        self.assertEqual(list(self.folder.glob(".visualgendock-*")), [])

    def test_cancel_stops_active_encoder_and_removes_temporary_files(self):
        started = threading.Event()
        cancel = threading.Event()
        processes = []
        original_popen = subprocess.Popen

        def record_encoder(arguments, **kwargs):
            if "-framerate" not in arguments:
                return original_popen(arguments, **kwargs)
            process = original_popen([arguments[0], "-re", *arguments[1:]], **kwargs)
            processes.append(process)
            started.set()
            return process

        frames = [Image.new("RGB", (64, 64)) for _ in range(5)]
        options = video._options({**self.request, "fps": 1})
        with (
            patch.object(video.subprocess, "Popen", side_effect=record_encoder),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            job = pool.submit(video._export, options, frames, self.executable, Mock(), cancel)
            try:
                self.assertTrue(started.wait(3), "FFmpeg did not start")
            finally:
                cancel.set()
            with self.assertRaises(CancelledError):
                job.result(timeout=5)
        self.assertIsNotNone(processes[0].poll())
        self.assertFalse(self.request["output"].exists())
        self.assertEqual(list(self.folder.glob(".visualgendock-*")), [])
