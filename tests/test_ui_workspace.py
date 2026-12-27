import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import (
    Q_ARG,
    QCoreApplication,
    QEvent,
    QMetaObject,
    QObject,
    Qt,
    QUrl,
    qInstallMessageHandler,
)
from PySide6.QtGui import QColor, QGuiApplication, QImage
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuickControls2 import QQuickStyle

from visualgendock import hardware, images, video
from visualgendock.app import Workspace
from visualgendock.jobs import JobQueue

REPOSITORY = Path(__file__).resolve().parents[1]


class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QT_QUICK_BACKEND", "software")
        cls.qt = QGuiApplication.instance() or QGuiApplication([])
        QQuickStyle.setStyle("Fusion")

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="visualgendock-test-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.queue = JobQueue()
        self.workspace = Workspace(self.directory / "workspace", self.queue)
        self.addCleanup(self.workspace.shutdown)
        self.models = self.directory / "models"
        self.models.mkdir()
        self.image_model = self.make_model("Image test fixture", "StableDiffusionPipeline")
        self.video_model = self.make_model("Video test fixture", "StableVideoDiffusionPipeline")
        self.workspace.setModelRoot(QUrl.fromLocalFile(str(self.models)))
        self.wait_until(lambda: not self.workspace.scanning)

    def make_model(self, display_name, pipeline):
        directory = self.models / display_name
        directory.mkdir()
        if pipeline == "StableDiffusionPipeline":
            weighted = {
                "vae": ("diffusers", "AutoencoderKL"),
                "text_encoder": ("transformers", "CLIPTextModel"),
                "unet": ("diffusers", "UNet2DConditionModel"),
            }
            configuration = {
                "tokenizer": (
                    "transformers",
                    "CLIPTokenizer",
                    ("vocab.json", "merges.txt"),
                ),
                "scheduler": ("diffusers", "DDIMScheduler", ("scheduler_config.json",)),
            }
        else:
            weighted = {
                "vae": ("diffusers", "AutoencoderKLTemporalDecoder"),
                "image_encoder": ("transformers", "CLIPVisionModelWithProjection"),
                "unet": ("diffusers", "UNetSpatioTemporalConditionModel"),
            }
            configuration = {
                "feature_extractor": (
                    "transformers",
                    "CLIPImageProcessor",
                    ("preprocessor_config.json",),
                ),
                "scheduler": (
                    "diffusers",
                    "EulerDiscreteScheduler",
                    ("scheduler_config.json",),
                ),
            }
        index = {"_class_name": pipeline, **weighted}
        header = b'{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        for name in weighted:
            component = directory / name
            component.mkdir()
            (component / "config.json").write_text("{}", encoding="utf-8")
            (component / "model.safetensors").write_bytes(
                len(header).to_bytes(8, "little") + header + bytes(4)
            )
        for name, (library, component_class, filenames) in configuration.items():
            index[name] = (library, component_class)
            component = directory / name
            component.mkdir()
            for filename in filenames:
                (component / filename).write_text("{}", encoding="utf-8")
        (directory / "model_index.json").write_text(
            json.dumps(index),
            encoding="utf-8",
        )
        return directory

    def wait_until(self, finished):
        deadline = time.monotonic() + 4
        while not finished() and time.monotonic() < deadline:
            self.qt.processEvents()
            self.workspace._poll_jobs()
            time.sleep(0.01)
        self.assertTrue(finished())

    def image_form(self):
        return {
            "mode": "txt2img",
            "model": str(self.image_model),
            "prompt": "Local test image",
            "negative_prompt": "",
            "width": 512,
            "height": 512,
            "steps": 1,
            "seed": "",
            "guidance_scale": 7.5,
        }

    def test_discovery_and_local_preferences(self):
        self.assertEqual(len(self.workspace.models), 2)
        by_family = {entry["family"]: entry for entry in self.workspace.models}
        self.assertIn("txt2img", by_family["sd"]["modes"])
        self.assertEqual(by_family["stable-video-diffusion"]["modes"], ["img2vid"])

        folder = self.directory / "renders"
        folder.mkdir()
        self.workspace.setTheme("light")
        self.assertTrue(self.workspace.wallpaperMotion)
        self.workspace.setWallpaperMotion(False)
        self.workspace.setOutputRoot(QUrl.fromLocalFile(str(folder)))
        self.workspace.setModelRoot(QUrl("https://example.invalid/models"))
        self.assertTrue(self.workspace.noticeError)

        self.workspace.shutdown()
        reopened = Workspace(self.directory / "workspace")
        self.addCleanup(reopened.shutdown)
        self.assertEqual(reopened.theme, "light")
        self.assertFalse(reopened.wallpaperMotion)
        self.assertEqual(reopened.outputRoot, str(folder))
        self.assertEqual(reopened.modelRoot, str(self.models))

    def test_requires_supported_mode_local_input_and_valid_seed(self):
        form = self.image_form()
        self.assertEqual(self.workspace.submit({**form, "mode": "txt2vid"}), "")
        self.assertIn("model", self.workspace.notice)
        self.assertEqual(self.workspace.submit({**form, "mode": "inpaint"}), "")
        self.assertIn("input image", self.workspace.notice)
        self.assertEqual(self.workspace.submit({**form, "seed": str(2**63)}), "")
        self.assertIn("63-bit", self.workspace.notice)
        form.update(model=str(self.video_model), mode="img2vid", seed=str(2**32))
        self.assertEqual(self.workspace.submit(form), "")
        self.assertIn("32-bit", self.workspace.notice)
        self.assertEqual(self.queue.snapshot(), [])

    def test_cancels_a_running_job_and_persists_terminal_state(self):
        entered = threading.Event()

        def cancellable(request, progress, cancel):
            progress(35, "Denoising")
            entered.set()
            if not cancel.wait(4):
                raise RuntimeError("The fixture was never cancelled")
            raise CancelledError

        with patch.object(images, "generate", cancellable):
            job_id = self.workspace.submit(self.image_form())
            self.assertTrue(entered.wait(4))
            self.workspace._poll_jobs()
            self.assertEqual(self.workspace.activeJobs[0]["progress"], 35)
            self.workspace.cancel(job_id)

            # Closing between timer ticks must still save the terminal state.
            self.workspace.shutdown()

        reopened = Workspace(self.directory / "workspace")
        self.addCleanup(reopened.shutdown)
        self.assertEqual(reopened.history[0]["id"], job_id)
        self.assertEqual(reopened.history[0]["status"], "cancelled")
        self.assertEqual(reopened.assets, [])

    def test_reports_failed_jobs(self):
        with patch.object(images, "generate", side_effect=RuntimeError("Fixture cannot load")):
            job_id = self.workspace.submit(self.image_form())
            self.wait_until(lambda: bool(self.workspace.history))
        self.assertEqual(self.workspace.history[0]["id"], job_id)
        self.assertEqual(self.workspace.history[0]["status"], "failed")
        self.assertIn("Fixture cannot load", self.workspace.notice)
        self.assertTrue(self.workspace.noticeError)
        self.assertEqual(self.workspace.assets, [])

    def test_successful_job_gallery_export_and_populated_qml(self):
        seen = {}
        video_request = {}

        resources = {
            "cpu": "Fixture CPU",
            "cpu_threads": 4,
            "ram_total": 16 * 1024**3,
            "ram_available": 8 * 1024**3,
            "recommended_device": "cuda",
            "devices": [
                {
                    "kind": "rocm",
                    "name": "Fixture GPU",
                    "vram_total": 4 * 1024**3,
                    "vram_free": None,
                    "usable": True,
                }
            ],
            "ffmpeg": False,
        }
        with patch.object(hardware, "detect", return_value=resources):
            self.workspace.refreshResources()
            self.wait_until(lambda: not self.workspace.probing)
        self.assertEqual(self.workspace.resources, resources)

        def generate(request, progress, cancel):
            seen.update(request)
            image = QImage(32, 24, QImage.Format.Format_RGB32)
            image.fill(QColor("#493aaa"))
            self.assertTrue(image.save(request["output"]))
            return request["output"]

        def inspect_video(request, progress, cancel):
            video_request.update(request)
            raise CancelledError

        warnings = []

        def check_message(_kind, context, message):
            if "QML" in message or ".qml" in message or ".qml" in (context.file or ""):
                warnings.append(message)

        previous = qInstallMessageHandler(check_message)
        engine = QQmlApplicationEngine()
        try:
            engine.rootContext().setContextProperty("studioBackend", self.workspace)
            file = REPOSITORY / "src" / "visualgendock" / "qml" / "Main.qml"
            engine.load(QUrl.fromLocalFile(str(file)))
            self.assertEqual(len(engine.rootObjects()), 1)
            root = engine.rootObjects()[0]
            page_item = root.findChild(QObject, "studioPage")
            wallpaper_loader = page_item.findChild(QObject, "wallpaperLoader")
            wallpaper = wallpaper_loader.property("item")
            self.assertIsNotNone(wallpaper)
            self.assertTrue(wallpaper.property("animated"))
            self.workspace.setWallpaperMotion(False)
            self.qt.processEvents()
            self.assertFalse(wallpaper.property("playing"))
            self.assertFalse(wallpaper.property("animated"))
            self.workspace.setTheme("light")
            self.workspace.setWallpaperMotion(True)
            self.qt.processEvents()
            self.assertTrue(wallpaper.property("animated"))
            self.assertTrue(root.setProperty("page", 1))
            self.wait_until(lambda: wallpaper_loader.property("item") is None)
            self.assertTrue(root.setProperty("page", 0))
            self.wait_until(lambda: wallpaper_loader.property("item") is not None)
            prompt = page_item.findChild(QObject, "generationPrompt")
            self.assertTrue(prompt.setProperty("text", self.image_form()["prompt"]))
            with patch.object(images, "generate", generate):
                self.assertTrue(
                    QMetaObject.invokeMethod(
                        page_item, "queueGeneration", Qt.ConnectionType.DirectConnection
                    )
                )
                self.wait_until(lambda: bool(self.workspace.assets))
            self.wait_until(lambda: wallpaper_loader.property("item") is None)
            self.assertTrue(
                QMetaObject.invokeMethod(
                    page_item,
                    "selectModel",
                    Qt.ConnectionType.DirectConnection,
                    Q_ARG("QVariant", str(self.video_model)),
                    Q_ARG("QVariant", "img2vid"),
                )
            )
            self.qt.processEvents()
            self.assertEqual(page_item.property("family"), "stable-video-diffusion")
            self.assertTrue(page_item.setProperty("imagePath", self.workspace.assets[0]["output"]))
            with patch.object(video, "generate", inspect_video):
                self.assertTrue(
                    QMetaObject.invokeMethod(
                        page_item, "queueGeneration", Qt.ConnectionType.DirectConnection
                    )
                )
                self.wait_until(lambda: len(self.workspace.history) == 2)
            for page in range(5):
                self.assertTrue(root.setProperty("page", page))
                self.qt.processEvents()
        finally:
            engine.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            qInstallMessageHandler(previous)
        self.assertEqual(warnings, [])

        asset = self.workspace.assets[0]
        job_id = asset["id"]
        self.assertEqual(video_request["prompt"], "")
        self.assertEqual(video_request["image"], asset["output"])
        self.assertEqual(video_request["offload"], "auto")
        self.assertEqual((video_request["width"], video_request["height"]), (1024, 576))
        self.assertEqual((video_request["frames"], video_request["fps"]), (14, 7))
        self.assertEqual(seen["seed"], -1)
        self.assertEqual(seen["model"], str(self.image_model))
        self.assertEqual(seen["width"], 512)
        self.assertEqual(asset["media_kind"], "image")
        self.assertTrue(QUrl(asset["url"]).isLocalFile())

        export = self.directory / "export.png"
        self.workspace.exportAsset(job_id, QUrl.fromLocalFile(str(export)))
        self.wait_until(lambda: not self.workspace.exporting)
        original = Path(asset["output"]).read_bytes()
        self.assertEqual(export.read_bytes(), original)
        self.workspace.exportAsset(job_id, QUrl.fromLocalFile(str(export)))
        self.assertTrue(self.workspace.noticeError)
        self.assertEqual(export.read_bytes(), original)

        self.workspace.shutdown()
        reopened = Workspace(self.directory / "workspace")
        self.addCleanup(reopened.shutdown)
        self.assertEqual([job["status"] for job in reopened.history], ["cancelled", "succeeded"])
        self.assertEqual(reopened.assets[0]["id"], job_id)

    def test_smoke_command_uses_temporary_preferences(self):
        environment = dict(
            os.environ,
            PYTHONPATH=str(REPOSITORY / "src"),
            XDG_DATA_HOME=str(self.directory / "isolated-app-data"),
            QT_QPA_PLATFORM="offscreen",
            QT_QUICK_BACKEND="software",
        )
        result = subprocess.run(
            [sys.executable, "-m", "visualgendock", "--smoke-test"],
            cwd=REPOSITORY,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("QML smoke test passed", result.stdout)
        self.assertFalse(Path(environment["XDG_DATA_HOME"]).exists())


if __name__ == "__main__":
    unittest.main()
