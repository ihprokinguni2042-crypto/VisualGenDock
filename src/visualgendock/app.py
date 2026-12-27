"""Qt bridge for local model discovery, generation jobs and output files."""

import argparse
import json
import os
import shutil
import sqlite3
import stat
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import (
    Property,
    QCoreApplication,
    QEvent,
    QObject,
    QStandardPaths,
    QTimer,
    QtMsgType,
    QUrl,
    Signal,
    Slot,
    qInstallMessageHandler,
)
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuickControls2 import QQuickStyle

from . import __version__

IMAGE_MODES = {"txt2img", "img2img", "inpaint"}
VIDEO_MODES = {"txt2vid", "img2vid"}
ACTIVE_STATUSES = {"queued", "running", "cancelling"}
TERMINAL_STATUSES = {"succeeded", "failed", "cancelled"}


def _file_path(url):
    if not url.isLocalFile():
        raise ValueError("Choose a local path.")
    path = Path(url.toLocalFile())
    if not path.is_absolute():
        raise ValueError("Choose an absolute local path.")
    return path


def _copy_output(source, destination):
    def open_regular(path, flags):
        descriptor = os.open(
            path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        )
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            os.close(descriptor)
            raise ValueError("The selected output is not a regular file.")
        return descriptor

    created = False
    try:
        with (
            open(source, "rb", opener=open_regular) as original,
            destination.open("xb") as exported,
        ):
            created = True
            shutil.copyfileobj(original, exported)
    except Exception:
        if created:
            destination.unlink(missing_ok=True)
        raise
    return destination.name


class Workspace(QObject):
    modelsChanged = Signal()
    modelRootChanged = Signal()
    outputRootChanged = Signal()
    themeChanged = Signal()
    wallpaperMotionChanged = Signal()
    jobsChanged = Signal()
    historyChanged = Signal()
    resourcesChanged = Signal()
    progressChanged = Signal()
    noticeChanged = Signal()
    workFinished = Signal(str, int, object, str)

    def __init__(self, data_directory, queue=None):
        super().__init__()
        data_directory = Path(data_directory)
        data_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._database = sqlite3.connect(data_directory / "studio.sqlite3", timeout=1)
        self._database.executescript(
            """
            CREATE TABLE IF NOT EXISTS preferences (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS history (id TEXT PRIMARY KEY, record TEXT NOT NULL);
            """
        )
        preferences = dict(self._database.execute("SELECT key, value FROM preferences"))
        self._model_root = preferences.get("model_root", "")
        self._output_root = preferences.get("output_root", str(data_directory / "outputs"))
        self._theme = preferences.get("theme", "dark")
        self._wallpaper_motion = preferences.get("wallpaper_motion", "true") == "true"
        self._records = [
            json.loads(record)
            for (record,) in self._database.execute(
                "SELECT record FROM history ORDER BY rowid DESC"
            )
        ]
        self._record_ids = {entry["id"] for entry in self._records}
        self._assets = self._available_assets()

        self._queue = queue
        self._models = []
        self._jobs = []
        self._resources = {}
        self._scanning = False
        self._probing = False
        self._exporting = False
        self._scan_revision = 0
        self._notice = ""
        self._notice_error = False
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="visualgendock")
        self.workFinished.connect(self._work_finished)

        self._job_timer = QTimer(self, interval=150)
        self._job_timer.timeout.connect(self._poll_jobs)

    def start(self):
        self._job_timer.start()
        self.refreshResources()
        if self._model_root:
            self.scanModels()

    def shutdown(self):
        if self._closed:
            return
        self._job_timer.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)
        try:
            if self._queue is not None:
                self._queue.close()
                self._poll_jobs()
        finally:
            self._closed = True
            self._database.close()

    @Property("QVariantList", notify=modelsChanged)
    def models(self):
        return self._models

    @Property(str, notify=modelRootChanged)
    def modelRoot(self):
        return self._model_root

    @Property(QUrl, notify=modelRootChanged)
    def modelFolderUrl(self):
        return QUrl.fromLocalFile(self._model_root) if self._model_root else QUrl()

    @Property(str, notify=outputRootChanged)
    def outputRoot(self):
        return self._output_root

    @Property(QUrl, notify=outputRootChanged)
    def outputFolderUrl(self):
        return QUrl.fromLocalFile(self._output_root)

    @Property(str, notify=themeChanged)
    def theme(self):
        return self._theme

    @Property(bool, notify=wallpaperMotionChanged)
    def wallpaperMotion(self):
        return self._wallpaper_motion

    @Property("QVariantList", notify=jobsChanged)
    def activeJobs(self):
        return self._jobs

    @Property("QVariantList", notify=historyChanged)
    def history(self):
        return self._records

    @Property("QVariantList", notify=historyChanged)
    def assets(self):
        return self._assets

    @Property("QVariantMap", notify=resourcesChanged)
    def resources(self):
        return self._resources

    @Property(bool, notify=progressChanged)
    def scanning(self):
        return self._scanning

    @Property(bool, notify=progressChanged)
    def probing(self):
        return self._probing

    @Property(bool, notify=progressChanged)
    def exporting(self):
        return self._exporting

    @Property(str, notify=noticeChanged)
    def notice(self):
        return self._notice

    @Property(bool, notify=noticeChanged)
    def noticeError(self):
        return self._notice_error

    def _say(self, message, *, error=False):
        self._notice = message
        self._notice_error = error
        self.noticeChanged.emit()

    @Slot()
    def dismissNotice(self):
        self._say("")

    def _save_preference(self, key, value):
        try:
            with self._database:
                self._database.execute(
                    "INSERT INTO preferences(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )
            return True
        except sqlite3.Error as exc:
            self._say(f"Could not save preference: {exc}", error=True)
            return False

    @Slot(str)
    def setTheme(self, theme):
        if theme in {"dark", "light"} and self._save_preference("theme", theme):
            self._theme = theme
            self.themeChanged.emit()

    @Slot(bool)
    def setWallpaperMotion(self, enabled):
        if enabled == self._wallpaper_motion:
            return
        if self._save_preference("wallpaper_motion", "true" if enabled else "false"):
            self._wallpaper_motion = enabled
            self.wallpaperMotionChanged.emit()

    @Slot(QUrl)
    def setModelRoot(self, url):
        try:
            folder = _file_path(url)
            if not folder.is_dir():
                raise ValueError("The model folder no longer exists.")
        except (ValueError, OSError) as exc:
            self._say(str(exc), error=True)
            return
        if self._save_preference("model_root", str(folder)):
            self._model_root = str(folder)
            self.modelRootChanged.emit()
            self.scanModels()

    @Slot(QUrl)
    def setOutputRoot(self, url):
        try:
            folder = _file_path(url)
            if not folder.is_dir():
                raise ValueError("The output folder no longer exists.")
        except (ValueError, OSError) as exc:
            self._say(str(exc), error=True)
            return
        if self._save_preference("output_root", str(folder)):
            self._output_root = str(folder)
            self.outputRootChanged.emit()

    @Slot(QUrl, result=str)
    def localPath(self, url):
        try:
            return str(_file_path(url))
        except ValueError as exc:
            self._say(str(exc), error=True)
            return ""

    @Slot(str, result=str)
    def fileName(self, path):
        return Path(path).name

    def _run_work(self, operation, revision, action, *args):
        def run():
            try:
                result, error = action(*args), ""
            except Exception as exc:  # noqa: BLE001 - report worker failures on the Qt thread
                result, error = None, str(exc) or type(exc).__name__
            if not self._closed:
                self.workFinished.emit(operation, revision, result, error)

        self._executor.submit(run)

    @Slot()
    def scanModels(self):
        if self._model_root:
            from .models import discover

            self._scan_revision += 1
            self._models = []
            self._scanning = True
            self.modelsChanged.emit()
            self.progressChanged.emit()
            self._run_work("scan", self._scan_revision, discover, self._model_root)

    @Slot()
    def refreshResources(self):
        if not self._probing:
            from .hardware import detect

            self._probing = True
            self.progressChanged.emit()
            self._run_work("resources", 0, detect)

    @Slot(str, int, object, str)
    def _work_finished(self, operation, revision, result, error):
        if self._closed:
            return
        if operation == "scan":
            if revision != self._scan_revision:
                return
            self._scanning = False
            self._models = result or []
            self.modelsChanged.emit()
        elif operation == "resources":
            self._probing = False
            self._resources = result or {}
            self.resourcesChanged.emit()
        elif operation == "export":
            self._exporting = False
            if not error:
                self._say(f"Exported {result}")
        self.progressChanged.emit()
        if error:
            self._say(error, error=True)

    def _request(self, form):
        records = {entry["path"]: entry for entry in self._models}
        model = records.get(form.get("model"))
        mode = form.get("mode")
        if not model or mode not in model.get("modes", []):
            raise ValueError("Select a local model that supports this mode.")
        if mode not in IMAGE_MODES | VIDEO_MODES:
            raise ValueError("Select a supported generation mode.")

        prompt = str(form.get("prompt", "")).strip()
        if not prompt and model["family"] != "stable-video-diffusion":
            raise ValueError("Enter a prompt.")
        seed_text = str(form.get("seed", "")).strip()
        try:
            seed = int(seed_text) if seed_text else -1
        except ValueError as exc:
            raise ValueError("Seed must be a whole number.") from exc
        seed_bits = 32 if mode in VIDEO_MODES else 63
        if not -1 <= seed < 2**seed_bits:
            raise ValueError(f"Seed must be blank, -1, or a nonnegative {seed_bits}-bit integer.")

        request = {
            "mode": mode,
            "model": model["path"],
            "prompt": prompt,
            "negative_prompt": str(form.get("negative_prompt", "")).strip(),
            "width": form["width"],
            "height": form["height"],
            "steps": form["steps"],
            "seed": seed,
        }
        if model.get("config"):
            request["config"] = model["config"]
        if mode in {"img2img", "inpaint", "img2vid"}:
            image = str(form.get("image", ""))
            if not image or not Path(image).is_file():
                raise ValueError("Choose an input image.")
            request["image"] = image
        if mode == "inpaint":
            mask = str(form.get("mask", ""))
            if not mask or not Path(mask).is_file():
                raise ValueError("Choose an inpainting mask.")
            request["mask"] = mask
        if mode in VIDEO_MODES:
            request.update(
                frames=form["frames"],
                fps=form["fps"],
                offload=form.get("offload", "auto"),
            )
        else:
            request["offload"] = bool(form.get("offload", False))
            request["guidance_scale"] = form["guidance_scale"]
            if mode in {"img2img", "inpaint"}:
                request["strength"] = form["strength"]
            for kind in ("lora", "vae"):
                path = form.get(kind)
                if path:
                    entry = records.get(path)
                    if (
                        not entry
                        or entry["kind"] != kind
                        or entry["family"] not in {model["family"], "unknown"}
                    ):
                        raise ValueError(f"Choose a compatible {kind} file.")
                    request[kind] = path
            if request.get("lora"):
                request["lora_scale"] = form["lora_scale"]

        folder = Path(self._output_root)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        suffix = ".mp4" if mode in VIDEO_MODES else ".png"
        request["output"] = str(folder / f"{mode}-{uuid4().hex[:16]}{suffix}")
        return request

    @Slot("QVariantMap", result=str)
    def submit(self, form):
        if self._queue is None:
            return ""
        try:
            job_id = self._queue.submit(self._request(form))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            self._say(f"Could not queue job: {exc}", error=True)
            return ""
        self.dismissNotice()
        self._poll_jobs()
        return job_id

    @Slot(str)
    def cancel(self, job_id):
        if self._queue is not None and self._queue.cancel(job_id):
            self._poll_jobs()

    def _available_assets(self):
        assets = []
        for entry in self._records:
            if entry["status"] != "succeeded" or not entry.get("output"):
                continue
            output = Path(entry["output"])
            if (
                not output.is_symlink()
                and output.is_file()
                and output.suffix.lower() in {".png", ".mp4"}
            ):
                assets.append(
                    {
                        **entry,
                        "file_name": output.name,
                        "url": QUrl.fromLocalFile(str(output)).toString(),
                        "media_kind": "video" if output.suffix.lower() == ".mp4" else "image",
                    }
                )
        return assets

    @Slot()
    def refreshGallery(self):
        self._assets = self._available_assets()
        self.historyChanged.emit()

    @Slot()
    def _poll_jobs(self):
        if self._closed or self._queue is None:
            return
        jobs = self._queue.snapshot()
        active = [job for job in jobs if job["status"] in ACTIVE_STATUSES]
        if active != self._jobs:
            self._jobs = active
            self.jobsChanged.emit()
        finished = [
            job
            for job in reversed(jobs)
            if job["status"] in TERMINAL_STATUSES and job["id"] not in self._record_ids
        ]
        if finished:
            finished.sort(key=lambda job: job.get("finished_at") or "")
            try:
                with self._database:
                    self._database.executemany(
                        "INSERT OR IGNORE INTO history(id, record) VALUES(?, ?)",
                        [(job["id"], json.dumps(job)) for job in finished],
                    )
            except sqlite3.Error as exc:
                self._say(f"Could not save job history: {exc}", error=True)
                return
            self._record_ids.update(job["id"] for job in finished)
            self._records = finished[::-1] + self._records
            self.refreshGallery()
            latest = finished[-1]
            if latest["status"] == "failed":
                self._say(latest.get("error") or "Generation failed. See History.", error=True)

    @Slot(str, QUrl)
    def exportAsset(self, job_id, url):
        if self._exporting:
            return
        try:
            asset = next((entry for entry in self._assets if entry["id"] == job_id), None)
            if not asset:
                raise ValueError("The selected output is unavailable.")
            source = Path(asset["output"])
            destination = _file_path(url)
            if destination.suffix.lower() != source.suffix.lower():
                raise ValueError(f"Use the {source.suffix} file extension.")
            if destination.exists():
                raise ValueError("An export with that name already exists.")
        except (ValueError, OSError) as exc:
            self._say(str(exc), error=True)
            return
        self._exporting = True
        self.progressChanged.emit()
        self._run_work("export", 0, _copy_output, source, destination)

    @Slot()
    def openOutputFolder(self):
        folder = Path(self._output_root)
        try:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
                raise OSError("Could not open the output folder.")
        except OSError as exc:
            self._say(str(exc), error=True)


def _run_desktop(smoke, data_directory=None):
    application = QGuiApplication(sys.argv[:1])
    application.setApplicationName("VisualGenDock")
    application.setOrganizationName("VisualGenDock")
    application.setApplicationVersion(__version__)
    QQuickStyle.setStyle("Fusion")

    if data_directory is None:
        data_directory = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppLocalDataLocation
        )
        if not data_directory:
            print("Qt could not locate an application data directory.", file=sys.stderr)
            return 1
    if smoke:
        queue = None
    else:
        from .jobs import JobQueue

        queue = JobQueue()

    warnings = []

    def qt_message(kind, context, message):
        sys.stderr.write(message + "\n")
        if kind in {QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg} and (
            ".qml" in message or "QML" in message or ".qml" in (context.file or "")
        ):
            warnings.append(message)

    previous_handler = qInstallMessageHandler(qt_message) if smoke else None
    try:
        workspace = Workspace(data_directory, queue)
    except (sqlite3.Error, OSError) as exc:
        if queue is not None:
            queue.close(wait=False)
        if smoke:
            qInstallMessageHandler(previous_handler)
        print(f"Could not open the workspace: {exc}", file=sys.stderr)
        return 1

    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("studioBackend", workspace)
    engine.load(QUrl.fromLocalFile(str(Path(__file__).with_name("qml") / "Main.qml")))
    try:
        if not engine.rootObjects():
            return 1
        if smoke:
            window = engine.rootObjects()[0]
            for page in range(1, 5):
                QTimer.singleShot(page * 45, lambda page=page: window.setProperty("page", page))
            QTimer.singleShot(225, lambda: workspace.setTheme("light"))
            QTimer.singleShot(260, lambda: window.setProperty("width", 850))
            QTimer.singleShot(295, lambda: window.setProperty("page", 0))
            QTimer.singleShot(350, lambda: workspace.setWallpaperMotion(False))
            QTimer.singleShot(500, application.quit)
        else:
            workspace.start()
        result = application.exec()
    finally:
        engine.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        workspace.shutdown()
        if smoke:
            qInstallMessageHandler(previous_handler)
    if smoke and not result:
        if warnings:
            return 1
        print("VisualGenDock QML smoke test passed.")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="VisualGenDock local generation workspace")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Load and check the QML interface, then exit",
    )
    arguments = parser.parse_args(argv)
    if arguments.smoke_test:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QT_QUICK_BACKEND", "software")
        with tempfile.TemporaryDirectory(prefix="visualgendock-smoke-") as data_directory:
            return _run_desktop(True, data_directory)
    return _run_desktop(False)
