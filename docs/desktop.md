# Desktop workspace

VisualGenDock runs with Python 3.11 or newer and PySide6 6.8 or newer. Qt Quick Controls, Qt Multimedia and a supported graphical environment are included with the standard PySide6 installation. Linux is the verified desktop target. FFmpeg on `PATH` is required for video generation.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m visualgendock
```

With PySide6 installed, you can run from a checkout using `PYTHONPATH=src python3 -m visualgendock`. Install the PyTorch build for your device and use `python -m pip install '.[inference]'` for the optional generation runtime. Supply the model weights, tokenizers and configuration in local folders. Read the [image](images.md) and [video](video.md) documentation for the supported pipeline variants and runtime requirements.

## Generate and export

1. In **Library**, choose a local folder. Search by file name, family or path, or filter by type. **Use in Studio** selects a compatible generation mode. Standalone checkpoints that need a local configuration are listed in the library.
2. In **Studio**, choose the model and mode. Fill in the prompt and the required source image or mask. Stable Video Diffusion uses an input image and its prompt fields are hidden. Adjust dimensions, steps, seed and the available advanced options. Leave the seed blank for a random one. CPU offload makes compatible GPU jobs use less VRAM during generation. Video controls also provide automatic and sequential offload.
3. Select **Queue generation** or press **Ctrl+Enter**. The queue shows each active job and accepts cancellation. The most recent completed file opens in the Studio preview. In **Gallery**, select an image or video to preview it and export a copy. Choose a new filename with the output's original extension.
4. Review completed, failed and cancelled jobs in **History**. Expand a job to view its prompt, model and error or file path. **Settings** provides the output folder, appearance and detected CPU, RAM, accelerators and FFmpeg availability.

The empty Studio preview displays an animated light pattern in both themes. The pattern has separate background, wave and glow layers. Motion pauses while generation is active or the window is inactive. Use **Animate the empty preview** in **Settings** to keep it still.

The application saves PNG images and MP4 videos. It stores settings and terminal job records in `studio.sqlite3` in the Qt application-local data directory. On a typical Linux system this is `~/.local/share/VisualGenDock/VisualGenDock/`. Qt honors `XDG_DATA_HOME` when it is configured. The initial output directory is `outputs/` within the same application data directory. Job history contains prompts, model paths, file paths and error messages. Outputs and history are local. They are stored as ordinary files and can be read by accounts with filesystem access.

Jobs run one at a time in the desktop process. Cancellation takes effect at the backend's next cancellation point. Closing the window requests cancellation and gives the backend time to stop and record the final states. Export refuses an existing destination. Gallery entries require a still-accessible generated file, and the history record remains available after that file is moved or deleted. Video preview uses the codecs available through Qt Multimedia.

## Verify

```sh
PYTHONPATH=src python3 -m unittest discover -s tests
QT_QPA_PLATFORM=offscreen QT_QUICK_BACKEND=software PYTHONPATH=src python3 -m visualgendock --smoke-test
```

The smoke test opens all five QML pages, switches appearance, checks a compact window layout, pauses preview motion and exits. It uses a temporary data directory and does not load generation models, scan the configured local folders or probe hardware. Desktop integration tests exercise local fixture discovery, the transition from the empty preview to a generated image, queue cancellation, history persistence, gallery rendering and exclusive export. They use temporary files and do not require a GPU or production model weights.
