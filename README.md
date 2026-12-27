# VisualGenDock

**0.1.0 · GPL-3.0-only · local development preview**

Browse local models, prepare image or video jobs, inspect the queue and export completed work. Start the desktop without a GPU or an inference stack. Generation requires a compatible local model and runtime.

## Build and run on Linux

Use Python 3.11+ with a graphical Qt environment. Install FFmpeg on the host for video output. In a clean checkout:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m visualgendock
```

For generation, install a PyTorch build compatible with your hardware, then run `python -m pip install '.[inference]'` in the same environment. This optional step installs software dependencies, which can be large. It does not install model weights. For development with distro-provided PySide6, use `PYTHONPATH=src python3 -m visualgendock` directly.

## First generation

1. Open the model library and select a folder you trust. Review the detected family and available files.
2. Select an image or video mode. Supply a local input image and mask when the selected mode requires them.
3. Choose the output location, enter a prompt and start a job. Check errors and progress in the queue. Export an existing result to a new filename.

Discovery and inference are separate. A SafeTensors file alone may lack the architecture, tokenizer or configuration needed by the selected backend. The app does not download weights for you. Keep model terms, permissions for input media and available memory in mind. Job history and outputs can reveal prompts and paths.

[Image support](docs/images.md) · [Video, hardware and queue](docs/video.md) · [Desktop and local history](docs/desktop.md)

## Verify

```sh
python -m pip install "pillow>=13"
python -m unittest discover -s tests -v
QT_QPA_PLATFORM=offscreen QT_QUICK_BACKEND=software python -m visualgendock --smoke-test
```

With the optional inference packages installed, exercise the three image
modes on a small locally initialized CPU model:

```sh
VGEN_INFERENCE_TESTS=1 HF_HUB_OFFLINE=1 python -m unittest discover -s tests -p test_images_inference.py
```

The [Pillow advisory](SECURITY.md) is still open. Review it before using the optional stack.
See [CI](.github/workflows/ci.yml) for the clean build and dependency checks.

## Project information

[Roadmap](ROADMAP.md) · [Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Community](CODE_OF_CONDUCT.md)

SPDX-License-Identifier: GPL-3.0-only

The project is distributed under the [full GPL-3.0-only license](LICENSE). See [third-party notices](docs/THIRD_PARTY.md) for dependency terms.
