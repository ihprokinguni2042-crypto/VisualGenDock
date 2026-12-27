# VisualGenDock 0.1.0 · Local verification

## Scope

The desktop discovers local assets and exposes image and video workspaces, a serial queue with cancellation, gallery, history and export. Image adapters cover SD, SDXL and compatible FLUX pipelines. Video adapters cover compatible Wan, CogVideoX and Stable Video Diffusion pipelines. The runtime probes available devices and supports offload options.

**Stack** — Python, PySide6, QML, SQLite and FFmpeg, with optional PyTorch and Diffusers.

[Source tree](../) · [Build prerequisites](../README.md) · [Tests](../tests/)

## Build and launch

From this repository root on Linux, with the prerequisites installed:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m visualgendock
```

## Verification

Forty tests passed. The opt-in Diffusers inference test was skipped without the optional inference environment. The packaged desktop and the QML smoke test opened successfully.

SafeTensors header validation, queue and cancellation, simulated model calls, real FFmpeg encoding and FFprobe inspection, QML theme and gallery tests, and a built wheel opened in isolation.

## Known limits

No full diffusion inference or GPU execution was verified. The optional runtime was unavailable. A real local SD 1.5 file was classified as a checkpoint without runnable configuration. Supported families still require matching local configuration, codecs, weights and sufficient memory.

## Next work

- [ ] Run the opt-in real inference suite and maintain tested model, GPU and driver combinations with memory measurements.
- [ ] Add per-family memory estimates, resumable jobs, finer cancellation and additional validated adapters.
- [ ] Expand gallery metadata controls, model diagnostics and accessible keyboard navigation.

## Publication status

Local source preview under [GPL-3.0-only](../LICENSE). The source tree includes
[dependency notices](THIRD_PARTY.md), contribution guidance and a CI workflow.
This record describes local testing. Check the Actions tab for hosted CI and
current dependency audit results. Version 0.1.0 is a development preview.
