# Local video generation

VisualGenDock generates silent H.264 MP4 clips from local Diffusers models. Each model folder needs a supported `model_index.json` and its component configuration, tokenizer or processor assets, and SafeTensors weights. The registry checks the model folder before loading it. Inference uses Diffusers' local-files-only and SafeTensors options.

## Models and settings

| Family | Built-in Diffusers classes | Default size | Frames | Default frames / FPS |
| --- | --- | --- | --- | --- |
| Wan | `WanPipeline` for text and `WanImageToVideoPipeline` for an image | 832 × 480 | 5–257, in increments of 4 | 17 / 16 |
| CogVideoX | `CogVideoXPipeline` for text and `CogVideoXImageToVideoPipeline` for an image | 720 × 480 | 5–49, in increments of 4 | 17 / 8 |
| Stable Video Diffusion | `StableVideoDiffusionPipeline` for an image | 1024 × 576 | 2–25 | 14 / 7 |

Each family uses the pipeline class declared by the selected folder. Choose a resolution and frame count appropriate for the checkpoint. Wan and CogVideoX require dimensions divisible by 16. Stable Video Diffusion requires dimensions divisible by 8 and uses image conditioning only. The application bounds each dimension to 64–2048 pixels, the step count to 1–200, and the frame rate to 1–60. [Wan API](https://huggingface.co/docs/diffusers/v0.35.1/en/api/pipelines/wan), [CogVideoX API](https://huggingface.co/docs/diffusers/v0.35.1/en/api/pipelines/cogvideox), [Stable Video Diffusion API](https://huggingface.co/docs/diffusers/v0.35.1/en/api/pipelines/stable_diffusion/svd)

Image inputs accept still PNG, JPEG, and WebP files up to 16 megapixels. Use a complete video model with its own VAE. Single-file checkpoints, custom pipelines, LoRA, masks, and VAE overrides are outside the video interface.

## Setup and use

1. Install Python 3.11+, a PyTorch 2.5+ build for your CPU, CUDA, or ROCm device, and FFmpeg with the `libx264` encoder. [PyTorch installation selector](https://pytorch.org/get-started/locally/), [FFmpeg downloads](https://ffmpeg.org/download.html)
2. From the repository root, install the optional inference software with `python -m pip install '.[inference]'`. This provides Diffusers 0.35.1+, Accelerate, Pillow, and related libraries.
3. Run `PYTHONPATH=src python3 -m visualgendock`. Choose a model directory in the library and select its text-to-video or image-to-video mode in the studio.

The resource view reports CPU threads and, where the operating system supplies them, total and available RAM. GPU memory values come from PyTorch or the local driver. Linux fallbacks use `nvidia-smi` and AMD DRM sysfs. A driver-reported GPU can appear before a compatible PyTorch runtime is installed. Fields with unavailable data use `null`. On ROCm, PyTorch exposes the GPU through its `cuda` namespace. [PyTorch HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html)

The video backend defaults to CPU when PyTorch cannot access an accelerator. CPU inference uses float32 and can require substantial RAM and time. Automatic offload on a GPU moves one model component at a time. Sequential offload trades speed for lower peak VRAM. GPU Wan inference keeps its VAE in float32. Long clips and large checkpoints can exceed the available memory even with offload. [Diffusers memory optimization](https://huggingface.co/docs/diffusers/v0.35.1/en/optimization/memory)

## Python interface

`video.generate(request, progress, cancel)` returns the absolute path of the saved clip. The request uses `mode`, `model`, and `output`, plus `prompt` for `txt2vid` or `image` for `img2vid`. Wan and CogVideoX can also use `negative_prompt`. Set `width`, `height`, `steps`, `frames`, and `fps` to override defaults. A seed from 0 through 4294967295 selects a repeatable random generator, and `-1` selects a fresh seed. Exact results can vary across hardware and library versions.

The optional `device` field accepts `auto`, `cpu`, `cuda`, or `rocm`. The optional `offload` field accepts `auto`, `model`, `sequential`, or `none`. A boolean maps to model offload when true and no offload when false. The progress callback receives an integer percentage and a message. Pass a `threading.Event` for cooperative cancellation.

```python
from threading import Event

from visualgendock.video import generate

output = generate(
    {
        "mode": "txt2vid",
        "model": "/path/to/local-cogvideox-pipeline",
        "prompt": "Soft clouds drift above a still alpine lake.",
        "width": 720,
        "height": 480,
        "frames": 17,
        "fps": 8,
        "steps": 30,
        "seed": 42,
        "output": "alpine-lake.mp4",
    },
    lambda percent, message: print(f"{percent}% {message}"),
    Event(),
)
print(output)
```

`jobs.JobQueue` runs image and video requests in submission order through one worker. Submit with `submit(request)`, inspect with `get(job_id)` or `snapshot()`, and cancel with `cancel(job_id)`. `close()` requests cancellation and waits for the active job to clean up. The states are `queued`, `running`, `cancelling`, `cancelled`, `succeeded`, and `failed`. A failed record includes its error message.

Cancellation takes effect between pipeline stages, at denoising callbacks, or during encoding. Loading a model and executing a single accelerator step must reach the next checkpoint. Encoding uses temporary files beside the requested output and removes them after completion, error, or cancellation. The completed MP4 is published without replacing an existing path. The output filesystem must support hard links.

## Verification

Run the backend tests from the repository root.

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_video*.py'
```

The tests use synthetic model layouts and frames. They verify input validation, offline loader arguments, ROCm offload dispatch, queue state transitions, and hardware parsing. With Pillow, FFmpeg, and FFprobe installed, they also encode and decode an actual MP4 and verify active-encoder cancellation and output collision handling. Full checkpoint inference requires a separately supplied checkpoint and suitable hardware.
