# Local image generation

VisualGenDock uses Diffusers to render one image at a time from local model
weights. Start the desktop with `PYTHONPATH=src python3 -m visualgendock`
from a source checkout, open **Library**, and scan a folder containing models.
Select a model and generation mode in **Studio**.

## Models and modes

| Family | Diffusers pipeline classes | Modes |
| --- | --- | --- |
| Stable Diffusion | `StableDiffusionPipeline`, `StableDiffusionImg2ImgPipeline`, `StableDiffusionInpaintPipeline` | Text to image, image to image, inpainting |
| Stable Diffusion XL | `StableDiffusionXLPipeline`, `StableDiffusionXLImg2ImgPipeline`, `StableDiffusionXLInpaintPipeline` | Text to image, image to image, inpainting |
| FLUX.1 | `FluxPipeline`, `FluxImg2ImgPipeline`, `FluxInpaintPipeline` | Text to image, image to image, inpainting |

A nine-channel SD or SDXL model is limited to inpainting. An SDXL refiner
configuration with only the second text encoder is limited to image to image.
FLUX can use a negative prompt when the installed pipeline exposes true
classifier-free guidance for that mode. VisualGenDock uses a true guidance
scale of `2.0` in that case.

### Diffusers directories

Place a compatible local model under the library folder. Each pipeline
directory needs `model_index.json`, local component configurations, local
tokenizer assets, and SafeTensors weights for each weighted component. The
shard indexes and every referenced shard must be present. Import normal
Diffusers component filenames such as `diffusion_pytorch_model.safetensors`
and `model.safetensors`. A directory with weights available only under a
named precision variant may need to be exported in the standard layout.

The registry inspects file headers and configurations without importing
PyTorch or reading tensor payloads. It accepts only supported built-in
pipeline and component classes. Model folders must contain ordinary files.
Copy snapshots that use links, such as a Hugging Face cache snapshot, into an
ordinary directory before scanning. Python modules, custom-code mappings,
pickle formats, and shard paths outside the component are rejected. Loading
uses local-only and SafeTensors settings. Import models and tokenizers from
sources you trust.

### Single-file checkpoints

A compatible SD, SDXL, or FLUX SafeTensors checkpoint needs a matching local
Diffusers configuration. Use one of these layouts:

- `portrait.safetensors` next to `portrait.diffusers/model_index.json`
- `portrait.safetensors` next to `diffusers-config/model_index.json`
- A local folder passed as the Python request's `config` value

The configuration needs its component configurations and tokenizer files.
FLUX single-file checkpoints also require local text encoder and VAE weights
in that folder. An SD configuration that declares a safety checker requires
its local weights and processor assets. The registry lists standalone
checkpoints without an eligible config as `checkpoint`, with no generation
modes.

### LoRA and VAE

Use one compatible LoRA SafeTensors adapter per job and set its scale with
`lora_scale`. LoRA inference requires PEFT. The registry recognizes common
LoRA keys and includes an architecture when the file declares one. The adapter
needs to match the selected model's family and layer layout.

Use a local AutoencoderKL Diffusers directory or a compatible SafeTensors VAE
file. A single-file VAE uses the selected pipeline's local VAE configuration.

## Python usage

Install dependencies appropriate for your hardware. For a source install with
standard PyPI distributions, run:

```sh
python3 -m pip install '.[inference]'
```

Install a compatible CUDA or ROCm PyTorch build for GPU use. Inference falls
back to CPU FP32 when PyTorch has no usable accelerator. GPU inference uses
FP16, or BF16 for compatible FLUX hardware. Set `offload` to enable
Accelerate's model CPU offload on a GPU. The VAE uses tiled processing at
1024 pixels or above where the pipeline supports it. CPU inference on
large models can be slow and requires enough system memory.

```sh
PYTHONPATH=src python3 - <<'PY'
from threading import Event
from visualgendock.images import generate

path = generate(
    {
        "mode": "txt2img",
        "model": "models/sd-local",
        "prompt": "A tidal pool in early morning light",
        "width": 512,
        "height": 512,
        "steps": 25,
        "seed": 42,
        "output": "tidal-pool.png",
    },
    lambda percent, message: print(percent, message),
    Event(),
)
print(path)
PY
```

Image-to-image takes an `image` path. Inpainting also takes a `mask` path,
with white marking pixels to repaint and black marking pixels to retain. The
inputs are resized to the requested resolution. Supported input formats are
PNG, JPEG, WebP, TIFF, and BMP, with one frame and at most 4,096 × 4,096
pixels in total.

Dimensions must be 64 to 4096 and divisible by 8, or by 16 for FLUX. Steps are
1 to 150. A seed of `-1` chooses a random seed, and explicit seeds may range
from `0` through `2**63 - 1`. Set `strength` for image-to-image and
inpainting, up to `1.0`. The strength and step count must schedule at least
one denoising step. Optional `guidance_scale` accepts `0` through `30`,
and optional `lora_scale` accepts `0` through `2`.

Progress is reported when loading starts, after each denoising step, and when
the PNG is saved. Set the cancellation event to interrupt between these
stages and at the next denoising callback. An active model load finishes before
cancellation is observed. The destination must be a new `.png` in an existing
directory. The finished PNG is published atomically on a local filesystem
that supports hard links.

The PNG's `visualgendock` text entry contains the prompt, negative prompt,
actual seed, generation settings, and local model and adapter basenames.
Absolute source paths are omitted. Differences in model files, runtime,
hardware, or precision can affect reproducibility.

## Tests

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_images*.py'
```

The default tests exercise SafeTensors validation, file discovery, loader
arguments, output, progress, and cancellation with local fixtures. To run the
optional real Diffusers integration test in an inference environment:

```sh
VGEN_INFERENCE_TESTS=1 HF_HUB_OFFLINE=1 PYTHONPATH=src \
  python3 -m unittest discover -s tests -p test_images_inference.py
```

The integration test creates its own small Stable Diffusion weights and
tokenizer, then renders each image mode on CPU. A separate end-to-end test
with production SDXL or FLUX weights is outside this test's coverage.

See the upstream [Diffusers single-file loading guide](https://huggingface.co/docs/diffusers/api/loaders/single_file),
[FLUX pipeline reference](https://huggingface.co/docs/diffusers/api/pipelines/flux), and
[SafeTensors file format](https://github.com/huggingface/safetensors#format).
