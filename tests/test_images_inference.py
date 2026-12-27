"""Opt-in, entirely local Diffusers inference against a tiny generated SD pipeline."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from threading import Event

from PIL import Image

from visualgendock import images, models


@unittest.skipUnless(
    os.environ.get("VGEN_INFERENCE_TESTS") == "1",
    "set VGEN_INFERENCE_TESTS=1 in an environment with local inference dependencies",
)
class LocalDiffusersImageTests(unittest.TestCase):
    def test_tiny_stable_diffusion_pipeline_runs_all_image_modes(self) -> None:
        from unittest.mock import patch

        import torch
        from diffusers import (
            AutoencoderKL,
            DDIMScheduler,
            StableDiffusionPipeline,
            UNet2DConditionModel,
        )
        from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}),
            patch("visualgendock.hardware.accelerator_kind", return_value=None),
        ):
            previous_threads = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, previous_threads)
            torch.set_num_threads(1)
            root = Path(temporary)
            vocab = root / "vocab.json"
            vocab.write_text(
                '{"<|startoftext|>":0,"<|endoftext|>":1,"a</w>":2,"b</w>":3}',
                encoding="utf-8",
            )
            merges = root / "merges.txt"
            merges.write_text("#version: 0.2\n", encoding="utf-8")
            tokenizer = CLIPTokenizer(
                vocab_file=str(vocab), merges_file=str(merges), model_max_length=16
            )
            text_encoder = CLIPTextModel(
                CLIPTextConfig(
                    vocab_size=len(tokenizer),
                    hidden_size=8,
                    intermediate_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    max_position_embeddings=16,
                    bos_token_id=0,
                    eos_token_id=1,
                    pad_token_id=1,
                )
            )
            vae = AutoencoderKL(
                in_channels=3,
                out_channels=3,
                down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
                up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
                block_out_channels=(8, 8),
                latent_channels=4,
                layers_per_block=1,
                norm_num_groups=4,
                sample_size=64,
            )
            unet = UNet2DConditionModel(
                sample_size=32,
                in_channels=4,
                out_channels=4,
                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                block_out_channels=(8, 8),
                layers_per_block=1,
                cross_attention_dim=8,
                attention_head_dim=2,
                norm_num_groups=4,
            )
            pipeline = StableDiffusionPipeline(
                vae=vae,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                unet=unet,
                scheduler=DDIMScheduler(num_train_timesteps=100, steps_offset=1, clip_sample=False),
                safety_checker=None,
                feature_extractor=None,
                requires_safety_checker=False,
            )
            model = root / "tiny"
            pipeline.save_pretrained(model, safe_serialization=True)
            self.assertEqual(models.discover(str(model))[0]["family"], "sd")
            source, mask = root / "source.png", root / "mask.png"
            Image.new("RGB", (64, 64), "blue").save(source)
            Image.new("L", (64, 64), 255).save(mask)

            for mode in ("txt2img", "img2img", "inpaint"):
                with self.subTest(mode=mode):
                    request = {
                        "mode": mode,
                        "model": str(model),
                        "prompt": "a b",
                        "negative_prompt": "b",
                        "width": 64,
                        "height": 64,
                        "steps": 2,
                        "seed": 7,
                        "strength": 1.0,
                        "output": str(root / f"{mode}.png"),
                        "image": str(source),
                        "mask": str(mask),
                    }
                    progress_values = []
                    result = images.generate(
                        request,
                        lambda percent, _, values=progress_values: values.append(percent),
                        Event(),
                    )
                    with Image.open(result) as rendered:
                        self.assertEqual(rendered.size, (64, 64))
                        self.assertIn("visualgendock", rendered.info)
                    self.assertEqual(progress_values[-1], 100)
