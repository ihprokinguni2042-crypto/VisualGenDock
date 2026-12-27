# Third-party software

This source tree contains no model weights, NVIDIA or AMD drivers, or bundled Qt runtime.
The following are separately installed components. Preserve the license and notice files
of the exact builds you ship.

| Component | License option or terms | Use |
| --- | --- | --- |
| [PySide6 and Shiboken](https://doc.qt.io/qtforpython-6/licenses.html) | LGPL-3.0-only or GPL-3.0-only among the open-source choices | Desktop |
| [Qt](https://doc.qt.io/qt-6/licensing.html) | LGPL-3.0 or GPL-3.0 where offered | Dynamic desktop libraries |
| [FFmpeg](https://ffmpeg.org/legal.html) | Build-specific LGPL or GPL terms | Separate video encoder process |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | BSD-style, with additional component notices | Optional tensor operations |
| [Diffusers](https://github.com/huggingface/diffusers/blob/main/LICENSE), [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE), [Accelerate](https://github.com/huggingface/accelerate/blob/main/LICENSE), [PEFT](https://github.com/huggingface/peft/blob/main/LICENSE), [SafeTensors](https://github.com/huggingface/safetensors/blob/main/LICENSE) | Apache-2.0 | Optional pipelines and weights |
| [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) | MIT-CMU | Image handling |
| [SentencePiece](https://github.com/google/sentencepiece/blob/master/LICENSE) | Apache-2.0 | Optional tokenizers |
| [Protocol Buffers](https://github.com/protocolbuffers/protobuf/blob/main/LICENSE) | BSD-3-Clause | Optional tokenizers |

The desktop selects Qt's open-source licensing options. An installed package or
a model can have further required notices. Check transitive packages, optional
accelerator libraries, weights, encoders and model cards for each distribution.
The application's GPL does not grant redistribution rights to arbitrary models.
No binary distribution or optional GPU stack is certified by this inventory.
