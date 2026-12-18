"""What the distillation trainer needs from the teacher, and Scout's version of it.

The trainer uses five things: the global layers, the frozen embedding table, each
layer's `input_layernorm` weight (and the norm's eps and RoPE theta), a tokeniser, and
h for a token sequence. Tests pass a small object with the same attributes.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor


class ScoutTeacher:
    def __init__(self, model_dir: Path, gpu_weights: str = "250GiB"):
        import transformers
        from transformers import AutoTokenizer

        from src.kv import scout_teacher as st

        self._st = st
        self.model, cfg = st.load_teacher(Path(model_dir), gpu_weights)
        self.layers = tuple(st.GLOBAL_LAYERS)
        self._tok = AutoTokenizer.from_pretrained(model_dir)
        text = self.model.model
        self.embed_weight = text.embed_tokens.weight.detach()  # (vocab, d_in), bf16
        self.norm_weight = torch.stack(
            [
                text.layers[L].input_layernorm.weight.detach().float()
                for L in self.layers
            ]
        )
        self.norm_eps = float(cfg.rms_norm_eps)
        self.rope_theta = float(cfg.rope_theta)
        self.versions = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "model_dir": str(model_dir),
        }

    def tokenize(self, text: str) -> Tensor:
        return self._tok(text, return_tensors="pt").input_ids[0]

    def h(self, ids: Tensor) -> list[Tensor]:
        """h at each global layer, (T, D) bf16 on the card."""
        return self._st.teacher_h(self.model, ids)
