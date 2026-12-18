"""Llama 4 Scout as a source of h: the capture hooks, and loading it onto one card.

`h` is the attention input after `input_layernorm` at a no-RoPE global layer. The hook
code was written for `scripts/kv/capture_scout.py`, which imports it from here; the
distillation trainer (`src.distill`) uses the same hooks, so both read the same tensor.

Heavy imports (torch, transformers) happen inside the functions, so this module and the
capture script's pure helpers can be imported without them.
"""

from __future__ import annotations

import sys
from pathlib import Path

TOKEN_CHUNK = 4096

# Filled once the model config is read (`load_teacher`, or the capture script's main).
GLOBAL_LAYERS: list[int] = []
# "qk": store the q/k the model hands to attention (the capture's check needs them;
# the trainer does not, and they cost about 5 GB at 32,768 tokens).
CAP = {"on": False, "qk": True, "q": {}, "k": {}, "h": {}}


def install_patches():
    """Experts chunking patch and the SDPA capture registration (need transformers)."""
    import torch
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.models.llama4 import modeling_llama4 as M

    def chunked_experts_forward(self, hidden_states):
        """Llama4TextExperts.forward, token-chunked. Experts are per-token, so this is exact."""
        n_exp = self.gate_up_proj.shape[0]
        hs = hidden_states.view(n_exp, -1, self.hidden_size)
        out = torch.empty_like(hs)
        for s in range(0, hs.shape[1], TOKEN_CHUNK):
            gate, up = torch.bmm(hs[:, s : s + TOKEN_CHUNK], self.gate_up_proj).chunk(
                2, dim=-1
            )
            out[:, s : s + TOKEN_CHUNK] = torch.bmm(
                up * self.act_fn(gate), self.down_proj
            )
        return out.view(-1, self.hidden_size)

    M.Llama4TextExperts.forward = (
        chunked_experts_forward  # before load, so accelerate wraps it
    )

    def capture_sdpa(module, query, key, value, attention_mask, **kw):
        if CAP["on"] and CAP["qk"] and module.layer_idx in GLOBAL_LAYERS:
            CAP["q"][module.layer_idx] = (
                query[0].transpose(0, 1).contiguous()
            )  # (T, n_q, d)
            CAP["k"][module.layer_idx] = (
                key[0].transpose(0, 1).contiguous()
            )  # (T, n_kv, d)
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)

    AttentionInterface.register("capture_sdpa", capture_sdpa)


def h_hook(layer_idx):
    def hook(_module, _args, kwargs):
        if CAP["on"]:
            CAP["h"][layer_idx] = kwargs["hidden_states"][0].detach()

    return hook


def read_tensor(model_dir: Path, weight_map: dict, name: str):
    from safetensors import safe_open

    with safe_open(model_dir / weight_map[name], "pt") as f:
        return f.get_tensor(name)


def load_teacher(model_dir: Path, gpu_weights: str = "250GiB"):
    """Scout's text model in bf16 on cuda:0 with the h hooks installed.

    Returns (model, text_config) and fills GLOBAL_LAYERS. Exits if any text weight is
    missing, as the capture does: h from a partly random model is worthless.
    """
    import torch
    from transformers import Llama4Config, Llama4ForCausalLM

    cfg = Llama4Config.from_pretrained(model_dir).text_config
    if not GLOBAL_LAYERS:
        GLOBAL_LAYERS.extend(i for i, r in enumerate(cfg.no_rope_layers) if r == 0)
    assert all(cfg.layer_types[i] == "full_attention" for i in GLOBAL_LAYERS), (
        cfg.layer_types
    )
    install_patches()
    model, info = Llama4ForCausalLM.from_pretrained(
        model_dir,
        config=cfg,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: gpu_weights, "cpu": "600GiB"},
        attn_implementation="capture_sdpa",
        output_loading_info=True,
    )
    unexpected_text = [
        k
        for k in info["unexpected_keys"]
        if "vision" not in k and "multi_modal" not in k
    ]
    if info["missing_keys"] or unexpected_text or info.get("mismatched_keys"):
        sys.exit(
            "weights did not load cleanly -- refusing to use a partly random model"
        )
    placed = {str(d) for d in getattr(model, "hf_device_map", {}).values()}
    off_card = placed - {"0", "cuda:0"}
    if off_card:
        sys.exit(f"Scout is not fully on cuda:0 (also on {sorted(off_card)})")
    model.eval()
    for L in GLOBAL_LAYERS:
        model.model.layers[L].self_attn.register_forward_pre_hook(
            h_hook(L), with_kwargs=True
        )
    return model, cfg


def teacher_h(model, ids):
    """h at every global layer for one token sequence: a list of (T, D) bf16 tensors
    on the card, in GLOBAL_LAYERS order. Runs the text model only, under no_grad."""
    import torch

    CAP.update(on=True, qk=False, q={}, k={}, h={})
    try:
        with torch.no_grad():
            model.model(input_ids=ids[None].to("cuda:0"), use_cache=False)
    finally:
        CAP.update(on=False, qk=True)
    out = [CAP["h"][L] for L in GLOBAL_LAYERS]
    CAP.update(q={}, k={}, h={})
    return out
