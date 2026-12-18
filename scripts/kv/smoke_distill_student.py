"""Student-only smoke for the distillation trainer at the real sizes, on the box.

Measures what CPU tests cannot: peak GPU memory and seconds per step of one student step
at 32,768 tokens (SDPA must not build the 32,768 x 32,768 attention matrix), and the cost
of allocating and filling a pinned buffer slot. Random targets; Scout is not loaded.

    OMP_NUM_THREADS=16 PYTHONPATH=. python scripts/kv/smoke_distill_student.py
"""

import time

import numpy as np
import torch

from src.distill.buffer import RingBuffer
from src.distill.student import Student
from src.distill.train_distill import distill_backward

dev = torch.device("cuda:0")
torch.backends.cuda.matmul.allow_tf32 = True
T, D = 32768, 5120
torch.manual_seed(0)
s = Student(
    d_in=5120,
    d_model=2048,
    n_heads=16,
    n_blocks=2,
    mlp_hidden=8192,
    n_out=12,
    d_out=D,
    rope_theta=500000.0,
    norm_eps=1e-5,
).to(dev)
print("params", sum(p.numel() for p in s.parameters()), flush=True)
opt = torch.optim.AdamW(s.parameters(), lr=1e-4, fused=True)
emb = torch.randn(T, 5120, device=dev, dtype=torch.bfloat16)
ids = torch.zeros(T, dtype=torch.long)
h_gpu = [torch.randn(T, D, device=dev, dtype=torch.bfloat16) for _ in range(12)]
buf = RingBuffer(2, 12, T, D, pin=True)
for i in range(3):
    t = time.time()
    buf.add(ids, h_gpu)
    torch.cuda.synchronize()
    print(
        f"buffer.add #{i}: {time.time() - t:.2f} s (first two allocate a pinned slot)",
        flush=True,
    )
del h_gpu
wmats = torch.randn(12, D, D, device=dev) / 70
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
rng = np.random.default_rng(0)
for i in range(5):
    t = time.time()
    _, h = buf.sample(rng)
    hd = h.to(dev, non_blocking=True)
    torch.cuda.synchronize()
    t1 = time.time()
    opt.zero_grad(set_to_none=True)
    losses = distill_backward(s, emb, hd, wmats, n_sink=1, amp_dtype=torch.bfloat16)
    torch.nn.utils.clip_grad_norm_(s.parameters(), 1.0)
    opt.step()
    torch.cuda.synchronize()
    print(
        f"step {i}: h2d {t1 - t:.2f} s, total {time.time() - t:.2f} s, loss {float(losses.mean()):.3f}, "
        f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, reserved {torch.cuda.memory_reserved() / 2**30:.1f} GiB",
        flush=True,
    )
print("SMOKE_DONE")
