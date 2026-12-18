"""Replay buffer of teacher books: the token ids and h at every global layer.

A ring in host RAM. One book at 32,768 tokens, 12 layers and 5,120 dimensions is 4.03 GB
in bf16, so the capacity is bounded by the container's memory limit, not the host's.
Slots are allocated on first use; with `pin` they are page-locked, which makes the copy
back to the card several times faster.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor


class RingBuffer:
    def __init__(
        self,
        capacity: int,
        n_layers: int,
        T: int,
        D: int,
        *,
        pin: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ):
        if capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {capacity}")
        self.capacity, self.shape, self.pin, self.dtype = (
            capacity,
            (n_layers, T, D),
            pin,
            dtype,
        )
        self._h: list[Tensor | None] = [None] * capacity
        self._ids = torch.zeros((capacity, T), dtype=torch.long)
        self.count = 0  # books ever added

    @staticmethod
    def book_bytes(n_layers: int, T: int, D: int, dtype=torch.bfloat16) -> int:
        return n_layers * T * D * torch.empty((), dtype=dtype).element_size()

    def __len__(self) -> int:
        return min(self.count, self.capacity)

    def _slot(self, slot: int) -> Tensor:
        if self._h[slot] is None:
            self._h[slot] = torch.empty(
                self.shape, dtype=self.dtype, pin_memory=self.pin
            )
        return self._h[slot]

    def preallocate(self) -> None:
        """Allocate every slot now instead of on first use."""
        for slot in range(self.capacity):
            self._slot(slot)

    def add(self, ids: Tensor, h: Sequence[Tensor]) -> int:
        """Store one book, overwriting the oldest once full. Returns the slot."""
        n_layers, T, D = self.shape
        if len(h) != n_layers or ids.shape != (T,):
            raise ValueError(
                f"book has {len(h)} layers and ids {tuple(ids.shape)}; "
                f"the buffer holds {n_layers} layers of {T} tokens"
            )
        slot = self.count % self.capacity
        store = self._slot(slot)
        for i, x in enumerate(h):
            store[i].copy_(x)
        self._ids[slot].copy_(ids)
        self.count += 1
        return slot

    def sample(self, rng: np.random.Generator) -> tuple[Tensor, Tensor]:
        """One stored book drawn uniformly: (ids (T,), h (n_layers, T, D)), on the host."""
        if not len(self):
            raise ValueError("the buffer is empty")
        slot = int(rng.integers(len(self)))
        return self._ids[slot], self._h[slot]
