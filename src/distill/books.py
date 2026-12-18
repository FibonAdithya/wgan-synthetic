"""Token sequences for distillation: fresh PG-19 train books, and the captured books.

Training text comes from the PG-19 train split only. Books 0-19 of the capture are PG-19
test rows, so nothing the student trains on is ever evaluated.
"""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import torch
from torch import Tensor

_END = object()


def _text(texts, i: int) -> str:
    t = texts[int(i)]
    return t.as_py() if hasattr(t, "as_py") else t


def pg19_texts(parquet_dir: Path, split: str = "train"):
    """The `text` column of every `<split>-*.parquet` shard, in shard order."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = sorted(Path(parquet_dir).glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split}-*.parquet shards in {parquet_dir}")
    tables = [pq.read_table(f, columns=["text"]) for f in files]
    return pa.concat_tables(tables).column("text")


class BookStream:
    """Rows with at least `ctx` tokens, cut to `ctx`, in the given row order.

    Tokenising runs in a daemon thread and fills a bounded queue, so the consumer (the
    card) does not wait on it. Iterating yields (row, ids); an error in the thread is
    re-raised in the consumer. Rows are visited once: the iterator ends when the order
    is exhausted.
    """

    def __init__(
        self,
        texts,
        order: Sequence[int],
        tokenize: Callable[[str], Tensor],
        ctx: int,
        max_queue: int = 8,
    ):
        self.texts, self.order, self.tokenize, self.ctx = texts, order, tokenize, ctx
        self.rows_read = 0
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _put(self, item) -> None:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.2)
                return
            except queue.Full:
                continue

    def _run(self) -> None:
        try:
            for row in self.order:
                if self._stop.is_set():
                    return
                ids = self.tokenize(_text(self.texts, row))
                self.rows_read += 1
                if len(ids) >= self.ctx:
                    self._put((int(row), ids[: self.ctx].clone()))
            self._put(_END)
        except BaseException as exc:  # noqa: BLE001  (handed to the consumer)
            self._put(exc)

    def __iter__(self) -> Iterator[tuple[int, Tensor]]:
        while True:
            item = self._q.get()
            if item is _END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def close(self) -> None:
        self._stop.set()


def capture_book_ids(
    capture_dir: Path,
    parquet: Path,
    tokenize: Callable[[str], Tensor],
    books: Sequence[int],
    ctx: int,
) -> Tensor:
    """Token ids of captured books, (len(books), ctx), re-tokenised from the PG-19 rows
    the capture recorded in `doc{b}/book.json`.

    The capture does not store ids. Each book's token count is checked against the one
    recorded at capture time, so a different tokeniser or parquet file is refused.
    """
    import pyarrow.parquet as pq

    texts = pq.read_table(parquet, columns=["text"]).column("text")
    out = []
    for b in books:
        meta = json.loads((Path(capture_dir) / f"doc{b}" / "book.json").read_text())
        ids = tokenize(_text(texts, meta["row"]))
        if len(ids) != meta["n_tokens_full"] or meta["n_tokens"] != ctx:
            raise ValueError(
                f"book {b} (row {meta['row']}): {len(ids)} tokens now, "
                f"{meta['n_tokens_full']} at capture; capture ctx {meta['n_tokens']}, "
                f"asked {ctx}"
            )
        out.append(ids[:ctx])
    return torch.stack(out)
