"""Ring buffer, book stream and the hubness probe of the distillation trainer."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.distill.books import BookStream, capture_book_ids, pg19_texts
from src.distill.buffer import RingBuffer
from src.distill.hubness import body_sample_positions, hubness_skew_rows
from src.eval.ann_difficulty import _subsample, hubness_skew, k_occurrence, knn


def _book(i, n_layers=2, T=4, D=3):
    return torch.full((T,), i), [
        torch.full((T, D), float(i + j)) for j in range(n_layers)
    ]


def test_ring_overwrites_the_oldest_slot():
    buf = RingBuffer(3, 2, 4, 3)
    assert len(buf) == 0
    slots = [buf.add(*_book(i)) for i in range(4)]
    assert slots == [0, 1, 2, 0] and len(buf) == 3 and buf.count == 4
    assert sorted(int(buf._ids[s][0]) for s in range(3)) == [1, 2, 3]
    assert float(buf._h[0][1][0, 0]) == 4.0  # book 3, layer 1


def test_sample_draws_only_filled_slots_and_every_one_of_them():
    buf = RingBuffer(5, 2, 4, 3)
    with pytest.raises(ValueError, match="empty"):
        buf.sample(np.random.default_rng(0))
    for i in range(2):
        buf.add(*_book(i))
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(50):
        ids, h = buf.sample(rng)
        assert h.shape == (2, 4, 3) and h.dtype == torch.bfloat16
        assert float(h[0][0, 0]) == float(ids[0])
        seen.add(int(ids[0]))
    assert seen == {0, 1}


def test_add_refuses_a_book_of_the_wrong_shape():
    buf = RingBuffer(2, 2, 4, 3)
    ids, h = _book(0)
    with pytest.raises(ValueError, match="layers"):
        buf.add(ids, h[:1])
    with pytest.raises(ValueError):
        RingBuffer(0, 2, 4, 3)


def test_book_bytes_at_the_real_sizes():
    assert RingBuffer.book_bytes(12, 32768, 5120) == 4_026_531_840


def _tok(text):
    return torch.tensor([int(w) for w in text.split()])


TEXTS = ["1 2 3 4 5", "6 7", "8 9 10 11", "12 13 14", "15"]


def test_stream_skips_short_rows_and_follows_the_order():
    stream = BookStream(TEXTS, [3, 1, 0, 4, 2], _tok, ctx=3)
    got = [(row, ids.tolist()) for row, ids in stream]
    assert got == [(3, [12, 13, 14]), (0, [1, 2, 3]), (2, [8, 9, 10])]
    assert stream.rows_read == 5


def test_stream_reads_pyarrow_scalars_and_a_full_queue_does_not_drop_rows():
    col = pa.chunked_array([pa.array(TEXTS[:2]), pa.array(TEXTS[2:])])
    stream = BookStream(col, range(5), _tok, ctx=1, max_queue=1)
    assert [row for row, _ in stream] == [0, 1, 2, 3, 4]


def test_stream_reraises_a_tokeniser_error_in_the_consumer():
    def bad(text):
        raise RuntimeError("tokeniser broke")

    with pytest.raises(RuntimeError, match="tokeniser broke"):
        list(BookStream(TEXTS, range(5), bad, ctx=1))


def _parquet(path, texts):
    pq.write_table(
        pa.table({"text": texts, "short_book_title": ["t"] * len(texts)}), path
    )


def test_pg19_texts_reads_only_the_named_split(tmp_path):
    _parquet(tmp_path / "train-00001-of-00002-b.parquet", ["c", "d"])
    _parquet(tmp_path / "train-00000-of-00002-a.parquet", ["a", "b"])
    _parquet(tmp_path / "test-00000-of-00001-x.parquet", ["held out"])
    assert pg19_texts(tmp_path).to_pylist() == ["a", "b", "c", "d"]
    (tmp_path / "only_test").mkdir()
    _parquet(tmp_path / "only_test" / "test-00000-of-00001-x.parquet", ["held out"])
    with pytest.raises(FileNotFoundError, match="train"):
        pg19_texts(tmp_path / "only_test")


def _capture_book(tmp_path, b, row, n_full, ctx):
    d = tmp_path / f"doc{b}"
    d.mkdir()
    (d / "book.json").write_text(
        json.dumps({"row": row, "n_tokens_full": n_full, "n_tokens": ctx})
    )


def test_capture_book_ids_uses_the_recorded_rows_and_checks_the_count(tmp_path):
    _parquet(tmp_path / "test.parquet", TEXTS)
    _capture_book(tmp_path, 0, row=2, n_full=4, ctx=3)
    _capture_book(tmp_path, 1, row=0, n_full=5, ctx=3)
    ids = capture_book_ids(tmp_path, tmp_path / "test.parquet", _tok, [0, 1], 3)
    assert ids.tolist() == [[8, 9, 10], [1, 2, 3]]
    _capture_book(tmp_path, 2, row=3, n_full=99, ctx=3)
    with pytest.raises(ValueError, match="book 2"):
        capture_book_ids(tmp_path, tmp_path / "test.parquet", _tok, [2], 3)
    with pytest.raises(ValueError, match="book 0"):
        capture_book_ids(tmp_path, tmp_path / "test.parquet", _tok, [0], 2)


def test_body_sample_positions_are_the_rows_subsample_keeps():
    n_books, T, n_sink, n_tail = 3, 50, 1, 8
    per = T - n_sink - n_tail
    # Flat body rows as flat_rows(...)[flags == BODY] lays them out: [book, position].
    flat = np.array(
        [[b, p] for b in range(n_books) for p in range(n_sink, T - n_tail)],
        dtype=np.float32,
    )
    kept = _subsample(flat, 40, seed=42)
    pos = body_sample_positions(n_books, T, n_sink, n_tail, max_rows=40, seed=42)
    mine = np.array([[b, p] for b in range(n_books) for p in pos[b]], dtype=np.float32)
    assert np.array_equal(mine, kept)
    every = body_sample_positions(n_books, T, n_sink, n_tail, max_rows=0, seed=42)
    assert [len(p) for p in every] == [per] * n_books
    assert every[0][0] == n_sink and every[0][-1] == T - n_tail - 1


def test_hubness_skew_rows_matches_ann_difficulty():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 12)).astype(np.float32)
    x[:5] *= 0.05  # a few rows near the centre become hubs
    _, idx, _ = knn(x, 10)
    want = hubness_skew(k_occurrence(idx, len(x), 10))
    assert hubness_skew_rows(torch.from_numpy(x), k=10) == pytest.approx(want, rel=1e-9)
    assert want > 1.0


def test_preallocate_fills_every_slot_and_add_reuses_them():
    buf = RingBuffer(3, 2, 4, 3)
    assert buf._h == [None, None, None]
    buf.preallocate()
    slots = list(buf._h)
    assert all(s is not None and s.shape == (2, 4, 3) for s in slots)
    assert len(buf) == 0  # allocated, not filled: sample still refuses
    buf.add(*_book(5))
    assert buf._h[0] is slots[0] and float(buf._h[0][0][0, 0]) == 5.0
