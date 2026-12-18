"""The residual diagnostic's transforms and its path into the gate, on tiny shapes."""

import json

import numpy as np
import pytest
import torch

from src.data.kv_capture import h_path, write_bf16_safetensor
from src.distill import residual

T, D, N_SINK, N_TAIL = 40, 6, 1, 8


def _pair(seed=0, t=T, d=D):
    g = torch.Generator().manual_seed(seed)
    student = torch.randn(t, d, generator=g)
    real = student + torch.randn(t, d, generator=g)
    return real, student


def _sorted_rows(x):
    return x[np.lexsort(x.numpy().T[::-1])]


def test_segments_are_the_body_and_the_tail():
    assert residual.segments(T, N_SINK, N_TAIL) == [(1, 32), (32, 40)]
    with pytest.raises(ValueError, match="no body"):
        residual.segments(9, N_SINK, N_TAIL)


def test_shuffled_keeps_every_residual_row_inside_its_segment():
    real, student = _pair()
    out = residual.shuffled_residual(
        real,
        student,
        n_sink=N_SINK,
        n_tail=N_TAIL,
        generator=torch.Generator().manual_seed(1),
    )
    res_in, res_out = real - student, out - student
    for lo, hi in ((1, 32), (32, 40)):
        # the same residual vectors, whole, in another order
        assert torch.allclose(
            _sorted_rows(res_out[lo:hi]), _sorted_rows(res_in[lo:hi]), atol=1e-5
        )
        assert not torch.allclose(res_out[lo:hi], res_in[lo:hi], atol=1e-5)
    assert torch.equal(out[:N_SINK], real[:N_SINK])


def test_shuffled_does_not_move_residuals_between_body_and_tail():
    student = torch.zeros(T, D)
    real = torch.ones(T, D)
    real[T - N_TAIL :] = -1.0
    out = residual.shuffled_residual(
        real,
        student,
        n_sink=N_SINK,
        n_tail=N_TAIL,
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.equal(out, real)


def test_shuffled_adds_the_residual_to_the_student_row_it_lands_on():
    # residuals are distinct multiples of e0, student rows distinct multiples of e1, so
    # every output row shows which student row and which residual it holds
    student = torch.zeros(T, D)
    student[:, 1] = torch.arange(T, dtype=torch.float32)
    real = student.clone()
    real[:, 0] = 100.0 + torch.arange(T, dtype=torch.float32)
    out = residual.shuffled_residual(
        real,
        student,
        n_sink=N_SINK,
        n_tail=N_TAIL,
        generator=torch.Generator().manual_seed(3),
    )
    assert torch.equal(out[:, 1], student[:, 1])
    body = out[N_SINK : T - N_TAIL, 0]
    assert sorted(body.tolist()) == [100.0 + i for i in range(N_SINK, T - N_TAIL)]


def test_gaussian_has_each_segment_s_mean_and_covariance():
    t, n_tail = 6001, 2000
    g = torch.Generator().manual_seed(0)
    student = torch.randn(t, 4, generator=g)
    mix = torch.tensor(
        [[2.0, 0, 0, 0], [1.0, 1.0, 0, 0], [0, 0, 0.5, 0], [0, 0, 0, 0.1]]
    )
    res = torch.randn(t, 4, generator=g) @ mix
    res[t - n_tail :] = res[t - n_tail :] * 0.2 + 10.0  # the tail: shifted and narrow
    real = student + res
    out = residual.gaussian_residual(
        real,
        student,
        n_sink=1,
        n_tail=n_tail,
        generator=torch.Generator().manual_seed(5),
    )
    drawn = out - student
    for lo, hi in ((1, t - n_tail), (t - n_tail, t)):
        want, got = res[lo:hi], drawn[lo:hi]
        assert torch.allclose(got.mean(0), want.mean(0), atol=0.15)
        assert torch.allclose(torch.cov(got.T), torch.cov(want.T), atol=0.25)
        # a fresh draw, not the residual rows themselves
        assert not torch.allclose(got, want, atol=1e-3)
    assert torch.equal(out[:1], real[:1])


def test_gaussian_with_fewer_rows_than_dimensions_stays_in_their_span():
    real, student = _pair(seed=2, t=30, d=12)
    n_tail = 4
    out = residual.gaussian_residual(
        real,
        student,
        n_sink=1,
        n_tail=n_tail,
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.isfinite(out).all()
    res = (real - student)[-n_tail:].double()
    drawn = (out - student)[-n_tail:].double()
    centred = res - res.mean(0)
    # the part of each draw outside the span of the centred residual rows is zero
    basis = torch.linalg.svd(centred, full_matrices=False).Vh[: n_tail - 1]
    off = (drawn - res.mean(0)) - (drawn - res.mean(0)) @ basis.T @ basis
    assert off.abs().max() < 1e-3


def _clusters(n_clusters=4, size=8):
    """Student rows in well-separated clusters, each real residual marked with its token."""
    n = n_clusters * size
    cluster = torch.arange(n) // size
    g = torch.Generator().manual_seed(0)
    student = torch.zeros(n + 1, 3)
    student[1:, 0] = cluster * 100.0 + torch.rand(n, generator=g)
    real = student.clone()
    real[1:, 1] += 1000.0 + torch.arange(
        n
    )  # residual component 1 names the source token
    return real, student, cluster


def test_neighbour_takes_the_residual_of_another_token_with_a_near_student_row():
    real, student, cluster = _clusters()
    out = residual.neighbour_residual(
        real,
        student,
        n_sink=1,
        n_tail=8,  # the tail is the last cluster
        generator=torch.Generator().manual_seed(0),
        k=5,
    )
    source = ((out - student)[1:, 1] - 1000.0).round().long()
    own = torch.arange(len(source))
    assert (source != own).all()  # never the token's own residual
    assert torch.equal(cluster[source], cluster)  # always a token of the same cluster
    assert torch.equal(out[:, 0], student[:, 0])
    assert torch.equal(out[:1], real[:1])


def test_neighbour_excludes_the_token_itself_in_every_distance_chunk(monkeypatch):
    monkeypatch.setattr(
        residual, "DIST_CHUNK", 5
    )  # the 24 body rows now take five chunks
    real, student, cluster = _clusters()
    for seed in range(5):
        out = residual.neighbour_residual(
            real,
            student,
            n_sink=1,
            n_tail=8,
            generator=torch.Generator().manual_seed(seed),
            k=5,
        )
        source = ((out - student)[1:, 1] - 1000.0).round().long()
        assert (source != torch.arange(len(source))).all()
        assert torch.equal(cluster[source], cluster)


def test_neighbour_does_not_reach_across_body_and_tail():
    # the tail rows repeat the last body rows exactly, so their nearest rows by distance
    # are in the body; the residual's sign says which segment it came from
    student = torch.zeros(21, 2)
    student[1:11, 0] = torch.arange(10.0)
    student[11:, 0] = torch.arange(10.0)
    real = student.clone()
    real[1:11, 1] += 1.0
    real[11:, 1] -= 1.0
    out = residual.neighbour_residual(
        real,
        student,
        n_sink=1,
        n_tail=10,
        generator=torch.Generator().manual_seed(0),
        k=3,
    )
    assert torch.equal(out, real)


def test_neighbour_draws_among_the_k_nearest_and_not_beyond():
    n = 200
    student = torch.zeros(n + 1, 2)
    student[1:, 0] = torch.arange(float(n))  # a line: the nearest rows are at 1, then 2
    real = student.clone()
    real[1:, 1] += 1000.0 + torch.arange(n)

    def gaps(k):
        out = residual.neighbour_residual(
            real,
            student,
            n_sink=1,
            n_tail=20,
            generator=torch.Generator().manual_seed(1),
            k=k,
        )
        source = ((out - student)[1:, 1] - 1000.0).round().long()
        gap = (source - torch.arange(n)).abs()
        return gap[5:175]  # body rows away from both ends of the body

    assert set(gaps(2).tolist()) == {1}
    assert set(gaps(4).tolist()) == {1, 2}


def test_neighbour_needs_a_second_row_in_each_segment():
    real, student = _pair(t=6)
    with pytest.raises(ValueError, match="no other row"):
        residual.neighbour_residual(
            real,
            student,
            n_sink=1,
            n_tail=1,
            generator=torch.Generator().manual_seed(0),
        )


def _books_in_clusters(n_books=3, n_clusters=4, size=6):
    """Books whose student rows share well-separated clusters; component 1 of each real
    residual names its book and row."""
    n = n_clusters * size
    cluster = torch.arange(n) // size
    reals, students = [], []
    for b in range(n_books):
        g = torch.Generator().manual_seed(b)
        s = torch.zeros(n + 1, 3)
        s[1:, 0] = cluster * 100.0 + torch.rand(n, generator=g)
        r = s.clone()
        r[1:, 1] += 10_000.0 * (b + 1) + torch.arange(n)
        reals.append(r)
        students.append(s)
    return reals, students, cluster


def test_other_books_borrows_a_near_row_s_residual_from_another_book():
    reals, students, cluster = _books_in_clusters()
    outs = residual.other_book_residuals(
        reals,
        students,
        n_sink=1,
        n_tail=6,
        generator=torch.Generator().manual_seed(0),
        k=4,
    )
    for b, (out, s) in enumerate(zip(outs, students)):
        mark = (out - s)[1:, 1].round().long()
        book, row = mark // 10_000 - 1, mark % 10_000
        assert (book != b).all()  # never the book it is added to
        assert set(book.tolist()) <= {0, 1, 2}
        assert torch.equal(cluster[row], cluster)  # a row of the same cluster
        assert torch.equal(out[:, 0], s[:, 0])
        assert torch.equal(out[:1], reals[b][:1])
    # both other books are used, not only the first
    first = (outs[0] - students[0])[1:, 1].round().long() // 10_000 - 1
    assert set(first.tolist()) == {1, 2}


def test_other_books_does_not_reach_across_body_and_tail():
    reals, students = [], []
    for _ in range(2):
        s = torch.zeros(21, 2)
        s[1:11, 0] = torch.arange(10.0)
        s[11:, 0] = torch.arange(10.0)  # the tail repeats the body rows exactly
        r = s.clone()
        r[1:11, 1] += 1.0
        r[11:, 1] -= 1.0
        reals.append(r)
        students.append(s)
    outs = residual.other_book_residuals(
        reals,
        students,
        n_sink=1,
        n_tail=10,
        generator=torch.Generator().manual_seed(0),
        k=3,
    )
    assert all(torch.equal(o, r) for o, r in zip(outs, reals))


def test_other_books_needs_two_books():
    real, student = _pair()
    with pytest.raises(ValueError, match="at least two books"):
        residual.other_book_residuals(
            [real],
            [student],
            n_sink=1,
            n_tail=8,
            generator=torch.Generator().manual_seed(0),
        )


def test_student_mode_is_the_student_rows_unchanged():
    real, student = _pair()
    out = residual.student_only(
        real, student, n_sink=N_SINK, n_tail=N_TAIL, generator=None
    )
    assert out is student


def _captures(tmp_path, books, layers, same=False):
    """A real and a student capture; with `same`, every book holds the same rows."""
    for name, seed in (("real", 0), ("student", 1)):
        rng = np.random.default_rng(seed)
        for b in books:
            if same:
                rng = np.random.default_rng(seed)
            (tmp_path / name / f"doc{b}").mkdir(parents=True)
            for L in layers:
                x = rng.normal(size=(T, D)).astype(np.float32)
                write_bf16_safetensor(h_path(tmp_path / name, b, L), "h", x)
    return tmp_path / "real", tmp_path / "student"


def _fake_gate(monkeypatch, seen):
    """Replace the gate's measurement with one that records the books it was given."""

    def records(h_books, wk, wq, layer, books, seed, **kw):
        seen.append((layer, [h.clone() for h in h_books], kw))
        for g in range(2):
            yield {"layer": layer, "kv_head": g, "source": kw["source"], "seconds": 0.0}

    monkeypatch.setattr(residual.kv_gate, "real_layer_records", records)
    monkeypatch.setattr(
        residual,
        "load_layer_weights",
        lambda d, L: {"k_proj": torch.zeros(2, D), "q_proj": torch.zeros(2, D)},
    )
    monkeypatch.setattr(residual.kv_gate, "_device", lambda: torch.device("cpu"))


def test_measure_passes_the_transformed_books_to_the_gate(tmp_path, monkeypatch):
    books, layers = [12, 13], [3, 7]
    real_dir, student_dir = _captures(tmp_path, books, layers)
    seen = []
    _fake_gate(monkeypatch, seen)
    out = tmp_path / "student.jsonl"
    residual.measure(
        real_dir,
        student_dir,
        "student",
        books,
        layers,
        0,
        out,
        n_sink=N_SINK,
        n_tail=N_TAIL,
    )
    assert [s[0] for s in seen] == layers
    for layer, h_books, kw in seen:
        want = residual.kv_gate.load_books(student_dir, layer, books)
        assert all(torch.equal(a, b.float()) for a, b in zip(h_books, want))
        assert kw["source"] == "distill+student"
        assert (kw["n_sink"], kw["n_tail"]) == (N_SINK, N_TAIL)
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert [(r["layer"], r["kv_head"]) for r in recs] == [
        (3, 0),
        (3, 1),
        (7, 0),
        (7, 1),
    ]
    with pytest.raises(FileExistsError):
        residual.measure(
            real_dir,
            student_dir,
            "student",
            books,
            layers,
            0,
            out,
            n_sink=N_SINK,
            n_tail=N_TAIL,
        )


def test_measure_shuffles_each_book_with_its_own_real_residuals(tmp_path, monkeypatch):
    books, layers = [12, 13], [3]
    real_dir, student_dir = _captures(tmp_path, books, layers)
    seen = []
    _fake_gate(monkeypatch, seen)
    residual.measure(
        real_dir,
        student_dir,
        "shuffled",
        books,
        layers,
        0,
        tmp_path / "s.jsonl",
        n_sink=N_SINK,
        n_tail=N_TAIL,
    )
    (_, h_books, kw) = seen[0]
    assert kw["source"] == "distill+shuffled"
    real = residual.kv_gate.load_books(real_dir, 3, books)
    stud = residual.kv_gate.load_books(student_dir, 3, books)
    for h, r, s in zip(h_books, real, stud):
        r, s = r.float(), s.float()
        body = slice(N_SINK, T - N_TAIL)
        assert torch.allclose(
            _sorted_rows((h - s)[body]), _sorted_rows((r - s)[body]), atol=1e-4
        )
        assert not torch.allclose(h[body], r[body], atol=1e-4)


def test_measure_draws_a_different_permutation_for_each_book(tmp_path, monkeypatch):
    books = [12, 13]
    real_dir, student_dir = _captures(tmp_path, books, [3], same=True)
    seen = []
    _fake_gate(monkeypatch, seen)
    residual.measure(
        real_dir,
        student_dir,
        "shuffled",
        books,
        [3],
        0,
        tmp_path / "s.jsonl",
        n_sink=N_SINK,
        n_tail=N_TAIL,
    )
    first, second = seen[0][1]
    # the two books hold the same rows, so only the permutation can make them differ
    assert not torch.allclose(first, second, atol=1e-4)


def test_measure_runs_the_neighbour_set(tmp_path, monkeypatch):
    books = [12]
    real_dir, student_dir = _captures(tmp_path, books, [3])
    seen = []
    _fake_gate(monkeypatch, seen)
    residual.measure(
        real_dir,
        student_dir,
        "neighbour",
        books,
        [3],
        0,
        tmp_path / "n.jsonl",
        n_sink=N_SINK,
        n_tail=N_TAIL,
    )
    (_, (h,), kw) = seen[0]
    assert kw["source"] == "distill+neighbour"
    r = residual.kv_gate.load_books(real_dir, 3, books)[0].float()
    s = residual.kv_gate.load_books(student_dir, 3, books)[0].float()
    body = slice(N_SINK, T - N_TAIL)
    assert not torch.allclose(h[body], r[body], atol=1e-4)
    assert not torch.allclose(h[body], s[body], atol=1e-4)
    # every output residual is one of the real residual rows of the body
    res_out, res_in = (h - s)[body], (r - s)[body]
    assert (torch.cdist(res_out, res_in).min(1).values < 1e-4).all()


def test_measure_runs_the_other_books_set(tmp_path, monkeypatch):
    books = [12, 13, 14]
    real_dir, student_dir = _captures(tmp_path, books, [3])
    seen = []
    _fake_gate(monkeypatch, seen)
    residual.measure(
        real_dir,
        student_dir,
        "neighbour_other",
        books,
        [3],
        0,
        tmp_path / "o.jsonl",
        n_sink=N_SINK,
        n_tail=N_TAIL,
    )
    (_, h_books, kw) = seen[0]
    assert kw["source"] == "distill+neighbour_other" and len(h_books) == 3
    real = [x.float() for x in residual.kv_gate.load_books(real_dir, 3, books)]
    stud = [x.float() for x in residual.kv_gate.load_books(student_dir, 3, books)]
    body = slice(N_SINK, T - N_TAIL)
    for b in range(3):
        res_out = (h_books[b] - stud[b])[body]
        own = (real[b] - stud[b])[body]
        other = torch.cat([(real[i] - stud[i])[body] for i in range(3) if i != b])
        # float32 sums of bf16 rows: equal to a row of another book up to rounding, and far
        # from every row of the book itself
        assert (torch.cdist(res_out, other).min(1).values < 0.02).all()
        assert (torch.cdist(res_out, own).min(1).values > 0.1).all()


def test_measure_refuses_an_unknown_mode(tmp_path):
    with pytest.raises(ValueError, match="not one of"):
        residual.measure(tmp_path, tmp_path, "mean", [12], [3], 0, tmp_path / "x.jsonl")
