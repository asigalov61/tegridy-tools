"""
demo_intseq_aligner.py -- self-verifying demo for the intseq_aligner toolkit.

Runs a battery of correctness tests (including exhaustive brute-force
verification of the Gotoh engine on hundreds of random cases), then exercises
every alignment mode (one-to-one, one-to-many, many-to-many, MSA), saves
visual plots and writes a text report.

Usage:
    python3 demo_intseq_aligner.py [--outdir DIR] [--verbose 0|1|2]
                                   [--quick] [--selftest-only]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intseq_aligner as isa  # noqa: E402
from intseq_aligner import IntegerSequenceAligner, ScoringScheme  # noqa: E402

PASSED = []
FAILED = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        PASSED.append(name)
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAILED.append((name, detail))
        print(f"  FAIL  {name}  {detail}")


# --------------------------------------------------------------------------- #
#  Independent brute-force reference (exhaustive path enumeration)            #
# --------------------------------------------------------------------------- #


def brute_enumerate(a, b):
    """All global alignment column layouts of a vs b (exhaustive recursion)."""
    layouts = []

    def rec(i, j, cols):
        if i == len(a) and j == len(b):
            layouts.append(tuple(cols))
            return
        if i < len(a) and j < len(b):
            rec(i + 1, j + 1, cols + [(a[i], b[j])])
        if i < len(a):
            rec(i + 1, j, cols + [(a[i], None)])
        if j < len(b):
            rec(i, j + 1, cols + [(None, b[j])])

    rec(0, 0, [])
    return layouts


def brute_score(cols, scoring: ScoringScheme) -> float:
    total, pa, pb = 0.0, False, False
    for x, y in cols:
        if x is not None and y is not None:
            total += scoring.pair_score(x, y)
            pa = pb = False
        elif x is None:
            total += scoring.gap_extend if pa else scoring.gap_open + scoring.gap_extend
            pa, pb = True, False
        else:
            total += scoring.gap_extend if pb else scoring.gap_open + scoring.gap_extend
            pa, pb = False, True
    return total


def reference_optimal(a, b, scoring: ScoringScheme):
    """(best score, set of all optimal layouts) by exhaustive enumeration."""
    scored = [(brute_score(c, scoring), c) for c in brute_enumerate(a, b)]
    if not scored:
        return 0.0, {()}
    best = max(s for s, _ in scored)
    return best, {c for s, c in scored if abs(s - best) <= 1e-9 * max(1.0, abs(best))}


def layout_of(aligned_a, aligned_b):
    return tuple(zip(aligned_a, aligned_b))


# --------------------------------------------------------------------------- #
#  Test 1: randomized brute-force equivalence                                 #
# --------------------------------------------------------------------------- #


def test_brute_force_equivalence(verbose: int) -> None:
    print("\n[1] Brute-force equivalence (engine vs exhaustive reference)")
    schemes = [
        ScoringScheme(),                                    # defaults
        ScoringScheme(mismatch=-1.5),                       # tie-friendly
        ScoringScheme(match=3, mismatch=-2, gap_open=-4, gap_extend=-1),
        ScoringScheme(gap_open=-1, gap_extend=-1),          # linear-ish gaps
    ]
    rng = np.random.default_rng(20260114)
    n_checked = 0
    for trial in range(260):
        sc = schemes[trial % len(schemes)]
        la = int(rng.integers(0, 6))
        lb = int(rng.integers(0, 6))
        a = rng.integers(0, 4, size=la).tolist()
        b = rng.integers(0, 4, size=lb).tolist()
        aln = IntegerSequenceAligner(sc, max_optimal_paths="all", verbose=0)
        res = aln.align(a, b)
        best, ref_set = reference_optimal(a, b, sc)
        ok_score = abs(res.score - best) <= 1e-9 * max(1.0, abs(best))
        got_set = {layout_of(p["aligned_a"], p["aligned_b"]) for p in res.optimal_paths}
        got_set.add(layout_of(res.aligned_a, res.aligned_b))
        ok_paths = (got_set == ref_set and res.n_optimal_paths == len(ref_set)
                    if res.optimal_paths else
                    layout_of(res.aligned_a, res.aligned_b) in ref_set)
        if not (ok_score and ok_paths):
            check(f"brute case {trial}", False,
                  f"a={a} b={b} engine={res.score:.4f} ref={best:.4f} "
                  f"engine_paths={len(got_set)} ref_paths={len(ref_set)}")
            return
        n_checked += 1
    check(f"brute-force equivalence on {n_checked} random pairs "
          "(score + full optimal-path set)", True)


# --------------------------------------------------------------------------- #
#  Test 2: crafted structural properties                                      #
# --------------------------------------------------------------------------- #


def test_structural(verbose: int) -> None:
    print("\n[2] Structural properties (crafted cases)")
    aln = IntegerSequenceAligner(verbose=0)

    s = [3, 1, 4, 1, 5, 9, 2, 6]
    r = aln.align(s, s)
    check("identical sequences -> perfect identity",
          r.identity == 1.0 and abs(r.score - len(s) * aln.scoring.match) < 1e-9
          and r.gaps_in_a == 0 and r.gaps_in_b == 0, f"score={r.score}")

    r = aln.align([1, 2, 3], [1, 9, 9, 9, 2, 3])
    expect = 3 * 2 + (-2) + 3 * (-0.5)  # three matches, one gap run of 3
    check("affine gaps -> single run of 3",
          abs(r.score - expect) < 1e-9 and r.gap_runs_in_a == 1
          and r.gaps_in_a == 3 and r.gap_runs_in_b == 0,
          f"score={r.score} expected={expect}")

    # designed tie: two substitutions (-3) == gap-open pair around a match (-3)
    tie_sc = ScoringScheme(mismatch=-1.5)
    tie_aln = IntegerSequenceAligner(tie_sc, max_optimal_paths="all", verbose=0)
    r = tie_aln.align([1, 2], [2, 1])
    best, ref_set = reference_optimal([1, 2], [2, 1], tie_sc)
    got_set = {layout_of(p["aligned_a"], p["aligned_b"]) for p in r.optimal_paths}
    check("all co-optimal paths enumerated on a tie",
          abs(r.score - best) < 1e-9 and got_set == ref_set and len(ref_set) >= 2,
          f"{len(ref_set)} optimal layouts")

    # coarse many-to-many mapping
    r = aln.align([1, 2, 3, 4, 5, 6, 7], [1, 2, 9, 8, 3, 4, 5, 7])
    coarse = r.coarse_alignment(min_anchor=2)
    flex = [b for b in coarse if b.kind == "flexible"]
    anchors = [b for b in coarse if b.kind == "anchor"]
    check("coarse alignment exposes N:M flexible regions",
          len(anchors) >= 2 and len(flex) >= 1 and any(b.mapping == "N:M" for b in flex),
          f"anchors={[(b.a_start, b.a_end, b.b_start, b.b_end) for b in anchors]} "
          f"flex={[(b.a_start, b.a_end, b.b_start, b.b_end, b.mapping) for b in flex]}")

    # banded equivalence: a band >= max(m,n) covers every cell
    rng = np.random.default_rng(7)
    ok_band = True
    for _ in range(25):
        a = rng.integers(0, 5, size=int(rng.integers(1, 30))).tolist()
        b = rng.integers(0, 5, size=int(rng.integers(1, 30))).tolist()
        full = aln.align(a, b)
        band_aln = IntegerSequenceAligner(band=max(len(a), len(b)), verbose=0)
        banded = band_aln.align(a, b)
        if abs(full.score - banded.score) > 1e-9:
            ok_band = False
            break
    check("banded DP with band >= max(len) equals full DP", ok_band)

    # narrow band still exact when sequences are near-identical
    t = list(range(40))
    banded2 = IntegerSequenceAligner(band=3, verbose=0)
    rb = banded2.align(t, t)
    check("narrow band exact on identical sequences",
          abs(rb.score - 40 * 2) < 1e-9 and rb.identity == 1.0)

    # invalid inputs are rejected
    ok_reject = True
    for bad in (["x"], [1.5], "abc"):
        try:
            aln.align(bad, [1])
            ok_reject = False
            break
        except isa.IntseqError:
            continue
    check("invalid token types rejected cleanly", ok_reject)


# --------------------------------------------------------------------------- #
#  Test 3: GPU fallback behaviour                                            #
# --------------------------------------------------------------------------- #


def test_gpu_fallback(verbose: int) -> None:
    print("\n[3] GPU backend / graceful fallback")
    have = isa.gpu_available()
    print(f"  cupy+CUDA available in this environment: {have}")
    cpu = IntegerSequenceAligner(gpu="off", verbose=0)
    forced = IntegerSequenceAligner(gpu="force", verbose=1)
    r1 = cpu.align([1, 2, 3], [3, 1, 2, 3])
    r2 = forced.align([1, 2, 3], [3, 1, 2, 3])
    check("gpu='force' falls back to CPU and matches CPU result",
          not r2.used_gpu and abs(r1.score - r2.score) < 1e-9)
    batch = forced.align_batch([([1, 2, 3], [3, 1, 2, 3])] * 3)
    check("align_batch works under gpu='force' without CUDA",
          len(batch) == 3 and all(abs(r.score - r1.score) < 1e-9 for r in batch))


# --------------------------------------------------------------------------- #
#  Test 4: star MSA                                                          #
# --------------------------------------------------------------------------- #


def test_msa(verbose: int) -> None:
    print("\n[4] Centre-star multiple sequence alignment")
    aln = IntegerSequenceAligner(verbose=0)
    seqs = [[1, 2, 3, 4, 5], [1, 2, 9, 3, 4, 5], [0, 1, 2, 3, 4, 5]]
    msa = aln.align_multiple(seqs)
    core_cols = {t: [row.index(t) if t in row else None for row in msa.rows]
                 for t in (1, 2, 3, 4, 5)}
    aligned_core = all(len(set(cols)) == 1 and cols[0] is not None
                       for cols in core_cols.values())
    check("conserved core aligns into shared columns", aligned_core,
          f"core columns: { {t: c[0] for t, c in core_cols.items()} }")
    check("MSA stats computed",
          msa.n_columns() > 0 and 0.0 < msa.mean_conservation <= 1.0
          and msa.identity_matrix.shape == (3, 3))
    single = aln.align_multiple([[5, 5, 5]])
    check("MSA of one sequence", single.n_sequences() == 1 and single.n_columns() == 3)


# --------------------------------------------------------------------------- #
#  Test 5: one-to-many and many-to-many                                      #
# --------------------------------------------------------------------------- #


def test_bulk_modes(verbose: int) -> None:
    print("\n[5] One-to-many / many-to-many")
    aln = IntegerSequenceAligner(verbose=0)
    ref = [1, 2, 3, 4, 5]
    queries = [
        [1, 2, 3, 4, 5],          # exact copy -> best
        [1, 2, 3, 4],             # deletion
        [1, 7, 7, 7, 3, 4, 5],    # noisy insertion
        [9, 8, 7, 6, 5],          # unrelated
    ]
    otm = aln.align_one_to_many(ref, queries)
    check("one-to-many best match identified",
          otm.best_index == 0 and otm.msa is not None
          and otm.scores.shape == (4,) and otm.results[0].identity == 1.0,
          f"best=queries[{otm.best_index}] score={otm.scores[otm.best_index]:g}")
    cons = otm.msa.consensus()
    check("consensus contains the core", all(t in cons for t in (1, 2, 3, 4, 5)),
          f"consensus={cons}")

    A = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    B = [[7, 8, 9], [1, 2, 3], [1, 3, 5]]
    mtm = aln.align_many_to_many(A, B)
    pairs = {(i, j) for i, j, _ in mtm.assignment}
    check("many-to-many assignment finds the true pairs",
          len(mtm.assignment) == 3 and (0, 1) in pairs and (2, 0) in pairs,
          f"assigned pairs: {sorted(mtm.assignment)}")
    check("many-to-many matrices", mtm.score_matrix.shape == (3, 3)
          and mtm.identity_matrix.shape == (3, 3)
          and abs(mtm.score_matrix[0, 1] - 6.0) < 1e-9)  # A[0]==B[1] -> 3 matches x 2
    greedy = aln.align_many_to_many(A, B, assignment="greedy")
    check("hungarian assignment >= greedy assignment",
          sum(s for _, _, s in mtm.assignment) >= sum(s for _, _, s in greedy.assignment) - 1e-9)

    # parallel path
    par = IntegerSequenceAligner(n_jobs=2, verbose=0)
    rng = np.random.default_rng(3)
    pairs_list = [(rng.integers(0, 9, size=40).tolist(),
                   rng.integers(0, 9, size=40).tolist()) for _ in range(8)]
    serial = aln.align_batch(pairs_list)
    parallel = par.align_batch(pairs_list)
    check("n_jobs=2 batch matches serial batch",
          all(abs(r1.score - r2.score) < 1e-9 for r1, r2 in zip(serial, parallel)))


# --------------------------------------------------------------------------- #
#  Test 6: plots                                                              #
# --------------------------------------------------------------------------- #


def test_plots(outdir: Path, verbose: int) -> None:
    print("\n[6] Visualisation outputs")
    aln = IntegerSequenceAligner(debug=True, verbose=0)
    r = aln.align([10, 21, 4, 7, 4, 9, 12, 4, 18, 3],
                  [10, 55, 4, 7, 9, 12, 4, 4, 18, 3, 99])
    otm = IntegerSequenceAligner(verbose=0).align_one_to_many(
        [1, 2, 3, 4, 5],
        [[1, 2, 3, 4, 5], [1, 2, 3, 4], [1, 7, 7, 7, 3, 4, 5], [9, 8, 7, 6, 5]])
    mtm = IntegerSequenceAligner(verbose=0).align_many_to_many(
        [[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[7, 8, 9], [1, 2, 3], [1, 3, 5]])
    msa = IntegerSequenceAligner(verbose=0).align_multiple(
        [[1, 2, 3, 4, 5], [1, 2, 9, 3, 4, 5], [0, 1, 2, 3, 4, 5]])

    files = {
        "01_pairwise_alignment.png": lambda p: isa.plot_alignment(r, save=str(p)),
        "02_dp_heatmap.png": lambda p: isa.plot_dp_matrix(r, save=str(p)),
        "03_one_to_many_scores.png": lambda p: isa.plot_score_matrix(
            otm.scores, row_labels=[f"q{i}" for i in range(len(otm.results))],
            col_labels=["score"], identities=otm.identities, save=str(p)),
        "04_one_to_many_msa.png": lambda p: isa.plot_msa(otm.msa, save=str(p)),
        "05_many_to_many_matrix.png": lambda p: isa.plot_score_matrix(
            mtm.score_matrix, row_labels=[f"A{i}" for i in range(3)],
            col_labels=[f"B{j}" for j in range(3)],
            identities=mtm.identity_matrix, assignment=mtm.assignment, save=str(p)),
        "06_star_msa.png": lambda p: isa.plot_msa(msa, save=str(p)),
    }
    ok_all = True
    for name, fn in files.items():
        path = outdir / name
        try:
            fn(path)
            ok = path.exists() and path.stat().st_size > 15_000
            # blank-image guard: at least 0.5% of pixels must be non-white
            img = np.asarray(__import__("matplotlib.image", fromlist=["imread"]).imread(str(path)))
            nonwhite = float((img[..., :3] < 0.95).any(axis=-1).mean())
            ok = ok and nonwhite > 0.005
            check(f"plot {name}", ok, f"{path.stat().st_size // 1024} KB, "
                                       f"{nonwhite:.1%} non-white pixels")
        except Exception as exc:
            ok_all = False
            check(f"plot {name}", False, str(exc))
            continue
        ok_all &= ok
    if not ok_all:
        pass


# --------------------------------------------------------------------------- #
#  Performance benchmarks                                                     #
# --------------------------------------------------------------------------- #


def benchmark(quick: bool, report_lines) -> None:
    print("\n[7] Performance benchmarks")
    rng = np.random.default_rng(42)
    rows = []

    aln = IntegerSequenceAligner(verbose=0)
    a = rng.integers(0, 50, size=1000).tolist()
    b = list(a)
    for i in range(0, 1000, 13):     # sprinkle edits
        b[i] = int(rng.integers(0, 50))
    b.insert(400, 42)
    b.pop(750)

    t0 = time.perf_counter()
    r_full = aln.align(a, b)
    t_full = time.perf_counter() - t0
    rows.append(("pairwise 1000x1001, full exact DP", t_full, f"score {r_full.score:g}"))

    band_aln = IntegerSequenceAligner(band=64, verbose=0)
    t0 = time.perf_counter()
    r_band = band_aln.align(a, b)
    t_band = time.perf_counter() - t0
    rows.append(("same pair, banded (band=64)", t_band,
                 f"score {r_band.score:g} (exact here: {r_band.identity:.0%} identical)"))

    if not quick:
        a2 = rng.integers(0, 80, size=2000).tolist()
        b2 = list(a2)
        for i in range(0, 2000, 29):
            b2[i] = int(rng.integers(0, 80))
        t0 = time.perf_counter()
        r2 = aln.align(a2, b2)
        t2 = time.perf_counter() - t0
        rows.append(("pairwise 2000x2000, full exact DP", t2, f"score {r2.score:g}"))

    qs = [rng.integers(0, 30, size=250).tolist() for _ in range(60)]
    ref = rng.integers(0, 30, size=250).tolist()
    ser = IntegerSequenceAligner(verbose=0)
    t0 = time.perf_counter()
    ser.align_one_to_many(ref, qs, build_msa=False)
    t_ser = time.perf_counter() - t0
    rows.append(("one-to-many 60x250 queries, serial", t_ser, ""))

    par = IntegerSequenceAligner(n_jobs=2, verbose=0)
    t0 = time.perf_counter()
    par.align_one_to_many(ref, qs, build_msa=False)
    t_par = time.perf_counter() - t0
    rows.append(("one-to-many 60x250 queries, n_jobs=2", t_par,
                 f"{t_ser / t_par:.2f}x speedup"))

    print(f"  {'benchmark':<45} {'seconds':>9}   notes")
    for name, t, note in rows:
        print(f"  {name:<45} {t:>9.3f}   {note}")
        report_lines.append(f"  {name:<45} {t:>9.3f}   {note}")
    report_lines.append("")


# --------------------------------------------------------------------------- #
#  Showcase demo                                                              #
# --------------------------------------------------------------------------- #


def demo_showcase(outdir: Path, verbose: int, report_lines) -> None:
    print("\n" + "=" * 78)
    print("DEMO -- variable-length integer sequence alignment in action")
    print("=" * 78)

    # ---- Example 1: one-to-one with full debugging ------------------------- #
    print("\n--- Example 1: one-to-one maximal alignment (verbose + debug) ---")
    aln = IntegerSequenceAligner(verbose=verbose, debug=True)
    a = [10, 21, 4, 7, 4, 9, 12, 4, 18, 3, 5, 6, 2, 8, 11]
    b = [10, 21, 4, 7, 9, 12, 4, 4, 18, 3, 6, 2, 8, 11, 5, 99]
    res = aln.align(a, b)
    print(res.to_text())
    report_lines.append("Example 1: one-to-one")
    report_lines.append(res.to_text())
    print("fine blocks:")
    for blk in res.blocks:
        print("   ", blk)
    print("coarse (anchor / flexible) view:")
    for blk in res.coarse_alignment(min_anchor=2):
        print("   ", blk)
    report_lines.append("coarse blocks:\n" +
                        "\n".join(f"  {b_}" for b_ in res.coarse_alignment(min_anchor=2)))
    isa.plot_alignment(res, save=str(outdir / "demo1_pairwise.png"))
    isa.plot_dp_matrix(res, save=str(outdir / "demo1_dp_heatmap.png"))

    # ---- Example 2: all co-optimal alignments ------------------------------ #
    print("\n--- Example 2: enumerating every co-optimal alignment ---")
    tie_sc = ScoringScheme(mismatch=-1.5)
    tie_aln = IntegerSequenceAligner(tie_sc, max_optimal_paths="all", verbose=0)
    r = tie_aln.align([1, 2], [2, 1])
    print(f"score {r.score:g} has {r.n_optimal_paths} distinct optimal layouts:")
    for k, p in enumerate(r.optimal_paths, 1):
        print(f"   path {k}: " + "  ".join(
            f"({x if x is not None else '-'},{y if y is not None else '-'})"
            for x, y in zip(p["aligned_a"], p["aligned_b"])))
    report_lines.append(f"Example 2: {r.n_optimal_paths} co-optimal layouts for "
                        f"[1,2] vs [2,1] with mismatch=-1.5")

    # ---- Example 3: one-to-many -------------------------------------------- #
    print("\n--- Example 3: one reference vs many noisy queries ---")
    aln2 = IntegerSequenceAligner(verbose=verbose)
    rng = np.random.default_rng(123)
    ref = [5, 5, 12, 3, 8, 8, 1, 4, 4, 9, 2, 7, 6, 6, 11, 10, 3, 3, 8, 2]
    queries = [list(ref)]
    for _ in range(7):
        q = list(ref)
        for _ in range(int(rng.integers(1, 4))):
            q[int(rng.integers(0, len(q)))] = int(rng.integers(0, 15))
        if rng.random() < 0.7:
            q.insert(int(rng.integers(0, len(q))), int(rng.integers(0, 15)))
        queries.append(q)
    otm = aln2.align_one_to_many(ref, queries)
    print(f"  query   score    identity   matches")
    for i, r in enumerate(otm.results):
        mark = "  <- best" if i == otm.best_index else ""
        print(f"  q{i:<5}  {r.score:>7.2f}  {r.identity:>7.1%}  {r.matches:>4}{mark}")
    print("\n" + otm.msa.to_text(width=40))
    report_lines.append(f"Example 3: one-to-many, best query q{otm.best_index} "
                        f"(score {otm.scores[otm.best_index]:g})")
    isa.plot_score_matrix(otm.scores,
                          row_labels=[f"q{i}" for i in range(len(otm.results))],
                          col_labels=["score"], identities=otm.identities,
                          save=str(outdir / "demo3_one_to_many_scores.png"))
    isa.plot_msa(otm.msa, save=str(outdir / "demo3_one_to_many_msa.png"))

    # ---- Example 4: many-to-many ------------------------------------------- #
    print("\n--- Example 4: group A vs group B (cross matching) ---")
    group_a = [[1, 2, 3, 4, 5, 6], [10, 11, 12, 13, 14], [20, 21, 22, 23],
               [30, 31, 32, 33, 34, 35, 36]]
    group_b = [[20, 21, 22, 23], [30, 31, 99, 32, 33, 34, 35, 36],
               [10, 11, 12, 13, 14], [1, 2, 3, 4, 5, 6]]
    mtm = aln2.align_many_to_many(group_a, group_b)
    print("  score matrix (rows: A, cols: B):")
    print("        " + "".join(f"{f'B{j}':>9}" for j in range(len(group_b))))
    for i, row in enumerate(mtm.score_matrix):
        print(f"  A{i:<4}" + "".join(f"{v:>9.2f}" for v in row))
    print("\n  best assignment (Hungarian):")
    for i, j, s in mtm.assignment:
        print(f"    A{i} <-> B{j}   score {s:g}")
    report_lines.append(f"Example 4: many-to-many assignment pairs "
                        f"{[(i, j) for i, j, _ in mtm.assignment]}")
    isa.plot_score_matrix(mtm.score_matrix,
                          row_labels=[f"A{i}" for i in range(len(group_a))],
                          col_labels=[f"B{j}" for j in range(len(group_b))],
                          identities=mtm.identity_matrix, assignment=mtm.assignment,
                          save=str(outdir / "demo4_many_to_many_matrix.png"))
    top_i, top_j, top_s = max(((i, j, mtm.score_matrix[i, j])
                               for i in range(len(group_a))
                               for j in range(len(group_b))), key=lambda t: t[2])
    isa.plot_alignment(mtm.results[top_i][top_j],
                       save=str(outdir / "demo4_top_pair.png"))

    # ---- Example 5: MSA of many sequences ----------------------------------- #
    print("\n--- Example 5: star MSA of 6 sequences with mixed edits ---")
    core = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    seqs = [
        list(core),
        list(core[:4]) + [99] + list(core[4:]),                 # substitution
        [77] + list(core),                                     # leading insertion
        list(core[:3]) + list(core[5:]),                       # deletion of 4,5
        list(core) + [88, 87],                                  # tail insertion
        list(core[:8]) + [66, 65] + list(core[8:]),            # mid insertion
    ]
    msa = aln2.align_multiple(seqs)
    print(msa.to_text(width=40))
    report_lines.append(f"Example 5: star MSA, {msa.n_sequences()} sequences x "
                        f"{msa.n_columns()} columns, mean conservation "
                        f"{msa.mean_conservation:.1%}")
    isa.plot_msa(msa, save=str(outdir / "demo5_star_msa.png"))


# --------------------------------------------------------------------------- #
#  Main                                                                        #
# --------------------------------------------------------------------------- #


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent / "alignment_plots"),
                    help="directory for plots and report")
    ap.add_argument("--verbose", type=int, default=1, choices=(0, 1, 2))
    ap.add_argument("--quick", action="store_true", help="skip the 2000x2000 benchmark")
    ap.add_argument("--selftest-only", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    isa.set_verbosity(args.verbose)
    print("=" * 78)
    print(f"intseq_aligner {isa.__version__} -- self-test + demo "
          f"(output dir: {outdir})")
    print("=" * 78)

    report_lines: list = []

    t0 = time.perf_counter()
    test_brute_force_equivalence(args.verbose)
    test_structural(args.verbose)
    test_gpu_fallback(args.verbose)
    test_msa(args.verbose)
    test_bulk_modes(args.verbose)
    test_plots(outdir, args.verbose)
    benchmark(args.quick, report_lines)
    print(f"\nself-test wall time: {time.perf_counter() - t0:.1f}s")

    print("\n" + "=" * 78)
    print(f"SELF-TEST SUMMARY: {len(PASSED)} passed, {len(FAILED)} failed")
    for name, detail in FAILED:
        print(f"  FAILED: {name}  {detail}")
    print("=" * 78)
    if FAILED or args.selftest_only:
        return 1 if FAILED else 0

    demo_showcase(outdir, args.verbose, report_lines)

    report_path = outdir / "alignment_report.txt"
    report_path.write_text(
        "intseq_aligner demo report\n===========================\n\n" +
        "\n".join(report_lines) + "\n")
    print(f"\nreport written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
