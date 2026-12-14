"""
intseq_aligner -- high-performance alignment of variable-length integer sequences
=================================================================================

A self-contained, production-quality toolkit for globally aligning sequences of
integer tokens (event codes, sensor ids, music notes, log tokens, ...).

Why it is more advanced than plain Needleman-Wunsch
---------------------------------------------------
* **Gotoh dynamic programming with affine gap penalties** (three coupled
  matrices M / X / Y).  A gap run of length k costs ``gap_open + k*gap_extend``
  instead of ``k * gap`` -- this models real indels far better and yields the
  mathematically **optimal (maximal) score** under the affine model.
* **Anti-diagonal NumPy vectorisation**: the DP is swept diagonal by
  diagonal, each diagonal computed with O(1) vectorised array operations.
  Only two rolling score diagonals are kept => O(m+n) score memory, plus a
  compact packed uint8 traceback-pointer matrix (2 bits per DP state).
* **Guaranteed-optimal traceback** reconstructs one canonical maximal
  alignment (deterministic, match-preferring tie-breaking), and can
  **enumerate *all* co-optimal alignments** (``max_optimal_paths``) using the
  retained score matrices with exact tie detection.
* **Banded mode** (``band=...``) restricts the DP to a diagonal band around
  the proportional main diagonal -- huge speed/memory win for similar-length
  sequences, and the optimal path whenever it stays inside the band.
* **Optional GPU acceleration** via CuPy.  The GPU backend evaluates the same
  anti-diagonal recurrences *batched over many sequence pairs at once*, which
  is the regime where GPUs actually help (one-to-many / many-to-many scoring
  of large collections).  A single long pair does not benefit -- the library
  measures the workload and decides for you (``gpu="auto"``), and silently
  falls back to the CPU engine if CuPy/CUDA is unavailable.

Alignment modes
---------------
one-to-one      ``aligner.align(a, b)``                  optimal global pairwise alignment
one-to-many     ``aligner.align_one_to_many(ref, qs)``   reference vs. every query,
                                                         ranked matches, consensus MSA
many-to-many    ``aligner.align_many_to_many(A, B)``    all cross pairs + best
                                                         assignment (greedy / Hungarian)
multiple MSA    ``aligner.align_multiple(seqs)``         centre-star progressive MSA
                                                         (robust, deterministic)

Element-level correspondence blocks are extracted from every alignment:
``result.blocks`` segments each region as ``1:1`` (single match),
``N:N`` (substituted segment), ``N:0`` / ``0:N`` (deletion / insertion runs),
and ``result.coarse_alignment()`` contracts divergent regions between match
anchors into flexible ``N:M`` (many-to-many), ``N:0`` and ``0:N`` blocks --
exactly the one-to-one / one-to-many / many-to-many element mappings users
usually want on top of a maximal alignment.

Verbosity, debug, progress
---------------------------
``verbose`` levels: 0 = warnings only, 1 = info + tqdm bars, 2 = debug
(per-diagonal timing, DP internals, GPU decisions).  ``debug=True`` forces
verbose=2 and retains the full score matrices (enabling DP heatmaps and
exact all-optimal-path enumeration).

Quick start
-----------
>>> from intseq_aligner import IntegerSequenceAligner, plot_alignment
>>> aln = IntegerSequenceAligner(verbose=1)
>>> res = aln.align([1, 2, 3, 4, 5], [1, 2, 9, 3, 4, 5])
>>> print(res.to_text())
>>> plot_alignment(res, save="alignment.png")

Dependencies: numpy (required), tqdm / matplotlib / scipy / cupy (optional,
each degrades gracefully).
"""

from __future__ import annotations

import logging
import math
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache
from math import ceil
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

__version__ = "1.0.0"
__all__ = [
    "ScoringScheme",
    "AlignmentBlock",
    "AlignmentResult",
    "OneToManyResult",
    "ManyToManyResult",
    "MSAResult",
    "IntegerSequenceAligner",
    "align",
    "set_verbosity",
    "plot_alignment",
    "plot_dp_matrix",
    "plot_score_matrix",
    "plot_msa",
]

# --------------------------------------------------------------------------- #
#  Logging, verbosity and tqdm plumbing                                       #
# --------------------------------------------------------------------------- #

_LOG = logging.getLogger("intseq_align")
if not _LOG.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                                      datefmt="%H:%M:%S"))
    _LOG.addHandler(_h)
    _LOG.propagate = False

_VERBOSITY_LEVELS = {0: logging.WARNING, 1: logging.INFO, 2: logging.DEBUG}


def set_verbosity(level: int = 1) -> None:
    """Set module verbosity. 0 = warnings, 1 = info + progress bars, 2 = debug."""
    lv = _VERBOSITY_LEVELS.get(int(level), logging.DEBUG if level > 2 else logging.WARNING)
    _LOG.setLevel(lv)
    for h in _LOG.handlers:
        h.setLevel(lv)


try:  # optional progress bars
    from tqdm import tqdm as _tqdm
except Exception:  # pragma: no cover
    _tqdm = None


def _progress(iterable, total=None, desc="", enabled=True, unit="it"):
    """Wrap an iterable with tqdm when enabled and tqdm is installed."""
    if not enabled or _tqdm is None:
        return iterable
    return _tqdm(iterable, total=total, desc=desc, unit=unit, leave=False)


# --------------------------------------------------------------------------- #
#  Errors and token handling                                                  #
# --------------------------------------------------------------------------- #


class IntseqError(ValueError):
    """Base error for invalid inputs to the aligner."""


def _validate_tokens(seq: Any, name: str) -> List[int]:
    """Convert an arbitrary iterable of integer tokens into a plain list of ints."""
    if seq is None:
        raise IntseqError(f"sequence {name!r} is None")
    if isinstance(seq, (str, bytes)):
        raise IntseqError(f"sequence {name!r} is a string; supply integers instead")
    try:
        arr = np.asarray(list(seq))
    except Exception as exc:
        raise IntseqError(f"sequence {name!r} is not iterable: {exc}") from exc
    if arr.size == 0:
        return []
    if arr.dtype.kind not in "iub":
        if arr.dtype.kind == "f":
            rounded = np.rint(arr)
            if not np.array_equal(rounded, arr):
                raise IntseqError(f"sequence {name!r} contains non-integral values")
            arr = rounded.astype(np.int64)
        elif arr.dtype.kind == "O":
            try:
                arr = np.asarray([int(x) for x in arr], dtype=np.int64)
            except Exception as exc:
                raise IntseqError(f"sequence {name!r} contains non-integer tokens: {exc}") from exc
        else:
            raise IntseqError(f"sequence {name!r} has unsupported dtype {arr.dtype}")
    return [int(x) for x in np.asarray(arr).ravel()]


# --------------------------------------------------------------------------- #
#  Scoring scheme                                                             #
# --------------------------------------------------------------------------- #


@dataclass
class ScoringScheme:
    """Affine-gap scoring model for integer tokens.

    Parameters
    ----------
    match, mismatch:
        Scores for equal / unequal aligned token pairs.
    gap_open, gap_extend:
        A gap run of length k costs ``gap_open + k * gap_extend``
        (both should be <= 0).  Default model: a single substitution
        (-1) is cheaper than opening a gap (-2.5), but long divergent
        runs are cheaper as one indel than as many mismatches.
    substitution:
        Optional fine-grained override.  Either
        * a dict ``{(token_a, token_b): score}`` (missing pairs fall back
          to match/mismatch; asymmetric pairs are auto-mirrored), or
        * a callable ``f(token_a, token_b) -> float``.
    """

    match: float = 2.0
    mismatch: float = -1.0
    gap_open: float = -2.0
    gap_extend: float = -0.5
    substitution: Optional[Union[Dict[Tuple[int, int], float], Callable[[int, int], float]]] = None

    _MAX_CALLABLE_ALPHABET = 512  # refuse to materialise huge callable matrices

    def __post_init__(self):
        self._cache: "OrderedDict[Tuple[int, ...], np.ndarray]" = OrderedDict()

    def validate(self) -> None:
        if self.gap_open > 0 or self.gap_extend > 0:
            raise IntseqError("gap_open and gap_extend must be <= 0 (they are penalties)")
        if self.gap_open > self.gap_extend:
            _LOG.warning("gap_open > gap_extend (extending a gap costs more than "
                         "opening one) is almost never intended")
        if self.match <= 0:
            _LOG.warning("match score <= 0 makes alignments degenerate; check your scoring")
        if self.substitution is not None and isinstance(self.substitution, dict):
            for k, v in self.substitution.items():
                if not (isinstance(k, tuple) and len(k) == 2):
                    raise IntseqError(f"substitution key {k!r} must be (token_a, token_b)")

    def pair_score(self, x: int, y: int) -> float:
        """Score a single aligned token pair (used by the rescore verifier)."""
        sub = self.substitution
        if sub is None:
            return self.match if x == y else self.mismatch
        if callable(sub):
            return float(sub(x, y))
        if (x, y) in sub:
            return float(sub[(x, y)])
        if (y, x) in sub:
            return float(sub[(y, x)])
        return self.match if x == y else self.mismatch

    def build_lookup(self, alphabet: Sequence[int]) -> np.ndarray:
        """Materialise a (u, u) float64 substitution matrix for sorted alphabet."""
        key = tuple(alphabet)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        u = len(alphabet)
        S = np.full((u, u), float(self.mismatch), dtype=np.float64)
        np.fill_diagonal(S, float(self.match))
        sub = self.substitution
        if sub is not None:
            if callable(sub):
                if u > self._MAX_CALLABLE_ALPHABET:
                    raise IntseqError(
                        f"callable substitution over {u} unique tokens would need {u*u} calls; "
                        "supply a dict or restrict the alphabet")
                pos = {t: i for i, t in enumerate(alphabet)}
                for i, x in enumerate(alphabet):
                    for j, y in enumerate(alphabet):
                        S[i, j] = float(sub(int(x), int(y)))
            else:
                pos = {t: i for i, t in enumerate(alphabet)}
                mirrored = 0
                for (x, y), v in sub.items():
                    i, j = pos.get(x), pos.get(y)
                    if i is None or j is None:
                        continue  # token not in this pair's alphabet; harmless
                    S[i, j] = float(v)
                    if (y, x) not in sub:
                        S[j, i] = float(v)
                        mirrored += 1
                if mirrored:
                    _LOG.debug("substitution matrix auto-mirrored %d asymmetric entries", mirrored)
        if len(self._cache) >= 64:
            self._cache.popitem(last=False)
        self._cache[key] = S
        return S


# --------------------------------------------------------------------------- #
#  Core engine: vectorised Gotoh DP (CPU) with packed traceback pointers       #
# --------------------------------------------------------------------------- #

_NEG = -np.inf  # impossible-cell sentinel; only finite additions occur, so no NaNs


def _band_ok(i_vals: np.ndarray, j_vals: np.ndarray, m: int, n: int, band: Optional[int]) -> Optional[np.ndarray]:
    """Boolean mask of cells within `band` cells of the proportional main diagonal
    (measured along the shorter axis).  |i - j*m/n| <= band  <=>  |i*n - j*m| <= band*n."""
    if band is None:
        return None
    return np.abs(i_vals * n - j_vals * m) <= float(band) * n


def _run_gotoh_cpu(ia: np.ndarray,
                   ib: np.ndarray,
                   S: np.ndarray,
                   gap_open: float,
                   gap_extend: float,
                   band: Optional[int],
                   keep_scores: bool,
                   debug: bool = False
                   ) -> Tuple[float, Optional[np.ndarray], Tuple[float, float, float],
                              Optional[Dict[str, np.ndarray]], Optional[np.ndarray]]:
    """Sweep the Gotoh DP anti-diagonal by anti-diagonal.

    Convention (after the caller has swapped so that m = len(ia) <= len(ib) = n):
        M[i, j] : best score of a[:i] vs b[:j] ending with token pair  a_i <-> b_j
        X[i, j] : ending with a_i aligned to a gap in b   (consumes a)
        Y[i, j] : ending with a gap in a aligned to b_j   (consumes b)

    Diagonals are stored padded to length m+1 and indexed by i (cell (i, d-i)),
    which costs no waste because every anti-diagonal has at most min(m,n)+1 = m+1
    valid cells.  Traceback pointers are packed 2 bits per state into one uint8.

    Returns
    -------
    (score, P, finals, matrices_or_None, sub_matrix_or_None)
        P : (m+1, n+1) uint8 pointer grid (None when not requested)
        finals : (M[m,n], X[m,n], Y[m,n])
        matrices : dict with 'M','X','Y' full score grids (float64) -- only when
            keep_scores (used for DP heatmaps and all-optimal-path enumeration)
        sub_matrix : (m, n) float64 matrix of substitution scores a_i vs b_j.
    """
    m, n = len(ia), len(ib)
    size = m + 1
    i_arr = np.arange(size, dtype=np.int64)
    im1 = np.clip(i_arr - 1, 0, max(m - 1, 0))
    go_ge = float(gap_open) + float(gap_extend)
    ge = float(gap_extend)
    # dummy pads keep the clipped gathers valid for empty sequences; their
    # values are always masked out by the per-state validity masks
    if m == 0:
        ia = np.zeros(1, dtype=np.int64)
    if n == 0:
        ib = np.zeros(1, dtype=np.int64)

    # --- diagonal d = 0 -----------------------------------------------------
    Mcur = np.full(size, _NEG)
    Xcur = np.full(size, _NEG)
    Ycur = np.full(size, _NEG)
    Mcur[0] = 0.0
    Mprev1, Xprev1, Yprev1 = Mcur, Xcur, Ycur
    Mprev2 = np.full(size, _NEG)
    Xprev2 = np.full(size, _NEG)
    Yprev2 = np.full(size, _NEG)

    P = np.zeros((size, n + 1), dtype=np.uint8)
    mats: Optional[Dict[str, np.ndarray]] = None
    if keep_scores:
        mats = {"M": np.full((size, n + 1), _NEG),
                "X": np.full((size, n + 1), _NEG),
                "Y": np.full((size, n + 1), _NEG)}
        mats["M"][0, 0] = 0.0

    if debug:
        _LOG.debug("DP start: m=%d n=%d (short axis padded diag width %d), band=%s, keep_scores=%s",
                   m, n, size, band, keep_scores)
        t_start = time.perf_counter()
        t_mark, d_mark = t_start, 0

    n_diag = m + n
    for d in range(1, n_diag + 1):
        j_arr = d - i_arr                       # may be <0 or >n at the extremes
        inwin = (j_arr >= 0) & (j_arr <= n)     # cells that exist on this diagonal
        validM = inwin & (i_arr >= 1) & (j_arr >= 1)
        validX = inwin & (i_arr >= 1)
        validY = inwin & (j_arr >= 1)
        ok = _band_ok(i_arr, j_arr, m, n, band)
        if ok is not None:
            validM &= ok
            validX &= ok
            validY &= ok

        # substitution scores a[i-1] vs b[j-1] (clipped gathers; masked cells die)
        ai = ia[im1]
        bj = ib[np.clip(j_arr - 1, 0, max(n - 1, 0))]
        sub = S[ai, bj]

        # --- M state ---------------------------------------------------------
        cM = np.stack((Mprev2[im1], Xprev2[im1], Yprev2[im1]))
        bestM = cM.max(axis=0)
        ptrM = cM.argmax(axis=0)
        Mnew = np.where(validM, bestM + sub, _NEG)

        # --- X state (consumes a, gap in b) ----------------------------------
        cX = np.stack((Mprev1[im1] + go_ge, Xprev1[im1] + ge, Yprev1[im1] + go_ge))
        bestX = cX.max(axis=0)
        ptrX = cX.argmax(axis=0)
        Xnew = np.where(validX, bestX, _NEG)

        # --- Y state (gap in a, consumes b) ----------------------------------
        # candidate order is ALWAYS (M, X, Y) so the packed 2-bit pointer code
        # has one universal meaning across all three states
        cY = np.stack((Mprev1 + go_ge, Xprev1 + go_ge, Yprev1 + ge))
        bestY = cY.max(axis=0)
        ptrY = cY.argmax(axis=0)
        Ynew = np.where(validY, bestY, _NEG)

        # --- pack traceback pointers for existing cells ---------------------
        lo = max(0, d - n)
        hi = min(m, d)
        if hi >= lo:
            ii = i_arr[lo:hi + 1]
            jj = j_arr[lo:hi + 1]
            P[ii, jj] = ptrM[lo:hi + 1] | (ptrX[lo:hi + 1] << 2) | (ptrY[lo:hi + 1] << 4)
            if mats is not None:
                mats["M"][ii, jj] = Mnew[lo:hi + 1]
                mats["X"][ii, jj] = Xnew[lo:hi + 1]
                mats["Y"][ii, jj] = Ynew[lo:hi + 1]

        Mprev2, Xprev2, Yprev2 = Mprev1, Xprev1, Yprev1
        Mprev1, Xprev1, Yprev1 = Mnew, Xnew, Ynew

        if debug and _LOG.isEnabledFor(logging.DEBUG) and (d - d_mark) >= 500:
            now = time.perf_counter()
            finite = Mnew[np.isfinite(Mnew)]
            _LOG.debug("  diagonals %d-%d/%d in %.3fs | best finite M on diag: %s",
                       d_mark + 1, d, n_diag, now - t_mark,
                       float(finite.max()) if finite.size else "-inf")
            t_mark, d_mark = now, d

    finals = (float(Mprev1[m]), float(Xprev1[m]), float(Yprev1[m]))
    if not any(map(math.isfinite, finals)):
        raise IntseqError("no finite alignment path exists (band too narrow? "
                          f"band={band} for m={m}, n={n})")
    score = max(finals)

    sub_matrix = None
    if keep_scores:
        if m and n:
            sub_matrix = S[ia[:m, None], ib[None, :n]]
        else:
            sub_matrix = np.zeros((m, n), dtype=np.float64)

    if debug:
        elapsed = time.perf_counter() - t_start if debug else 0.0
        _LOG.debug("DP done: %d diagonals in %.3fs | finals M=%.3f X=%.3f Y=%.3f -> score %.3f",
                   n_diag, elapsed, *finals, score)
    return score, P, finals, mats, sub_matrix


_STATE_M, _STATE_X, _STATE_Y = 0, 1, 2


def _traceback(P: np.ndarray, m: int, n: int, finals: Tuple[float, float, float],
               short: Sequence[int], long_: Sequence[int]
               ) -> Tuple[List[Tuple[Optional[int], Optional[int]]], List[Tuple[int, int, int]], int]:
    """Walk the packed pointer grid from (m, n) back to (0, 0).

    Returns (columns, path, end_state) in the *internal swapped* coordinate
    system; each column carries actual token values
    (short_token | None, long_token | None).  Ties at the terminal are broken
    M > X > Y (prefer ending on a match).
    """
    vals = np.array(finals, dtype=np.float64)
    st = int(np.argmax(vals))
    i, j = m, n
    cols: List[Tuple[Optional[int], Optional[int]]] = []
    path: List[Tuple[int, int, int]] = [(i, j, st)]
    guard = m + n + 2
    while not (i == 0 and j == 0):
        if len(path) > guard:
            raise RuntimeError("traceback exceeded m+n steps -- pointer grid corrupted")
        code = int((P[i, j] >> (2 * st)) & 3)
        if st == _STATE_M:
            cols.append((short[i - 1], long_[j - 1]))
            i, j = i - 1, j - 1
        elif st == _STATE_X:
            cols.append((short[i - 1], None))
            i -= 1
        else:
            cols.append((None, long_[j - 1]))
            j -= 1
        st = code
        path.append((i, j, st))
    if st != _STATE_M:
        raise RuntimeError(f"traceback ended at (0,0) in non-M state {st} -- internal bug")
    cols.reverse()
    return cols, path, int(np.argmax(vals))


def _all_optimal_paths(mats: Dict[str, np.ndarray],
                       sub_matrix: np.ndarray,
                       m: int, n: int,
                       short: Sequence[int], long_: Sequence[int],
                       gap_open: float, gap_extend: float,
                       max_paths: int,
                       tol_abs: float = 1e-9) -> List[Tuple[float, List[Tuple[Optional[int], Optional[int]]]]]:
    """Enumerate *all* co-optimal alignments (up to ``max_paths``) via DFS on the
    retained score matrices with exact tie detection.

    Returns a list of (score, columns) pairs, deduplicated by column layout.
    The canonical traceback is always included (it is an optimal path).
    """
    Ms, Xs, Ys = mats["M"], mats["X"], mats["Y"]
    go_ge = gap_open + gap_extend
    finals = (Ms[m, n], Xs[m, n], Ys[m, n])
    best = max(finals)
    out: "OrderedDict[Tuple, float]" = OrderedDict()
    steps = 0
    max_steps = 2_000_000

    # iterative DFS: stack of (i, j, st, cols_tuple_so_far); seeded from EVERY
    # terminal state achieving the maximum (several end states may tie)
    stack: List[Tuple[int, int, int, Tuple]] = []
    for st0 in (_STATE_M, _STATE_X, _STATE_Y):
        v = finals[st0]
        if math.isfinite(v) and abs(v - best) <= tol_abs * max(1.0, abs(best)):
            stack.append((m, n, st0, ()))
    while stack and len(out) < max_paths and steps < max_steps:
        i, j, st, cols = stack.pop()
        steps += 1
        if i == 0 and j == 0:
            out.setdefault(cols, best)
            continue
        cur = Ms[i, j] if st == _STATE_M else (Xs[i, j] if st == _STATE_X else Ys[i, j])
        if st == _STATE_M:
            pi, pj = i - 1, j - 1
            cost = sub_matrix[i - 1, j - 1]
            col = (short[i - 1], long_[j - 1])
            cand = ((Ms[pi, pj] + cost, _STATE_M, col),
                    (Xs[pi, pj] + cost, _STATE_X, col),
                    (Ys[pi, pj] + cost, _STATE_Y, col))
        elif st == _STATE_X:
            pi, pj = i - 1, j
            cand = ((Ms[pi, pj] + go_ge, _STATE_M, (short[i - 1], None)),
                    (Xs[pi, pj] + gap_extend, _STATE_X, (short[i - 1], None)),
                    (Ys[pi, pj] + go_ge, _STATE_Y, (short[i - 1], None)))
        else:
            pi, pj = i, j - 1
            cand = ((Ms[pi, pj] + go_ge, _STATE_M, (None, long_[j - 1])),
                    (Ys[pi, pj] + gap_extend, _STATE_Y, (None, long_[j - 1])),
                    (Xs[pi, pj] + go_ge, _STATE_X, (None, long_[j - 1])))
        for val, pst, col in cand:
            if math.isfinite(val) and abs(val - cur) <= tol_abs * max(1.0, abs(cur)):
                # candidate must equal the stored optimum of this state exactly
                stack.append((pi, pj, pst, cols + (col,)))
    if len(out) >= max_paths:
        _LOG.warning("all-optimal enumeration hit the cap of %d paths; results truncated", max_paths)
    if steps >= max_steps:
        _LOG.warning("all-optimal enumeration hit the step cap; results may be truncated")
    if not out:  # pragma: no cover -- defensive
        _LOG.error("all-optimal enumeration found no path although DP succeeded")
    # DFS accumulates columns from the terminal back to (0,0): restore forward order
    return [(float(best), list(reversed(cols))) for cols, sc in out.items()]


def _rescore_columns(aligned_a: Sequence[Optional[int]],
                     aligned_b: Sequence[Optional[int]],
                     scoring: ScoringScheme) -> float:
    """Independently re-score an explicit alignment (verifier + user utility)."""
    if len(aligned_a) != len(aligned_b):
        raise IntseqError("aligned rows must have equal length")
    total = 0.0
    prev_a_gap = prev_b_gap = False
    for x, y in zip(aligned_a, aligned_b):
        if x is None and y is None:
            continue  # never produced by the aligner, tolerated by the scorer
        if x is not None and y is not None:
            total += scoring.pair_score(x, y)
            prev_a_gap = prev_b_gap = False
        elif x is None:  # gap in a
            total += scoring.gap_extend if prev_a_gap else scoring.gap_open + scoring.gap_extend
            prev_a_gap, prev_b_gap = True, False
        else:            # gap in b
            total += scoring.gap_extend if prev_b_gap else scoring.gap_open + scoring.gap_extend
            prev_a_gap, prev_b_gap = False, True
    return total


# --------------------------------------------------------------------------- #
#  Alignment results, blocks and element-level mapping types                  #
# --------------------------------------------------------------------------- #


@dataclass
class AlignmentBlock:
    """A maximal run of homogeneous alignment columns.

    kind:     'match' | 'mismatch' | 'mixed' | 'gap_in_a' | 'gap_in_b'
              | 'anchor' | 'flexible'   (last two: coarse blocks only)
    mapping:  element-level mapping type of the block:
              '1:1' single token pair, 'N:N' substitution segment,
              'N:0' deletion (gap in a), '0:N' insertion (gap in b),
              'N:M' many-to-many flexible region (coarse blocks).
    Ranges are token-index ranges [start, end) into the *ungapped* sequences
    and may be empty (start == end) for coarse blocks.
    """

    kind: str
    mapping: str
    a_start: int
    a_end: int
    b_start: int
    b_end: int
    n_columns: int
    n_matches: int

    def __repr__(self) -> str:
        return (f"Block({self.kind},{self.mapping},A[{self.a_start}:{self.a_end}]"
                f"~B[{self.b_start}:{self.b_end}],cols={self.n_columns},matches={self.n_matches})")


def _extract_segments(aligned_a: Sequence[Optional[int]],
                      aligned_b: Sequence[Optional[int]]) -> List[AlignmentBlock]:
    """Segment an alignment into maximal runs: both-non-gap runs ('match' /
    'mismatch' / 'mixed') and single-sided gap runs ('gap_in_a' / 'gap_in_b')."""
    blocks: List[AlignmentBlock] = []
    L = len(aligned_a)
    c = 0
    ai = bi = 0  # consumed token counters on each side
    while c < L:
        x, y = aligned_a[c], aligned_b[c]
        if x is not None and y is not None:
            start_c, start_a, start_b = c, ai, bi
            matches = 0
            while c < L and aligned_a[c] is not None and aligned_b[c] is not None:
                if aligned_a[c] == aligned_b[c]:
                    matches += 1
                c += 1
                ai += 1
                bi += 1
            n = c - start_c
            kind = "match" if matches == n else ("mismatch" if matches == 0 else "mixed")
            blocks.append(AlignmentBlock(kind, "1:1" if n == 1 else "N:N",
                                         start_a, ai, start_b, bi, n, matches))
        elif x is None:  # gap in a, tokens on the b side
            start_c, start_b = c, bi
            while c < L and aligned_a[c] is None:
                c += 1
                bi += 1
            blocks.append(AlignmentBlock("gap_in_a", "0:N", ai, ai, start_b, bi,
                                         c - start_c, 0))
        else:            # gap in b, tokens on the a side
            start_c, start_a = c, ai
            while c < L and aligned_b[c] is None:
                c += 1
                ai += 1
            blocks.append(AlignmentBlock("gap_in_b", "N:0", start_a, ai, bi, bi,
                                         c - start_c, 0))
    return blocks


@dataclass
class AlignmentResult:
    """Complete result of one optimal global alignment."""

    seq_a: Tuple[int, ...]
    seq_b: Tuple[int, ...]
    aligned_a: Tuple[Optional[int], ...]
    aligned_b: Tuple[Optional[int], ...]
    score: float
    matches: int
    mismatches: int
    gaps_in_a: int
    gaps_in_b: int
    gap_runs_in_a: int
    gap_runs_in_b: int
    n_columns: int
    identity: float
    similarity: float
    blocks: List[AlignmentBlock] = field(default_factory=list)
    path: List[Tuple[int, int, int]] = field(default_factory=list)
    matrices: Optional[Dict[str, np.ndarray]] = None
    sub_matrix: Optional[np.ndarray] = None
    optimal_paths: Optional[List[Dict[str, Any]]] = None  # ALL co-optimal alignments (incl. the canonical one) when enumeration was requested
    n_optimal_paths: int = 1
    elapsed: float = 0.0
    used_gpu: bool = False
    banded: bool = False
    band: Optional[int] = None
    _swapped: bool = False
    _scoring: Optional[ScoringScheme] = None

    # ---------------- analysis helpers ---------------- #

    def coarse_alignment(self, min_anchor: int = 2) -> List[AlignmentBlock]:
        """Match anchors (runs of >= min_anchor equal tokens) plus flexible
        'N:M' / 'N:0' / '0:N' regions between them -- the practical one-to-one
        / one-to-many / many-to-many element mapping view of the alignment."""
        fine = _extract_segments(self.aligned_a, self.aligned_b)
        anchors = [b for b in fine if b.kind == "match" and b.n_columns >= min_anchor]
        out: List[AlignmentBlock] = []
        pa = pb = 0
        for anc in anchors:
            if anc.a_start > pa or anc.b_start > pb:
                na, nb = anc.a_start - pa, anc.b_start - pb
                out.append(AlignmentBlock(
                    "flexible",
                    "N:M" if (na and nb) else ("N:0" if na else "0:N"),
                    pa, anc.a_start, pb, anc.b_start, max(na, nb), 0))
            out.append(AlignmentBlock("anchor", "1:1", anc.a_start, anc.a_end,
                                      anc.b_start, anc.b_end, anc.n_columns, anc.n_matches))
            pa, pb = anc.a_end, anc.b_end
        if pa < len(self.seq_a) or pb < len(self.seq_b):
            out.append(AlignmentBlock(
                "flexible",
                "N:M" if (pa < len(self.seq_a) and pb < len(self.seq_b))
                else ("N:0" if pa < len(self.seq_a) else "0:N"),
                pa, len(self.seq_a), pb, len(self.seq_b),
                max(len(self.seq_a) - pa, len(self.seq_b) - pb), 0))
        return out

    def rescore(self) -> float:
        """Independently re-score this alignment from its explicit columns."""
        if self._scoring is None:
            raise IntseqError("no scoring scheme attached to this result")
        return _rescore_columns(self.aligned_a, self.aligned_b, self._scoring)

    def mapping_counts(self) -> Dict[str, int]:
        """Counts of element-level mapping types among fine blocks."""
        counts: Dict[str, int] = {"1:1": 0, "N:N": 0, "N:0": 0, "0:N": 0}
        for b in self.blocks:
            counts[b.mapping] = counts.get(b.mapping, 0) + 1
        return counts

    # ---------------- presentation ---------------- #

    def summary(self) -> str:
        mc = self.mapping_counts()
        alt = f", optimal_paths={self.n_optimal_paths}" if self.optimal_paths is not None else ""
        gpu = ", GPU" if self.used_gpu else ", CPU"
        band = f", band={self.band}" if self.banded else ""
        return (f"score={self.score:g}, identity={self.identity:.1%}, "
                f"matches={self.matches}, mismatches={self.mismatches}, "
                f"gaps(a/b)={self.gaps_in_a}/{self.gaps_in_b}, "
                f"blocks(1:1/N:N/N:0/0:N)={mc.get('1:1', 0)}/{mc.get('N:N', 0)}/"
                f"{mc.get('N:0', 0)}/{mc.get('0:N', 0)}"
                f"{alt}{gpu}{band}, {self.elapsed*1000:.1f} ms")

    def to_text(self, width: int = 60, show_header: bool = True) -> str:
        """Pretty monospace rendering: token rows plus a symbol row
        ('|' match, 'x' mismatch, ' ' gap column)."""
        cols = list(zip(self.aligned_a, self.aligned_b))
        if not cols:
            return "(empty alignment)"
        per_cell = 5
        chunk = max(1, width // per_cell)
        out = []
        if show_header:
            out.append(f"Alignment: |A|={len(self.seq_a)}, |B|={len(self.seq_b)} -- {self.summary()}")
            out.append("")
        for s in range(0, len(cols), chunk):
            part = cols[s:s + chunk]
            row_a, row_s, row_b = [], [], []
            for x, y in part:
                xa = "-" if x is None else str(x)
                yb = "-" if y is None else str(y)
                sym = " " if (x is None or y is None) else ("|" if x == y else "x")
                row_a.append(f"{xa:>4}")
                row_s.append(f"{'':>3}{sym}")
                row_b.append(f"{yb:>4}")
            prefix = f"[{s:>4}] "
            out.append(prefix + " ".join(row_a))
            out.append(" " * len(prefix) + " ".join(row_s))
            out.append(prefix + " ".join(row_b))
            out.append("")
        return "\n".join(out)

    def as_dict(self) -> Dict[str, Any]:
        """JSON-friendly serialisation (matrices excluded)."""
        return {
            "seq_a": list(self.seq_a),
            "seq_b": list(self.seq_b),
            "aligned_a": list(self.aligned_a),
            "aligned_b": list(self.aligned_b),
            "score": self.score,
            "matches": self.matches,
            "mismatches": self.mismatches,
            "gaps_in_a": self.gaps_in_a,
            "gaps_in_b": self.gaps_in_b,
            "n_columns": self.n_columns,
            "identity": self.identity,
            "blocks": [vars(b) for b in self.blocks],
            "elapsed": self.elapsed,
        }

    def __repr__(self) -> str:
        return f"AlignmentResult({self.summary()})"

    def __len__(self) -> int:
        return self.n_columns


# --------------------------------------------------------------------------- #
#  Centre-star multiple sequence alignment                                    #
# --------------------------------------------------------------------------- #


def _star_merge(center: Sequence[int],
                pair_alignments: Sequence[Tuple[List[Optional[int]], List[Optional[int]]]]
                ) -> Tuple[List[List[Optional[int]]], List[int]]:
    """Merge pairwise alignments (center-with-gaps, other-with-gaps) into an MSA.

    ``pair_alignments`` must be given best-match-first; the center is row 0.
    Both rows of each pair are the *same* center token sequence with gap runs
    spliced in, so merging is a deterministic two-pointer walk over the union
    of gap positions.
    """
    rows: List[List[Optional[int]]] = [list(center)]
    for ccols, ocols in pair_alignments:
        cur = rows[0]  # current MSA center row (tokens + None gaps)
        newc, newo = list(ccols), list(ocols)
        ops: List[Tuple[str, int]] = []
        pa = pb = 0
        while pa < len(cur) or pb < len(newc):
            if pa < len(cur) and pb < len(newc) and cur[pa] is not None and newc[pb] is not None:
                if cur[pa] != newc[pb]:
                    raise RuntimeError("center rows diverged while merging -- internal bug")
                ops.append(("t", 1))
                pa += 1
                pb += 1
            elif pa < len(cur) and cur[pa] is None:
                k = 0
                while pa < len(cur) and cur[pa] is None:
                    k += 1
                    pa += 1
                ops.append(("gA", k))   # gap columns that already exist in the MSA
            elif pb < len(newc) and newc[pb] is None:
                k = 0
                while pb < len(newc) and newc[pb] is None:
                    k += 1
                    pb += 1
                ops.append(("gB", k))   # gap columns new to the MSA
            else:  # pragma: no cover -- defensive
                raise RuntimeError("unbalanced center rows while merging -- internal bug")
        new_rows: List[List[Optional[int]]] = []
        for r in rows:
            nr: List[Optional[int]] = []
            oc = 0
            for op, k in ops:
                if op == "t":
                    nr.append(r[oc])
                    oc += 1
                elif op == "gA":
                    nr.extend(r[oc:oc + k])
                    oc += k
                else:
                    nr.extend([None] * k)
            if oc != len(r):  # pragma: no cover -- defensive
                raise RuntimeError("row length mismatch while merging -- internal bug")
            new_rows.append(nr)
        orow: List[Optional[int]] = []
        nc = 0
        for op, k in ops:
            if op == "t":
                orow.append(newo[nc])
                nc += 1
            elif op == "gB":
                orow.extend(newo[nc:nc + k])
                nc += k
            else:
                orow.extend([None] * k)
        if nc != len(newo):  # pragma: no cover -- defensive
            raise RuntimeError("merged row length mismatch -- internal bug")
        new_rows.append(orow)
        rows = new_rows
    L = {len(r) for r in rows}
    if len(L) != 1:  # pragma: no cover -- defensive
        raise RuntimeError(f"MSA rows have unequal lengths {L} -- internal bug")
    return rows


def _msa_column_stats(rows: Sequence[Sequence[Optional[int]]]
                      ) -> Tuple[np.ndarray, np.ndarray, List[Optional[int]]]:
    """Per-column (conservation, occupancy, majority-token) of an MSA.

    conservation = fraction of sequences holding the majority token (gaps count
    against it); occupancy = fraction of non-gap entries.
    """
    K, L = len(rows), len(rows[0]) if rows else 0
    conservation = np.zeros(L, dtype=np.float64)
    occupancy = np.zeros(L, dtype=np.float64)
    majority: List[Optional[int]] = []
    for j in range(L):
        counts: Dict[int, int] = {}
        nongap = 0
        for r in rows:
            t = r[j]
            if t is not None:
                counts[t] = counts.get(t, 0) + 1
                nongap += 1
        if counts:
            tok, cnt = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))
            majority.append(tok)
            conservation[j] = cnt / K
        else:
            majority.append(None)
        occupancy[j] = nongap / K
    return conservation, occupancy, majority


def _msa_pair_identity(rows: Sequence[Sequence[Optional[int]]]) -> np.ndarray:
    """K x K matrix of pairwise identities measured on shared non-gap columns."""
    K = len(rows)
    ident = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        ident[i, i] = 1.0
        for j in range(i + 1, K):
            both = matches = 0
            for x, y in zip(rows[i], rows[j]):
                if x is not None and y is not None:
                    both += 1
                    if x == y:
                        matches += 1
            ident[i, j] = ident[j, i] = (matches / both) if both else 0.0
    return ident


def _msa_sop_score(rows: Sequence[Sequence[Optional[int]]], scoring: ScoringScheme) -> float:
    """Sum-of-pairs score over all sequence pairs and MSA columns
    (gap-gap columns contribute 0)."""
    total = 0.0
    K = len(rows)
    for i in range(K):
        for j in range(i + 1, K):
            prev_i_gap = prev_j_gap = False
            for x, y in zip(rows[i], rows[j]):
                if x is not None and y is not None:
                    total += scoring.pair_score(x, y)
                    prev_i_gap = prev_j_gap = False
                elif x is None and y is None:
                    continue
                elif x is None:  # gap on i's side
                    total += scoring.gap_extend if prev_i_gap else scoring.gap_open + scoring.gap_extend
                    prev_i_gap, prev_j_gap = True, False
                else:
                    total += scoring.gap_extend if prev_j_gap else scoring.gap_open + scoring.gap_extend
                    prev_i_gap, prev_j_gap = False, True
    return total


# --------------------------------------------------------------------------- #
#  Multi-sequence result containers                                           #
# --------------------------------------------------------------------------- #


@dataclass
class MSAResult:
    """A multiple sequence alignment (rows of tokens, None = gap)."""

    rows: List[Tuple[Optional[int], ...]]
    labels: List[str]
    center_index: int = 0
    merge_order: List[int] = field(default_factory=list)
    conservation: np.ndarray = field(default_factory=lambda: np.zeros(0))
    occupancy: np.ndarray = field(default_factory=lambda: np.zeros(0))
    majority: List[Optional[int]] = field(default_factory=list)
    mean_conservation: float = 0.0
    sop_score: float = 0.0
    identity_matrix: Optional[np.ndarray] = None
    elapsed: float = 0.0

    def __post_init__(self):
        pass

    def n_sequences(self) -> int:
        return len(self.rows)

    def n_columns(self) -> int:
        return len(self.rows[0]) if self.rows else 0

    def consensus(self, min_occupancy: float = 0.5) -> List[Optional[int]]:
        """Column-wise majority token (None where occupancy < min_occupancy)."""
        out: List[Optional[int]] = []
        for j, maj in enumerate(self.majority):
            out.append(maj if self.occupancy[j] >= min_occupancy else None)
        return out

    def to_text(self, width: int = 60) -> str:
        if not self.rows:
            return "(empty MSA)"
        per_cell = 5
        chunk = max(1, width // per_cell)
        lines = [f"MSA: {self.n_sequences()} sequences x {self.n_columns()} columns, "
                 f"center=row {self.center_index}, mean conservation "
                 f"{self.mean_conservation:.1%}, SOP score {self.sop_score:g}", ""]
        for s in range(0, self.n_columns(), chunk):
            e = min(s + chunk, self.n_columns())
            lines.append(f"columns {s}..{e - 1}  (conservation: "
                         + " ".join(f"{c:.2f}" for c in self.conservation[s:e]) + ")")
            for lbl, r in zip(self.labels, self.rows):
                cells = [("-" if t is None else str(t)) for t in r[s:e]]
                lines.append(f"{lbl:>10}  " + " ".join(f"{c:>4}" for c in cells))
            lines.append("")
        return "\n".join(lines)


@dataclass
class OneToManyResult:
    """One reference sequence aligned against many query sequences."""

    reference: Tuple[int, ...]
    results: List[AlignmentResult]
    scores: np.ndarray
    identities: np.ndarray
    best_index: int
    msa: Optional[MSAResult] = None
    elapsed: float = 0.0

    def summary(self) -> str:
        best = self.results[self.best_index]
        return (f"one-to-many: {len(self.results)} queries, best match query["
                f"{self.best_index}] score={best.score:g}, identity={best.identity:.1%}")

    def __repr__(self) -> str:
        return f"OneToManyResult({self.summary()})"


@dataclass
class ManyToManyResult:
    """Every sequence of group A aligned against every sequence of group B."""

    group_a: List[Tuple[int, ...]]
    group_b: List[Tuple[int, ...]]
    score_matrix: np.ndarray
    identity_matrix: np.ndarray
    results: Optional[List[List[AlignmentResult]]] = None  # None in scores-only mode
    assignment: List[Tuple[int, int, float]] = field(default_factory=list)
    elapsed: float = 0.0

    def summary(self) -> str:
        return (f"many-to-many: {len(self.group_a)} x {len(self.group_b)} pairs, "
                f"{len(self.assignment)} assigned pairs")

    def best_for_each_in_a(self) -> List[int]:
        return [int(np.argmax(row)) for row in self.score_matrix]

    def best_for_each_in_b(self) -> List[int]:
        return [int(np.argmax(col)) for col in self.score_matrix.T]

    def __repr__(self) -> str:
        return f"ManyToManyResult({self.summary()})"


# --------------------------------------------------------------------------- #
#  Optional GPU backend (CuPy): batched anti-diagonal Gotoh                   #
# --------------------------------------------------------------------------- #
#
# A single pairwise DP cannot saturate a GPU (each anti-diagonal is one short
# kernel), but *many pairs evaluated simultaneously* can: all B pairs march
# through their diagonals together, one DP transition per kernel.  This is
# exactly the one-to-many / many-to-many regime.  The CPU engine remains the
# fallback for single pairs, tiny workloads, all-optimal-path enumeration and
# machines without CUDA.

_GPU_STATE: Dict[str, Any] = {"checked": False, "available": False, "error": None}


def gpu_available(device: int = 0, refresh: bool = False) -> bool:
    """True when CuPy imports and a CUDA device is usable (memoised)."""
    if _GPU_STATE["checked"] and not refresh:
        return _GPU_STATE["available"]
    _GPU_STATE.update(checked=True, available=False, error=None)
    try:
        import cupy as cp  # noqa: F401
        with cp.cuda.Device(int(device)):
            cp.cuda.runtime.getDeviceCount()
            arr = cp.zeros(8)
            float(arr.sum())  # force a real kernel launch
        _GPU_STATE["available"] = True
        _LOG.info("GPU backend ready (CuPy + CUDA device %s)", device)
    except Exception as exc:  # any failure -> documented CPU fallback
        _GPU_STATE["error"] = str(exc)
        _LOG.debug("GPU backend unavailable: %s", exc)
    return _GPU_STATE["available"]


def _gpu_align_batch(pairs: List[Tuple[np.ndarray, np.ndarray, bool]],  # (ia, ib, swapped)
                     alphabet: Sequence[int],
                     scoring: ScoringScheme,
                     band: Optional[int],
                     device: int,
                     dtype: str,
                     max_cells: int,
                     progress: bool
                     ) -> List[Dict[str, Any]]:
    """Batched pairwise Gotoh on the GPU.

    All pairs in a chunk march through their anti-diagonals together; each
    pair's terminal cell (m_b, n_b) sits on its own final diagonal, so the
    three terminal scores are captured per pair during the sweep.  Returns one
    dict per pair: {'score', 'P' (uint8 (m+1, n+1)), 'finals'}; the O(m+n)
    traceback is left to the CPU.  Raises on any CUDA failure so the caller
    can fall back to the CPU engine.
    """
    import cupy as cp

    S = scoring.build_lookup(alphabet)
    dt = cp.float32 if dtype == "float32" else cp.float64
    go_ge = scoring.gap_open + scoring.gap_extend
    ge = scoring.gap_extend

    # ---- chunk pairs so pointer grids fit in GPU memory ---------------------
    order_chunks: List[List[int]] = []
    cur, cur_cells = [], 0
    for k, (ia, ib, _sw) in enumerate(pairs):
        cells = (len(ia) + 1) * (len(ib) + 1)
        if cur and cur_cells + cells > max_cells:
            order_chunks.append(cur)
            cur, cur_cells = [], 0
        cur.append(k)
        cur_cells += cells
    if cur:
        order_chunks.append(cur)

    out: List[Optional[Dict[str, Any]]] = [None] * len(pairs)
    with cp.cuda.Device(int(device)):
        for chunk_ids in order_chunks:
            sel = [pairs[k] for k in chunk_ids]
            B = len(sel)
            mb = cp.asarray(np.array([len(s[0]) for s in sel], dtype=np.int64))
            nb = cp.asarray(np.array([len(s[1]) for s in sel], dtype=np.int64))
            mmax, nmax = int(mb.max()), int(nb.max())
            size = mmax + 1
            i_arr = cp.arange(size, dtype=cp.int64)
            im1 = cp.clip(i_arr - 1, 0, max(mmax - 1, 0))
            A_idx = cp.zeros((B, size), dtype=cp.int64)   # A_idx[b, i] = alphabet index of a[i-1]
            B_idx = cp.zeros((B, nmax + 1), dtype=cp.int64)
            for b, (ia, ib, _sw) in enumerate(sel):
                if len(ia):
                    A_idx[b, 1:len(ia) + 1] = cp.asarray(ia)
                if len(ib):
                    B_idx[b, 1:len(ib) + 1] = cp.asarray(ib)
            Sg = cp.asarray(S)
            NEG = dt(-cp.inf)
            M1 = cp.full((B, size), NEG, dtype=dt); M1[:, 0] = dt(0.0)
            X1 = cp.full((B, size), NEG, dtype=dt)
            Y1 = cp.full((B, size), NEG, dtype=dt)
            M2 = cp.full((B, size), NEG, dtype=dt)
            X2 = cp.full((B, size), NEG, dtype=dt)
            Y2 = cp.full((B, size), NEG, dtype=dt)
            Pg = cp.zeros((B, size, nmax + 1), dtype=cp.uint8)
            mbc = mb[:, None]
            nbc = nb[:, None]
            bidx = cp.arange(B, dtype=cp.int64)[:, None]
            Mfin = cp.full((B,), NEG, dtype=dt)
            Xfin = cp.full((B,), NEG, dtype=dt)
            Yfin = cp.full((B,), NEG, dtype=dt)
            # host-side map: diagonal d -> chunk-local rows terminating there
            term_rows_by_d: Dict[int, List[int]] = {}
            for b in range(B):
                term_rows_by_d.setdefault(int(mb[b]) + int(nb[b]), []).append(b)

            for d in range(1, mmax + nmax + 1):
                j_arr = d - i_arr                            # (size,)
                jclip = cp.clip(j_arr, 0, nmax)
                jg1 = cp.clip(j_arr - 1, 0, max(nmax - 1, 0))
                inwin = (j_arr[None, :] >= 0) & (j_arr[None, :] <= nmax)
                i_ok = i_arr[None, :] <= mbc
                j_ok = j_arr[None, :] <= nbc
                validM = inwin & i_ok & j_ok & (i_arr[None, :] >= 1) & (j_arr[None, :] >= 1)
                validX = inwin & i_ok & j_ok & (i_arr[None, :] >= 1)
                validY = inwin & i_ok & j_ok & (j_arr[None, :] >= 1)
                if band is not None:
                    okb = (cp.abs(i_arr[None, :] * nbc - jclip[None, :] * mbc)
                           <= dt(float(band)) * nbc)
                    validM &= okb
                    validX &= okb
                    validY &= okb

                ai = A_idx[:, im1]
                bj = B_idx[:, jg1]
                sub = Sg[ai, bj]

                cM = cp.stack((M2[:, im1], X2[:, im1], Y2[:, im1]))
                ptrM = cM.argmax(axis=0)
                Mnew = cp.where(validM, cM.max(axis=0) + sub, NEG)

                cX = cp.stack((M1[:, im1] + go_ge, X1[:, im1] + ge, Y1[:, im1] + go_ge))
                ptrX = cX.argmax(axis=0)
                Xnew = cp.where(validX, cX.max(axis=0), NEG)

                cY = cp.stack((M1 + go_ge, X1 + go_ge, Y1 + ge))  # universal (M, X, Y) order
                ptrY = cY.argmax(axis=0)
                Ynew = cp.where(validY, cY.max(axis=0), NEG)

                # write pointer bits only for the global window (j always valid)
                lo = max(0, d - nmax)
                hi = min(mmax, d)
                if hi >= lo:
                    ii = i_arr[lo:hi + 1][None, :]
                    jj = (d - i_arr[lo:hi + 1])[None, :]
                    Pg[bidx, ii, jj] = ptrM[:, lo:hi + 1] | \
                        (ptrX[:, lo:hi + 1] << 2) | (ptrY[:, lo:hi + 1] << 4)

                # capture terminal scores when a pair's own final diagonal arrives
                rows_list = term_rows_by_d.get(d)
                if rows_list:
                    rows = cp.asarray(rows_list, dtype=cp.int64)
                    mrows = mb[rows]
                    Mfin[rows] = Mnew[rows, mrows]
                    Xfin[rows] = Xnew[rows, mrows]
                    Yfin[rows] = Ynew[rows, mrows]

                M2, X2, Y2 = M1, X1, Y1
                M1, X1, Y1 = Mnew, Xnew, Ynew

            finals = cp.stack((Mfin, Xfin, Yfin), axis=1)
            P_host = cp.asnumpy(Pg)
            fin_host = cp.asnumpy(finals).astype(np.float64)
            for b, k in enumerate(chunk_ids):
                out[k] = {"score": float(fin_host[b].max()),
                          "P": P_host[b, :int(mb[b]) + 1, :int(nb[b]) + 1],
                          "finals": tuple(map(float, fin_host[b]))}
    return [o for o in out if o is not None]


def _decide_use_gpu(mode: str, n_pairs: int, total_cells: int) -> bool:
    """Policy for gpu='auto' | 'force' | 'off'."""
    if mode == "off":
        return False
    if not gpu_available():
        if mode == "force":
            _LOG.warning("gpu='force' but no usable CUDA backend (%s); "
                         "falling back to the CPU engine",
                         _GPU_STATE.get("error") or "unavailable")
        return False
    if mode == "force":
        return True
    # auto: the GPU only pays off for batches with real work
    use = n_pairs >= 8 and total_cells >= 2.0e7
    _LOG.debug("gpu=auto decision: n_pairs=%d, total_cells=%.3g -> %s",
               n_pairs, total_cells, "GPU" if use else "CPU")
    return use


# --------------------------------------------------------------------------- #
#  Facade: IntegerSequenceAligner                                              #
# --------------------------------------------------------------------------- #


def _swap_state(st: int) -> int:
    """Mirror DP states X <-> Y when the internal orientation was swapped."""
    return _STATE_Y if st == _STATE_X else (_STATE_X if st == _STATE_Y else _STATE_M)


def _count_gap_runs(row: Sequence[Optional[int]]) -> Tuple[int, int]:
    """(total gap columns, number of maximal gap runs) for one aligned row."""
    total = runs = 0
    in_run = False
    for t in row:
        if t is None:
            total += 1
            runs += 0 if in_run else 1
            in_run = True
        else:
            in_run = False
    return total, runs


def _assemble_result(ta: List[int],
                     tb: List[int],
                     swapped: bool,
                     cols_sw: List[Tuple[Optional[int], Optional[int]]],
                     path_sw: List[Tuple[int, int, int]],
                     score: float,
                     mats: Optional[Dict[str, np.ndarray]],
                     sub_matrix: Optional[np.ndarray],
                     used_gpu: bool,
                     elapsed: float,
                     scoring: ScoringScheme,
                     band: Optional[int],
                     max_optimal_paths: Union[int, str],
                     ) -> AlignmentResult:
    """Build the public AlignmentResult from the internal (short, long) DP output."""
    if swapped:
        cols: List[Tuple[Optional[int], Optional[int]]] = [(l, s) for (s, l) in cols_sw]
        path = [(j, i, _swap_state(st)) for (i, j, st) in path_sw]
    else:
        cols, path = list(cols_sw), list(path_sw)
    aligned_a = tuple(c[0] for c in cols)
    aligned_b = tuple(c[1] for c in cols)
    n_cols = len(cols)
    matches = sum(1 for x, y in cols if x is not None and y is not None and x == y)
    mismatches = sum(1 for x, y in cols if x is not None and y is not None and x != y)
    gaps_a, runs_a = _count_gap_runs(aligned_a)
    gaps_b, runs_b = _count_gap_runs(aligned_b)
    identity = (matches / n_cols) if n_cols else 0.0
    denom = min(len(ta), len(tb)) * scoring.match
    similarity = (score / denom) if denom > 0 else 0.0
    blocks = _extract_segments(aligned_a, aligned_b)

    optimal_paths: Optional[List[Dict[str, Any]]] = None
    n_optimal = 1
    cap = 1000 if max_optimal_paths == "all" else int(max_optimal_paths)
    if cap != 1 and mats is not None:
        short_len, long_len = (len(tb), len(ta)) if swapped else (len(ta), len(tb))
        short, long_ = (tb, ta) if swapped else (ta, tb)
        paths_sw = _all_optimal_paths(mats, sub_matrix, short_len, long_len,
                                      short, long_,
                                      scoring.gap_open, scoring.gap_extend, max(2, cap))
        optimal_paths = []
        for sc, pcols in paths_sw:
            if swapped:
                pcols_u = [(l, s) for (s, l) in pcols]
            else:
                pcols_u = pcols
            pa = tuple(c[0] for c in pcols_u)
            pb = tuple(c[1] for c in pcols_u)
            resc = _rescore_columns(pa, pb, scoring)
            if abs(resc - sc) > 1e-6 * max(1.0, abs(sc)):  # defensive
                _LOG.error("enumerated path failed independent re-scoring "
                           "(%.6f vs %.6f); dropping it", resc, sc)
                continue
            optimal_paths.append({"score": sc, "aligned_a": pa, "aligned_b": pb})
        n_optimal = len(optimal_paths)

    return AlignmentResult(
        seq_a=tuple(ta), seq_b=tuple(tb),
        aligned_a=aligned_a, aligned_b=aligned_b,
        score=score, matches=matches, mismatches=mismatches,
        gaps_in_a=gaps_a, gaps_in_b=gaps_b,
        gap_runs_in_a=runs_a, gap_runs_in_b=runs_b,
        n_columns=n_cols, identity=identity, similarity=similarity,
        blocks=blocks, path=path, matrices=mats, sub_matrix=sub_matrix,
        optimal_paths=optimal_paths, n_optimal_paths=n_optimal,
        elapsed=elapsed, used_gpu=used_gpu, banded=band is not None, band=band,
        _swapped=swapped, _scoring=scoring)


class IntegerSequenceAligner:
    """High-performance aligner for variable-length integer sequences.

    Parameters
    ----------
    scoring:
        A :class:`ScoringScheme` (affine gaps, optional substitution overrides).
    band:
        Restrict the DP to +-`band` cells around the proportional main
        diagonal (None = full, exact DP).  Huge speed/memory win; exact
        whenever the optimal path stays inside the band.
    max_optimal_paths:
        1 (default) = return one canonical optimal alignment.  An int k > 1 or
        "all" = enumerate every co-optimal alignment (up to k / 1000) via
        exact tie detection on the retained score matrices.
    keep_scores:
        True / False / "auto".  Retain full M/X/Y score grids (enables
        ``plot_dp_matrix`` and all-optimal enumeration).  "auto" keeps them
        for small pairs only.
    n_jobs:
        Worker processes for batch operations (one-to-many / many-to-many).
    gpu:
        "auto" (batched GPU when it pays off), "force", or "off".  CPU engine
        is always the fallback.
    device, gpu_dtype, gpu_max_cells:
        GPU tuning (device index, float32/float64, pointer-memory budget).
    verbose:
        0 = warnings, 1 = info + tqdm bars, 2 = debug (DP internals).
    debug:
        Shortcut for verbose=2 + keep_scores=True.
    """

    def __init__(self,
                 scoring: Optional[ScoringScheme] = None,
                 *,
                 band: Optional[int] = None,
                 max_optimal_paths: Union[int, str] = 1,
                 keep_scores: Union[bool, str] = "auto",
                 n_jobs: int = 1,
                 gpu: str = "auto",
                 device: int = 0,
                 gpu_dtype: str = "float32",
                 gpu_max_cells: int = 2 ** 26,
                 verbose: int = 1,
                 debug: bool = False):
        self.scoring = scoring if scoring is not None else ScoringScheme()
        self.scoring.validate()
        if band is not None and (not isinstance(band, (int, np.integer)) or band < 0):
            raise IntseqError("band must be a non-negative int or None")
        if gpu not in ("auto", "force", "off"):
            raise IntseqError("gpu must be 'auto', 'force' or 'off'")
        if gpu_dtype not in ("float32", "float64"):
            raise IntseqError("gpu_dtype must be 'float32' or 'float64'")
        if isinstance(max_optimal_paths, str):
            if max_optimal_paths != "all":
                raise IntseqError("max_optimal_paths must be an int >= 1 or 'all'")
        elif int(max_optimal_paths) < 1:
            raise IntseqError("max_optimal_paths must be >= 1")
        if keep_scores not in (True, False, "auto"):
            raise IntseqError("keep_scores must be True, False or 'auto'")
        if callable(self.scoring.substitution) and n_jobs > 1:
            _LOG.warning("callable substitution is not process-picklable; forcing n_jobs=1")
            n_jobs = 1

        self.band = None if band is None else int(band)
        self.max_optimal_paths = max_optimal_paths
        self.keep_scores = True if debug else keep_scores
        self.n_jobs = int(n_jobs)
        self.gpu = gpu
        self.device = int(device)
        self.gpu_dtype = gpu_dtype
        self.gpu_max_cells = int(gpu_max_cells)
        self.debug = bool(debug)
        self.verbose = 2 if debug else int(verbose)
        set_verbosity(self.verbose)
        _LOG.debug("IntegerSequenceAligner ready (scoring=%s, band=%s, gpu=%s, "
                   "max_optimal_paths=%s, keep_scores=%s, n_jobs=%d)",
                   self.scoring, self.band, self.gpu, self.max_optimal_paths,
                   self.keep_scores, self.n_jobs)

    # ------------------------------------------------------------------ #
    #  internal helpers                                                   #
    # ------------------------------------------------------------------ #

    def _keep_scores_for(self, m: int, n: int) -> bool:
        cells = (m + 1) * (n + 1)
        if self.keep_scores is True:
            if cells > 4_000_000:
                _LOG.warning("keep_scores=True on %dx%d grid (~%.0f MB); consider 'auto'",
                             m, n, cells * 8 * 3 / 1e6)
            return True
        if self.keep_scores is False:
            return False
        return cells <= 100_000

    def _needs_enumeration(self) -> bool:
        cap = 1000 if self.max_optimal_paths == "all" else int(self.max_optimal_paths)
        return cap != 1

    def _cap(self) -> int:
        return 1000 if self.max_optimal_paths == "all" else int(self.max_optimal_paths)

    @staticmethod
    def _prepare(ta: List[int], tb: List[int]):
        """Swap so the shorter sequence drives the DP; build index arrays."""
        swapped = len(ta) > len(tb)
        short, long_ = (tb, ta) if swapped else (ta, tb)
        alphabet = sorted(set(short) | set(long_))
        pos = {t: i for i, t in enumerate(alphabet)}
        ia = np.array([pos[t] for t in short], dtype=np.int64)
        ib = np.array([pos[t] for t in long_], dtype=np.int64)
        return swapped, ia, ib, alphabet

    # ------------------------------------------------------------------ #
    #  one-to-one alignment                                               #
    # ------------------------------------------------------------------ #

    def align(self, a: Any, b: Any, *, _log_summary: bool = True) -> AlignmentResult:
        """Optimal (maximal) global alignment of two integer sequences."""
        t0 = time.perf_counter()
        ta = _validate_tokens(a, "a")
        tb = _validate_tokens(b, "b")
        swapped, ia, ib, alphabet = self._prepare(ta, tb)
        S = self.scoring.build_lookup(alphabet)
        m, n = len(ia), len(ib)
        cells = (m + 1) * (n + 1)
        if cells > 3.0e8:
            _LOG.warning("very large DP grid %dx%d (~%.1f GB of pointer memory); "
                         "consider band=... for long similar sequences", m, n, cells / 1e9)
        keep = self._keep_scores_for(m, n)
        if self._needs_enumeration() and not keep:
            if cells > 4_000_000:
                _LOG.warning("all-optimal enumeration on a %dx%d grid needs full "
                             "score matrices (~%.0f MB)", m, n, cells * 8 * 3 / 1e6)
            keep = True
        _LOG.debug("align: |A|=%d |B|=%d (internal m=%d n=%d, swapped=%s) "
                   "band=%s keep_scores=%s", len(ta), len(tb), m, n, swapped,
                   self.band, keep)
        score, P, finals, mats, sub_matrix = _run_gotoh_cpu(
            ia, ib, S, self.scoring.gap_open, self.scoring.gap_extend,
            self.band, keep, debug=self.debug or _LOG.isEnabledFor(logging.DEBUG))
        short, long_ = (tb, ta) if swapped else (ta, tb)
        cols_sw, path_sw, _ = _traceback(P, m, n, finals, short, long_)
        elapsed = time.perf_counter() - t0
        res = _assemble_result(ta, tb, swapped, cols_sw, path_sw, score,
                              mats, sub_matrix, False, elapsed,
                              self.scoring, self.band, self.max_optimal_paths)
        resc = res.rescore()
        if abs(resc - score) > 1e-6 * max(1.0, abs(score)):  # defensive self-check
            _LOG.critical("INTERNAL ERROR: traceback score %.6f != DP score %.6f "
                          "(|A|=%d |B|=%d); please report", resc, score, len(ta), len(tb))
        if _log_summary:
            _LOG.info("aligned |A|=%d, |B|=%d -> %s", len(ta), len(tb), res.summary())
        return res

    # ------------------------------------------------------------------ #
    #  batch engine (GPU / processes / serial) shared by all bulk modes   #
    # ------------------------------------------------------------------ #

    def align_batch(self, pairs: Sequence[Tuple[Any, Any]],
                    desc: str = "aligning pairs") -> List[AlignmentResult]:
        """Align many (a, b) pairs with the best available engine.

        Order: batched GPU (when it pays off and CuPy+CUDA exist) -> process
        pool (n_jobs > 1) -> serial loop with a tqdm bar.
        """
        t0 = time.perf_counter()
        validated = [(_validate_tokens(a, f"pair[{k}].a"), _validate_tokens(b, f"pair[{k}].b"))
                     for k, (a, b) in enumerate(pairs)]
        if not validated:
            return []
        lens = [(len(x), len(y)) for x, y in validated]
        total_cells = sum((min(la, lb) + 1) * (max(la, lb) + 1) for la, lb in lens)
        _LOG.debug("align_batch: %d pairs, total DP cells %.4g, n_jobs=%d, gpu=%s",
                   len(validated), total_cells, self.n_jobs, self.gpu)

        # ---- GPU route (plain mode only; enumeration/matrices need the CPU) -- #
        gpu_plain = (not self._needs_enumeration()
                     and self.keep_scores is not True
                     and _decide_use_gpu(self.gpu, len(validated), total_cells))
        if gpu_plain:
            try:
                return self._align_batch_gpu(validated, total_cells)
            except Exception as exc:
                _LOG.warning("GPU batch failed (%s); falling back to the CPU engine", exc)

        # ---- process pool --------------------------------------------------- #
        if self.n_jobs > 1 and len(validated) >= 2:
            try:
                return self._align_batch_processes(validated, desc)
            except Exception as exc:
                _LOG.warning("process pool failed (%s); falling back to serial", exc)

        # ---- serial ---------------------------------------------------------- #
        return [self.align(a, b, _log_summary=False)
                for a, b in _progress(validated, total=len(validated), desc=desc,
                                      enabled=self.verbose >= 1)]

    def _align_batch_gpu(self, validated, total_cells) -> List[AlignmentResult]:
        prepped = []
        all_tokens = set()
        for ta, tb in validated:
            swapped, ia, ib, _alpha = self._prepare(ta, tb)
            all_tokens.update(ta)
            all_tokens.update(tb)
            prepped.append((ta, tb, swapped, ia, ib))
        alphabet = sorted(all_tokens)
        _LOG.info("GPU batch: %d pairs, %d unique tokens, ~%.3g cells/chunk cap",
                  len(prepped), len(alphabet), self.gpu_max_cells)
        raw = _gpu_align_batch([(ia, ib, sw) for _, _, sw, ia, ib in prepped],
                               alphabet, self.scoring, self.band, self.device,
                               self.gpu_dtype,
                               min(self.gpu_max_cells, max(int(total_cells), 1)),
                               progress=self.verbose >= 1)
        results = []
        t0 = time.perf_counter()
        for (ta, tb, swapped, _ia, _ib), r in zip(prepped, raw):
            m, n = (len(tb), len(ta)) if swapped else (len(ta), len(tb))
            short, long_ = (tb, ta) if swapped else (ta, tb)
            cols_sw, path_sw, _ = _traceback(r["P"], m, n, r["finals"], short, long_)
            res = _assemble_result(ta, tb, swapped, cols_sw, path_sw, r["score"],
                                   None, None, True, 0.0, self.scoring,
                                   self.band, 1)
            resc = res.rescore()
            if abs(resc - r["score"]) > 1e-3 * max(1.0, abs(r["score"])):
                _LOG.warning("GPU pair re-scored to %.6f but DP reported %.6f "
                             "(float32 tolerance); keeping the DP score", resc, r["score"])
            results.append(res)
        _LOG.debug("GPU batch traceback+assembly: %.3fs", time.perf_counter() - t0)
        return results

    def _align_batch_processes(self, validated, desc) -> List[AlignmentResult]:
        cfg = {"scoring": self.scoring, "band": self.band,
               "max_optimal_paths": self.max_optimal_paths,
               "keep_scores": self.keep_scores, "verbose": 0}
        payloads = [(a, b, cfg) for a, b in validated]
        results: List[Optional[AlignmentResult]] = [None] * len(payloads)
        workers = max(1, min(self.n_jobs, len(payloads)))
        _LOG.debug("spawning process pool with %d workers for %d pairs",
                   workers, len(payloads))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_pairwise_worker, p): i for i, p in enumerate(payloads)}
            for fut in _progress(as_completed(futures), total=len(futures),
                                 desc=desc, enabled=self.verbose >= 1):
                results[futures[fut]] = fut.result()
        return [r for r in results if r is not None]

    # ------------------------------------------------------------------ #
    #  one-to-many                                                        #
    # ------------------------------------------------------------------ #

    def align_one_to_many(self, reference: Any, queries: Sequence[Any], *,
                          build_msa: bool = True) -> OneToManyResult:
        """Align one reference sequence against every query sequence.

        Returns ranked per-query alignments, the best match, and (optionally)
        a consensus MSA with the reference as row 0 (centre-star merge of all
        query alignments).
        """
        t0 = time.perf_counter()
        ref = _validate_tokens(reference, "reference")
        qs: List[List[int]] = []
        kept_idx: List[int] = []
        for i, q in enumerate(queries):
            toks = _validate_tokens(q, f"queries[{i}]")
            if not toks:
                _LOG.warning("queries[%d] is empty; skipping it", i)
                continue
            qs.append(toks)
            kept_idx.append(i)
        if not qs:
            raise IntseqError("align_one_to_many needs at least one non-empty query")
        results = self.align_batch([(ref, q) for q in qs], desc="one-to-many")
        scores = np.array([r.score for r in results], dtype=np.float64)
        identities = np.array([r.identity for r in results], dtype=np.float64)
        best_index = int(np.argmax(scores))
        _LOG.info("one-to-many: best query is index %d (%s)", best_index,
                  results[best_index].summary())

        msa = None
        if build_msa:
            order = list(np.argsort(-identities, kind="stable"))
            pair_cols = [(list(results[i].aligned_a), list(results[i].aligned_b))
                         for i in order]
            rows = _star_merge(ref, pair_cols)  # rows[0]=ref, then merge order
            rows_final: List[List[Optional[int]]] = [rows[0]]
            for qi in range(len(qs)):
                pos = 1 + order.index(qi)
                rows_final.append(rows[pos])
            msa = self._finalize_msa(rows_final,
                                     labels=["ref"] + [f"q{i}" for i in kept_idx],
                                     center_index=0,
                                     merge_order=[0] + [int(i) + 1 for i in order])
        elapsed = time.perf_counter() - t0
        return OneToManyResult(reference=tuple(ref), results=results, scores=scores,
                               identities=identities, best_index=best_index,
                               msa=msa, elapsed=elapsed)

    # ------------------------------------------------------------------ #
    #  many-to-many                                                       #
    # ------------------------------------------------------------------ #

    def align_many_to_many(self, group_a: Sequence[Any], group_b: Sequence[Any], *,
                           mode: str = "all",
                           assignment: str = "hungarian") -> ManyToManyResult:
        """Align every sequence in group A against every sequence in group B.

        mode: 'all' keeps full AlignmentResults; 'scores' keeps only the
        score/identity matrices.  assignment: 'hungarian' (scipy, exact
        max-weight matching, falls back to greedy), 'greedy', or 'none'.
        """
        t0 = time.perf_counter()
        if mode not in ("all", "scores"):
            raise IntseqError("mode must be 'all' or 'scores'")
        if assignment not in ("hungarian", "greedy", "none"):
            raise IntseqError("assignment must be 'hungarian', 'greedy' or 'none'")
        A = [_validate_tokens(s, f"group_a[{i}]") for i, s in enumerate(group_a)]
        B = [_validate_tokens(s, f"group_b[{i}]") for i, s in enumerate(group_b)]
        if not A or not B:
            raise IntseqError("both groups must be non-empty")
        pairs = [(a, b) for a in A for b in B]
        results_flat = self.align_batch(pairs, desc="many-to-many")
        nA, nB = len(A), len(B)
        score_matrix = np.array([r.score for r in results_flat], dtype=np.float64).reshape(nA, nB)
        identity_matrix = np.array([r.identity for r in results_flat], dtype=np.float64).reshape(nA, nB)
        keep_results = None if mode == "scores" else [results_flat[i * nB:(i + 1) * nB] for i in range(nA)]

        assigned: List[Tuple[int, int, float]] = []
        if assignment == "hungarian":
            try:
                from scipy.optimize import linear_sum_assignment
                rows, cols = linear_sum_assignment(-score_matrix)
                assigned = [(int(r), int(c), float(score_matrix[r, c]))
                            for r, c in zip(rows, cols)]
            except ImportError:
                _LOG.warning("scipy unavailable for 'hungarian'; using greedy matching")
                assignment = "greedy"
        if assignment == "greedy":
            flat = np.argsort(-score_matrix, axis=None, kind="stable")
            used_a, used_b = set(), set()
            for f in flat:
                i, j = divmod(int(f), nB)
                if i in used_a or j in used_b:
                    continue
                used_a.add(i)
                used_b.add(j)
                assigned.append((i, j, float(score_matrix[i, j])))
        elapsed = time.perf_counter() - t0
        _LOG.info("many-to-many: %dx%d pairs done in %.2fs, %d assigned (mode=%s)",
                  nA, nB, elapsed, len(assigned), assignment)
        return ManyToManyResult(group_a=[tuple(s) for s in A], group_b=[tuple(s) for s in B],
                                score_matrix=score_matrix, identity_matrix=identity_matrix,
                                results=keep_results, assignment=assigned, elapsed=elapsed)

    # ------------------------------------------------------------------ #
    #  many-to-many -> single MSA                                          #
    # ------------------------------------------------------------------ #

    def align_multiple(self, sequences: Sequence[Any], *,
                       method: str = "star",
                       center: Optional[int] = None) -> MSAResult:
        """Progressive MSA of any number of sequences (centre-star method).

        The centre is the sequence with the highest mean pairwise identity to
        all others (or index `center` when given); sequences are merged in
        order of decreasing identity with the centre, which keeps the result
        deterministic and robust.
        """
        if method != "star":
            raise IntseqError("only method='star' is currently supported")
        t0 = time.perf_counter()
        seqs = []
        for i, s in enumerate(sequences):
            toks = _validate_tokens(s, f"sequences[{i}]")
            if not toks:
                raise IntseqError(f"sequences[{i}] is empty; MSA needs non-empty sequences")
            seqs.append(toks)
        K = len(seqs)
        if K == 0:
            raise IntseqError("sequences is empty")
        if K == 1:
            rows = [list(seqs[0])]
            return self._finalize_msa(rows, labels=["s0"], center_index=0,
                                      merge_order=[0],
                                      elapsed=time.perf_counter() - t0)
        idx_pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
        pair_pos = {p: k for k, p in enumerate(idx_pairs)}
        pair_results = self.align_batch([(seqs[i], seqs[j]) for i, j in idx_pairs],
                                        desc="MSA pairwise")
        ident = np.ones((K, K), dtype=np.float64)
        for (i, j), r in zip(idx_pairs, pair_results):
            ident[i, j] = ident[j, i] = r.identity
        if center is not None:
            if not (0 <= int(center) < K):
                raise IntseqError(f"center={center} out of range for {K} sequences")
            center_index = int(center)
        else:
            center_index = int(np.argmax(ident.sum(axis=1)))
        others = [i for i in range(K) if i != center_index]
        others.sort(key=lambda i: (-ident[center_index, i], i))
        _LOG.info("MSA: center = sequence %d (mean identity %.1f%%); merge order %s",
                  center_index, 100 * ident[center_index, others].mean(),
                  [center_index] + others)
        pair_cols = []
        for o in others:
            if center_index < o:
                r = pair_results[pair_pos[(center_index, o)]]
                ccols, ocols = r.aligned_a, r.aligned_b
            else:
                r = pair_results[pair_pos[(o, center_index)]]
                ccols, ocols = r.aligned_b, r.aligned_a
            pair_cols.append((list(ccols), list(ocols)))
        rows = _star_merge(seqs[center_index], pair_cols)
        rows_final = [None] * K
        rows_final[center_index] = rows[0]
        for pos, o in enumerate(others):
            rows_final[o] = rows[1 + pos]
        return self._finalize_msa(rows_final,
                                  labels=[f"s{i}" for i in range(K)],
                                  center_index=center_index,
                                  merge_order=[center_index] + others,
                                  elapsed=time.perf_counter() - t0)

    def _finalize_msa(self, rows: List[List[Optional[int]]], *, labels: List[str],
                      center_index: int, merge_order: List[int],
                      elapsed: Optional[float] = None,
                      seq_labels_origin: str = "sequence") -> MSAResult:
        conservation, occupancy, majority = _msa_column_stats(rows)
        ident_matrix = _msa_pair_identity(rows) if len(rows) > 1 else np.ones((1, 1))
        sop = _msa_sop_score(rows, self.scoring) if len(rows) > 1 else 0.0
        msa = MSAResult(
            rows=[tuple(r) for r in rows], labels=labels, center_index=center_index,
            merge_order=merge_order, conservation=conservation, occupancy=occupancy,
            majority=majority,
            mean_conservation=float(conservation.mean()) if len(conservation) else 0.0,
            sop_score=float(sop), identity_matrix=ident_matrix,
            elapsed=elapsed if elapsed is not None else 0.0)
        _LOG.info("MSA built: %d sequences x %d columns, mean conservation %.1f%%, "
                  "SOP score %g", msa.n_sequences(), msa.n_columns(),
                  100.0 * msa.mean_conservation, msa.sop_score)
        return msa


# --------------------------------------------------------------------------- #
#  Process-pool worker + module-level convenience                              #
# --------------------------------------------------------------------------- #


def _pairwise_worker(payload: Tuple[List[int], List[int], Dict[str, Any]]) -> AlignmentResult:
    """Run in a worker process; constructs a private CPU aligner from cfg."""
    a, b, cfg = payload
    aln = IntegerSequenceAligner(cfg["scoring"], band=cfg["band"],
                                 max_optimal_paths=cfg["max_optimal_paths"],
                                 keep_scores=cfg["keep_scores"], n_jobs=1,
                                 gpu="off", verbose=cfg.get("verbose", 0))
    return aln.align(a, b, _log_summary=False)


def align(a: Any, b: Any, **kwargs: Any) -> AlignmentResult:
    """Convenience one-shot alignment: ``align(a, b, scoring=..., band=...)``."""
    verbose = kwargs.pop("verbose", 1)
    return IntegerSequenceAligner(verbose=verbose, **kwargs).align(a, b)


# --------------------------------------------------------------------------- #
#  Visualisation                                                              #
# --------------------------------------------------------------------------- #


def _get_pyplot():
    try:
        import matplotlib.pyplot as plt  # noqa
    except Exception as exc:
        raise IntseqError("matplotlib is required for plotting "
                          "(pip install matplotlib)") from exc
    return plt


def _cmap(name: str):
    import matplotlib
    try:
        return matplotlib.colormaps[name]
    except Exception:  # older matplotlib
        return _get_pyplot().get_cmap(name)


def _token_colors(tokens: Iterable[Optional[int]]) -> Dict[int, tuple]:
    """Deterministic pleasant colour per unique token value (up to 60+ shades)."""
    base: List[tuple] = []
    for cmap_name in ("tab20", "tab20b", "tab20c"):
        cmap = _cmap(cmap_name)
        base.extend(cmap((i + 0.5) / 20.0) for i in range(20))
    uniq = sorted({int(t) for t in tokens if t is not None})
    colors: Dict[int, tuple] = {}
    for k, t in enumerate(uniq):
        r, g, b = base[k % len(base)][:3]
        shade = 1.0 - 0.22 * (k // len(base)) if k >= len(base) else 1.0
        colors[t] = (r * shade, g * shade, b * shade)
    return colors


def _cell_face_luminance(rgb: tuple) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _draw_cell(ax, x: float, y: float, tok: Optional[int], colors: Dict[int, tuple]) -> None:
    from matplotlib.patches import Rectangle
    if tok is None:
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor="#f4f4f4",
                               edgecolor="#b5b5b5", linestyle=(0, (2, 2)), linewidth=0.7))
        ax.text(x + 0.5, y + 0.5, "-", ha="center", va="center",
                fontsize=8, color="#999999")
        return
    fc = colors[tok]
    ax.add_patch(Rectangle((x, y), 1, 1, facecolor=fc,
                           edgecolor="#5f5f5f", linewidth=0.6))
    fs = 9 if len(str(tok)) <= 2 else (7.5 if len(str(tok)) <= 4 else 6.0)
    ax.text(x + 0.5, y + 0.5, str(tok), ha="center", va="center", fontsize=fs,
            color="white" if _cell_face_luminance(fc) < 0.55 else "black")


_BLOCK_SHADE = {"match": ("#2e9e4f", 0.10),
                "mismatch": ("#e08a1e", 0.12),
                "mixed": ("#e08a1e", 0.12),
                "gap_in_a": ("#d94f3d", 0.09),
                "gap_in_b": ("#d94f3d", 0.09)}


def plot_alignment(result: AlignmentResult, *,
                   save: Optional[str] = None,
                   show: bool = False,
                   cols_per_row: Optional[int] = None,
                   max_cols: int = 4000,
                   title: Optional[str] = None):
    """Render an alignment as two rows of coloured token tiles with connectors.

    Green tiles/links = matches, orange dashed links = mismatches, dashed grey
    tiles = gaps; background shading marks match / substitution / indel blocks.
    Long alignments wrap into stacked row pairs.  Returns the figure (and
    saves/closes it when ``save`` is given).
    """
    plt = _get_pyplot()
    from matplotlib.patches import Rectangle, Patch
    from matplotlib.lines import Line2D

    cols = list(zip(result.aligned_a, result.aligned_b))
    note = ""
    if len(cols) > max_cols:
        _LOG.warning("alignment has %d columns; plotting only the first %d",
                     len(cols), max_cols)
        cols = cols[:max_cols]
        note = f" (first {max_cols} columns shown)"
    if not cols:
        _LOG.warning("nothing to plot: empty alignment")
        return None

    # token index annotations (positions of non-gap tokens)
    a_idx: List[Optional[int]] = []
    b_idx: List[Optional[int]] = []
    ai = bi = 0
    for x, y in cols:
        a_idx.append(ai if x is not None else None)
        b_idx.append(bi if y is not None else None)
        ai += x is not None
        bi += y is not None

    colors = _token_colors([t for xy in cols for t in xy])
    cpr = cols_per_row or max(24, min(72, len(cols)))
    chunks = ceil(len(cols) / cpr)
    fig_w = max(8.0, min(19.0, cpr * 0.27 + 2.0))
    fig_h = 1.9 + chunks * 3.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    # per-column block shading, derived by walking the visible columns
    shade_spans = []  # (col_start, col_end, color, alpha)
    kinds = []
    for x, y in cols:
        if x is None:
            kinds.append("gap_in_a")
        elif y is None:
            kinds.append("gap_in_b")
        else:
            kinds.append("match" if x == y else "mismatch")
    c0 = 0
    for c in range(1, len(cols) + 1):
        if c == len(cols) or kinds[c] != kinds[c0]:
            color, alpha = _BLOCK_SHADE[kinds[c0]]
            shade_spans.append((c0, c, color, alpha))
            c0 = c

    row_h = 3.0
    for r in range(chunks):
        s = r * cpr
        e = min((r + 1) * cpr, len(cols))
        y_top = -r * row_h
        # block shading across both token rows
        for (cs, ce, color, alpha) in shade_spans:
            if ce <= s or cs >= e:
                continue
            ax.add_patch(Rectangle((max(cs, s) - s, y_top - 2.25),
                                   min(ce, e) - max(cs, s), 2.25,
                                   facecolor=color, alpha=alpha, edgecolor="none",
                                   zorder=0.5))
        for gcol in range(s, e):
            x, y = cols[gcol]
            lx = gcol - s
            _draw_cell(ax, lx, y_top - 1.0, x, colors)          # sequence A on top
            _draw_cell(ax, lx, y_top - 2.25, y, colors)         # sequence B below
            if x is not None and y is not None:
                is_match = x == y
                ax.add_line(Line2D([lx + 0.5, lx + 0.5], [y_top - 1.0, y_top - 2.25],
                                   color="#1f7a33" if is_match else "#d97a1e",
                                   linewidth=2.0 if is_match else 1.2,
                                   linestyle="-" if is_match else (0, (3, 2)),
                                   zorder=3))
            if gcol % 10 == 0 or gcol in (s, e - 1):
                if a_idx[gcol] is not None:
                    ax.text(lx + 0.5, y_top - 0.35, str(a_idx[gcol]), ha="center",
                            va="bottom", fontsize=6.5, color="#777777")
                if b_idx[gcol] is not None:
                    ax.text(lx + 0.5, y_top - 3.42, str(b_idx[gcol]), ha="center",
                            va="top", fontsize=6.5, color="#777777")
        ax.text(-0.6, y_top - 1.5, f"A cols {s}..{e - 1}", ha="right", va="center",
                fontsize=7.5, color="#444444")

    handles = [Patch(facecolor="#bfe6c8", edgecolor="#555", label="match column"),
               Patch(facecolor="#f7dcb8", edgecolor="#555", label="substitution column"),
               Patch(facecolor="#f4d2cc", edgecolor="#555", label="gap run"),
               Line2D([], [], color="#1f7a33", lw=2, label="match link"),
               Line2D([], [], color="#d97a1e", lw=1.2, ls=(0, (3, 2)),
                      label="mismatch link"),
               Patch(facecolor="#f4f4f4", edgecolor="#b5b5b5",
                     linestyle=(0, (2, 2)), label="gap tile")]
    ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.95)

    ax.set_xlim(-3.2, cpr + 0.5)
    ax.set_ylim(-(chunks - 1) * row_h - 3.6, 0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    mc = result.mapping_counts()
    if title is None:
        title = (f"Maximal alignment  |  score {result.score:g}  |  identity "
                 f"{result.identity:.1%}  |  matches {result.matches} / mismatches "
                 f"{result.mismatches} / gaps {result.gaps_in_a + result.gaps_in_b}"
                 f"  |  blocks 1:1={mc.get('1:1', 0)}, N:N={mc.get('N:N', 0)}, "
                 f"N:0={mc.get('N:0', 0)}, 0:N={mc.get('0:N', 0)}"
                 + (f"  |  {result.n_optimal_paths} optimal paths"
                    if result.optimal_paths is not None else "") + note)
    ax.set_title(title, fontsize=10.5)
    if save:
        fig.savefig(save, dpi=150)
        _LOG.info("saved alignment plot -> %s", save)
        plt.close(fig)
        return None
    if show:
        try:
            plt.show()
        except Exception as exc:
            _LOG.warning("cannot display figure (%s); save it to a file instead", exc)
    return fig


def plot_dp_matrix(result: AlignmentResult, *,
                   save: Optional[str] = None,
                   show: bool = False,
                   title: Optional[str] = None):
    """DP heat map (M matrix) with the optimal traceback path overlaid.

    Requires the retained score matrices (``keep_scores=True`` or ``debug=True``).
    """
    plt = _get_pyplot()
    if result.matrices is None:
        raise IntseqError("score matrices were not retained; construct the aligner "
                          "with keep_scores=True (or debug=True) to enable DP heat maps")
    M = result.matrices["M"]
    if result._swapped:
        M = M.T  # display with sequence A on the vertical axis
    disp = np.where(np.isfinite(M), M, np.nan)
    fig, ax = plt.subplots(figsize=(9, 7.5), constrained_layout=True)
    cmap = _cmap("viridis").copy()
    cmap.set_bad("#e8e8e8")
    im = ax.imshow(disp, cmap=cmap, origin="upper", aspect="equal")
    if result.path:
        js = [p[1] for p in result.path]
        ies = [p[0] for p in result.path]
        ax.plot(js, ies, color="#ff3df5", linewidth=1.6, label="optimal traceback",
                solid_joinstyle="round")
        ax.plot(js[0], ies[0], marker="o", color="#1f7a33", markersize=9,
                label="start (0,0)", linestyle="none")
        ax.plot(js[-1], ies[-1], marker="s", color="#d94f3d", markersize=9,
                label="end (m,n)", linestyle="none")
        ax.legend(loc="lower right", fontsize=8)
    ax.set_xlabel("sequence B index")
    ax.set_ylabel("sequence A index")
    fig.colorbar(im, ax=ax, label="M-matrix score (grey = impossible cell)")
    ax.set_title(title or f"DP M-matrix and optimal path (score {result.score:g}, "
                          f"{len(result.path) - 1} transitions)")
    if save:
        fig.savefig(save, dpi=150)
        _LOG.info("saved DP heat map -> %s", save)
        plt.close(fig)
        return None
    if show:
        try:
            plt.show()
        except Exception as exc:
            _LOG.warning("cannot display figure (%s); save it to a file instead", exc)
    return fig


def plot_score_matrix(scores: Any, *,
                      row_labels: Optional[Sequence[str]] = None,
                      col_labels: Optional[Sequence[str]] = None,
                      identities: Any = None,
                      assignment: Optional[Sequence[Tuple[int, int, float]]] = None,
                      save: Optional[str] = None,
                      show: bool = False,
                      title: Optional[str] = None):
    """Heat map of pairwise scores (one-to-many vector or many-to-many matrix).

    ``identities`` of the same shape adds a second annotation line per cell;
    ``assignment`` pairs (i, j) are outlined in green.
    """
    plt = _get_pyplot()
    from matplotlib.patches import Rectangle
    arr = np.asarray(scores, dtype=np.float64)
    vertical = False
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
        vertical = True
    ident = None if identities is None else np.asarray(identities, dtype=np.float64)
    if ident is not None and ident.ndim == 1:
        ident = ident.reshape(-1, 1)
    nR, nC = arr.shape
    vmax = max(float(np.abs(arr).max()), 1e-9)
    fig_w = max(4.5, min(16.0, 1.3 + 1.5 * nC))
    fig_h = max(3.5, min(14.0, 1.0 + 0.75 * nR))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)
    im = ax.imshow(arr, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(nR):
        for j in range(nC):
            v = arr[i, j]
            mid = (v + vmax) / (2 * vmax)
            txt = f"{v:.3g}"
            if ident is not None:
                txt += f"\n{ident[i, j]:.0%}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if mid < 0.30 or mid > 0.72 else "black")
    if assignment:
        for (i, j, _s) in assignment:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="#1f7a33", linewidth=2.8))
    else:  # outline the best match per row
        for i in range(nR):
            j = int(np.argmax(arr[i]))
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="#222222", linewidth=1.6))
    ax.set_xticks(range(nC))
    ax.set_xticklabels(list(col_labels) if col_labels else ["score"], fontsize=8)
    ax.set_yticks(range(nR))
    ax.set_yticklabels(list(row_labels) if row_labels else
                       [f"q{i}" for i in range(nR)], fontsize=8)
    if not vertical:
        ax.set_xlabel("group B")
    ax.set_ylabel("reference / group A" if vertical else "group A")
    fig.colorbar(im, ax=ax, label="alignment score")
    ax.set_title(title or ("query scores (green outline = best match per row)"
                           if not assignment else
                           "cross scores (green outline = assigned pairs)"))
    if save:
        fig.savefig(save, dpi=150)
        _LOG.info("saved score matrix plot -> %s", save)
        plt.close(fig)
        return None
    if show:
        try:
            plt.show()
        except Exception as exc:
            _LOG.warning("cannot display figure (%s); save it to a file instead", exc)
    return fig


def plot_msa(msa: MSAResult, *,
             save: Optional[str] = None,
             show: bool = False,
             cols_per_row: Optional[int] = None,
             title: Optional[str] = None):
    """Multiple sequence alignment grid with a per-column conservation track."""
    plt = _get_pyplot()
    from matplotlib.patches import Rectangle, Patch
    if not msa.rows or msa.n_columns() == 0:
        _LOG.warning("nothing to plot: empty MSA")
        return None
    n_rows, n_cols = len(msa.rows), msa.n_columns()
    cpr = cols_per_row or max(24, min(72, n_cols))
    chunks = ceil(n_cols / cpr)
    colors = _token_colors(t for r in msa.rows for t in r)
    fig_w = max(8.0, min(19.0, cpr * 0.27 + 3.2))
    row_h = 1.35
    fig_h = 2.1 + chunks * (n_rows * row_h + 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    for r in range(chunks):
        s = r * cpr
        e = min((r + 1) * cpr, n_cols)
        y0 = -(r * (n_rows * row_h + 1.5))
        # conservation track above the chunk
        for gcol in range(s, e):
            cons = float(msa.conservation[gcol])
            occ = float(msa.occupancy[gcol])
            if cons > 0:
                ax.add_patch(Rectangle((gcol - s, y0 + 0.1), 1, 0.9 * cons,
                                       facecolor="#2e9e4f", alpha=0.15 + 0.8 * occ,
                                       edgecolor="none"))
        ax.text(-0.6, y0 + 0.55, "cons.", ha="right", va="center", fontsize=7,
                color="#2e9e4f")
        for i, row in enumerate(msa.rows):
            y = y0 - 0.9 - (i + 1) * 1.0
            ax.text(-0.6, y + 0.5, msa.labels[i], ha="right", va="center",
                    fontsize=7.5,
                    color="#8a2d8a" if i == msa.center_index else "#333333")
            for gcol in range(s, e):
                _draw_cell(ax, gcol - s, y, row[gcol], colors)
        # consensus row
        y = y0 - 0.9 - (n_rows + 1) * 1.0
        ax.text(-0.6, y + 0.5, "cons.", ha="right", va="center", fontsize=7,
                color="#555555")
        for gcol in range(s, e):
            maj = msa.majority[gcol]
            if maj is None:
                _draw_cell(ax, gcol - s, y, None, colors)
            else:
                ax.add_patch(Rectangle((gcol - s, y), 1, 1,
                                       facecolor=colors.get(maj, (0.7, 0.7, 0.7)),
                                       alpha=0.45, edgecolor="#999999",
                                       linewidth=0.5))
                ax.text(gcol - s + 0.5, y + 0.5, str(maj), ha="center",
                        va="center", fontsize=7, color="#222222")
        for gcol in range(s, e, 10):
            ax.text(gcol - s + 0.5, y0 - (n_rows + 2) * 1.0 - 0.35, str(gcol),
                    ha="center", va="top", fontsize=6, color="#888888")

    handles = [Patch(facecolor="#2e9e4f", alpha=0.7, label="conservation track"),
               Patch(facecolor="#f4f4f4", edgecolor="#b5b5b5",
                     linestyle=(0, (2, 2)), label="gap"),
               Patch(facecolor="#cccccc", alpha=0.45, label="consensus (majority)")]
    ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.95)
    ax.set_xlim(-3.4, cpr + 0.5)
    ax.set_ylim(-(chunks - 1) * (n_rows * row_h + 1.5) - (n_rows + 2.6), 0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or (f"MSA  |  {msa.n_sequences()} sequences x {msa.n_columns()} "
                           f"columns  |  center = row {msa.center_index} "
                           f"({msa.labels[msa.center_index] if msa.labels else '?'})"
                           f"  |  mean conservation {msa.mean_conservation:.1%}"
                           f"  |  SOP score {msa.sop_score:g}"), fontsize=10.5)
    if save:
        fig.savefig(save, dpi=150)
        _LOG.info("saved MSA plot -> %s", save)
        plt.close(fig)
        return None
    if show:
        try:
            plt.show()
        except Exception as exc:
            _LOG.warning("cannot display figure (%s); save it to a file instead", exc)
    return fig
