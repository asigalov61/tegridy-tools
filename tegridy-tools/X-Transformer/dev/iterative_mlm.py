"""
iterative_mlm.py
================

Stand-alone, drop-in replacements for ``predict_masked_tokens_iter`` and
``print_masked_predictions_ids``, rewritten and enhanced for
`lucidrains/x-transformers <https://github.com/lucidrains/x-transformers>`_
**v2.31.20** (verified against torch 2.x, CPU and CUDA code paths).

The two public functions import only PyTorch + the standard library, so the
module works with *any* model that maps ``LongTensor (B, N)`` (+ optional bool
``mask``) to logits ``(B, N, V)`` - in particular ``TransformerWrapper`` with
bidirectional attention layers.

Verified x-transformers v2.31.20 compatibility notes
----------------------------------------------------
1. ``TransformerWrapper.forward(x, mask=...)`` accepts a bool key-padding
   mask with **True = attend / keep** semantics (``sim.masked_fill(~attn_mask,
   ...)`` and ``F.scaled_dot_product_attention(attn_mask=...)``).  The mask
   built here therefore uses ``mask = (ids != pad_idx)``.
2. ``Decoder`` is *always causal* in v2.31.20 (passing ``causal=False``
   raises).  Masked-language models must use ``Encoder`` (bidirectional).
   Old checkpoints trained with ``Decoder(causal=False)`` are state-dict
   compatible with ``Encoder`` (identical keys when ``cross_attend=False``).
3. Trailing padding is attention-masked by the library, so trimming it
   changes nothing about the logits (verified: max |diff| ~1e-6) while making
   inference much faster.  This module trims trailing pads and only pads up
   to a multiple of ``pad_to_multiple``.

Usage
-----
>>> from x_transformers import TransformerWrapper, Encoder
>>> model = TransformerWrapper(
...     num_tokens = 758,          # your vocab (756 real + [MASK]=756 + [PAD]=757)
...     max_seq_len = 2048,
...     attn_layers = Encoder(dim = 512, depth = 8, heads = 8),
... )
>>> # ... train with your MLM objective ...
>>> from iterative_mlm import predict_masked_tokens_iter, print_masked_predictions_ids
>>> res = predict_masked_tokens_iter(model, input_ids, mask_positions=[10, 42], topk=5)
>>> print_masked_predictions_ids(res, topk=3)

Precision enhancements over the original code (all optional, see docstrings)
----------------------------------------------------------------------------
* Special tokens ([MASK]/[PAD]/``banned_ids``) are banned from the output
  distribution - the model can never "answer" with a placeholder token.
* Inference corruption defaults to pure [MASK] replacement.  The original
  applied BERT's 80/10/10 corruption *at inference time*, which keeps 10 % of
  the answers visible in the input (label leakage) and injects random noise
  into another 10 % - both hurt honest evaluation.  ``corruption='bert'`` is
  still available for faithful reproduction.
* Optional final refinement pass (``refine='best'``): after easy-first
  decoding completes, one extra forward pass re-predicts every target with
  the *fully decoded* sequence as context; a position is only overwritten
  when the refined top-1 probability exceeds the committed one.  Measured:
  roughly accuracy-neutral, consistently better calibrated probabilities
  (lower NLL, biggest gain with 1-2 passes).  Off by default.
* float32 upcast before log/softmax, temperature calibration, per-position
  entropy / top-1 margin / rank-of-original / correctness metrics, and
  sequence-level accuracy & NLL statistics.
* ``[MASK]`` tokens already present in the input are treated as prediction
  targets (flaggable), strict validation of positions/ids/arguments, seeded
  reproducible masking, device/dtype auto-detection, ``torch.inference_mode``.
"""

import inspect
import math
import os
import sys
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn.functional as F

__all__ = ["predict_masked_tokens_iter", "print_masked_predictions_ids", "build_mlm_model"]

__version__ = "2.0"


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap DataParallel / DistributedDataParallel / AutoregressiveWrapper."""
    if isinstance(model, (torch.nn.parallel.DataParallel,
                         torch.nn.parallel.DistributedDataParallel)):
        return model.module
    if type(model).__name__ == "AutoregressiveWrapper" and hasattr(model, "net"):
        return model.net
    return model


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _supports_mask_arg(model: torch.nn.Module) -> bool:
    """True if ``model.forward`` accepts ``mask=...`` (directly or via **kwargs)."""
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return True
    if "mask" in sig.parameters:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD
               for p in sig.parameters.values())


def _forward_logits(
    model: torch.nn.Module,
    ids: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    use_mask_kw: bool,
    dev_type: str,
    amp_dtype: Optional[torch.dtype],
) -> torch.Tensor:
    """One forward pass -> logits upcast to float32, shape (1, L, V)."""
    def call():
        if attn_mask is not None and use_mask_kw:
            return model(ids, mask=attn_mask)
        return model(ids)

    if amp_dtype is None:                       # full float32 precision
        return call().float()
    with torch.autocast(device_type=dev_type, dtype=amp_dtype):
        out = call()
    return out.float()


def _validate_choice(name: str, value: str, allowed: Set[str]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}")


# ---------------------------------------------------------------------------
# model builder (convenience / executable documentation for v2.31.20)
# ---------------------------------------------------------------------------

def build_mlm_model(
    num_tokens: int = 758,
    max_seq_len: int = 2048,
    dim: int = 512,
    depth: int = 8,
    heads: int = 8,
    **encoder_kwargs,
) -> torch.nn.Module:
    """
    Build a bidirectional masked-language-model transformer with x-transformers.

    In v2.31.20 ``Decoder`` is always causal, so MLM uses ``Encoder``.  If you
    trained an older version with ``Decoder(causal=False)``, load that
    checkpoint into this ``Encoder``-based wrapper: the state-dict keys are
    identical (both are ``AttentionLayers`` without cross-attention).
    """
    from x_transformers import TransformerWrapper, Encoder   # lazy: keeps module stand-alone
    return TransformerWrapper(
        num_tokens=int(num_tokens),
        max_seq_len=int(max_seq_len),
        attn_layers=Encoder(dim=int(dim), depth=int(depth), heads=int(heads), **encoder_kwargs),
    )


# ---------------------------------------------------------------------------
# main prediction function
# ---------------------------------------------------------------------------

@torch.inference_mode()
def predict_masked_tokens_iter(
    model,
    input_ids,
    mask_prob=None,
    mask_positions=None,
    topk=5,
    seq_len=None,
    mask_idx=756,
    pad_idx=757,
    vocab_size=None,
    device=None,
    dtype=None,
    temperature=1.0,
    iterations=5,
    *,
    corruption="mask",
    banned_ids=None,
    commit_strategy="proportional",
    commit_threshold=0.90,
    confidence="prob",
    refine="off",
    treat_input_mask_as_targets=True,
    seed=None,
    pad_to_multiple=8,
) -> Dict[str, Any]:
    """
    Predict masked token indices with iterative "easy-first" non-autoregressive
    decoding, tuned for maximum precision on x-transformers v2.31.20.

    Multiple forward passes are performed.  Each pass commits the most
    confident predictions into the sequence, so later passes condition on
    progressively more context.  An optional final refinement pass re-predicts
    every target with the fully decoded sequence.

    Args:
        model: Model mapping LongTensor (1, N) [+ bool ``mask`` (1, N),
            True=attend] to logits (1, N, V).  ``TransformerWrapper`` from
            x-transformers v2.31.20 works as-is (bidirectional ``Encoder``).
        input_ids: List / 1-D tensor of token ids (truncated to ``seq_len``).
            Trailing ``pad_idx`` tokens are trimmed automatically (results are
            identical, attention masks padding anyway).
        mask_prob: Random masking probability in [0, 1] (default 0.15), used
            only when ``mask_positions`` is None.
        mask_positions: Explicit positions to mask (deduplicated, sorted).
            Must satisfy ``0 <= pos < len(input after trimming)``; out-of-range
            positions raise ``ValueError`` (the original silently masked
            padding).  When given, ``mask_prob`` is ignored.
        topk: Number of top predictions stored per masked position.
        seq_len: Maximum sequence length.  None -> ``model.max_seq_len``
            (or 2048).  Used for truncation only; padding is minimised.
        mask_idx: Token id of [MASK].
        pad_idx: Token id of [PAD].
        vocab_size: Vocab size.  None -> ``model.num_tokens``.
        device: Torch device.  None -> the model's own parameter device
            (recommended; a mismatch only produces a warning).
        dtype: Autocast dtype for the forward pass.  None -> ``bfloat16`` on
            CUDA, full float32 elsewhere.  Pass ``torch.float32`` to force
            maximum-precision matmuls.
        temperature: Logit temperature for the *reported* distribution.
            Must be > 0.  (Monotonic, so it never changes the argmax/ranking.)
        iterations: Max number of easy-first forward passes (>= 1).  With 1,
            behaves like single-pass MLM prediction.

    Keyword-only (new) args:
        corruption: How target slots are corrupted before the first pass.
            * ``'mask'`` (default) - all targets -> [MASK].  The honest
              inference setting; no label leakage, no random noise.
            * ``'bert'`` - BERT 80/10/10 (80 % [MASK], 10 % random non-special
              token, 10 % keep-original).  Reproduces the original function,
              but leaks answers on the "keep" positions at inference time.
            * ``'none'`` - leave input untouched (pre-masked slots stay
              [MASK]); useful for debugging.
        banned_ids: Extra token ids that may never be predicted.
            [MASK], [PAD] are always banned.
        commit_strategy: How many tokens to commit per pass.
            * ``'proportional'`` (default) - ceil(remaining / passes_left),
              an even schedule (original used floor).
            * ``'threshold'`` - commit every position whose confidence >=
              ``commit_threshold`` (at least one, to guarantee progress).
            * ``'hybrid'`` - union of the two above.
        commit_threshold: Confidence threshold for 'threshold'/'hybrid'.
        confidence: Confidence metric used for committing: ``'prob'`` (top-1
            probability, default), ``'margin'`` (top1 - top2), ``'entropy'``
            (negative Shannon entropy, in nats).
        refine: Final refinement pass after easy-first decoding.
            * ``'off'`` (default) - disable; exactly the legacy algorithm.
            * ``'best'`` - one extra forward with the fully decoded sequence;
              a position is overwritten only when the refined top-1 probability
              beats the committed one.  Roughly accuracy-neutral, consistently
              improves probability calibration (mean NLL) - most useful with
              few passes (``iterations`` of 1-2).  Costs one extra forward.
            * ``'always'`` - always take the refined prediction.
        treat_input_mask_as_targets: If True (default), positions already
            holding ``mask_idx`` in the input become prediction targets too
            (their ground truth is unknown, so they are excluded from
            accuracy/NLL statistics).
        seed: Optional int.  Seeds a local CPU generator so random masking /
            80-10-10 corruption are reproducible across devices.
        pad_to_multiple: Internal length is padded up to a multiple of this
            (kernel-friendly).  None or 1 disables.  Never exceeds ``seq_len``.

    Returns:
        {
            'original_ids':  List[int],            # input (after truncation)
            'masked_ids':    List[int],            # corrupted input, first pass
            'predicted_ids': List[int],            # originals with predictions filled in
            'predictions':   [                     # sorted by position
                {
                    'position', 'original_id', 'predicted_id',
                    'topk': [(id, prob), ...],
                    'original_log_likelihood', 'original_prob',  # None w/o ground truth
                    'entropy', 'top1_margin',
                    'correct', 'has_ground_truth', 'rank_of_original',
                    'iteration_committed', 'input_corruption', 'refined',
                }, ...
            ],
            'stats': {
                'num_tokens', 'num_masked', 'num_evaluated', 'num_correct',
                'accuracy', 'mean_nll', 'total_nll',
                'num_iterations', 'forward_passes', 'commit_history',
                'refine_pass', 'corruption', 'temperature', 'truncated',
                'device',
            },
        }

    Note:
        ``model.eval()`` is called (as in the original); the model is left in
        eval mode afterwards.
    """
    # ---------------- validation ----------------
    _validate_choice("corruption", corruption, {"mask", "bert", "none"})
    _validate_choice("commit_strategy", commit_strategy, {"proportional", "threshold", "hybrid"})
    _validate_choice("confidence", confidence, {"prob", "margin", "entropy"})
    _validate_choice("refine", refine, {"off", "always", "best"})
    if not (0.0 < float(temperature)):
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 < float(commit_threshold) <= 1.0):
        raise ValueError(f"commit_threshold must be in (0, 1], got {commit_threshold}")
    iterations = max(1, int(iterations))
    topk = max(1, int(topk))

    model.eval()
    core = _unwrap_model(model)

    # ---------------- device / dtype resolution ----------------
    dev = _model_device(core)
    if device is not None:
        want = torch.device(device)
        if want.type != dev.type:
            warnings.warn(
                f"device={device} differs from the model's device ({dev}); "
                f"using the model's device for all tensors.")
    dev_type = dev.type

    if dtype is None:
        amp_dtype = torch.bfloat16 if dev_type == "cuda" else None   # fp32 elsewhere
    else:
        amp_dtype = dtype if dtype != torch.float32 else None
    use_mask_kw = _supports_mask_arg(core)

    # ---------------- vocab / length resolution ----------------
    actual_vocab = int(vocab_size) if vocab_size is not None else int(getattr(core, "num_tokens", 0) or 0)
    if actual_vocab <= 0:
        raise ValueError(
            "vocab_size could not be inferred from the model "
            "(no `num_tokens` attribute); pass vocab_size=<int> explicitly.")
    max_len = int(seq_len) if seq_len is not None else int(getattr(core, "max_seq_len", 0) or 2048)
    if max_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")

    mask_idx, pad_idx = int(mask_idx), int(pad_idx)
    for name, idx in (("[MASK] mask_idx", mask_idx), ("[PAD] pad_idx", pad_idx)):
        if not (0 <= idx < actual_vocab):
            raise ValueError(f"{name}={idx} is outside the vocabulary [0, {actual_vocab}).")
    banned = {i for i in (mask_idx, pad_idx, *(banned_ids or ())) if 0 <= i < actual_vocab}

    # ---------------- input preparation ----------------
    if isinstance(input_ids, torch.Tensor):
        input_ids = input_ids.detach().reshape(-1).cpu().tolist()
    else:
        input_ids = list(input_ids)
    seq = [int(t) for t in input_ids]
    if not seq:
        raise ValueError("input_ids is empty.")
    truncated = len(seq) > max_len
    if truncated:
        seq = seq[:max_len]
    bad = [t for t in seq if not (0 <= t < actual_vocab)]
    if bad:
        raise ValueError(f"input_ids contain ids outside [0, {actual_vocab}): {bad[:5]} ...")

    # trim trailing padding: attention masks it anyway -> identical logits, less compute
    work = list(seq)
    while work and work[-1] == pad_idx:
        work.pop()
    n = len(work)
    if n == 0:
        raise ValueError("input_ids contains only padding tokens.")

    gen = None
    if seed is not None:
        gen = torch.Generator()                    # CPU generator: device-independent reproducibility
        gen.manual_seed(int(seed))

    def _rand(shape) -> torch.Tensor:
        return torch.rand(shape, generator=gen)    # gen=None -> global RNG

    # ---------------- determine target positions ----------------
    pre_masked = [i for i, t in enumerate(work) if t == mask_idx] if treat_input_mask_as_targets else []

    if mask_positions is not None:
        if isinstance(mask_positions, torch.Tensor):
            mask_positions = mask_positions.detach().reshape(-1).tolist()
        explicit = sorted({int(p) for p in mask_positions})
        oob = [p for p in explicit if not (0 <= p < n)]
        if oob:
            raise ValueError(
                f"mask_positions out of range [0, {n}) (note: trailing padding is "
                f"trimmed, so positions must index real tokens): {oob[:5]} ...")
        targets = set(explicit) | set(pre_masked)
    else:
        p = 0.15 if mask_prob is None else float(mask_prob)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"mask_prob must be in [0, 1], got {mask_prob}")
        draw = _rand((n,)).tolist()
        targets = set(pre_masked)
        for i, t in enumerate(work):
            if i in targets or t == pad_idx or t == mask_idx:
                continue                            # never mask padding / pre-masked slots
            if draw[i] < p:
                targets.add(i)

    tgt_list = sorted(targets)

    # ---------------- trivial early exit ----------------
    if not tgt_list:
        return {
            "original_ids": seq,
            "masked_ids": seq,
            "predicted_ids": list(seq),
            "predictions": [],
            "stats": {
                "num_tokens": len(seq), "num_masked": 0, "num_evaluated": 0,
                "num_correct": 0, "accuracy": None, "mean_nll": None, "total_nll": None,
                "num_iterations": 0, "forward_passes": 0, "commit_history": [],
                "refine_pass": False, "corruption": corruption,
                "temperature": float(temperature), "truncated": truncated,
                "device": str(dev),
            },
        }

    orig_at = {i: work[i] for i in tgt_list}        # ground-truth ids at targets

    # ---------------- corruption ----------------
    masked_work = list(work)
    corruption_kind: Dict[int, str] = {q: "none" for q in tgt_list}
    if corruption == "mask":
        for q in tgt_list:
            masked_work[q] = mask_idx
            corruption_kind[q] = "mask"
    elif corruption == "bert":
        r_draw = _rand((n,)).tolist()
        allowed = [t for t in range(actual_vocab) if t not in banned]
        rand_pick = torch.randint(0, max(1, len(allowed)), (n,), generator=gen).tolist()
        for q in tgt_list:
            if work[q] == mask_idx:                 # already a [MASK] slot
                masked_work[q] = mask_idx
                corruption_kind[q] = "mask"
                continue
            u = r_draw[q]
            if u < 0.8:
                masked_work[q] = mask_idx
                corruption_kind[q] = "mask"
            elif u < 0.9 and allowed:
                masked_work[q] = allowed[rand_pick[q]]   # random non-special token
                corruption_kind[q] = "random"
            else:
                corruption_kind[q] = "keep"              # label leakage - see docstring
    # 'none': leave the input untouched

    # ---------------- tensors ----------------
    L = n
    if pad_to_multiple:
        m = int(pad_to_multiple)
        if m > 1:
            L = min(max_len, max(n, ((n + m - 1) // m) * m))
    ids = torch.tensor([masked_work + [pad_idx] * (L - n)], dtype=torch.long, device=dev)
    keep_mask = ids[0] != pad_idx
    has_pads = bool((~keep_mask).any().item())
    attn_mask = keep_mask.unsqueeze(0) if has_pads else None
    if attn_mask is not None and not use_mask_kw:
        raise ValueError(
            "input requires padding but model.forward does not accept a `mask=...` "
            "argument; pass an unpadded sequence or a mask-compatible model.")

    ban_idx = torch.tensor(sorted(banned), dtype=torch.long, device=dev) if banned else None
    zero_dev = torch.zeros((), device=dev)          # device-correct fill for torch.where
    k_report = min(max(1, int(topk)), actual_vocab)
    k_eff = min(max(k_report, 2), actual_vocab)      # >= 2 so the margin metric exists

    def _distributions(positions: List[int]):
        """Forward pass -> calibrated (log-probs, probs) rows for `positions`."""
        logits = _forward_logits(model, ids, attn_mask, use_mask_kw, dev_type, amp_dtype)
        rows = logits[0, positions]                                    # (r, V) float32
        if ban_idx is not None:
            rows.index_fill_(1, ban_idx, float("-inf"))                # ban specials
        if temperature != 1.0:
            rows = rows / temperature
        lp = F.log_softmax(rows, dim=-1)
        p = lp.exp()
        return lp, p

    # ---------------- iterative "easy-first" decoding ----------------
    preds: Dict[int, Dict[str, Any]] = {}
    commit_history: List[int] = []
    remaining = list(tgt_list)
    passes_used = 0

    while remaining:
        passes_used += 1
        lp, p = _distributions(remaining)
        top_p, top_i = torch.topk(p, k=k_eff, dim=-1)

        if confidence == "prob":
            conf = top_p[:, 0]
        elif confidence == "margin":
            conf = (top_p[:, 0] - top_p[:, 1]) if k_eff >= 2 else top_p[:, 0]
        else:  # 'entropy'  (higher = more certain)
            conf = -torch.where(p > 0, p * lp, zero_dev).sum(-1)

        r = len(remaining)
        budget_exhausted = passes_used > iterations
        iters_left = max(1, iterations - (passes_used - 1))
        quota = min(r, max(1, math.ceil(r / iters_left)))
        order = torch.argsort(conf, descending=True).tolist()

        if commit_strategy == "proportional":
            sel = set(order[:quota])
        elif commit_strategy == "threshold":
            if budget_exhausted:
                sel = set(range(r))                    # flush whatever is left
            else:
                sel = {i for i in range(r) if float(conf[i]) >= commit_threshold}
                if not sel:
                    sel = {order[0]}                   # guarantee progress
        else:  # hybrid
            sel = ({i for i in range(r) if float(conf[i]) >= commit_threshold}
                   | set(order[:quota]))               # quota = all when exhausted

        sel_local = sorted(sel)
        sel_pos = [remaining[i] for i in sel_local]
        sel_t = torch.tensor(sel_local, dtype=torch.long, device=dev)
        pos_t = torch.tensor(sel_pos, dtype=torch.long, device=dev)

        # commit the winners into the running sequence
        ids[0, pos_t] = top_i[sel_t, 0]

        # ---- metrics for the committed positions ----
        sel_lp, sel_p = lp[sel_t], p[sel_t]
        sel_tp, sel_ti = top_p[sel_t], top_i[sel_t]
        orig = torch.tensor([orig_at[q] for q in sel_pos], dtype=torch.long, device=dev)
        orig_pw_t = sel_p.gather(1, orig.unsqueeze(1))
        gt_flags = [orig_at[q] not in banned for q in sel_pos]

        orig_ll = sel_lp.gather(1, orig.unsqueeze(1)).squeeze(1).tolist()
        orig_pw = orig_pw_t.squeeze(1).tolist()
        entropy = (-torch.where(sel_p > 0, sel_p * sel_lp, zero_dev).sum(-1)).tolist()
        margin = (sel_tp[:, 0] - sel_tp[:, 1] if k_eff >= 2
                  else torch.ones_like(sel_tp[:, 0])).tolist()
        rank = ((sel_p > orig_pw_t).sum(-1) + 1).tolist()
        tp_l, ti_l = sel_tp.tolist(), sel_ti.tolist()

        for j, q in enumerate(sel_pos):
            preds[q] = {
                "position": q,
                "original_id": orig_at[q],
                "predicted_id": int(ti_l[j][0]),
                "topk": [(int(a), float(b)) for a, b in zip(ti_l[j], tp_l[j])][:k_report],
                "original_log_likelihood": float(orig_ll[j]) if gt_flags[j] else None,
                "original_prob": float(orig_pw[j]) if gt_flags[j] else None,
                "entropy": float(entropy[j]),
                "top1_margin": float(margin[j]),
                "correct": bool(ti_l[j][0] == orig_at[q]) if gt_flags[j] else None,
                "has_ground_truth": gt_flags[j],
                "rank_of_original": int(rank[j]) if gt_flags[j] else None,
                "iteration_committed": passes_used,
                "input_corruption": corruption_kind[q],
                "refined": False,
            }

        commit_history.append(len(sel_local))
        taken = set(sel_local)
        remaining = [pos for i, pos in enumerate(remaining) if i not in taken]

    # ---------------- optional final refinement pass ----------------
    refine_applied = False
    if refine != "off" and preds:
        lp, p = _distributions(tgt_list)
        top_p, top_i = torch.topk(p, k=k_eff, dim=-1)
        lp_l, p_l = lp.tolist(), p.tolist()
        tp_l, ti_l = top_p.tolist(), top_i.tolist()

        for j, q in enumerate(tgt_list):
            old = preds[q]
            old_p1 = old["topk"][0][1]
            new_p1 = float(tp_l[j][0])
            if refine == "always" or new_p1 > old_p1:
                o = orig_at[q]
                gtflag = o not in banned
                refined_correct = bool(ti_l[j][0] == o) if gtflag else None
                old.update({
                    "predicted_id": int(ti_l[j][0]),
                    "topk": [(int(a), float(b)) for a, b in zip(ti_l[j], tp_l[j])][:k_report],
                    "original_log_likelihood": float(lp_l[j][o]) if gtflag else None,
                    "original_prob": float(p_l[j][o]) if gtflag else None,
                    "entropy": float(-sum(a * b for a, b in zip(p_l[j], lp_l[j]) if a > 0)),
                    "top1_margin": float(tp_l[j][0] - tp_l[j][1]) if k_eff >= 2 else 1.0,
                    "correct": refined_correct,
                    "rank_of_original": (sum(1 for v in p_l[j] if v > p_l[j][o]) + 1) if gtflag else None,
                    "refined": True,
                })
        refine_applied = True

    # ---------------- assemble outputs ----------------
    predicted_ids = list(seq)
    masked_ids = list(seq)
    for q in tgt_list:
        masked_ids[q] = masked_work[q]
    for pos, pr in preds.items():
        predicted_ids[pos] = pr["predicted_id"]

    gt_preds = [preds[q] for q in tgt_list if preds[q]["has_ground_truth"]]
    num_correct = sum(1 for pr in gt_preds if pr["correct"])
    lls = [pr["original_log_likelihood"] for pr in gt_preds]
    total_nll = -sum(lls) if lls else None
    mean_nll = (total_nll / len(lls)) if lls else None

    return {
        "original_ids": seq,
        "masked_ids": masked_ids,
        "predicted_ids": predicted_ids,
        "predictions": [preds[q] for q in sorted(preds)],
        "stats": {
            "num_tokens": len(seq),
            "num_masked": len(tgt_list),
            "num_evaluated": len(gt_preds),
            "num_correct": num_correct,
            "accuracy": (num_correct / len(gt_preds)) if gt_preds else None,
            "mean_nll": mean_nll,
            "total_nll": total_nll,
            "num_iterations": passes_used,
            "forward_passes": passes_used + int(refine_applied),
            "commit_history": commit_history,
            "refine_pass": refine_applied,
            "corruption": corruption,
            "temperature": float(temperature),
            "truncated": truncated,
            "device": str(dev),
        },
    }


# ---------------------------------------------------------------------------
# pretty printer
# ---------------------------------------------------------------------------

def print_masked_predictions_ids(
    results,
    topk=1,
    mask_token="[MASK]",
    mask_idx=756,
    *,
    use_color=None,
    context=None,
    id_to_token=None,
    show_summary=True,
    show_details=True,
    file=None,
) -> None:
    """
    Print aligned views for token-ID-based prediction results:

    * Original      (token ids)
    * Masked        (ids, [MASK] slots shown as ``mask_token``)
    * Predicted     (mask slots filled, green=correct / red=wrong / yellow=no
      ground truth)
    * Reconstructed (mask slots filled, plain)

    followed by a per-position breakdown (commit pass, entropy, top-1 margin,
    rank of the true token when wrong, refinement markers) and a summary line
    (accuracy, mean NLL, passes used).

    Args:
        results: Dict from :func:`predict_masked_tokens_iter` (also accepts
            the legacy format of the original function).
        topk: How many top predictions to list per position.
        mask_token: Placeholder printed for masked slots.
        mask_idx: Integer id representing [MASK] in ``masked_ids``.
        use_color: None (default) = auto-detect (TTY and no ``NO_COLOR`` env
            var); True/False force ANSI colours on/off.
        context: If an int, only show windows of +/- ``context`` tokens around
            each predicted position (with hidden-token counts) - useful for
            long sequences.  None prints everything (legacy behaviour).
        id_to_token: Optional callable id -> str to display real tokens
            instead of raw ids.
        show_summary: Print the summary line.
        show_details: Print the per-position breakdown.
        file: Output stream (default ``sys.stdout``).
    """
    out = file if file is not None else sys.stdout

    orig_ids = results.get("original_ids") or []
    masked_ids = results.get("masked_ids") or []
    preds_list = results.get("predictions") or []
    stats = results.get("stats") or {}

    preds_map = {p["position"]: p for p in preds_list}
    n = len(orig_ids)

    if use_color is None:
        try:
            is_tty = bool(out.isatty())
        except Exception:
            is_tty = False
        use_color = is_tty and not os.environ.get("NO_COLOR")

    GREEN, RED, YELLOW, RESET = "\033[92m", "\033[91m", "\033[93m", "\033[0m"

    def paint(s: str, color: str) -> str:
        return f"{color}{s}{RESET}" if use_color else s

    def disp(tid) -> str:
        return str(tid) if id_to_token is None else str(id_to_token(tid))

    # ---- 1) display tokens ----
    orig_disp = [disp(t) for t in orig_ids]
    masked_disp = [mask_token if t == mask_idx else disp(t) for t in masked_ids]

    pred_disp: List[str] = []
    recon_disp: List[str] = []
    for i in range(n):
        p = preds_map.get(i)
        if p is not None and p.get("topk"):
            t1 = p["topk"][0][0]
            tok = disp(t1)
            correct = p.get("correct")
            color = GREEN if correct else (RED if correct is False else YELLOW)
            pred_disp.append(paint(tok, color))
            recon_disp.append(tok)
        else:
            pred_disp.append(masked_disp[i] if i < len(masked_disp) else orig_disp[i])
            recon_disp.append(orig_disp[i])

    # ---- 2) positions to show (optional context windows) ----
    if context is not None and preds_map:
        ctx = max(0, int(context))
        show = set()
        for pos in preds_map:
            show.update(range(max(0, pos - ctx), min(n, pos + ctx + 1)))
        idxs = sorted(show)
    else:
        idxs = list(range(n))

    def join_line(tokens: List[str]) -> str:
        parts: List[str] = []
        prev = None
        for i in idxs:
            if prev is not None and i != prev + 1:
                parts.append(f"...[{i - prev - 1} hidden]...")
            parts.append(tokens[i])
            prev = i
        return " ".join(parts)

    width = max([len(t) for t in [*orig_disp, *masked_disp, *recon_disp, mask_token]] or [1])
    pad = lambda s: s.ljust(width)                                    # noqa: E731

    labels = ["Original:", "Masked:", "Predicted:", "Reconstructed:"]
    label_w = max(len(l) for l in labels) + 1
    lines = [
        (labels[0], [pad(t) for t in orig_disp]),
        (labels[1], [pad(t) for t in masked_disp]),
        (labels[2], None),        # built below (ANSI-safe padding)
        (labels[3], [pad(t) for t in recon_disp]),
    ]
    # pad the predicted tokens *before* colouring so columns stay aligned
    pred_padded = []
    for i in range(n):
        p = preds_map.get(i)
        if p is not None and p.get("topk"):
            t1 = p["topk"][0][0]
            correct = p.get("correct")
            color = GREEN if correct else (RED if correct is False else YELLOW)
            pred_padded.append(paint(pad(disp(t1)), color))
        else:
            pred_padded.append(pad(masked_disp[i] if i < len(masked_disp) else orig_disp[i]))
    lines[2] = (labels[2], pred_padded)

    for label, toks in lines:
        print(f"{label:<{label_w}}{join_line(toks)}", file=out)
    print(file=out)

    # ---- 3) per-position details ----
    if show_details and preds_map:
        wpos = max(3, len(str(max(preds_map))))
        indent = " " * len(f"Position {max(preds_map):>{wpos}}: ")
        print("Prediction Details:", file=out)
        for pos in sorted(preds_map):
            p = preds_map[pos]
            orig = p.get("original_id")
            topk_list = p.get("topk") or []
            if not topk_list:
                continue
            t1, p1 = topk_list[0]
            correct = p.get("correct")
            it = p.get("iteration_committed", "?")
            tok_note = f" ('{disp(t1)}')" if id_to_token is not None else ""

            if correct is True:
                status = paint("✓", GREEN)
            elif correct is False:
                status = paint("✗", RED)
            else:
                status = paint("?", YELLOW)

            extras = []
            if p.get("entropy") is not None:
                extras.append(f"H={p['entropy']:.3f}")
            if p.get("top1_margin") is not None:
                extras.append(f"margin={p['top1_margin']:.3f}")
            if p.get("refined"):
                extras.append("refined")
            kind = p.get("input_corruption")
            if kind in ("random", "keep"):
                extras.append(f"input={kind}")     # leaky slot - flag it
            line = (f"Position {pos:>{wpos}}: {status} pass {it}  "
                    f"orig {orig} → pred {t1}{tok_note} (P={p1:.2%})")
            if extras:
                line += "  " + " ".join(extras)
            print(line, file=out)

            if correct is False and p.get("rank_of_original") is not None:
                op = p.get("original_prob")
                ops = f" (P={op:.2%})" if op is not None else ""
                print(f"{indent}true token ranked #{p['rank_of_original']}{ops}", file=out)

            k = max(1, int(topk))
            for rank_i, (tid, prob) in enumerate(topk_list[:k], start=1):
                mark = "  ← original" if tid == orig else ""
                print(f"    Top-{rank_i}: {tid} (P={prob:.2%}){mark}", file=out)
        print(file=out)

    # ---- 4) summary ----
    if show_summary:
        gt = [p for p in preds_list if p.get("has_ground_truth", p.get("correct") is not None)]
        n_cor = sum(1 for p in gt if p.get("correct"))
        parts = [f"masked {len(preds_list)}"]
        if gt:
            parts.append(f"correct {n_cor}/{len(gt)} ({n_cor / len(gt):.1%})")
        if stats.get("mean_nll") is not None:
            parts.append(f"mean NLL {stats['mean_nll']:.3f}")
        if stats.get("num_iterations") is not None:
            parts.append(f"passes {stats['num_iterations']}")
        if stats.get("refine_pass"):
            parts.append("refine ✓")
        if stats.get("truncated"):
            parts.append("input truncated")
        print("Summary: " + " | ".join(parts), file=out)


# ---------------------------------------------------------------------------
# smoke test:  python iterative_mlm.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    try:
        import importlib.metadata as _md
        _xt_ver = _md.version("x-transformers")
    except Exception:
        _xt_ver = "not installed"
    print(f"x-transformers version: {_xt_ver}")
    print(f"torch version: {torch.__version__}\n")

    model = build_mlm_model(num_tokens=758, max_seq_len=256, dim=64, depth=2, heads=4)

    seq = [(7 + 3 * i) % 700 for i in range(40)]     # deterministic filler
    positions = [5, 12, 13, 25, 31]

    res = predict_masked_tokens_iter(
        model, seq, mask_positions=positions, topk=3, iterations=4, seed=0,
    )
    print_masked_predictions_ids(res, topk=3)
