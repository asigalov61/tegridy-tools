"""
AutoregressiveWrapper — enhanced, fully backward-compatible drop-in replacement
for the module of the same name in x-transformers (v2.33.1+) by lucidrains.

Everything from the original module is preserved 1:1 — class name, __init__,
beam_search, forward, generate defaults and RNG behaviour — so this file can be
dropped into x_transformers/ directly. When none of the new keyword arguments are
used, generate() / forward() are bit-for-bit identical to the stock module.

`generate` additionally supports

* token_bias              – additive logit bias: dict {token_id: scalar | (batch,)
                            tensor} | dense (vocab,) / (batch, vocab) tensor |
                            (ids, values) pair | callable fn(logits) -> bias
* mask_tokens             – hard-banned token ids (logits set to -inf): list[int] |
                            (n,) ids tensor | (batch, n) per-batch ids tensor |
                            bool (vocab,) / (batch, vocab) mask | callable
* presence_penalty         – openai-style flat penalty on already-generated tokens
* repetition_penalty      – ctrl-style divide-positive / multiply-negative penalty
                            on already-generated tokens (both scalar or (batch,))
* penalties_include_prompt– whether prompt tokens also count as "seen" for the
                            two penalties above
* return_prime            – return prompt + generated tokens instead of generated only
* verbose / tqdm          – stdout progress lines and/or a tqdm bar (bool or dict of
                            tqdm kwargs)
* return_metrics / metrics– next_token_prob, entropy, top_k_gap, hidden_cos_sim
                            (each stacked to (num_steps, batch) tensors)

`forward` additionally supports return_metrics for token-level accuracy and
macro-F1 (over the token classes present in the targets, ignore_index aware).

Order of operations on the raw next-token logits each sampling step:

    raw logits -> (contrastive decoding, if any) -> presence / repetition penalties
    -> token bias -> token mask (hard -inf) -> filter_logits_fn -> temperature -> sample

Metrics are computed on the raw distribution — after contrastive decoding (if any)
but before penalties, bias, masking, filtering and temperature scaling.
"""
from __future__ import annotations

import math
import sys
import time
from math import ceil
from typing import Tuple, Callable

import torch
from torch import nn, tensor, Tensor, stack
from torch.nn import Module
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from einops import rearrange, repeat, pack, unpack

from torch_einops_utils import masked_mean, pad_at_dim, lens_to_mask, cross_entropy, tree_map_tensor

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def identity(t, *args, **kwargs):
    return t

def join(arr, delimiter = ', '):
    return delimiter.join(arr)

def cast_tuple(t, length = 1):
    return t if isinstance(t, tuple) else (t,) * length

def eval_decorator(fn):
    def inner(self, *args, **kwargs):
        was_training = self.training
        self.eval()
        out = fn(self, *args, **kwargs)
        self.train(was_training)
        return out
    return inner

# gumbel topk

def log(t, eps = 1e-20):
    return t.clamp(min = eps).log()

def gumbel_noise(t):
    return -log(-log(torch.rand_like(t)))

def gumbel_sample(logits, temperature = 1., eps = 1e-6):
    noise = gumbel_noise(logits)
    return ((logits / max(temperature, eps)) + noise).argmax(dim = -1)

# function for modifying all the cached key / values

def modify_cached_kv(cache, fn, modify_seq_cond = False):
    for inter in cache.attn_intermediates:
        if inter.layer_type == 'a':
            inter.cached_kv = [fn(t) for t in inter.cached_kv]

    if modify_seq_cond and exists(cache.seq_cond_caches):
        cache.seq_cond_caches = tree_map_tensor(fn, cache.seq_cond_caches)

# for variable lengthed prefixes

def pad_at_dim(t, pad: tuple[int, int], dim = -1, value = 0.):
    if pad == (0, 0):
        return t

    dims_from_right = (- dim - 1) if dim < 0 else (t.ndim - dim - 1)
    zeros = ((0, 0) * dims_from_right)
    return F.pad(t, (*zeros, *pad), value = value)

def align_right(t, lens, pad_id = 0):
    batch, seq_len, device, dtype = *t.shape[:2], t.device, t.dtype

    assert lens.ndim == 1 and lens.shape[0] == batch
    assert lens.amax() <= seq_len

    pad_lens = seq_len - lens
    max_pad_len = pad_lens.amax()

    batch_arange = torch.arange(batch, device = device, dtype = torch.long)[..., None]
    prompt_len_arange = torch.arange(seq_len, device = device, dtype = torch.long)

    t = pad_at_dim(t, (max_pad_len, 0), value = pad_id, dim = 1)
    offset = max_pad_len - pad_lens

    aligned = t[batch_arange, prompt_len_arange + offset[..., None], ...]
    return aligned

# nucleus

def top_p(logits, thres = 0.9):
    sorted_logits, sorted_indices = torch.sort(logits, descending = True)
    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim = -1), dim = -1)

    sorted_indices_to_remove = cum_probs > thres
    sorted_indices_to_remove = F.pad(sorted_indices_to_remove, (1, -1), value = False)

    sorted_logits[sorted_indices_to_remove] = float('-inf')
    return sorted_logits.scatter(1, sorted_indices, sorted_logits)

# topk

def top_k(logits, frac_num_tokens = 0.1, k = None):
    num_tokens = logits.shape[-1]

    k = default(k, ceil(frac_num_tokens * num_tokens))
    k = min(k, num_tokens)

    val, ind = torch.topk(logits, k)
    probs = torch.full_like(logits, float('-inf'))
    probs.scatter_(1, ind, val)
    return probs

# top_a

def top_a(logits, min_p_pow = 2.0, min_p_ratio = 0.02):
    probs = logits.softmax(dim = -1)
    max_probs = probs.amax(dim = -1, keepdim = True)
    limit = torch.pow(max_probs, min_p_pow) * min_p_ratio
    return torch.where(probs < limit, float('-inf'), logits)

# min_p
# https://arxiv.org/abs/2407.01082

def min_p(logits, min_p = 0.1):
    probs = logits.softmax(dim = -1)
    max_probs = probs.amax(dim = -1, keepdim = True)
    limit = min_p * max_probs
    return torch.where(probs < limit, float('-inf'), logits)

# filter logits functions dict[str -> Callable]

FILTER_LOGITS_FN = dict(
    top_p = top_p,
    top_k = top_k,
    top_a = top_a,
    min_p = min_p
)

# contrastive decoding function

def contrastive_decode_fn(
    expert_logits,
    amateur_logits,
    alpha = 0.1,
    beta = 0.5
):
    """
    Appendix A Algorithm 2
    https://arxiv.org/abs/2309.09117
    """

    cutoff = math.log(alpha) + expert_logits.amax(dim = -1, keepdim = True)
    diffs = (1 + beta) * expert_logits - beta * amateur_logits
    contrastive_decode_logits = diffs.masked_fill(expert_logits < cutoff, -torch.finfo(expert_logits.dtype).max)
    return contrastive_decode_logits

# --- generation control helpers (token bias / token masking / penalties / metrics) ---

GENERATION_METRICS = ('next_token_prob', 'entropy', 'top_k_gap', 'hidden_cos_sim')

def cast_penalty(penalty, batch, device, name):
    """
    normalize a presence / repetition penalty — python scalar, or a (batch,) per-sample tensor
    -> either a python float or a 1-D tensor of shape (batch,) on the device
    """

    if not isinstance(penalty, Tensor):
        if isinstance(penalty, (list, tuple)):
            penalty = tensor(penalty, device = device, dtype = torch.float)
        else:
            return float(penalty)

    assert penalty.ndim <= 1, f'{name} must be a scalar or a 1-D tensor of shape (batch,)'
    return float(penalty) if penalty.numel() == 1 else penalty.to(device)

def apply_presence_penalty(logits, seen, penalty):
    """
    openai-style presence penalty — flat subtraction from the logits of tokens already generated
    """

    if isinstance(penalty, Tensor):
        penalty = penalty.to(device = logits.device, dtype = logits.dtype)[..., None]

    return logits - penalty * seen

def apply_repetition_penalty(logits, seen, penalty):
    """
    ctrl-style repetition penalty (https://arxiv.org/abs/1909.05858) —
    positive logits of seen tokens divided by the penalty, negative logits multiplied by it
    """

    if isinstance(penalty, Tensor):
        penalty = penalty.to(device = logits.device, dtype = logits.dtype)[..., None]

    penalized = torch.where(logits > 0, logits / penalty, logits * penalty)
    return torch.where(seen, penalized, logits)

def cast_bias_values(values, batch, num_ids, device, dtype):
    """
    normalize token bias values — scalar, (num_ids,), (batch,), or (batch, num_ids) —
    to a contiguous (batch, num_ids) tensor
    """

    if not isinstance(values, Tensor):
        if isinstance(values, (list, tuple)):
            values = tensor(values, device = device, dtype = dtype)
        else:
            values = torch.full((1, 1), float(values), device = device, dtype = dtype)
    else:
        values = values.to(device = device, dtype = dtype)

    if values.ndim == 0:
        values = values.reshape(1, 1)

    if values.ndim == 1:
        # (num_ids,) shared per-id values, or (batch,) per-batch scalar — if both lengths match, per-id wins

        assert values.shape[0] in (num_ids, batch), f'token_bias values must have length {num_ids} (per-id) or {batch} (per-batch)'
        values = values[None, :] if values.shape[0] == num_ids else values[:, None]

    assert values.ndim == 2 and values.shape[0] in (1, batch) and values.shape[1] in (1, num_ids), f'token_bias values must broadcast to ({batch}, {num_ids})'

    return torch.broadcast_to(values, (batch, num_ids)).contiguous()

def prepare_token_bias(token_bias, batch, vocab, device, dtype):
    """
    dict {token_id: scalar | (batch,) tensor} | (ids, values) pair | dense (vocab,) / (batch, vocab) tensor
    -> additive bias tensor broadcastable to (batch, vocab)
    """

    assert exists(token_bias)

    if isinstance(token_bias, dict):
        if len(token_bias) == 0:
            return None # nothing to bias

        ids = tensor(list(token_bias.keys()), device = device, dtype = torch.long)
        assert (ids >= 0).all() and (ids < vocab).all(), f'token_bias ids must be in [0, {vocab})'

        value_cols = []

        for value in token_bias.values():
            if isinstance(value, (list, tuple)):
                value = tensor(value, device = device, dtype = dtype).reshape(-1)

            if isinstance(value, Tensor):
                assert value.ndim <= 1 and value.numel() in (1, batch), 'token_bias dict values must be scalars or (batch,) tensors'
                value = value.reshape(-1).to(device = device, dtype = dtype)
                if value.shape[0] == 1:
                    value = value.expand(batch)
            else:
                value = torch.full((batch,), float(value), device = device, dtype = dtype)

            value_cols.append(value)

        values = stack(value_cols, dim = 1) # (batch, num_ids)
        ids = ids[None, :].repeat(batch, 1) # (batch, num_ids)

        bias = torch.zeros((batch, vocab), device = device, dtype = dtype)
        bias.scatter_add_(1, ids, values)
        return bias

    if isinstance(token_bias, Tensor):
        if token_bias.ndim == 1:
            assert token_bias.shape[0] == vocab, f'1-D token_bias tensor must have length {vocab} — use a dict or (ids, values) pair for sparse biases'
            return token_bias.to(device = device, dtype = dtype)

        assert token_bias.ndim == 2 and token_bias.shape[-1] == vocab and token_bias.shape[0] in (1, batch), 'dense token_bias tensor must be (vocab,) or (batch, vocab)'
        return token_bias.to(device = device, dtype = dtype)

    if isinstance(token_bias, (tuple, list)) and len(token_bias) == 2:
        ids, values = token_bias

        # (ids, values) pair — for {id: value} pairs use a dict

        if isinstance(ids, (list, tuple)):
            assert len(ids) > 0 and all(isinstance(i, int) for i in ids), 'token_bias ids must be integer token ids — for (id, value) pairs use a dict'
            ids = tensor(ids, device = device, dtype = torch.long)
        else:
            assert isinstance(ids, Tensor) and not ids.dtype.is_floating_point, 'token_bias ids must be integer token ids — for (id, value) pairs use a dict'
            ids = ids.to(device = device, dtype = torch.long)

        if ids.numel() == 0:
            return None # nothing to bias

        assert ids.ndim in (1, 2), 'token_bias ids must be (num_ids,) shared or (batch, num_ids) per-batch'

        num_ids = ids.shape[-1]
        ids = ids[None, :].repeat(batch, 1) if ids.ndim == 1 else (ids.repeat(batch, 1) if ids.shape[0] == 1 else ids)

        assert (ids >= 0).all() and (ids < vocab).all(), f'token_bias ids must be in [0, {vocab})'
        values = cast_bias_values(values, batch, num_ids, device, dtype)

        bias = torch.zeros((batch, vocab), device = device, dtype = dtype)
        bias.scatter_add_(1, ids, values)
        return bias

    raise ValueError('token_bias must be a dict, a tensor, a (ids, values) pair, or a callable fn(logits) -> bias')

def prepare_token_mask(mask_tokens, batch, vocab, device):
    """
    list[int] | (n,) shared ids tensor | (batch, n) per-batch ids tensor | bool (vocab,) / (batch, vocab) mask tensor
    -> bool tensor (batch, vocab), True where a token id is banned from sampling
    """

    assert exists(mask_tokens)

    if isinstance(mask_tokens, (list, tuple)):
        if len(mask_tokens) == 0:
            return None # nothing to mask

        assert all(isinstance(i, int) for i in mask_tokens), 'mask_tokens as a list must contain integer token ids'
        ids = tensor(mask_tokens, device = device, dtype = torch.long)
    elif isinstance(mask_tokens, Tensor):
        if mask_tokens.dtype == torch.bool:
            mask = mask_tokens.to(device)

            assert mask.ndim in (1, 2) and mask.shape[-1] == vocab and (mask.ndim == 1 or mask.shape[0] in (1, batch)), 'boolean mask_tokens tensor must be (vocab,) or (batch, vocab)'
            return mask

        ids = mask_tokens.to(device = device, dtype = torch.long)
    else:
        raise ValueError('mask_tokens must be a list of ids, a tensor of ids or boolean mask, or a callable fn(logits) -> mask')

    if ids.numel() == 0:
        return None # nothing to mask

    assert ids.ndim in (1, 2), 'mask_tokens ids must be (n,) shared or (batch, n) per-batch'
    assert (ids >= 0).all() and (ids < vocab).all(), f'mask_tokens ids must be in [0, {vocab})'

    ids = ids[None, :].expand(batch, -1) if ids.ndim == 1 else ids.expand(batch, -1)
    rows = torch.arange(batch, device = device)[:, None].expand_as(ids)

    mask = torch.zeros((batch, vocab), dtype = torch.bool, device = device)
    mask[rows, ids] = True
    return mask

def shannon_entropy(logits):
    """
    shannon entropy (in nats) of the softmax distribution over the last dimension
    """

    log_probs = F.log_softmax(logits, dim = -1)
    probs = log_probs.exp()
    probs_log_probs = torch.where(probs > 0., log_probs, torch.zeros_like(log_probs))
    return -(probs * probs_log_probs).sum(dim = -1)

def top_k_gap(logits):
    """
    logit(top-1) minus logit(top-2) — a small gap means the runner-up was nearly as likely
    """

    if logits.shape[-1] < 2:
        return torch.zeros(logits.shape[:-1], device = logits.device)

    top_two = logits.topk(2, dim = -1).values
    return top_two[..., 0] - top_two[..., 1]

def final_hidden_state(cache):
    """
    final hidden state of the last position, (batch, dim), from the net's intermediates —
    or None if the net does not expose hidden states
    """

    hidden = getattr(cache, 'last_hidden', None)

    if not exists(hidden):
        hiddens = getattr(cache, 'hiddens', None)
        if exists(hiddens):
            if isinstance(hiddens, (list, tuple)):
                hidden = hiddens[-1] if len(hiddens) > 0 else None
            elif isinstance(hiddens, Tensor):
                hidden = hiddens[-1] if hiddens.ndim == 4 else hiddens

    if not isinstance(hidden, Tensor) or hidden.ndim != 3:
        return None

    return hidden[:, -1].float()

def token_prediction_metrics(logits, targets, ignore_index):
    """
    token-level accuracy and macro-F1 (averaged over the token classes present in the targets)
    logits — (batch, seq, vocab) aligned with targets — (batch, seq)
    """

    with torch.no_grad():
        preds = logits.argmax(dim = -1)
        valid = targets != ignore_index
        correct = (preds == targets) & valid

        accuracy = correct.sum() / valid.sum().clamp(min = 1)

        num_tokens = logits.shape[-1]
        flat_targets = targets[valid]
        flat_preds = preds[valid]
        hits = flat_preds == flat_targets

        ones = lambda t: torch.ones_like(t, dtype = torch.float32)
        count_zeros = lambda: torch.zeros(num_tokens, device = logits.device, dtype = torch.float32)

        tp = count_zeros().scatter_add_(0, flat_targets[hits], ones(flat_targets[hits]))
        pred_count = count_zeros().scatter_add_(0, flat_preds, ones(flat_preds))
        target_count = count_zeros().scatter_add_(0, flat_targets, ones(flat_targets))

        present = target_count > 0
        f1 = (2. * tp / (pred_count + target_count).clamp(min = 1.))[present].mean() if present.any() else torch.zeros((), device = logits.device)

        return dict(accuracy = accuracy, f1 = f1)

# autoregressive wrapper class

class AutoregressiveWrapper(Module):
    def __init__(
        self,
        net,
        ignore_index = -100,
        pad_value = 0,
        mask_prob = 0.,
        mask_id: int | None = None,
        add_attn_z_loss = False,
        next_embed_loss_weight = 0.1,
        looped_loss_threshold_exit = 0.05,
        looped_loss_slope = 50,
        looped_exit_loss_weight = 1.
    ):
        super().__init__()
        self.pad_value = pad_value
        self.ignore_index = ignore_index

        self.net = net
        self.max_seq_len = net.max_seq_len

        # paper shows masking (MLM) in conjunction with autoregressive decoder-only training leads to big improvements https://arxiv.org/abs/2210.13432

        assert mask_prob < 1.
        self.mask_prob = mask_prob
        self.mask_id = mask_id

        # whether to add router z-loss

        self.add_attn_z_loss = add_attn_z_loss

        # whether to add a continuous loss

        self.add_continuous_pred_head = net.add_continuous_pred_head
        self.next_embed_loss_weight = next_embed_loss_weight

        # looped exit gate training

        self.looped_loss_threshold_exit = looped_loss_threshold_exit
        self.looped_loss_slope = looped_loss_slope
        self.looped_exit_loss_weight = looped_exit_loss_weight

    @torch.no_grad()
    @eval_decorator
    def beam_search(
        self,
        prompts,
        seq_len,
        beams = 4,
        return_beams_and_scores = False,
        eos_token = None,
        temperature = 1.,
        stochastic = False,
        prompt_lens: Tensor | None = None,
        filter_logits_fn: str | Callable = identity,
        restrict_to_max_seq_len = True,
        filter_kwargs: dict = dict(),
        cache_kv = True,
        **kwargs
    ):
        assert not exists(eos_token), 'eos token not supported yet'

        max_seq_len, greedy, device = self.max_seq_len, temperature == 0., prompts.device

        prompts, packed_shape = pack([prompts], '* n')

        batch, orig_seq_len = prompts.shape

        # handle filter logits fn given as string

        if isinstance(filter_logits_fn, str):
            assert filter_logits_fn in FILTER_LOGITS_FN, f"only {join(FILTER_LOGITS_FN.keys())} are available"

            filter_logits_fn = FILTER_LOGITS_FN[filter_logits_fn]

        # handle variable lengthed prompts (prefixes)

        seq_start_pos = None
        if exists(prompt_lens):
            prompts = align_right(prompts, prompt_lens, pad_id = self.pad_value)
            seq_start_pos = orig_seq_len - prompt_lens

        # output from which sampled tokens appended to

        out = prompts

        # kv caches

        cache = None

        should_cache = cache_kv and self.net.can_cache_kv

        # scores for the beams

        scores = torch.zeros((batch,), device = device)

        batch_arange = torch.arange(batch, device = device)

        # sampling up to seq_len

        for i in range(seq_len):
            is_first = i == 0

            x = out

            if restrict_to_max_seq_len:
                max_len_exceeded = out.shape[-1] > max_seq_len

                assert not (cache_kv and max_len_exceeded and not self.net.can_cache_kv_outside_max_seq_len), 'the network cannot use cached key values when decoding outside the max sequence length. most likely because you are using absolute positional embedding. you can switch to rotary embeddings to resolve this issue'

                x = x[:, -max_seq_len:]

                if exists(cache):
                    modify_cached_kv(cache, lambda t: t[..., -(max_seq_len - 1):, :])

            logits, new_cache = self.net(
                x,
                return_intermediates = True,
                cache = cache,
                seq_start_pos = seq_start_pos,
                **kwargs
            )

            if should_cache:
                cache = new_cache

            logits = logits[:, -1]

            # to add to the scores

            log_probs = logits.log_softmax(dim = -1)

            # maybe filter by top_k, top_p (nucleus) for stochastic beam search

            if stochastic and not greedy:
                logits = filter_logits_fn(logits, **filter_kwargs)
                logits = (logits / temperature) + gumbel_noise(logits)

            # (gumbel) topk

            samples = logits.topk(beams, dim = -1).indices

            # get the scores for keeping track of beams

            next_scores = log_probs.gather(-1, samples)

            # expand beam times

            scores = repeat(scores, 'b -> b beams', beams = beams)
            scores = scores + next_scores

            out = repeat(out, 'b ... -> (b beams) ...', beams = beams)
            samples = rearrange(samples, 'b beams -> (b beams) 1')

            if should_cache and is_first:
                modify_cached_kv(cache, lambda t: repeat(t, 'b ... -> (b beams) ...', beams = beams), modify_seq_cond = True)

            if exists(seq_start_pos) and is_first:
                seq_start_pos = repeat(seq_start_pos, 'b -> (b beams)', beams = beams)

            # concat sample

            out = torch.cat((out, samples), dim=-1)

            # sort by score and excise
            # excise out the beams

            scores = rearrange(scores, '(b prev_beams) next_beams -> b (prev_beams next_beams)', b = batch)
            curr_num_beams = scores.shape[-1]

            if curr_num_beams > beams:
                scores, sort_indices = scores.sort(dim = -1, descending = True)

                scores = scores[:, :beams]
                top_beams_indices = sort_indices[:, :beams]

                top_beams_indices = curr_num_beams * batch_arange[:, None] + top_beams_indices

                flattened_beam_indices = rearrange(top_beams_indices, 'b beams -> (b beams)')

                out = out[flattened_beam_indices]

                if should_cache:
                    parent_beam_indices = flattened_beam_indices // beams
                    modify_cached_kv(cache, lambda t: t[parent_beam_indices], modify_seq_cond = True)

            scores = rearrange(scores, 'b beams -> (b beams)')

            if not exists(eos_token):
                continue

            is_eos_tokens = (out == eos_token)

            if is_eos_tokens.any(dim = -1).all():
                break

        if exists(eos_token):
            # mask out everything after the eos tokens
            shifted_is_eos_tokens = F.pad(is_eos_tokens, (1, -1))
            mask = shifted_is_eos_tokens.float().cumsum(dim = -1) >= 1
            out = out.masked_fill(mask, self.pad_value)

        # select out the top beam

        out = rearrange(out, '(b beams) seq -> b beams seq', b = batch)

        out = out[..., orig_seq_len:]

        out, = unpack(out, packed_shape, '* beams n') # prompt may have no batch dimension

        if not return_beams_and_scores:
            return out[..., 0, :]

        scores = rearrange(scores, '(b beams) -> beams b', b = batch)
        out = rearrange(out, 'b beams n -> beams b n')

        return out, scores

    @torch.no_grad()
    @eval_decorator
    def generate(
        self,
        prompts: list[Tensor] | Tensor,
        seq_len,
        eos_token = None,
        temperature = 1.,
        prompt_lens: Tensor | None = None,
        filter_logits_fn: str | Callable = top_k,
        restrict_to_max_seq_len = True,
        amateur_model: Module | Tuple[Module] | None = None,
        filter_kwargs: dict = dict(),
        contrastive_decode_kwargs: dict | Tuple[dict] = dict(
            beta = 0.5,
            alpha = 0.1
        ),
        cache_kv = True,
        return_intermediates = False,
        token_bias = None,
        mask_tokens = None,
        presence_penalty = None,
        repetition_penalty = None,
        penalties_include_prompt = False,
        return_prime = False,
        verbose = False,
        tqdm = False,
        return_metrics = False,
        metrics = None,
        **kwargs
    ):
        """
        sample `seq_len` tokens autoregressively, with optional sampling controls

        new keyword arguments — all default off, omitting every one of them
        reproduces the stock x-transformers behaviour exactly

        token_bias — additive logit bias, applied each step before filtering
            - dict {token_id: scalar | (batch,) tensor}
            - dense tensor (vocab,) shared or (batch, vocab) per-batch
            - (ids, values) pair — ids (n,) shared or (batch, n) per-batch,
              values scalar / (n,) / (batch,) / (batch, n)
            - Callable fn(logits) -> any of the above formats, or None — called every
              step, closures allow step-dependent control
        mask_tokens — token ids hard-banned from sampling (logits set to -inf)
            - list[int] | (n,) ids tensor | (batch, n) per-batch ids tensor
            - boolean (vocab,) / (batch, vocab) mask tensor
            - Callable fn(logits) -> any of the above formats, or None
        presence_penalty — openai-style, flat subtraction from logits of already-generated tokens
        repetition_penalty — ctrl-style, positive logits of already-generated tokens divided by
            the penalty, negative multiplied — both accept a scalar or a (batch,) tensor
        penalties_include_prompt — whether prompt tokens count as "seen" for the penalties
            (default False — only sampled tokens count)
        return_prime — return prompt + generated instead of generated only
        verbose — print per-step progress lines to stdout
        tqdm — show a tqdm progress bar; a dict is merged into the tqdm kwargs
        return_metrics — return a metrics dict alongside the output
        metrics — subset of {next_token_prob, entropy, top_k_gap, hidden_cos_sim};
            passing it turns return_metrics on automatically

        order of operations on the raw next-token logits each step:

            contrastive decoding -> presence / repetition penalties -> token_bias
            -> mask_tokens -> filter_logits_fn -> temperature -> sample

        the metrics are computed on the raw distribution (after contrastive decoding
        if any, but before penalties / bias / masking / filtering / temperature)

            next_token_prob — P(sampled token) under the raw distribution
            entropy — shannon entropy (nats) of the raw distribution
            top_k_gap — logit(top-1) - logit(top-2) of the raw logits
            hidden_cos_sim — cosine similarity between this step's and the previous
                step's final hidden state (1.0 on the first step, as there is no
                previous state)

        each metric is collected per step as a (batch,) tensor and stacked to
        (num_steps, batch) after the loop. hidden_cos_sim is omitted (with a
        printed warning) if the net does not expose hidden states.

        return signature

            out                                     default
            out, cache                             return_intermediates = True
            out, metrics                           return_metrics = True
            out, cache, metrics                    both
        """

        max_seq_len, greedy = self.max_seq_len, temperature == 0.

        # handle prompts given as list of variable lengthed token ids

        if isinstance(prompts, list):
            assert len(prompts) > 0, 'prompts cannot be empty list'
            assert not exists(prompt_lens), '`prompt_len` will be auto derived if prompts are passed in as list of Tensors'

            prompt_lens = tensor([t.shape[0] for t in prompts], device = prompts[0].device)

            prompts = pad_sequence(prompts, batch_first = True)

        # pack maybe no batch

        prompts, ps = pack([prompts], '* n')

        b, t, device = *prompts.shape, prompts.device

        # handle filter logits fn given as string

        if isinstance(filter_logits_fn, str):
            assert filter_logits_fn in FILTER_LOGITS_FN, f"only {join(FILTER_LOGITS_FN.keys())} are available"

            filter_logits_fn = FILTER_LOGITS_FN[filter_logits_fn]

        # handle variable lengthed prompts (prefixes)

        seq_start_pos = None
        if exists(prompt_lens):
            prompts = align_right(prompts, prompt_lens, pad_id = self.pad_value)
            seq_start_pos = t - prompt_lens

        # output from which sampled tokens appended to

        out = prompts

        # kv caches

        cache = None

        # maybe looped

        if self.net.looped:
            kwargs.update(looped_inference = True)

        # if doing contrastive decoding, turn off filter automatically

        if exists(amateur_model):
            amateur_model = cast_tuple(amateur_model)
            contrastive_decode_kwargs = cast_tuple(contrastive_decode_kwargs)

            assert len(amateur_model) == len(contrastive_decode_kwargs)

            amateur_caches = [None] * len(amateur_model)
            filter_logits_fn = identity

            amateur_model = tuple(module.net if isinstance(module, AutoregressiveWrapper) else module for module in amateur_model)

            for module in amateur_model:
                module.eval()

        # ---- optional presence / repetition penalties ----

        has_penalties = exists(presence_penalty) or exists(repetition_penalty)

        if has_penalties:
            if exists(presence_penalty):
                presence_penalty = cast_penalty(presence_penalty, b, device, 'presence_penalty')

            if exists(repetition_penalty):
                repetition_penalty = cast_penalty(repetition_penalty, b, device, 'repetition_penalty')

                if isinstance(repetition_penalty, Tensor):
                    assert (repetition_penalty > 0).all(), 'repetition_penalty must be positive'
                else:
                    assert repetition_penalty > 0, 'repetition_penalty must be positive'

        # vocab-sized control tensors (token bias / token mask / penalty "seen" ids)
        # prepared lazily on the first step, once the vocabulary size is known

        vocab = None
        token_bias_tensor = None
        token_mask_tensor = None
        seen = None

        # ---- optional metrics ----

        if exists(metrics):
            metrics = [metrics] if isinstance(metrics, str) else list(metrics)

        if exists(metrics) and len(metrics) > 0:
            unknown = [name for name in metrics if name not in GENERATION_METRICS]
            assert not unknown, f'unknown metrics {unknown} - available metrics are {join(GENERATION_METRICS)}'

            return_metrics = True
            metric_names = tuple(dict.fromkeys(metrics))
        elif return_metrics:
            metric_names = GENERATION_METRICS
        else:
            metric_names = ()

        metrics_lists = {name: [] for name in metric_names}

        track_hidden_cos_sim = 'hidden_cos_sim' in metric_names
        prev_hidden = None

        # ---- optional progress reporting (verbosity / tqdm bar) ----

        start_time = time.time()

        pbar = None
        wants_progress_bar = (isinstance(tqdm, bool) and tqdm) or (not isinstance(tqdm, bool) and exists(tqdm))

        if wants_progress_bar:
            try:
                from tqdm import tqdm as tqdm_progress

                pbar_kwargs = dict(total = seq_len, desc = 'autoregressive generation')
                if isinstance(tqdm, dict):
                    pbar_kwargs.update(tqdm)

                pbar = tqdm_progress(**pbar_kwargs)
            except ImportError:
                print('warning: tqdm is not installed - continuing without a progress bar', file = sys.stderr)

        def emit(message):
            if exists(pbar):
                pbar.write(message)
            else:
                print(message, flush = True)

        if verbose:
            filter_name = filter_logits_fn if isinstance(filter_logits_fn, str) else getattr(filter_logits_fn, '__name__', 'custom filter')
            emit(f'[generate] batch {b} | prompt length {t} | generating {seq_len} tokens | temperature {temperature} | greedy {greedy} | filter {filter_name}')

            active_controls = []
            if exists(token_bias):
                active_controls.append('token_bias')
            if exists(mask_tokens):
                active_controls.append('mask_tokens')
            if exists(presence_penalty):
                active_controls.append(f'presence_penalty {presence_penalty if isinstance(presence_penalty, float) else "per-batch"}')
            if exists(repetition_penalty):
                active_controls.append(f'repetition_penalty {repetition_penalty if isinstance(repetition_penalty, float) else "per-batch"}')
            if exists(amateur_model):
                active_controls.append('contrastive decoding')
            if return_metrics:
                active_controls.append(f'metrics {join(metric_names)}')

            if active_controls:
                emit(f'[generate] active controls: {join(active_controls)}')

        batch_arange = torch.arange(b, device = device)

        num_steps = 0

        # sampling up to seq_len

        for _ in range(seq_len):

            x = out

            if restrict_to_max_seq_len:
                max_len_exceeded = out.shape[-1] > max_seq_len

                assert not (cache_kv and max_len_exceeded and not self.net.can_cache_kv_outside_max_seq_len), 'the network cannot use cached key values when decoding outside the max sequence length. most likely because you are using absolute positional embedding. you can switch to rotary embeddings to resolve this issue'

                x = out[:, -max_seq_len:]

                if exists(cache):
                    for inter in cache.attn_intermediates:
                        if inter.layer_type == 'a':
                            inter.cached_kv = [t[..., -(max_seq_len - 1):, :] for t in inter.cached_kv]

            logits, new_cache = self.net(
                x,
                return_intermediates = True,
                cache = cache,
                seq_start_pos = seq_start_pos,
                **kwargs
            )

            if cache_kv and self.net.can_cache_kv:
                cache = new_cache

            logits = logits[:, -1]

            # --- optional metric: hidden state cosine similarity (from this step's intermediates) ---

            if track_hidden_cos_sim:
                hidden = final_hidden_state(new_cache)

                if exists(hidden):
                    if exists(prev_hidden):
                        metrics_lists['hidden_cos_sim'].append(F.cosine_similarity(hidden, prev_hidden, dim = -1))
                    else:
                        # no previous state on the first step — report perfect similarity
                        metrics_lists['hidden_cos_sim'].append(torch.ones_like(hidden[..., 0]))

                    prev_hidden = hidden
                else:
                    track_hidden_cos_sim = False
                    metrics_lists.pop('hidden_cos_sim')
                    print('warning: could not retrieve the final hidden state from the network - hidden_cos_sim metric disabled', file = sys.stderr)

            # handle contrastive decoding, Li et al.
            # https://arxiv.org/abs/2210.15097

            if exists(amateur_model):
                for i, (amateur, amateur_cache, amateur_contrastive_decode_kwargs) in enumerate(zip(amateur_model, amateur_caches, contrastive_decode_kwargs)):
                    amateur_logits, next_amateur_cache = amateur(
                        x,
                        return_intermediates = True,
                        cache = amateur_cache,
                        seq_start_pos = seq_start_pos,
                        **kwargs
                    )

                    amateur_logits = amateur_logits[:, -1]

                    assert amateur_logits.shape == logits.shape, 'logits dimension are not the same between amateur and expert model'
                    logits = contrastive_decode_fn(logits, amateur_logits, **amateur_contrastive_decode_kwargs)

                    if cache_kv and amateur.can_cache_kv:
                        amateur_caches[i] = next_amateur_cache

            # --- lazily prepare the vocab-sized control tensors on the first step ---

            if not exists(vocab):
                vocab = logits.shape[-1]

                if exists(token_bias) and not callable(token_bias):
                    token_bias_tensor = prepare_token_bias(token_bias, b, vocab, device, logits.dtype)

                if exists(mask_tokens) and not callable(mask_tokens):
                    token_mask_tensor = prepare_token_mask(mask_tokens, b, vocab, device)

                if has_penalties:
                    seen = torch.zeros((b, vocab), dtype = torch.bool, device = device)

                    if penalties_include_prompt:
                        # tokens of the (non-padded part of the) prompt count as already seen

                        if exists(seq_start_pos):
                            positions = torch.arange(t, device = device)
                            is_prompt_token = positions[None, :] >= seq_start_pos[:, None]
                        else:
                            is_prompt_token = torch.ones((b, t), dtype = torch.bool, device = device)

                        rows, cols = is_prompt_token.nonzero(as_tuple = True)
                        seen[rows, prompts[rows, cols]] = True

            # --- optional metrics: snapshot the raw (un-filtered, un-temperature-scaled) logits ---
            # taken after contrastive decoding (if any), but before penalties / bias / masking / filtering

            if return_metrics:
                raw_logits = logits.clone()

                if 'entropy' in metric_names:
                    metrics_lists['entropy'].append(shannon_entropy(raw_logits.float()))

                if 'top_k_gap' in metric_names:
                    metrics_lists['top_k_gap'].append(top_k_gap(raw_logits.float()))

            # --- optional presence / repetition penalties ---

            if has_penalties:
                if exists(presence_penalty):
                    logits = apply_presence_penalty(logits, seen, presence_penalty)

                if exists(repetition_penalty):
                    logits = apply_repetition_penalty(logits, seen, repetition_penalty)

            # --- optional token bias (applied after the penalties, so explicit bias dominates) ---

            if exists(token_bias):
                if callable(token_bias):
                    bias = token_bias(logits)

                    if exists(bias):
                        bias = prepare_token_bias(bias, b, vocab, device, logits.dtype)

                    if exists(bias):
                        logits = logits + bias
                elif exists(token_bias_tensor):
                    logits = logits + token_bias_tensor

            # --- optional token masking — a hard ban that overrides any bias ---

            if exists(mask_tokens):
                if callable(mask_tokens):
                    step_mask = mask_tokens(logits)

                    if exists(step_mask):
                        step_mask = prepare_token_mask(step_mask, b, vocab, device)
                else:
                    step_mask = token_mask_tensor

                if exists(step_mask):
                    assert not step_mask.all(dim = -1).any(), 'mask_tokens bans every token for at least one sequence - nothing can be sampled'
                    logits = logits.masked_fill(step_mask, float('-inf'))

            # filter by top_k, top_p (nucleus), top_a, or custom

            if greedy:
                sample = logits.argmax(dim = -1, keepdim = True)
            else:
                filtered_logits = filter_logits_fn(logits, **filter_kwargs)
                probs = F.softmax(filtered_logits / temperature, dim=-1)
                sample = torch.multinomial(probs, 1)

            # --- optional metric: probability of the sampled token under the raw distribution ---

            if return_metrics and 'next_token_prob' in metric_names:
                raw_probs = raw_logits.float().softmax(dim = -1)
                metrics_lists['next_token_prob'].append(raw_probs.gather(-1, sample).squeeze(-1))

            # concat sample

            out = torch.cat((out, sample), dim=-1)

            # track the sampled token as "seen" for the penalties

            if has_penalties:
                seen[batch_arange, sample.squeeze(-1)] = True

            # progress reporting

            num_steps += 1

            elapsed = time.time() - start_time
            tokens_per_sec = num_steps / max(elapsed, 1e-6)

            if exists(pbar):
                pbar.update(1)

                postfix = dict(tok_s = f'{tokens_per_sec:.1f}')
                if metrics_lists.get('entropy'):
                    postfix['entropy'] = f'{metrics_lists["entropy"][-1].mean().item():.3f}'

                pbar.set_postfix(postfix)

            if verbose:
                msg = f'[generate] step {num_steps}/{seq_len} | {tokens_per_sec:.1f} tok/s'

                if metrics_lists.get('entropy'):
                    msg += f' | entropy {metrics_lists["entropy"][-1].mean().item():.3f}'

                if exists(eos_token):
                    num_finished = (out == eos_token).any(dim = -1).sum().item()
                    msg += f' | finished {num_finished}/{b}'

                emit(msg)

            if not exists(eos_token):
                continue

            is_eos_tokens = (out == eos_token)

            if is_eos_tokens.any(dim = -1).all():
                if verbose:
                    emit(f'[generate] all sequences emitted eos at step {num_steps} - stopping early')

                break

        if exists(eos_token):
            # mask out everything after the eos tokens
            shifted_is_eos_tokens = F.pad(is_eos_tokens, (1, -1))
            mask = shifted_is_eos_tokens.float().cumsum(dim = -1) >= 1
            out = out.masked_fill(mask, self.pad_value)

        # maybe return the prime (prompt) along with the generated tokens

        if not return_prime:
            out = out[:, t:]

        out, = unpack(out, ps, '* n')

        # stack the collected metrics to (num_steps, batch) tensors

        metrics_out = None

        if return_metrics:
            metrics_out = {}

            for name in metric_names:
                if name not in metrics_lists:
                    continue # metric dropped (e.g. hidden_cos_sim unavailable)

                values = metrics_lists[name]
                metrics_out[name] = torch.stack(values, dim = 0) if len(values) > 0 else torch.zeros((0, b), device = device)

        if verbose:
            total_elapsed = time.time() - start_time
            emit(f'[generate] finished {num_steps} step(s) in {total_elapsed:.2f}s ({num_steps / max(total_elapsed, 1e-6):.1f} tok/s)')

        if exists(pbar):
            pbar.close()

        if not return_metrics:
            if not return_intermediates:
                return out

            return out, cache

        if not return_intermediates:
            return out, metrics_out

        return out, cache, metrics_out

    def forward(
        self,
        x,
        return_outputs = False,
        prepend_embeds = None,
        lens = None,
        return_metrics = False,
        **kwargs
    ):
        """
        training forward pass — next-token cross entropy (and optional losses)

        new keyword argument

        return_metrics — additionally return token-level accuracy and macro-F1
            (over the token classes present in the targets, ignore_index aware,
            computed under torch.no_grad and detached from the graph)

        return signature

            loss                                    default
            loss, metrics                           return_metrics = True
            loss, (logits, cache)                   return_outputs = True
            loss, (logits, cache), metrics          both
        """

        seq, ignore_index, add_attn_z_loss, add_next_embed_loss = x.shape[1], self.ignore_index, self.add_attn_z_loss, self.add_continuous_pred_head

        # if lens for sequences passed in, set padding to `ignore_index`

        if exists(lens):
            mask = lens_to_mask(lens, seq)
            x = x.masked_fill(~mask, ignore_index)

        # split for next token prediction

        inp, target = x, x[:, 1:]
        inp = torch.where(inp == ignore_index, self.pad_value, inp)

        if self.training and self.mask_prob > 0.:
            rand = torch.randn(inp.shape, device = x.device)
            rand[:, 0] = -torch.finfo(rand.dtype).max # first token should not be masked out
            num_mask = min(int(seq * self.mask_prob), seq - 1)
            indices = rand.topk(num_mask, dim = -1).indices
            mask = ~torch.zeros_like(inp).scatter(1, indices, 1.).bool()
            kwargs.update(self_attn_kv_mask = mask)

            if exists(self.mask_id):
                inp = inp.masked_fill(~mask, self.mask_id)

        out, cache = self.net(
            inp,
            return_intermediates = True,
            return_attn_z_loss = add_attn_z_loss,
            return_next_embed_pred = add_next_embed_loss,
            prepend_embeds = prepend_embeds,
            looped_pred_all_logits = True,
            **kwargs
        )

        # destruct differently if doing continuous pred

        if add_next_embed_loss:
            logits, (next_embed_pred, init_embeds) = out
        else:
            logits = out

        # if there are prepended embeds, excise it out

        if exists(prepend_embeds):
            prepend_len = prepend_embeds.shape[1]
            logits = logits[:, prepend_len:]

        # take all tokens but the last

        logits = logits[:, :-1]

        # loss function

        loss_fn = cross_entropy if not self.net.output_is_log_prob else F.nll_loss

        # losses - if looped

        if self.net.looped:
            exit_logits = stack(cache.exit_logits, dim = 1)
            pred_logits = stack(cache.all_pred_logits, dim = 1)

            exit_logits = exit_logits[..., :-1, :]
            pred_logits = pred_logits[..., :-1, :]

            exit_logits = rearrange(exit_logits, '... 1 -> ...')

            targets = repeat(target, 'b n -> b l n', l = exit_logits.shape[1])
            expanded_targets, packed_shape = pack([targets], '*')

            # losses across loops

            losses = loss_fn(
                rearrange(pred_logits, '... l -> (...) l'),
                expanded_targets,
                ignore_index = ignore_index,
                reduction = 'none'
            )

            losses, = unpack(losses, packed_shape, '*')

            # the exit loss

            with torch.no_grad():
                loss_change_per_loop = losses[:, 1:] - losses[:, :-1]

                exit_target = torch.sigmoid(self.looped_loss_slope * (loss_change_per_loop + self.looped_loss_threshold_exit))

            exit_loss = F.binary_cross_entropy_with_logits(
                exit_logits[:, :-1],
                exit_target.detach(),
                reduction = 'none'
            )

            exit_loss_mask = (targets[:, 1:] != ignore_index)

            exit_loss = exit_loss[exit_loss_mask].mean()

            # exit probs for weighting the loss

            with torch.no_grad():
                step_exit_logprobs = F.logsigmoid(exit_logits)
                continue_logprobs = F.logsigmoid(-exit_logits)

                cum_continue_logprobs = pad_at_dim(continue_logprobs, (1, -1), value = 0., dim = 1).cumsum(dim = 1)
                step_exit_logprobs = pad_at_dim(step_exit_logprobs[:, :-1], (0, 1), value = 0., dim = 1) # last step always exit

                exit_probs = (step_exit_logprobs + cum_continue_logprobs).exp()

            # weighted losses

            ignore_mask = targets != ignore_index

            losses = losses * exit_probs.detach()

            loss = masked_mean(losses, ignore_mask)

            # total loss

            loss = (
                loss +
                exit_loss * self.looped_exit_loss_weight
            )

        else:
            # regular cross entropy loss

            loss = loss_fn(
                rearrange(logits, 'b n c -> b c n'),
                target,
                ignore_index = ignore_index
            )

        if add_attn_z_loss:
            loss = loss + cache.attn_z_loss

        if add_next_embed_loss:
            mask = target != ignore_index
            embed_pred = next_embed_pred[:, :-1]
            cont_targets = init_embeds[:, 1:].detach()

            cont_loss = F.l1_loss(embed_pred, cont_targets, reduction = 'none')
            cont_loss = cont_loss[mask].mean()

            loss = loss + cont_loss * self.next_embed_loss_weight

        # optional token-level accuracy / macro-F1 metrics

        metrics = None
        if return_metrics:
            metrics = token_prediction_metrics(logits.detach(), target.detach(), ignore_index)

        if not return_outputs and not return_metrics:
            return loss

        if not return_outputs:
            return loss, metrics

        if not return_metrics:
            return loss, (logits, cache)

        return loss, (logits, cache), metrics
