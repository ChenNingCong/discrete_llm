"""
Exact tabular model for the a^n b^m c^n d^m task.

Computes P(slot, token | x_t) exactly for every reachable corrupted sequence
by marginalizing over all clean sequences using prefix/suffix DPs.  This gives
the Bayes-optimal generation distribution and serves as a ground-truth oracle
to validate the neural model.

Theory:
    For x0 = a^n b^m c^n d^m (length N), k tokens deleted -> corrupted x_t
    (length L = N-k).  One of the k deleted (slot, token) pairs is chosen
    uniformly as the training target.  The optimal conditional is:

        P*(slot=s, token=v | x_t)
            = sum_{x0, k, D, rank} P(x0) P(k|x0) P(D|x0,k) P(rank|k)
              * 1[(x0 w/o D = x_t) and (D[rank]-rank = s) and (x0[D[rank]] = v)]

    Using prefix/suffix DP we compute this exactly without enumerating all 2^N
    subsets.

Usage:
    python tabular_model.py                         # build + eval (n,m in 2-4)
    python tabular_model.py --n_max 6 --m_max 6    # larger (slower)
    python tabular_model.py --checkpoint ck.pt     # also score neural model
"""

import argparse
import math
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from data import (
    A_TOKEN, B_TOKEN, C_TOKEN, D_TOKEN, STOP_TOKEN,
    TOKEN_NAMES, generate_sequence, is_valid_dyck2,
)


# ---------------------------------------------------------------------------
# Subsequence-counting DPs
# ---------------------------------------------------------------------------

def _prefix_dp(x0: list, x_t: list) -> np.ndarray:
    """
    prefix_dp[i, p] = # ways to embed x_t[0:p] as a subsequence of x0[0:i].
    Shape (N+1, L+1).
    """
    N, L = len(x0), len(x_t)
    dp = np.zeros((N + 1, L + 1), dtype=np.float64)
    dp[:, 0] = 1.0                          # empty prefix: always 1 way
    for i in range(1, N + 1):
        dp[i, 1:] = dp[i - 1, 1:]          # skip x0[i-1]
        if L > 0:
            match = np.array([x0[i - 1] == x_t[p] for p in range(L)])
            dp[i, 1:] += match * dp[i - 1, :L]
    return dp


def _suffix_dp(x0: list, x_t: list) -> np.ndarray:
    """
    suffix_dp[i, p] = # ways to embed x_t[p:] as a subsequence of x0[i:].
    Shape (N+1, L+1).
    """
    N, L = len(x0), len(x_t)
    dp = np.zeros((N + 1, L + 1), dtype=np.float64)
    dp[:, L] = 1.0                          # empty suffix: always 1 way
    for i in range(N - 1, -1, -1):
        dp[i, :L] = dp[i + 1, :L]          # skip x0[i]
        if L > 0:
            match = np.array([x0[i] == x_t[p] for p in range(L)])
            dp[i, :L] += match * dp[i + 1, 1:L + 1]
    return dp


# ---------------------------------------------------------------------------
# Build the exact distribution
# ---------------------------------------------------------------------------

def build_tabular_model(
    n_min: int, n_max: int,
    m_min: int, m_max: int,
    verbose: bool = True,
) -> dict:
    """
    Return a dict  x_t_tuple -> {(slot, token): probability}
    giving the exact Bayes-optimal conditional P(slot, token | x_t).

    For large n_max / m_max the inner loops grow as O((n+1)^2 (m+1)^2 N^2)
    per clean sequence, but remain tractable up to n_max ~ 8.
    """
    from math import comb

    clean_seqs = [generate_sequence(n, m)
                  for n in range(n_min, n_max + 1)
                  for m in range(m_min, m_max + 1)]
    n_clean = len(clean_seqs)

    # unnormalised joint P(x_t, slot, token)
    counts: dict = defaultdict(lambda: defaultdict(float))

    t0 = time.time()
    for si, x0 in enumerate(clean_seqs):
        if verbose:
            print(f'  [{si+1:3d}/{n_clean}] len={len(x0):2d} ...', end='\r', flush=True)

        N   = len(x0)
        p_x = 1.0 / n_clean          # P(x0)
        p_k = 1.0 / (N + 1)          # P(k | x0) uniform over {0,...,N}

        # ---- k = 0 : STOP token, x_t = x0 itself -------------------------
        counts[tuple(x0)][(0, STOP_TOKEN)] += p_x * p_k

        # ---- k ≥ 1 : enumerate all corrupted sub-sequences ----------------
        # For x0 = a^na b^mb c^na d^mb, every subsequence has the block form
        # a^{n'} b^{m'} c^{n''} d^{m''} with n' ≤ na, m' ≤ mb, etc.
        na = x0.count(A_TOKEN)
        mb = x0.count(B_TOKEN)
        for n_p in range(na + 1):
          for m_p in range(mb + 1):
            for n_pp in range(na + 1):
              for m_pp in range(mb + 1):
                x_t = ([A_TOKEN] * n_p  + [B_TOKEN] * m_p +
                       [C_TOKEN] * n_pp + [D_TOKEN] * m_pp)
                L = len(x_t)
                k = N - L
                if k <= 0:
                    continue            # k=0 handled above

                pre = _prefix_dp(x0, x_t)   # (N+1, L+1)
                suf = _suffix_dp(x0, x_t)   # (N+1, L+1)

                total_ways = pre[N, L]
                if total_ways == 0:
                    continue            # x_t is not a subseq of x0

                c_Nk   = comb(N, k)
                # weight per (D, rank) triplet that yields (x_t, s, v):
                #   P(x0) · P(k|x0) / (C(N,k) · k)
                w = p_x * p_k / (c_Nk * k)

                x_t_key = tuple(x_t)
                for i in range(N):
                    v        = x0[i]
                    pre_row  = pre[i, :]        # (L+1,)
                    suf_row  = suf[i + 1, :]    # (L+1,)
                    contribs = pre_row * suf_row # (L+1,): slot p → pre[i,p]*suf[i+1,p]
                    nz = contribs.nonzero()[0]
                    for p in nz:
                        counts[x_t_key][(int(p), v)] += w * contribs[p]

    # Normalise to conditional distribution
    model: dict = {}
    for x_t_key, raw in counts.items():
        total = sum(raw.values())
        if total > 0:
            model[x_t_key] = {st: c / total for st, c in raw.items()}

    if verbose:
        elapsed = time.time() - t0
        print(f'\nBuilt tabular model: {len(model):,} states  ({elapsed:.1f}s)')

    return model


# ---------------------------------------------------------------------------
# Generation from the tabular model
# ---------------------------------------------------------------------------

def tabular_generate_unconditional(
    tab: dict,
    n_samples: int = 1024,
    max_len: int = 64,
    rng: np.random.Generator | None = None,
) -> list[list[int]]:
    """
    Generate sequences unconditionally: keep inserting until STOP is predicted
    (or max_len is reached as a safety cap).  No target length is given.
    """
    if rng is None:
        rng = np.random.default_rng()
    results = []

    for _ in range(n_samples):
        x: list[int] = []

        while len(x) < max_len:
            key = tuple(x)
            if key not in tab:
                break
            dist  = tab[key]
            pairs = list(dist.keys())
            probs = np.array([dist[p] for p in pairs], dtype=np.float64)
            probs /= probs.sum()

            idx         = rng.choice(len(pairs), p=probs)
            slot, token = pairs[idx]
            if token == STOP_TOKEN:
                break
            x = x[:slot] + [token] + x[slot:]

        results.append(x)
    return results


def tabular_generate(
    tab: dict,
    target_len: int,
    n_samples: int = 512,
    rng: np.random.Generator | None = None,
    temperature: float = 1.0,
) -> list[list[int]]:
    """
    Sample sequences by iteratively inserting tokens from P(slot, token | x_t).
    Stops when STOP is predicted or target_len tokens have been inserted.
    """
    if rng is None:
        rng = np.random.default_rng()
    results = []

    for _ in range(n_samples):
        x: list[int] = []

        while len(x) < target_len:
            key = tuple(x)
            if key not in tab:
                break                   # unseen state (shouldn't happen for small n,m)
            dist   = tab[key]
            pairs  = list(dist.keys())
            logits = np.log(np.array([dist[p] for p in pairs], dtype=np.float64))
            if temperature != 1.0:
                logits /= max(temperature, 1e-9)
            # numerically stable softmax
            logits -= logits.max()
            probs   = np.exp(logits)
            probs  /= probs.sum()

            idx           = rng.choice(len(pairs), p=probs)
            slot, token   = pairs[idx]
            if token == STOP_TOKEN:
                break
            x = x[:slot] + [token] + x[slot:]

        results.append(x)
    return results


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def eval_generation(
    tab: dict,
    n_min: int, n_max: int,
    m_min: int, m_max: int,
    n_samples_per_len: int = 256,
    rng: np.random.Generator | None = None,
    label: str = 'tabular',
) -> dict:
    """
    Generate one batch per (n, m) pair and compute validity + KL metrics
    identical to those in train.py::generation_eval().
    """
    if rng is None:
        rng = np.random.default_rng()

    all_pairs    = [(n, m) for n in range(n_min, n_max + 1)
                           for m in range(m_min, m_max + 1)]
    in_range_set = set(all_pairs)
    q_uniform    = 1.0 / len(all_pairs)

    n_valid = n_total = 0
    valid_nm: Counter = Counter()

    for n, m in all_pairs:
        seqs = tabular_generate(tab, 2 * n + 2 * m, n_samples_per_len, rng)
        for seq in seqs:
            n_total += 1
            if is_valid_dyck2(seq):
                n_valid += 1
                valid_nm[(seq.count(A_TOKEN), seq.count(B_TOKEN))] += 1

    kl = frac_in_range = float('nan')
    if n_valid > 0:
        in_range      = sum(c for nm, c in valid_nm.items() if nm in in_range_set)
        frac_in_range = in_range / n_valid
        kl = 0.0
        for nm, cnt in valid_nm.items():
            if nm not in in_range_set:
                continue
            p = cnt / n_valid
            kl += p * math.log(p / q_uniform)

    return {
        'label':          label,
        'validity_rate':  n_valid / n_total,
        'kl_nm':          kl,
        'frac_in_range':  frac_in_range,
        'n_valid':        n_valid,
        'n_total':        n_total,
        'valid_nm_top5':  valid_nm.most_common(5),
    }


def print_eval(metrics: dict) -> None:
    print(f"\n=== {metrics['label']} ===")
    print(f"  validity rate : {metrics['validity_rate']:.4f}  "
          f"({metrics['n_valid']}/{metrics['n_total']})")
    print(f"  KL(emp||unif) : {metrics['kl_nm']:.4f}")
    print(f"  frac in range : {metrics['frac_in_range']:.4f}")
    print(f"  top-5 (n,m)   : {metrics['valid_nm_top5']}")


# ---------------------------------------------------------------------------
# Unconditional generation + distribution comparison
# ---------------------------------------------------------------------------

def _seq_stats(seqs: list[list[int]]) -> tuple[Counter, Counter]:
    """Return (length_counter, nm_counter) over a list of sequences."""
    lengths = Counter(len(s) for s in seqs)
    nm      = Counter(
        (s.count(A_TOKEN), s.count(B_TOKEN))
        for s in seqs if is_valid_dyck2(s)
    )
    return lengths, nm


def compare_unconditional(
    tab: dict,
    neural_model,
    device: str,
    n_min: int, n_max: int,
    m_min: int, m_max: int,
    n_samples: int = 2048,
    max_len: int = 64,
    rng: np.random.Generator | None = None,
) -> None:
    """
    Generate n_samples sequences unconditionally from both the tabular model
    and the neural model (stop only on STOP token), then compare:

      - validity rate
      - length distribution
      - (n, m) distribution over valid sequences
      - KL( P_tabular(n,m) || P_neural(n,m) ) over valid sequences
      - KL( P_neural(n,m)  || P_tabular(n,m) )
    """
    from generate import generate_batch

    if rng is None:
        rng = np.random.default_rng()

    # ---- tabular unconditional ----
    print(f'Generating {n_samples} sequences from tabular model ...')
    tab_seqs = tabular_generate_unconditional(tab, n_samples, max_len, rng)

    # ---- neural unconditional ----
    # Use a large target_len so the model runs until it predicts STOP itself.
    print(f'Generating {n_samples} sequences from neural model  ...')
    neural_model.eval()
    neural_seqs = generate_batch(
        neural_model, n_samples, target_len=max_len,
        device=device, temperature=1.0,
    )

    # ---- stats ----
    tab_len_ctr,    tab_nm_ctr    = _seq_stats(tab_seqs)
    neural_len_ctr, neural_nm_ctr = _seq_stats(neural_seqs)

    def validity(seqs):
        return sum(is_valid_dyck2(s) for s in seqs) / len(seqs)

    print(f'\n{"metric":<35} {"tabular":>10} {"neural":>10}')
    print('-' * 57)
    print(f'{"validity rate":<35} {validity(tab_seqs):>10.4f} {validity(neural_seqs):>10.4f}')

    # length distribution mean and std
    def mean_std(ctr):
        vals = [l for l, c in ctr.items() for _ in range(c)]
        return np.mean(vals), np.std(vals)
    tm, ts = mean_std(tab_len_ctr)
    nm2, ns = mean_std(neural_len_ctr)
    print(f'{"mean generated length":<35} {tm:>10.2f} {nm2:>10.2f}')
    print(f'{"std generated length":<35} {ts:>10.2f} {ns:>10.2f}')

    # ---- KL divergences over (n,m) for valid sequences ----
    # Build smoothed probability distributions over the joint (n,m) space
    all_nm = set(tab_nm_ctr.keys()) | set(neural_nm_ctr.keys())
    epsilon = 1e-9

    tab_total    = max(sum(tab_nm_ctr.values()),    1)
    neural_total = max(sum(neural_nm_ctr.values()), 1)

    def p(ctr, total, key):
        return (ctr.get(key, 0) + epsilon) / (total + epsilon * len(all_nm))

    kl_tab_neural = sum(
        p(tab_nm_ctr, tab_total, nm) * math.log(
            p(tab_nm_ctr, tab_total, nm) / p(neural_nm_ctr, neural_total, nm)
        )
        for nm in all_nm
    )
    kl_neural_tab = sum(
        p(neural_nm_ctr, neural_total, nm) * math.log(
            p(neural_nm_ctr, neural_total, nm) / p(tab_nm_ctr, tab_total, nm)
        )
        for nm in all_nm
    )
    print(f'{"KL(tabular || neural)  over (n,m)":<35} {kl_tab_neural:>10.4f}')
    print(f'{"KL(neural  || tabular) over (n,m)":<35} {kl_neural_tab:>10.4f}')

    # ---- (n,m) histogram for valid sequences ----
    all_pairs = sorted(all_nm)
    in_range  = {(n, m) for n in range(n_min, n_max + 1)
                         for m in range(m_min, m_max + 1)}
    print(f'\n{"(n,m)":<12} {"tabular P":>12} {"neural P":>12} {"in-range":>10}')
    print('-' * 48)
    for nm in sorted(all_pairs, key=lambda x: -(tab_nm_ctr.get(x, 0) + neural_nm_ctr.get(x, 0))):
        tp = tab_nm_ctr.get(nm, 0) / tab_total
        np_ = neural_nm_ctr.get(nm, 0) / neural_total
        mark = '*' if nm in in_range else ''
        print(f'  n={nm[0]},m={nm[1]}  {tp:>12.4f} {np_:>12.4f} {mark:>10}')


# ---------------------------------------------------------------------------
# Neural model scoring against the tabular distribution
# ---------------------------------------------------------------------------

def neural_vs_tabular_kl(
    neural_model,
    tab: dict,
    device: str,
    skip_empty: bool = True,
) -> dict:
    """
    For every state x_t in the tabular model compute
        KL( P_tabular(·|x_t)  ||  P_neural(·|x_t) )
    and return mean/max over all states.

    This directly measures how far the neural model is from the Bayes-optimal
    distribution, state by state.
    """
    neural_model.eval()
    kl_vals = []

    with torch.no_grad():
        for x_t_key, true_dist in tab.items():
            x_t = list(x_t_key)
            L   = len(x_t)

            if L == 0 and skip_empty:
                continue                # skip empty sequence (edge case for T=0)

            if L == 0:
                # Build a (1,0) tensor — may crash older PyTorch; skip safely
                try:
                    x_tensor = torch.zeros(1, 0, dtype=torch.long, device=device)
                except Exception:
                    continue
            else:
                x_tensor = torch.tensor([x_t], dtype=torch.long, device=device)

            try:
                slot_logits, token_logits = neural_model(x_tensor)
            except Exception:
                continue

            # log P_neural(slot=s, token=v | x_t)
            log_slot  = F.log_softmax(slot_logits[0],  dim=-1)       # (L+1,)
            log_token = F.log_softmax(token_logits[0], dim=-1)       # (L+1, V)
            # joint: log_joint[s, v] = log P_neural(slot=s, token=v | x_t)
            log_joint = log_slot.unsqueeze(-1) + log_token            # (L+1, V)

            kl = 0.0
            for (s, v), p_true in true_dist.items():
                log_q = log_joint[s, v].item()
                if math.isfinite(log_q):
                    kl += p_true * (math.log(p_true) - log_q)
                else:
                    kl += float('inf')
                    break
            kl_vals.append(kl)

    if not kl_vals:
        return {'mean_kl': float('nan'), 'max_kl': float('nan'), 'n_states': 0}

    return {
        'mean_kl': float(np.mean(kl_vals)),
        'max_kl':  float(np.max(kl_vals)),
        'n_states': len(kl_vals),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Exact tabular model for a^n b^m c^n d^m')
    p.add_argument('--n_min', type=int, default=2)
    p.add_argument('--n_max', type=int, default=4)
    p.add_argument('--m_min', type=int, default=2)
    p.add_argument('--m_max', type=int, default=4)
    p.add_argument('--n_samples', type=int, default=256,
                   help='Samples per (n,m) pair for generation eval.')
    p.add_argument('--seed',     type=int, default=0)
    p.add_argument('--checkpoint', type=str, default='',
                   help='Path to a neural model .pt checkpoint to compare against.')
    p.add_argument('--device',   type=str, default='',
                   help='Device for neural model (default: cuda if available).')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    rng  = np.random.default_rng(args.seed)

    print(f'Building tabular model  n=[{args.n_min},{args.n_max}]  '
          f'm=[{args.m_min},{args.m_max}] ...')
    tab = build_tabular_model(args.n_min, args.n_max, args.m_min, args.m_max)

    if args.checkpoint:
        # Primary mode: unconditional generation comparison
        from model import TopoDiffModel

        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'Loading neural checkpoint: {args.checkpoint}  (device={device})')
        ckpt   = torch.load(args.checkpoint, map_location=device, weights_only=False)
        config = ckpt['config']
        neural = TopoDiffModel(config).to(device)
        neural.load_state_dict(ckpt['model'])
        neural.eval()

        compare_unconditional(
            tab, neural, device,
            args.n_min, args.n_max,
            args.m_min, args.m_max,
            n_samples=args.n_samples,
            rng=rng,
        )

        # Also compute per-state KL(tabular || neural)
        print('\nComputing per-state KL(tabular || neural) ...')
        kl_info = neural_vs_tabular_kl(neural, tab, device)
        print(f"  mean KL = {kl_info['mean_kl']:.4f}   "
              f"max KL = {kl_info['max_kl']:.4f}   "
              f"over {kl_info['n_states']} states")

    else:
        # Tabular-only mode: just show what the exact distribution generates
        print('\n--- Unconditional tabular generation ---')
        tab_seqs = tabular_generate_unconditional(tab, args.n_samples, rng=rng)
        tab_len_ctr, tab_nm_ctr = _seq_stats(tab_seqs)
        validity = sum(is_valid_dyck2(s) for s in tab_seqs) / len(tab_seqs)
        print(f'validity rate : {validity:.4f}  ({sum(is_valid_dyck2(s) for s in tab_seqs)}/{len(tab_seqs)})')
        print(f'top (n,m) pairs: {tab_nm_ctr.most_common(8)}')
