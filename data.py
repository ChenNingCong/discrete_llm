"""
Synthetic dataset: a^n b^m c^n d^m

Tokens:
    PAD = 0  (padding)
    a   = 1
    b   = 2
    c   = 3
    d   = 4

A valid sequence looks like: [a a a b b c c c d d] for n=3, m=2.
The context-sensitive dependency: count(a) == count(c) and count(b) == count(d).

Training regime:
    - Sample a clean sequence of the form a^n b^m c^n d^m.
    - Delete one token at a uniformly random position.
    - The model must predict which slot and which token was deleted.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader as TorchDataLoader

PAD_TOKEN  = 0
A_TOKEN    = 1
B_TOKEN    = 2
C_TOKEN    = 3
D_TOKEN    = 4
STOP_TOKEN = 5
VOCAB_SIZE = 6

TOKEN_NAMES = {
    PAD_TOKEN:  'PAD',
    A_TOKEN:    'a',
    B_TOKEN:    'b',
    C_TOKEN:    'c',
    D_TOKEN:    'd',
    STOP_TOKEN: '[STOP]',
}


def is_valid_dyck2(tokens: list[int]) -> bool:
    """
    Return True iff tokens form a valid a^n b^m c^n d^m sequence (n,m >= 1).

    Validity conditions:
      1. Tokens follow the strict block order  a* b* c* d*  with no interleaving.
      2. count(a) == count(c)  and  count(b) == count(d).
      3. Both n and m are at least 1 (non-empty blocks).
      4. No PAD tokens present.
    """
    tokens = [t for t in tokens if t != PAD_TOKEN]
    if not tokens:
        return False

    i, n = 0, len(tokens)

    def consume(tok):
        nonlocal i
        cnt = 0
        while i < n and tokens[i] == tok:
            cnt += 1
            i += 1
        return cnt

    na = consume(A_TOKEN)
    nb = consume(B_TOKEN)
    nc = consume(C_TOKEN)
    nd = consume(D_TOKEN)

    return i == n and na >= 1 and nb >= 1 and na == nc and nb == nd


def generate_sequence(n: int, m: int) -> list[int]:
    """Return a^n b^m c^n d^m as a list of token ids."""
    return [A_TOKEN] * n + [B_TOKEN] * m + [C_TOKEN] * n + [D_TOKEN] * m


def corrupt_sequence(seq: list[int]) -> tuple[list[int], int, int]:
    """
    Uniformly delete ONE token from seq (kept for tests / single-step use).

    Returns:
        corrupted   : seq with one token removed
        del_idx     : the index of the removed token (= insertion slot in corrupted)
        del_token   : the identity of the removed token
    """
    idx = np.random.randint(0, len(seq))
    del_token = seq[idx]
    corrupted = seq[:idx] + seq[idx + 1:]
    return corrupted, idx, del_token


def corrupt_sequence_multi(seq: list[int], k: int) -> tuple[list[int], int, int]:
    """
    Delete k tokens from seq at uniformly random positions (without replacement).

    One of the k deletions is chosen uniformly at random as the training target,
    so the model is taught to reverse a single insertion step regardless of the
    overall noise level k.

    Slot computation:
        In the corrupted sequence the insertion slot for the target token equals
        its original position minus the number of other deletions that occurred
        at positions strictly before it.  Since del_indices is sorted, that count
        is exactly the rank of the target deletion in del_indices.

    Returns:
        corrupted    : seq with k tokens removed (length N-k)
        target_slot  : insertion slot in the corrupted sequence
        target_token : the token that should be inserted at target_slot
    """
    N = len(seq)
    assert 1 <= k <= N, f"k={k} must be in [1, N] for N={N}"

    if k == N:
        # All tokens deleted → empty sequence.  Only slot 0 exists; target is
        # a uniformly random token from the original sequence.
        rank         = int(np.random.randint(0, N))
        return [], 0, seq[rank]

    del_indices  = sorted(np.random.choice(N, size=k, replace=False).tolist())
    del_set      = set(del_indices)
    corrupted    = [seq[i] for i in range(N) if i not in del_set]

    # Pick one deletion as the training target
    rank         = int(np.random.randint(0, k))
    target_pos   = del_indices[rank]
    target_token = seq[target_pos]
    target_slot  = target_pos - rank   # subtract deletions that came before

    return corrupted, target_slot, target_token


class AnBmCnDmDataset(Dataset):
    """
    Each item is a training example consisting of:
        x            : (max_seq_len,)  corrupted sequence padded with PAD_TOKEN
        padding_mask : (max_seq_len,)  bool, True at padding positions
        valid_slots  : (max_seq_len+1,) bool, True at valid gap positions
        target_slot  : ()  which slot was deleted
        target_token : ()  which token was deleted
        seq_len      : ()  actual (corrupted) sequence length before padding
    """

    def __init__(
        self,
        n_min: int = 2,
        n_max: int = 8,
        m_min: int = 2,
        m_max: int = 8,
        size: int = 10_000,
        max_seq_len: int = 64,
        seed: int | None = None,
    ):
        max_clean_len = 2 * n_max + 2 * m_max
        assert max_clean_len <= max_seq_len, (
            f"max clean seq len {max_clean_len} > max_seq_len {max_seq_len}. "
            "Increase max_seq_len."
        )
        self.n_min = n_min
        self.n_max = n_max
        self.m_min = m_min
        self.m_max = m_max
        self.size = size
        self.max_seq_len = max_seq_len

        rng = np.random.default_rng(seed)
        ns = rng.integers(n_min, n_max + 1, size=size)
        ms = rng.integers(m_min, m_max + 1, size=size)
        self._sequences = [generate_sequence(int(n), int(m)) for n, m in zip(ns, ms)]

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict:
        seq = self._sequences[idx]
        N   = len(seq)
        # Sample corruption level uniformly: k in {0, ..., N}.
        # k=0  → sequence is complete, target is STOP_TOKEN.
        # k=N  → sequence is fully empty, target is a random token at slot 0.
        # 0<k<N → k tokens deleted, target is one of the deleted tokens.
        # Including k=N makes T=0 (empty) in-distribution: the gap representation
        # seen at generation start (gap_mlp(bos_emb, eos_emb)) is identical to
        # what the model sees for k=N training examples, so no length guard is needed.
        k = int(np.random.randint(0, N + 1))
        if k == 0:
            corrupted = seq          # no deletion
            del_idx   = 0            # canonical slot for STOP
            del_token = STOP_TOKEN
        else:
            corrupted, del_idx, del_token = corrupt_sequence_multi(seq, k)

        L = len(corrupted)  # actual (pre-pad) length
        pad_len = self.max_seq_len - L

        x = corrupted + [PAD_TOKEN] * pad_len
        padding_mask = [False] * L + [True] * pad_len
        # Valid gaps: 0 .. L  (L+1 valid gaps for L tokens)
        # Total gaps: max_seq_len + 1
        valid_slots = [True] * (L + 1) + [False] * pad_len

        return {
            'x':            torch.tensor(x,            dtype=torch.long),
            'padding_mask': torch.tensor(padding_mask, dtype=torch.bool),
            'valid_slots':  torch.tensor(valid_slots,  dtype=torch.bool),
            'target_slot':  torch.tensor(del_idx,      dtype=torch.long),
            'target_token': torch.tensor(del_token,    dtype=torch.long),
            'seq_len':      torch.tensor(L,            dtype=torch.long),
        }


def get_dataloader(
    n_min: int = 2,
    n_max: int = 8,
    m_min: int = 2,
    m_max: int = 8,
    size: int = 10_000,
    max_seq_len: int = 64,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4,
    seed: int | None = None,
) -> TorchDataLoader:
    dataset = AnBmCnDmDataset(
        n_min=n_min, n_max=n_max, m_min=m_min, m_max=m_max,
        size=size, max_seq_len=max_seq_len, seed=seed,
    )
    return TorchDataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True,
    )
