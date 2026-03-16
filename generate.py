"""
Inference / generation for the Topological Diffusion model.

Starting from a partial sequence, the model iteratively inserts tokens
until the target length is reached.  At each step:
  1. Compute gap representations for the current sequence.
  2. Pick the (slot, token) pair with the highest joint log-probability.
  3. Physically insert the token at that slot.
"""

import torch
import torch.nn.functional as F

from model import TopoDiffModel, TopoDiffConfig
from data import TOKEN_NAMES, VOCAB_SIZE, PAD_TOKEN, A_TOKEN, B_TOKEN, C_TOKEN, D_TOKEN, STOP_TOKEN


@torch.no_grad()
def generate_step(
    model: TopoDiffModel,
    x_t: torch.Tensor,
    device: str | torch.device,
) -> tuple[torch.Tensor, int, int]:
    """
    Insert the globally best (slot, token) pair into x_t.

    Args:
        model  : TopoDiffModel (in eval mode)
        x_t    : (L,)  current token sequence (no batch dim)
        device : torch device

    Returns:
        x_next     : (L+1,) sequence after insertion
        best_slot  : int, which gap was chosen
        best_token : int, which token was inserted
    """
    model.eval()
    x = x_t.unsqueeze(0).to(device)          # (1, L)
    slot_logits, token_logits = model(x)      # (1, L+1), (1, L+1, V)

    # Mask PAD (token 0) — padding artefact, never a valid insertion.
    # STOP_TOKEN is intentionally NOT masked — the model may predict it freely.
    token_logits[:, :, PAD_TOKEN] = float('-inf')

    # Joint log-probability over all (slot, token) pairs
    log_slot  = F.log_softmax(slot_logits,  dim=-1)           # (1, L+1)
    log_token = F.log_softmax(token_logits, dim=-1)           # (1, L+1, V)
    joint     = log_slot.unsqueeze(-1) + log_token            # (1, L+1, V)

    flat_idx   = joint.view(-1).argmax().item()
    V          = token_logits.size(-1)
    best_slot  = flat_idx // V
    best_token = flat_idx  % V

    x_next = torch.cat([
        x_t[:best_slot],
        torch.tensor([best_token], dtype=torch.long),
        x_t[best_slot:],
    ])
    return x_next, best_slot, best_token


@torch.no_grad()
def generate(
    model: TopoDiffModel,
    start_tokens: list[int],
    max_len: int,
    device: str | torch.device,
    verbose: bool = True,
) -> tuple[torch.Tensor, list[list[int]]]:
    """
    Grow a sequence from start_tokens until STOP_TOKEN is predicted or max_len
    tokens have been inserted.

    Args:
        model        : TopoDiffModel
        start_tokens : initial token ids (may be empty)
        max_len      : hard upper bound on sequence length (safety limit)
        device       : torch device
        verbose      : print each insertion step

    Returns:
        x       : final sequence (without STOP token)
        history : list of intermediate sequences (one entry per insertion)
    """
    x = torch.tensor(start_tokens, dtype=torch.long)
    history = [x.tolist()]

    while len(x) < max_len:
        x_next, slot, token = generate_step(model, x, device)
        if token == STOP_TOKEN:
            if verbose:
                print(f"  [STOP] after {len(x)} tokens")
            break
        x = x_next
        history.append(x.tolist())
        if verbose:
            tok_str = [TOKEN_NAMES.get(t, str(t)) for t in x.tolist()]
            print(f"  insert '{TOKEN_NAMES.get(token, token)}' @ slot {slot}: {tok_str}")

    return x, history


# ---------------------------------------------------------------------------
# Batched generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_batch(
    model: TopoDiffModel,
    n_sequences: int,
    target_len: int,
    device: str | torch.device,
    start_tokens: list[int] | None = None,
    temperature: float = 1.0,
) -> list[list[int]]:
    """
    Generate n_sequences in parallel using a single batched forward pass per
    insertion step.

    Because every sequence receives exactly one insertion per step and all
    start at the same length, the batch tensor is uniformly shaped throughout
    — no variable-length padding is ever needed.

    With temperature=1.0 (default) each sequence independently samples from
    the joint (slot, token) distribution, producing diverse outputs even when
    all sequences start from the same seed.  Set temperature→0 for greedy
    argmax (all sequences identical).

    Args:
        model        : TopoDiffModel (in eval mode)
        n_sequences  : number of sequences to generate in parallel
        target_len   : hard upper bound on sequence length
        device       : torch device
        start_tokens : common seed for all sequences (default: empty)
        temperature  : sampling temperature (1.0 = sample, ~0 = greedy)

    Returns:
        list of n_sequences token lists; each may be shorter than target_len
        if STOP_TOKEN was predicted before the limit was reached.
    """
    model.eval()
    init = list(start_tokens) if start_tokens else []
    n_insert = target_len - len(init)
    assert n_insert >= 0, "start_tokens longer than target_len"

    # Initialise batch — all sequences share the same seed
    if init:
        x = torch.tensor(init, dtype=torch.long, device=device)
        x = x.unsqueeze(0).expand(n_sequences, -1).clone()   # (B, L0)
    else:
        x = torch.zeros(n_sequences, 0, dtype=torch.long, device=device)

    B    = n_sequences
    done = torch.zeros(B, dtype=torch.bool, device=device)   # sequences that hit STOP
    # final_x[i] is set when sequence i predicts STOP; others fill in at the end
    final_x: list[list[int] | None] = [None] * B

    for _ in range(n_insert):
        L = x.size(1)

        # Single batched forward pass — no padding mask needed (all same length)
        slot_logits, token_logits = model(x)     # (B, L+1), (B, L+1, V)
        token_logits[:, :, PAD_TOKEN] = float('-inf')

        log_slot  = F.log_softmax(slot_logits,  dim=-1)      # (B, L+1)
        log_token = F.log_softmax(token_logits, dim=-1)      # (B, L+1, V)
        joint     = log_slot.unsqueeze(-1) + log_token       # (B, L+1, V)

        V         = token_logits.size(-1)
        flat      = joint.view(B, -1)                        # (B, (L+1)*V)
        if temperature <= 0:
            best = flat.argmax(dim=-1)                       # greedy
        else:
            probs = F.softmax(flat / temperature, dim=-1)
            best  = torch.multinomial(probs, num_samples=1).squeeze(1)
        best_slots  = best // V                              # (B,)
        best_tokens = best  % V                              # (B,)

        # Detect STOP predictions: finalise those sequences now
        stopped = (best_tokens == STOP_TOKEN) & ~done
        for i in stopped.nonzero(as_tuple=False).squeeze(1).tolist():
            final_x[i] = x[i].tolist()
        done |= stopped

        if done.all():
            break

        # Vectorised insertion: build x_new of shape (B, L+1)
        # For new position j in each row i:
        #   j < slot[i]  → x[i, j]       (unchanged prefix)
        #   j == slot[i] → best_token[i]  (new token)
        #   j > slot[i]  → x[i, j-1]    (shifted suffix)
        pos        = torch.arange(L + 1, device=device).unsqueeze(0).expand(B, -1)
        slots      = best_slots.unsqueeze(1)                 # (B, 1)
        after_mask = pos > slots                             # (B, L+1)
        src        = (pos - after_mask.long()).clamp(max=max(L - 1, 0))  # (B, L+1)

        if L > 0:
            x_new = x.gather(1, src)
        else:
            x_new = torch.zeros(B, 1, dtype=torch.long, device=device)

        at_slot = (pos == slots)                             # (B, L+1)
        x_new   = torch.where(at_slot, best_tokens.unsqueeze(1).expand_as(x_new), x_new)

        # Don't update rows that already stopped (their content doesn't matter
        # since final_x is already recorded, but keep x consistent for the batch)
        x = x_new

    # Sequences that never predicted STOP get their current state
    for i in range(B):
        if final_x[i] is None:
            final_x[i] = x[i].tolist()

    return final_x   # list of B token lists (variable length)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Generate from a TopoDiff checkpoint.')
    parser.add_argument('--checkpoint',  type=str,   default='checkpoints/best_model.pt')
    parser.add_argument('--start',       type=str,   default='a,b,c',
                        help='Comma-separated token names (a/b/c/d) as starting sequence.')
    parser.add_argument('--target_len',  type=int,   default=8)
    parser.add_argument('--device',      type=str,   default='')
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    ckpt   = torch.load(args.checkpoint, map_location=device)
    config = ckpt['config']
    model  = TopoDiffModel(config).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    name_to_tok = {'a': A_TOKEN, 'b': B_TOKEN, 'c': C_TOKEN, 'd': D_TOKEN}
    start = [name_to_tok[t.strip()] for t in args.start.split(',')]
    print(f'Starting from: {[TOKEN_NAMES[t] for t in start]}')

    x, history = generate(model, start, max_len=args.target_len, device=device, verbose=True)
    final_str = [TOKEN_NAMES.get(t, str(t)) for t in x.tolist()]
    print(f'\nFinal sequence ({len(x)} tokens): {final_str}')
