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
    allow_stop: bool = True,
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
    # Mask STOP when the sequence is too short to be complete yet.
    token_logits[:, :, PAD_TOKEN] = float('-inf')
    if not allow_stop:
        token_logits[:, :, STOP_TOKEN] = float('-inf')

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
    min_len: int = 0,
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
        x_next, slot, token = generate_step(model, x, device, allow_stop=len(x) >= min_len)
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
