"""
Topological Diffusion Model.

Forward process: randomly delete one token (sequence shrinks by 1).
Backward process: a Pointer+Token head identifies the best (gap, token)
pair and inserts it, expanding the sequence by 1.

Key differences from vanilla GPT-2:
  - No causal mask (bidirectional attention)
  - RoPE instead of absolute positional embeddings
  - Gap-Pointer head with slot logits + token logits
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TopoDiffConfig:
    vocab_size: int = 8          # small vocab for synthetic task
    max_seq_len: int = 64        # maximum sequence length seen during training
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.0


# ---------------------------------------------------------------------------
# Rotary Positional Embeddings (RoPE)
# ---------------------------------------------------------------------------

def precompute_freqs_cis(dim: int, max_len: int, theta: float = 10000.0) -> torch.Tensor:
    """
    Returns complex-valued tensor of shape (max_len, dim // 2).
    Each entry is e^{i * m * theta_k} for position m and freq k.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)                    # (max_len, head_dim//2)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex
    return freqs_cis


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE to query and key tensors.

    Args:
        q, k : (B, n_head, T, head_dim)
        freqs_cis : (T, head_dim // 2)  complex
    """
    B, nh, T, hs = q.shape
    # Reshape to complex pairs
    xq = q.float().reshape(B, nh, T, hs // 2, 2)
    xk = k.float().reshape(B, nh, T, hs // 2, 2)
    xq_c = torch.view_as_complex(xq.contiguous())   # (B, nh, T, hs//2)
    xk_c = torch.view_as_complex(xk.contiguous())

    # Broadcast freqs_cis over batch and head dims
    fc = freqs_cis[:T].unsqueeze(0).unsqueeze(0)    # (1, 1, T, hs//2)
    xq_out = torch.view_as_real(xq_c * fc).flatten(3)  # (B, nh, T, hs)
    xk_out = torch.view_as_real(xk_c * fc).flatten(3)
    return xq_out.type_as(q), xk_out.type_as(k)


# ---------------------------------------------------------------------------
# Transformer building blocks (bidirectional, RoPE)
# ---------------------------------------------------------------------------

class BidirectionalSelfAttention(nn.Module):
    """
    Multi-head self-attention without causal mask, with RoPE.
    The freqs_cis tensor is passed in from the parent model's buffer.
    """

    def __init__(self, config: TopoDiffConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Apply rotary embeddings
        q, k = apply_rotary_emb(q, k, freqs_cis)

        # Bidirectional scaled dot-product attention
        dp = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=dp, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config: TopoDiffConfig):
        super().__init__()
        self.c_fc   = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu   = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config: TopoDiffConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = BidirectionalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp  = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), freqs_cis, attn_mask)
        x = x + self.mlp(self.ln_2(x))
        return x


# ---------------------------------------------------------------------------
# Gap-Pointer Head
# ---------------------------------------------------------------------------

class GapHead(nn.Module):
    """
    For hidden states h of shape (B, T, C), construct T+1 gap representations
    and return per-gap slot logits (scalar) and token logits (vocab).

    Gap i lies between h[i-1] and h[i], with learned [BOS] and [EOS]
    anchors at the sequence boundaries.
    """

    def __init__(self, config: TopoDiffConfig):
        super().__init__()
        C = config.n_embd
        # Learned boundary embeddings
        self.bos_emb = nn.Parameter(torch.randn(1, 1, C) * 0.02)
        self.eos_emb = nn.Parameter(torch.randn(1, 1, C) * 0.02)
        # MLP: concat of left+right hidden states -> gap representation
        self.gap_mlp = nn.Sequential(
            nn.Linear(2 * C, 2 * C),
            nn.GELU(),
            nn.Linear(2 * C, C),
        )
        # Prediction heads
        self.slot_head  = nn.Linear(C, 1)          # scalar score per gap
        self.token_head = nn.Linear(C, config.vocab_size)  # vocab dist per gap

    def forward(
        self,
        h: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h            : (B, T, C)
            padding_mask : (B, T) bool, True = padding — used to replace padding
                           hidden states with eos_emb so the boundary gap at the
                           true sequence end correctly sees eos_emb, not a PAD
                           token's hidden state.
        Returns:
            slot_logits  : (B, T+1)
            token_logits : (B, T+1, V)
        """
        B, T, C = h.shape
        bos = self.bos_emb.expand(B, 1, C)
        eos = self.eos_emb.expand(B, 1, C)

        # Replace hidden states at padding positions with eos_emb so the first
        # "out-of-sequence" gap correctly computes (h[L-1], eos_emb).
        if padding_mask is not None:
            h = torch.where(padding_mask.unsqueeze(-1), self.eos_emb.expand(B, T, C), h)

        # Augment hidden states with boundary anchors: (B, T+2, C)
        h_aug = torch.cat([bos, h, eos], dim=1)

        left  = h_aug[:, :T + 1, :]   # (B, T+1, C) - left neighbour of each gap
        right = h_aug[:, 1:T + 2, :]  # (B, T+1, C) - right neighbour of each gap

        gap_repr    = self.gap_mlp(torch.cat([left, right], dim=-1))  # (B, T+1, C)
        slot_logits  = self.slot_head(gap_repr).squeeze(-1)            # (B, T+1)
        token_logits = self.token_head(gap_repr)                       # (B, T+1, V)
        return slot_logits, token_logits


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------

class TopoDiffModel(nn.Module):
    """
    Topological Diffusion Model.

    Input:  token sequence x of shape (B, T) [may include padding]
    Output: slot_logits (B, T+1), token_logits (B, T+1, V)
    """

    def __init__(self, config: TopoDiffConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte  = nn.Embedding(config.vocab_size, config.n_embd),
            h    = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.gap_head = GapHead(config)

        # Pre-compute RoPE frequencies (2× max_seq_len for safety during generation)
        self.register_buffer(
            'freqs_cis',
            precompute_freqs_cis(config.n_embd // config.n_head, config.max_seq_len * 2),
        )
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x            : (B, T) token indices
            padding_mask : (B, T) bool, True = padding position (ignore)

        Returns:
            slot_logits  : (B, T+1)
            token_logits : (B, T+1, V)
        """
        B, T = x.shape
        h = self.transformer.wte(x)  # (B, T, C)

        # Build float additive attention mask (0 = attend, -inf = ignore)
        attn_mask = None
        if padding_mask is not None:
            # Shape: (B, 1, 1, T) — broadcast over (batch, heads, queries, keys)
            attn_mask = torch.zeros(B, 1, 1, T, device=x.device, dtype=h.dtype)
            attn_mask = attn_mask.masked_fill(
                padding_mask.unsqueeze(1).unsqueeze(2), float('-inf')
            )

        freqs_cis = self.freqs_cis[:T]
        for block in self.transformer.h:
            h = block(h, freqs_cis, attn_mask)
        h = self.transformer.ln_f(h)

        return self.gap_head(h, padding_mask)

    def compute_loss(
        self,
        slot_logits: torch.Tensor,
        token_logits: torch.Tensor,
        target_slot: torch.Tensor,
        target_token: torch.Tensor,
        valid_slots_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Joint loss: cross-entropy over slots + cross-entropy over tokens at target slot.

        Args:
            slot_logits      : (B, T+1)
            token_logits     : (B, T+1, V)
            target_slot      : (B,)  index of the deleted slot
            target_token     : (B,)  identity of the deleted token
            valid_slots_mask : (B, T+1) bool, True = valid slot;
                               padding-induced slots are set to -inf before softmax

        Returns:
            total_loss, ptr_loss, val_loss
        """
        if valid_slots_mask is not None:
            slot_logits = slot_logits.masked_fill(~valid_slots_mask, float('-inf'))

        loss_ptr = F.cross_entropy(slot_logits, target_slot)

        # Gather token logits at the target slot position
        # target_slot : (B,) -> (B, 1, V) for gather on dim=1
        idx = target_slot.view(B := target_slot.size(0), 1, 1).expand(B, 1, token_logits.size(-1))
        tok_at_slot = token_logits.gather(1, idx).squeeze(1)  # (B, V)
        loss_val = F.cross_entropy(tok_at_slot, target_token)

        return loss_ptr + loss_val, loss_ptr, loss_val
