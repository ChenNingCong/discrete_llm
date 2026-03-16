# Topological Diffusion

## 1. Mathematical Concept

Unlike standard Discrete Diffusion (e.g., D3PM, SEDD) which uses fixed-slot masking,
this model treats language as an **elastic chain**.

**Forward Process $q$:** At noise level $t \in (0, 1]$, delete $k = \lfloor t \cdot N \rfloor$
tokens uniformly at random (without replacement). The sequence collapses to length $N - k$.
$t$ is sampled **uniformly** over $(0, 1]$ at each training step, so the model sees every
noise level from nearly-complete ($t \approx 0$) to nearly-empty ($t \approx 1$).
This is what enables generation from scratch — the model learns to insert at **all** corruption levels.

**Backward Process $p_\theta$:** A Pointer Network identifies the best gap in the current
sequence and inserts one token, physically expanding the chain by 1. Repeating this $k$ times
recovers the full sequence.

**Invariance:** RoPE (Rotary Positional Embeddings) ensures the relationship between token $A$
and token $C$ is stable even when token $B$ is inserted between them — the relative phase
difference encodes distance, not absolute position.

---

## 2. Architecture Modifications (nanoGPT)

### A. Positionality
- **Remove:** `self.transformer.wpe` (Absolute Positional Embeddings)
- **Add:** RoPE inside `BidirectionalSelfAttention`
- **Note:** Even though the process is non-autoregressive, we use a **bidirectional**
  (unmasked) transformer. RoPE keeps relative distances consistent as tokens shift indices.

### B. The Gap-Pointer Head

For a sequence of length $L$ there are $L+1$ insertion slots.

$$H = [h_1, h_2, \dots, h_L]$$

**Gap Representations $G$:**
- $G_0 = \text{MLP}(\text{concat}(\mathbf{e}_\text{BOS},\; h_1))$
- $G_i = \text{MLP}(\text{concat}(h_i,\; h_{i+1}))$ for $i = 1 \dots L-1$
- $G_L = \text{MLP}(\text{concat}(h_L,\; \mathbf{e}_\text{EOS}))$

**Output Heads:**
- Slot Logits: $\text{Linear}(G) \to 1$ — scalar score per gap
- Token Logits: $\text{Linear}(G) \to V$ — vocab distribution per gap

---

## 3. Training: Multi-Level Corruption

```python
def train_step(model, x_0):
    """
    x_0 : list of length N  (clean sequence)
    """
    N = len(x_0)

    # 1. Sample corruption level uniformly — this is the key change vs. single-step.
    #    k in {1, ..., N-1} so the model sees every noise level.
    k = random.randint(1, N - 1)

    # 2. Delete k tokens at random positions (without replacement)
    del_indices = sorted(random.sample(range(N), k))
    corrupted   = [x_0[i] for i in range(N) if i not in set(del_indices)]
    # len(corrupted) == N - k

    # 3. Pick ONE of the k deletions as the training target (uniform).
    #    The model is trained to reverse a single insertion step regardless of
    #    how many tokens are missing — it doesn't need to know k.
    rank         = random.randint(0, k - 1)          # which deletion to target
    target_pos   = del_indices[rank]                 # position in x_0
    target_token = x_0[target_pos]
    # In the corrupted sequence the insertion slot =
    #   original_pos − (number of deletions strictly before it)
    # Since del_indices is sorted, that count equals `rank`.
    target_slot  = target_pos - rank

    # 4. Forward pass
    slot_logits, token_logits = model(corrupted)

    # 5. Joint loss
    loss_ptr = F.cross_entropy(slot_logits, target_slot)
    loss_val = F.cross_entropy(token_logits[target_slot], target_token)
    return loss_ptr + loss_val
```

**Why this works:** Because $t$ (equivalently $k$) is sampled uniformly, the model learns
to denoise at every noise level. At inference time, we start from an empty sequence and
apply $N$ insertion steps — each step is in-distribution because the model saw sequences of
every length during training.

---

## 4. Inference: Iterative Insertion from Empty

```python
@torch.no_grad()
def generate(model, target_len):
    """
    Grow a sequence from empty to target_len via repeated insertion.
    Each step is in-distribution (model trained at all noise levels).
    """
    x = []
    while len(x) < target_len:
        slot_logits, token_logits = model(x)

        # Joint log-probability P(slot, token)
        log_p = F.log_softmax(slot_logits, dim=-1).unsqueeze(-1) \
              + F.log_softmax(token_logits, dim=-1)

        flat_idx   = log_p.view(-1).argmax()
        best_slot  = flat_idx // vocab_size
        best_token = flat_idx  % vocab_size

        x = x[:best_slot] + [best_token] + x[best_slot:]

    return x
```

---

## 5. Synthetic Task: $a^n b^m c^n d^m$

To verify the model learns **topological links** rather than spatial indices.

- **Structure:** count(a) == count(c), count(b) == count(d), strict block order a\*b\*c\*d\*
- **Corruption:** Delete $k \sim \text{Uniform}\{1,\dots,N-1\}$ tokens at random
- **Verification:** A model trained only with single-step corruption (k=1) cannot generate
  from scratch because it never sees short sequences. A model trained with multi-level
  corruption generalises to full generation.

---

## 6. Implementation Checklist

- [x] RoPE: Replace `wpe` with Rotary Embeddings
- [x] Bidirectional attention (no causal mask)
- [x] Gap Representation: `len(x_t) + 1` gaps with learned BOS/EOS boundaries
- [x] Multi-level corruption: $k \sim \text{Uniform}\{1,\dots,N-1\}$ per training step
- [ ] Stop Condition: `[NO_INSERT]` token or joint log-prob threshold for variable-length generation
- [x] Padding: attention mask + `valid_slots` mask for variable-length batching
