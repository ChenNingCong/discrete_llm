# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a research project implementing **Topological Diffusion** — a novel discrete diffusion model for language generation. Unlike standard discrete diffusion (D3PM, SEDD) that uses fixed-slot masking, this model treats language as an **elastic chain** where:

- **Forward process**: A token is randomly deleted and the sequence collapses (shifts left), decreasing length by 1.
- **Backward process**: A Pointer Network identifies a gap and inserts a new token, pushing the chain right, increasing length by 1.

The design spec is in `diffusion.md`. The starting point codebase is `train_gpt2.py` (a standard GPT-2 training reference script from llm.c/nanoGPT).

## Training Commands

Single GPU benchmark (bfloat16):
```bash
python train_gpt2.py --write_tensors=0 --num_iterations=50 --sequence_length=1024 --compile=1 --tensorcores=1 --dtype=bfloat16
```

With flash attention:
```bash
python train_gpt2.py --write_tensors=0 --num_iterations=50 --sequence_length=1024 --compile=1 --tensorcores=1 --dtype=bfloat16 --flash=1
```

Multi-GPU (4 GPUs):
```bash
torchrun --standalone --nproc_per_node=4 train_gpt2.py --write_tensors=0 --num_iterations=50 --sequence_length=1024 --compile=1 --tensorcores=1 --dtype=bfloat16
```

Key training flags: `--model` (gpt2|gpt2-medium|gpt2-large|gpt2-xl|d12|d24|d36|d48), `--batch_size`, `--sequence_length`, `--num_iterations`, `--output_dir`, `--input_bin`, `--input_val_bin`.

## Architecture: Planned Modifications to GPT-2

Per `diffusion.md`, the transformer in `train_gpt2.py` needs these changes to implement Topological Diffusion:

### 1. Positional Embeddings
- **Remove** `self.transformer.wpe` (absolute positional embeddings)
- **Add** RoPE (Rotary Positional Embeddings) inside `CausalSelfAttention`
- Use **bidirectional** (unmasked) attention — the process is non-autoregressive

### 2. Gap-Pointer Head
For a sequence of length L, there are L+1 insertion slots. Gap representations are constructed as:
- `G_i = MLP(concat(h_i, h_{i+1}))` for interior gaps
- Learned `[BOS]` and `[EOS]` embeddings for boundary gaps G_0 and G_L
- Two output heads: **slot logits** (scalar per gap) and **token logits** (vocab distribution per gap)

### 3. Training Objective
Joint loss over deletion index `idx`:
- `loss_ptr = CrossEntropy(slot_logits, idx)` — predict which slot was deleted
- `loss_val = CrossEntropy(token_logits[:, idx, :], target_token)` — predict the deleted token

### 4. Inference
Generate by iteratively inserting tokens: compute joint log-prob `log_softmax(slot_logits) + log_softmax(token_logits)`, find the global argmax `(best_slot, best_token)`, and physically splice the token into the sequence.

### 5. Synthetic Validation Task
The design calls for testing on a context-sensitive language `a^n b^m c^n d^m` — a language where interleaving dependencies require topological (not spatial) understanding. A correctly implemented model should generalize to sequence lengths beyond the training set.

## Implementation Checklist (from diffusion.md)
- [ ] Replace `wpe` with Rotary Embeddings
- [ ] Implement gap representations (always `len(x_t) + 1` gaps)
- [ ] Add stop condition (`[NO_INSERT]` label or joint log-prob threshold)
- [ ] Handle variable-length batching with attention masks and `ignore_index`

## Data Format

Input data is binary `.bin` files with a 256×int32 header (magic number `20240520`, version, token count) followed by uint16-encoded tokens. `DistributedDataLoader` handles sharded data via glob patterns.
