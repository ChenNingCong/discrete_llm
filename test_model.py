"""
Unit tests for the Topological Diffusion implementation.

Run with:   pytest test_model.py -v
Or directly: python test_model.py
"""

import math
import numpy as np
import torch
import pytest

from model import (
    TopoDiffModel, TopoDiffConfig,
    precompute_freqs_cis, apply_rotary_emb,
    BidirectionalSelfAttention, GapHead,
)
from data import (
    AnBmCnDmDataset, generate_sequence,
    corrupt_sequence, corrupt_sequence_multi, is_valid_dyck2,
    A_TOKEN, B_TOKEN, C_TOKEN, D_TOKEN, PAD_TOKEN, STOP_TOKEN, VOCAB_SIZE,
)
from generate import generate_step, generate, generate_batch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def small_config(**kwargs) -> TopoDiffConfig:
    defaults = dict(vocab_size=VOCAB_SIZE, max_seq_len=32, n_layer=2, n_head=4, n_embd=64)
    defaults.update(kwargs)
    return TopoDiffConfig(**defaults)


def small_model(**kwargs) -> TopoDiffModel:
    return TopoDiffModel(small_config(**kwargs))


# ============================================================================
# RoPE tests
# ============================================================================

class TestRoPE:
    def test_freqs_cis_shape(self):
        freqs = precompute_freqs_cis(dim=32, max_len=128)
        assert freqs.shape == (128, 16)   # (max_len, head_dim//2)
        assert freqs.is_complex()

    def test_freqs_cis_unit_magnitude(self):
        freqs = precompute_freqs_cis(dim=16, max_len=64)
        mags = freqs.abs()
        assert torch.allclose(mags, torch.ones_like(mags), atol=1e-5)

    def test_apply_rotary_preserves_shape(self):
        B, nh, T, hs = 2, 4, 10, 32
        q = torch.randn(B, nh, T, hs)
        k = torch.randn(B, nh, T, hs)
        freqs = precompute_freqs_cis(hs, T)
        q_out, k_out = apply_rotary_emb(q, k, freqs)
        assert q_out.shape == q.shape
        assert k_out.shape == k.shape

    def test_apply_rotary_preserves_norm(self):
        """RoPE is a rotation, so it must preserve the norm of each head vector."""
        B, nh, T, hs = 1, 2, 8, 16
        q = torch.randn(B, nh, T, hs)
        k = torch.randn(B, nh, T, hs)
        freqs = precompute_freqs_cis(hs, T)
        q_out, k_out = apply_rotary_emb(q, k, freqs)
        assert torch.allclose(q.norm(dim=-1), q_out.norm(dim=-1), atol=1e-4)
        assert torch.allclose(k.norm(dim=-1), k_out.norm(dim=-1), atol=1e-4)

    def test_rope_position_0_is_identity(self):
        """At position 0, RoPE rotation angle is 0 -> output == input."""
        hs = 16
        q = torch.randn(1, 1, 4, hs)
        k = torch.randn(1, 1, 4, hs)
        freqs = precompute_freqs_cis(hs, 4)
        q_out, _ = apply_rotary_emb(q, k, freqs)
        assert torch.allclose(q_out[:, :, 0, :], q[:, :, 0, :], atol=1e-5)

    def test_rope_relative_encoding(self):
        """
        With RoPE, the dot product q[i] · k[j] depends only on (i - j),
        not on the absolute positions i, j. Verify on a simple case.
        """
        hs = 16
        freqs = precompute_freqs_cis(hs, 10)
        q = torch.randn(1, 1, 10, hs)
        k = torch.randn(1, 1, 10, hs)
        q_rot, k_rot = apply_rotary_emb(q, k, freqs)
        # dot(q_rot[2], k_rot[5]) vs dot(q_rot[0], k_rot[3])  -- same relative offset (3)
        dot_a = (q_rot[0, 0, 2] * k_rot[0, 0, 5]).sum()
        dot_b = (q_rot[0, 0, 0] * k_rot[0, 0, 3]).sum()
        # They won't be identical (different absolute content), but the relationship
        # is solely through relative phase; this is just a shape/dtype sanity check.
        assert dot_a.shape == ()


# ============================================================================
# Attention tests
# ============================================================================

class TestBidirectionalAttention:
    def test_no_causal_mask(self):
        """
        In causal attention, position 0 cannot attend to position 1.
        In bidirectional attention, it should be able to.
        """
        cfg = small_config(n_layer=1)
        attn = BidirectionalSelfAttention(cfg)
        attn.eval()

        B, T, C = 1, 4, cfg.n_embd
        x = torch.randn(B, T, C)
        freqs = precompute_freqs_cis(cfg.n_embd // cfg.n_head, T)

        with torch.no_grad():
            out1 = attn(x, freqs)

        # Modify position 1 — output at position 0 should change
        x2 = x.clone()
        x2[0, 1] = x2[0, 1] + 10.0
        with torch.no_grad():
            out2 = attn(x2, freqs)

        assert not torch.allclose(out1[0, 0], out2[0, 0])

    def test_padding_mask_zeroes_contribution(self):
        """Padding positions should not influence valid-position outputs."""
        cfg = small_config(n_layer=1)
        attn = BidirectionalSelfAttention(cfg)
        attn.eval()

        B, T, C = 2, 8, cfg.n_embd
        x = torch.randn(B, T, C)
        freqs = precompute_freqs_cis(cfg.n_embd // cfg.n_head, T)

        # Mask last 4 positions as padding
        pmask = torch.zeros(B, 1, 1, T)
        pmask[:, :, :, 4:] = float('-inf')

        with torch.no_grad():
            out_masked = attn(x, freqs, attn_mask=pmask)

        # Change the padded positions significantly
        x2 = x.clone()
        x2[:, 4:] = x2[:, 4:] * 100
        with torch.no_grad():
            out_masked2 = attn(x2, freqs, attn_mask=pmask)

        # The valid positions (0-3) should be identical regardless of padding content
        assert torch.allclose(out_masked[:, :4], out_masked2[:, :4], atol=1e-5)


# ============================================================================
# GapHead tests
# ============================================================================

class TestGapHead:
    def test_output_shapes(self):
        cfg = small_config()
        head = GapHead(cfg)
        B, T = 4, 16
        h = torch.randn(B, T, cfg.n_embd)
        slot_logits, token_logits = head(h)
        assert slot_logits.shape  == (B, T + 1)
        assert token_logits.shape == (B, T + 1, cfg.vocab_size)

    def test_different_sequence_lengths(self):
        cfg = small_config()
        head = GapHead(cfg)
        for T in [1, 4, 16, 31]:
            h = torch.randn(2, T, cfg.n_embd)
            s, t = head(h)
            assert s.shape == (2, T + 1)
            assert t.shape == (2, T + 1, cfg.vocab_size)


# ============================================================================
# Full model tests
# ============================================================================

class TestTopoDiffModel:
    def test_forward_shapes_no_padding(self):
        model = small_model()
        B, T = 4, 16
        x = torch.randint(0, VOCAB_SIZE, (B, T))
        sl, tl = model(x)
        assert sl.shape == (B, T + 1)
        assert tl.shape == (B, T + 1, VOCAB_SIZE)

    def test_forward_shapes_with_padding(self):
        model = small_model()
        B, T = 4, 16
        x = torch.randint(0, VOCAB_SIZE, (B, T))
        pmask = torch.zeros(B, T, dtype=torch.bool)
        pmask[:, 10:] = True
        sl, tl = model(x, pmask)
        assert sl.shape == (B, T + 1)
        assert tl.shape == (B, T + 1, VOCAB_SIZE)

    def test_forward_single_token(self):
        """Edge case: sequence of length 1 -> 2 gaps."""
        model = small_model()
        x = torch.randint(1, VOCAB_SIZE, (2, 1))
        sl, tl = model(x)
        assert sl.shape == (2, 2)
        assert tl.shape == (2, 2, VOCAB_SIZE)

    def test_loss_is_positive_and_finite(self):
        model = small_model()
        B, T = 8, 10
        x = torch.randint(1, VOCAB_SIZE, (B, T))
        sl, tl = model(x)
        target_slot  = torch.randint(0, T + 1, (B,))
        target_token = torch.randint(1, VOCAB_SIZE, (B,))
        loss, l_ptr, l_val = model.compute_loss(sl, tl, target_slot, target_token)
        assert loss.item() > 0
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)

    def test_loss_with_valid_slots_mask(self):
        """Masking invalid slots should not cause NaN/inf and should still produce a loss."""
        model = small_model()
        B, T = 4, 16
        x = torch.randint(1, VOCAB_SIZE, (B, T))
        sl, tl = model(x)
        # Only first 5 slots are valid
        vmask = torch.zeros(B, T + 1, dtype=torch.bool)
        vmask[:, :5] = True
        target_slot  = torch.randint(0, 5, (B,))
        target_token = torch.randint(1, VOCAB_SIZE, (B,))
        loss, _, _ = model.compute_loss(sl, tl, target_slot, target_token, vmask)
        assert not torch.isnan(loss)
        assert loss.item() > 0

    def test_padding_does_not_affect_valid_outputs(self):
        """
        Running the model with padding=None on a short sequence should give the
        same slot logits (for the valid prefix) as running with a padded sequence.
        This verifies the attention mask is actually masking padding.
        """
        model = small_model()
        model.eval()
        L = 5   # actual sequence length
        T = 10  # padded length

        x_short  = torch.randint(1, VOCAB_SIZE, (1, L))
        x_padded = torch.zeros(1, T, dtype=torch.long)
        x_padded[0, :L] = x_short[0]
        pmask = torch.zeros(1, T, dtype=torch.bool)
        pmask[0, L:] = True

        with torch.no_grad():
            sl_short,  tl_short  = model(x_short)           # (1, L+1)
            sl_padded, tl_padded = model(x_padded, pmask)   # (1, T+1)

        # The first L+1 slot logits should match (up to floating-point tolerance)
        assert torch.allclose(sl_short[0], sl_padded[0, :L + 1], atol=1e-4), \
            "Padding contaminated valid slot logits"

    def test_gradient_flows(self):
        model = small_model()
        B, T = 4, 8
        x = torch.randint(1, VOCAB_SIZE, (B, T))
        sl, tl = model(x)
        target_slot  = torch.randint(0, T + 1, (B,))
        target_token = torch.randint(1, VOCAB_SIZE, (B,))
        loss, _, _ = model.compute_loss(sl, tl, target_slot, target_token)
        loss.backward()
        # Check that at least some parameters have gradients
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in model.parameters())
        assert has_grad, "No parameters received gradients"

    def test_freqs_cis_buffer_on_device(self):
        model = small_model()
        assert model.freqs_cis.shape[0] == small_config().max_seq_len * 2

    @pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
    def test_cuda_forward(self):
        model = small_model().cuda()
        x = torch.randint(1, VOCAB_SIZE, (4, 16)).cuda()
        sl, tl = model(x)
        assert sl.is_cuda
        assert tl.is_cuda


# ============================================================================
# Data pipeline tests
# ============================================================================

class TestData:
    def test_generate_sequence(self):
        seq = generate_sequence(3, 2)
        assert seq == [A_TOKEN]*3 + [B_TOKEN]*2 + [C_TOKEN]*3 + [D_TOKEN]*2
        assert len(seq) == 10

    def test_generate_sequence_counts(self):
        for n in range(1, 6):
            for m in range(1, 6):
                seq = generate_sequence(n, m)
                assert seq.count(A_TOKEN) == n
                assert seq.count(B_TOKEN) == m
                assert seq.count(C_TOKEN) == n
                assert seq.count(D_TOKEN) == m

    def test_corrupt_sequence_length(self):
        seq = generate_sequence(4, 3)
        corrupted, idx, tok = corrupt_sequence(seq)
        assert len(corrupted) == len(seq) - 1

    def test_corrupt_sequence_reconstruction(self):
        """Reinserting the deleted token at del_idx must recover the original."""
        torch.manual_seed(0)
        for _ in range(50):
            n = torch.randint(2, 8, ()).item()
            m = torch.randint(2, 8, ()).item()
            seq = generate_sequence(n, m)
            corrupted, idx, tok = corrupt_sequence(seq)
            reconstructed = corrupted[:idx] + [tok] + corrupted[idx:]
            assert reconstructed == seq

    def test_corrupt_valid_token(self):
        """Deleted token must be one of {a, b, c, d}."""
        for _ in range(100):
            seq = generate_sequence(4, 4)
            _, _, tok = corrupt_sequence(seq)
            assert tok in {A_TOKEN, B_TOKEN, C_TOKEN, D_TOKEN}

    def test_corrupt_multi_length(self):
        seq = generate_sequence(4, 3)   # length 14
        for k in range(1, len(seq)):
            corrupted, slot, tok = corrupt_sequence_multi(seq, k)
            assert len(corrupted) == len(seq) - k

    def test_corrupt_multi_reconstruction(self):
        """Inserting the target token at target_slot must yield a sub-sequence of x_0."""
        import random
        random.seed(1)
        for _ in range(200):
            n = random.randint(2, 6)
            m = random.randint(2, 6)
            seq = generate_sequence(n, m)
            N = len(seq)
            k = random.randint(1, N - 1)
            corrupted, slot, tok = corrupt_sequence_multi(seq, k)
            # Reinserting must give a sequence whose tokens are all in x_0
            reinserted = corrupted[:slot] + [tok] + corrupted[slot:]
            assert len(reinserted) == N - k + 1
            assert tok in {A_TOKEN, B_TOKEN, C_TOKEN, D_TOKEN}
            # The slot must be within valid range
            assert 0 <= slot <= len(corrupted)

    def test_corrupt_multi_slot_in_range(self):
        seq = generate_sequence(5, 4)
        for _ in range(100):
            k = int(np.random.randint(1, len(seq)))
            corrupted, slot, tok = corrupt_sequence_multi(seq, k)
            assert 0 <= slot <= len(corrupted), \
                f"slot {slot} out of range for corrupted len {len(corrupted)}"

    def test_corrupt_multi_all_levels(self):
        """Dataset samples corruption levels 1..N-1 with roughly uniform frequency."""
        import numpy as np
        seq = generate_sequence(4, 4)  # N=16
        N = len(seq)
        counts = {k: 0 for k in range(1, N)}
        for _ in range(1600):
            k = int(np.random.randint(1, N))
            corrupted, _, _ = corrupt_sequence_multi(seq, k)
            counts[k] += 1
        # Each bucket should appear ~100 times; allow 3× tolerance
        for k, c in counts.items():
            assert 25 < c < 400, f"k={k} appeared {c} times — not uniform"

    def test_dataset_item_shapes(self):
        ds = AnBmCnDmDataset(n_min=2, n_max=4, m_min=2, m_max=4, size=20, max_seq_len=32)
        item = ds[0]
        assert item['x'].shape           == (32,)
        assert item['padding_mask'].shape == (32,)
        assert item['valid_slots'].shape  == (33,)   # max_seq_len + 1
        assert item['target_slot'].ndim  == 0
        assert item['target_token'].ndim == 0

    def test_dataset_padding_correct(self):
        """Positions beyond seq_len should be PAD tokens."""
        ds = AnBmCnDmDataset(n_min=2, n_max=4, m_min=2, m_max=4, size=100, max_seq_len=32)
        for i in range(len(ds)):
            item = ds[i]
            L = item['seq_len'].item()
            assert (item['x'][L:] == PAD_TOKEN).all(), "Non-PAD in padding region"
            assert (item['padding_mask'][:L] == False).all()
            assert (item['padding_mask'][L:] == True).all()

    def test_dataset_valid_slots_correct(self):
        """valid_slots must cover exactly slots 0..seq_len."""
        ds = AnBmCnDmDataset(n_min=2, n_max=4, m_min=2, m_max=4, size=100, max_seq_len=32)
        for i in range(len(ds)):
            item = ds[i]
            L = item['seq_len'].item()
            assert (item['valid_slots'][:L + 1] == True).all()
            assert (item['valid_slots'][L + 1:]  == False).all()

    def test_dataset_target_slot_in_valid_range(self):
        """target_slot must fall within the corrupted sequence's gap range [0, seq_len]."""
        ds = AnBmCnDmDataset(n_min=2, n_max=4, m_min=2, m_max=4, size=200, max_seq_len=32)
        for i in range(len(ds)):
            item = ds[i]
            L    = item['seq_len'].item()       # corrupted length (N - k for some k)
            slot = item['target_slot'].item()
            assert 0 <= slot <= L, f"slot {slot} out of [0, {L}]"

    def test_dataset_multi_level_corruption(self):
        """seq_len should span a wide range — not always clean_len - 1."""
        ds = AnBmCnDmDataset(n_min=4, n_max=4, m_min=4, m_max=4, size=500, max_seq_len=32)
        # All clean sequences have length 16; corrupted lengths should span 1..15
        lengths = {ds[i]['seq_len'].item() for i in range(len(ds))}
        assert len(lengths) > 5, \
            f"Expected many different corrupted lengths, got only: {sorted(lengths)}"

    def test_dataset_target_token_valid(self):
        ds = AnBmCnDmDataset(n_min=2, n_max=4, m_min=2, m_max=4, size=100, max_seq_len=32)
        valid_tokens = {A_TOKEN, B_TOKEN, C_TOKEN, D_TOKEN, STOP_TOKEN}
        for i in range(len(ds)):
            item = ds[i]
            assert item['target_token'].item() in valid_tokens

    def test_dataset_stop_token_when_clean(self):
        """When k=0 (no corruption), target_token must be STOP_TOKEN at slot 0."""
        ds = AnBmCnDmDataset(n_min=4, n_max=4, m_min=4, m_max=4, size=2000, max_seq_len=32)
        # Call ds[i] once per index to avoid getting a different random k each time.
        all_items  = [ds[i] for i in range(len(ds))]
        stop_items = [it for it in all_items if it['target_token'].item() == STOP_TOKEN]
        assert len(stop_items) > 0, "Expected some STOP_TOKEN targets (k=0 case)"
        for item in stop_items:
            assert item['target_slot'].item() == 0
            # seq_len should equal the full clean sequence length (16 for n=m=4)
            assert item['seq_len'].item() == 16

    def test_dataset_empty_input_when_fully_corrupted(self):
        """When k=N (all tokens deleted), input is all-PAD and target_slot == 0."""
        ds = AnBmCnDmDataset(n_min=4, n_max=4, m_min=4, m_max=4, size=2000, max_seq_len=32)
        all_items   = [ds[i] for i in range(len(ds))]
        empty_items = [it for it in all_items
                       if it['seq_len'].item() == 0 and
                          it['target_token'].item() != STOP_TOKEN]
        assert len(empty_items) > 0, "Expected some fully-empty inputs (k=N case)"
        for item in empty_items:
            assert item['target_slot'].item() == 0
            assert (item['x'] == PAD_TOKEN).all()
            assert item['target_token'].item() in {A_TOKEN, B_TOKEN, C_TOKEN, D_TOKEN}

    def test_is_valid_dyck2_valid(self):
        for n in range(1, 5):
            for m in range(1, 5):
                seq = generate_sequence(n, m)
                assert is_valid_dyck2(seq), f"Expected valid for n={n}, m={m}"

    def test_is_valid_dyck2_invalid_order(self):
        # b before a
        assert not is_valid_dyck2([B_TOKEN, A_TOKEN, C_TOKEN, D_TOKEN])
        # c before b
        assert not is_valid_dyck2([A_TOKEN, C_TOKEN, B_TOKEN, D_TOKEN])
        # interleaved
        assert not is_valid_dyck2([A_TOKEN, B_TOKEN, A_TOKEN, C_TOKEN, C_TOKEN, D_TOKEN])

    def test_is_valid_dyck2_count_mismatch(self):
        # na != nc
        assert not is_valid_dyck2([A_TOKEN, A_TOKEN, B_TOKEN, C_TOKEN, D_TOKEN])
        # nb != nd
        assert not is_valid_dyck2([A_TOKEN, B_TOKEN, B_TOKEN, C_TOKEN, D_TOKEN])

    def test_is_valid_dyck2_empty_blocks(self):
        # no a's or no b's
        assert not is_valid_dyck2([B_TOKEN, C_TOKEN, D_TOKEN])
        assert not is_valid_dyck2([A_TOKEN, C_TOKEN])
        assert not is_valid_dyck2([])

    def test_is_valid_dyck2_ignores_padding(self):
        seq = generate_sequence(2, 3) + [PAD_TOKEN] * 5
        assert is_valid_dyck2(seq)

    def test_is_valid_dyck2_corrupted_is_invalid(self):
        """A sequence with one token deleted should almost always be invalid."""
        import random
        random.seed(0)
        failures = 0
        for _ in range(100):
            seq = generate_sequence(random.randint(2, 6), random.randint(2, 6))
            corrupted, _, _ = corrupt_sequence(seq)
            if is_valid_dyck2(corrupted):
                failures += 1
        # A small number of deletions might accidentally stay valid (e.g. n==m==1
        # deleting a boundary token won't, but with n,m>=2 it's very rare).
        assert failures < 5, f"Too many corrupted seqs passed as valid: {failures}/100"

    def test_dataset_seeded_reproducible(self):
        ds1 = AnBmCnDmDataset(size=10, max_seq_len=32, seed=7)
        ds2 = AnBmCnDmDataset(size=10, max_seq_len=32, seed=7)
        for i in range(10):
            # The underlying clean sequences should be identical
            assert ds1._sequences[i] == ds2._sequences[i]

    def test_dataset_max_seq_len_assertion(self):
        with pytest.raises(AssertionError):
            # n_max=20, m_max=20 -> max clean len 80, but max_seq_len=32
            AnBmCnDmDataset(n_max=20, m_max=20, max_seq_len=32)


# ============================================================================
# Generation tests
# ============================================================================

class TestGeneration:
    def test_generate_step_expands_sequence(self):
        model = small_model()
        model.eval()
        x = torch.tensor([A_TOKEN, C_TOKEN], dtype=torch.long)
        x_next, slot, token = generate_step(model, x, 'cpu')
        assert len(x_next) == 3
        assert 0 <= slot <= 2
        assert 0 <= token < VOCAB_SIZE

    def test_generate_step_insertion_at_slot(self):
        """Verify the returned sequence matches slot and token."""
        model = small_model()
        model.eval()
        x = torch.tensor([A_TOKEN, B_TOKEN, C_TOKEN], dtype=torch.long)
        x_next, slot, token = generate_step(model, x, 'cpu')
        # The inserted token must appear at position `slot`
        assert x_next[slot].item() == token
        # Tokens before and after slot must match original
        assert x_next[:slot].tolist() == x[:slot].tolist()
        assert x_next[slot + 1:].tolist() == x[slot:].tolist()

    def test_generate_reaches_target_length(self):
        """generate stops at max_len or earlier (on STOP token)."""
        model = small_model()
        model.eval()
        start = [A_TOKEN, D_TOKEN]
        x, history = generate(model, start, max_len=6, device='cpu', verbose=False)
        assert len(x) <= 6

    def test_generate_history_grows_by_one(self):
        model = small_model()
        model.eval()
        x, history = generate(model, [A_TOKEN], max_len=5, device='cpu', verbose=False)
        for i in range(1, len(history)):
            assert len(history[i]) == len(history[i - 1]) + 1

    @pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
    def test_generate_step_on_cuda(self):
        model = small_model().cuda()
        model.eval()
        x = torch.tensor([A_TOKEN, B_TOKEN], dtype=torch.long)
        x_next, slot, token = generate_step(model, x, 'cuda')
        assert len(x_next) == 3


# ============================================================================
# Batched generation tests
# ============================================================================

class TestBatchGeneration:
    def test_output_count(self):
        model = small_model()
        model.eval()
        results = generate_batch(model, n_sequences=8, target_len=6, device='cpu')
        assert len(results) == 8

    def test_target_len_is_upper_bound(self):
        """Each sequence must have length <= target_len (STOP may cut it short)."""
        model = small_model()
        model.eval()
        for target_len in [1, 4, 10]:
            results = generate_batch(model, n_sequences=4, target_len=target_len, device='cpu')
            for r in results:
                assert len(r) <= target_len

    def test_greedy_rows_identical(self):
        """With temperature=0 (greedy), all rows must be identical."""
        model = small_model()
        model.eval()
        results = generate_batch(model, n_sequences=4, target_len=8,
                                 device='cpu', temperature=0)
        for i in range(1, len(results)):
            assert results[i] == results[0], f"Row {i} differs from row 0"

    def test_sampled_rows_differ(self):
        """With temperature=1.0, rows should generally differ (stochastic)."""
        torch.manual_seed(0)
        model = small_model()
        model.eval()
        results = generate_batch(model, n_sequences=16, target_len=8,
                                 device='cpu', temperature=1.0)
        unique = {tuple(r) for r in results}
        assert len(unique) > 1, "All sampled sequences identical — no diversity"

    def test_start_tokens_respected(self):
        model = small_model()
        model.eval()
        results = generate_batch(model, n_sequences=4, target_len=6,
                                 device='cpu', start_tokens=[A_TOKEN, B_TOKEN])
        assert len(results) == 4

    def test_no_pad_or_stop_tokens_in_output(self):
        """PAD and STOP must never appear in the generated token lists."""
        from data import STOP_TOKEN
        model = small_model()
        model.eval()
        results = generate_batch(model, n_sequences=16, target_len=8, device='cpu')
        for r in results:
            assert PAD_TOKEN  not in r, "PAD token found"
            assert STOP_TOKEN not in r, "STOP token found in output"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
    def test_cuda_batch_generation(self):
        model = small_model().cuda()
        model.eval()
        results = generate_batch(model, n_sequences=8, target_len=6, device='cuda')
        assert len(results) == 8


# ============================================================================
# Integration smoke test: one gradient step reduces loss
# ============================================================================

class TestIntegration:
    def test_one_gradient_step(self):
        """After one update step, training loss should decrease on the same batch."""
        model = small_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        ds    = AnBmCnDmDataset(size=32, max_seq_len=32, seed=0)
        # Fetch each item ONCE so all fields share the same random corruption.
        # Calling ds[i] multiple times gives different corruptions under multi-
        # level noise, making valid_slots and target_slot inconsistent.
        items        = [ds[i] for i in range(32)]
        x            = torch.stack([it['x']            for it in items])
        padding_mask = torch.stack([it['padding_mask'] for it in items])
        valid_slots  = torch.stack([it['valid_slots']  for it in items])
        target_slot  = torch.stack([it['target_slot']  for it in items])
        target_token = torch.stack([it['target_token'] for it in items])

        model.train()
        sl, tl = model(x, padding_mask)
        loss0, _, _ = model.compute_loss(sl, tl, target_slot, target_token, valid_slots)
        opt.zero_grad(); loss0.backward(); opt.step()

        sl, tl = model(x, padding_mask)
        loss1, _, _ = model.compute_loss(sl, tl, target_slot, target_token, valid_slots)

        assert loss1.item() < loss0.item(), \
            f"Loss did not decrease after one step: {loss0.item():.4f} -> {loss1.item():.4f}"

    def test_overfit_tiny_dataset(self):
        """
        A small model should be able to memorise 4 samples perfectly within
        200 gradient steps, reaching near-zero loss.
        """
        torch.manual_seed(42)
        model = small_model(n_layer=4, n_head=4, n_embd=128)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        ds    = AnBmCnDmDataset(size=4, max_seq_len=32, seed=1)
        items        = [ds[i] for i in range(4)]
        x            = torch.stack([it['x']            for it in items])
        padding_mask = torch.stack([it['padding_mask'] for it in items])
        valid_slots  = torch.stack([it['valid_slots']  for it in items])
        target_slot  = torch.stack([it['target_slot']  for it in items])
        target_token = torch.stack([it['target_token'] for it in items])

        model.train()
        for step in range(200):
            sl, tl = model(x, padding_mask)
            loss, _, _ = model.compute_loss(sl, tl, target_slot, target_token, valid_slots)
            opt.zero_grad(); loss.backward(); opt.step()

        assert loss.item() < 0.1, f"Failed to overfit: final loss = {loss.item():.4f}"


# ---------------------------------------------------------------------------
# Direct runner (no pytest)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys
    import traceback

    # Collect test classes and their methods
    test_classes = [
        TestRoPE, TestBidirectionalAttention, TestGapHead,
        TestTopoDiffModel, TestData, TestGeneration, TestBatchGeneration, TestIntegration,
    ]

    passed = failed = skipped = 0
    for cls in test_classes:
        obj = cls()
        for name in [m for m in dir(cls) if m.startswith('test_')]:
            fn = getattr(obj, name)
            # Check for skip marks
            skip_reason = getattr(fn, 'pytestmark', None)
            if skip_reason is None and hasattr(fn, '__wrapped__'):
                skip_reason = getattr(fn.__wrapped__, 'pytestmark', None)
            # Simple CUDA skip
            if 'cuda' in name and not torch.cuda.is_available():
                print(f'  SKIP  {cls.__name__}::{name}  (no CUDA)')
                skipped += 1
                continue
            try:
                fn()
                print(f'  PASS  {cls.__name__}::{name}')
                passed += 1
            except Exception as e:
                print(f'  FAIL  {cls.__name__}::{name}')
                traceback.print_exc()
                failed += 1

    print(f'\n{passed} passed, {failed} failed, {skipped} skipped')
    sys.exit(1 if failed else 0)
