"""
Training script for the Topological Diffusion model on the a^n b^m c^n d^m task.

Usage:
    python train.py                             # default settings
    python train.py --n_max 12 --m_max 12     # larger sequences
    python train.py --wandb_dry_run           # smoke-test W&B, then delete the run
    python train.py --sample_every 5          # generation eval every 5 epochs
"""

import os
import time
import argparse
import logging

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import wandb

from model import TopoDiffModel, TopoDiffConfig
from data import get_dataloader, VOCAB_SIZE, AnBmCnDmDataset, is_valid_dyck2, TOKEN_NAMES
from generate import generate_step, generate_batch


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    # Model
    p.add_argument('--n_layer',     type=int,   default=6)
    p.add_argument('--n_head',      type=int,   default=8)
    p.add_argument('--n_embd',      type=int,   default=256)
    p.add_argument('--max_seq_len', type=int,   default=64)
    # Data
    p.add_argument('--n_min',       type=int,   default=2)
    p.add_argument('--n_max',       type=int,   default=8)
    p.add_argument('--m_min',       type=int,   default=2)
    p.add_argument('--m_max',       type=int,   default=8)
    p.add_argument('--train_size',  type=int,   default=50_000)
    p.add_argument('--val_size',    type=int,   default=5_000)
    # Training
    p.add_argument('--batch_size',    type=int,   default=256)
    p.add_argument('--lr',            type=float, default=3e-4)
    p.add_argument('--warmup_epochs', type=int,   default=5,   help='linear LR warmup epochs')
    p.add_argument('--weight_decay',  type=float, default=0.01)
    p.add_argument('--grad_clip',     type=float, default=1.0)
    p.add_argument('--num_epochs',    type=int,   default=50)
    p.add_argument('--compile',       type=int,   default=0,
                   help='Use torch.compile (0=off, 1=on).')
    p.add_argument('--output_dir',    type=str,   default='checkpoints')
    p.add_argument('--seed',          type=int,   default=42)
    # Sampling / generation eval
    p.add_argument('--sample_every',  type=int,   default=0,
                   help='Run generation eval every N epochs (0 = off).')
    p.add_argument('--n_gen_eval',    type=int,   default=1024,
                   help='Number of val sequences used for generation accuracy.')
    p.add_argument('--n_show',        type=int,   default=4,
                   help='Number of example generations to print per eval.')
    # W&B
    p.add_argument('--wandb_project',  type=str,  default='topodiff')
    p.add_argument('--wandb_run_name', type=str,  default='',
                   help='Run name; auto-generated from key hyperparams if empty.')
    p.add_argument('--wandb_offline',  action='store_true',
                   help='Log to disk only (wandb offline mode).')
    p.add_argument('--wandb_dry_run',  action='store_true',
                   help='Run 2 epochs on a tiny dataset to verify W&B logging, '
                        'then automatically delete the run from W&B.')
    return p.parse_args()


def make_run_name(args) -> str:
    """Human-readable run name, e.g. L6H8D256_n2-8m2-8_lr3e-4_bs256_seed42."""
    prefix = 'dry-run_' if args.wandb_dry_run else ''
    return (
        f'{prefix}'
        f'L{args.n_layer}H{args.n_head}D{args.n_embd}'
        f'_n{args.n_min}-{args.n_max}m{args.m_min}-{args.m_max}'
        f'_lr{args.lr:.0e}'
        f'_bs{args.batch_size}'
        f'_seed{args.seed}'
    )


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate(model, val_loader, device):
    model.eval()
    total_loss = total_ptr = total_val = 0.0
    correct_slot = correct_token = n_total = 0

    with torch.no_grad():
        for batch in val_loader:
            x            = batch['x'].to(device)
            padding_mask = batch['padding_mask'].to(device)
            valid_slots  = batch['valid_slots'].to(device)
            target_slot  = batch['target_slot'].to(device)
            target_token = batch['target_token'].to(device)

            slot_logits, token_logits = model(x, padding_mask)
            loss, l_ptr, l_val = model.compute_loss(
                slot_logits, token_logits, target_slot, target_token, valid_slots
            )

            B = x.size(0)
            total_loss += loss.item()
            total_ptr  += l_ptr.item()
            total_val  += l_val.item()

            pred_slot = slot_logits.argmax(dim=-1)
            correct_slot += (pred_slot == target_slot).sum().item()

            idx = target_slot.view(B, 1, 1).expand(B, 1, token_logits.size(-1))
            tok = token_logits.gather(1, idx).squeeze(1)
            correct_token += (tok.argmax(-1) == target_token).sum().item()
            n_total += B

    n = len(val_loader)
    return {
        'val/loss':       total_loss / n,
        'val/ptr_loss':   total_ptr  / n,
        'val/token_loss': total_val  / n,
        'val/slot_acc':   correct_slot  / n_total,
        'val/token_acc':  correct_token / n_total,
    }


@torch.no_grad()
def generation_eval(
    model: TopoDiffModel,
    val_dataset: AnBmCnDmDataset,
    device: str,
    epoch: int,
    n_eval: int = 256,
    n_show: int = 4,
    log=None,
) -> tuple[dict, wandb.Table]:
    """
    Multi-step generation evaluation on the a^n b^m c^n d^m language.

    For each sample we draw a target (n, m) from the val dataset, then grow
    a sequence from scratch (starting empty) by iteratively inserting tokens
    until it reaches the target length 2n+2m.  We then check whether the
    result is a valid a^n b^m c^n d^m string.

    Additionally, for valid sequences we compute the KL divergence between
    the empirical (gen_n, gen_m) distribution and the target uniform
    distribution over [n_min, n_max] x [m_min, m_max].  This detects mode
    collapse (e.g. model always generates the same n or m).

    Returns:
        metrics : dict with gen/dyck2_acc, gen/kl_nm, gen/frac_in_range
        table   : wandb.Table with one row per generated example
    """
    import math
    from collections import Counter
    from data import A_TOKEN, B_TOKEN, STOP_TOKEN

    model.eval()
    n_eval = min(n_eval, len(val_dataset))
    indices = torch.randperm(len(val_dataset))[:n_eval].tolist()

    table = wandb.Table(columns=[
        'epoch', 'target_n', 'target_m', 'target_len',
        'gen_n', 'gen_m', 'generated', 'dyck2_valid',
    ])

    n_valid = 0
    shown   = 0
    valid_nm_counts: Counter = Counter()   # (gen_n, gen_m) for valid sequences

    # Group indices by target length so generate_batch can process each group
    # in a single batched forward pass per insertion step.
    from collections import defaultdict
    groups: dict[int, list[int]] = defaultdict(list)
    for i in indices:
        N = len(val_dataset._sequences[i])
        groups[N].append(i)

    results: dict[int, list[int]] = {}   # index → generated token list
    for N, idx_group in groups.items():
        x_batch = generate_batch(model, n_sequences=len(idx_group),
                                 target_len=N, device=device,
                                 temperature=1.0)   # sample for diversity
        for j, orig_i in enumerate(idx_group):
            results[orig_i] = x_batch[j]

    for i in indices:
        x_original = val_dataset._sequences[i]
        N          = len(x_original)
        tgt_n      = x_original.count(A_TOKEN)
        tgt_m      = x_original.count(B_TOKEN)

        toks     = results[i]
        is_valid = is_valid_dyck2(toks)
        gen_n    = toks.count(A_TOKEN)
        gen_m    = toks.count(B_TOKEN)
        n_valid += is_valid
        if is_valid:
            valid_nm_counts[(gen_n, gen_m)] += 1

        gen_str = ' '.join(TOKEN_NAMES.get(t, str(t)) for t in toks)
        table.add_data(epoch, tgt_n, tgt_m, N, gen_n, gen_m, gen_str, is_valid)

        if shown < n_show and log is not None:
            shown += 1
            tag = '✓ valid' if is_valid else '✗ invalid'
            log.info(
                f'\n'
                f'  target     : a^{tgt_n} b^{tgt_m} c^{tgt_n} d^{tgt_m} (len={N})\n'
                f'  generated  : a^{gen_n} b^{gen_m} c^{gen_n} d^{gen_m} '
                f'[{gen_str}]  {tag}'
            )

    # ------------------------------------------------------------------
    # KL divergence: empirical (gen_n, gen_m) over valid seqs vs uniform
    # ------------------------------------------------------------------
    n_min, n_max = val_dataset.n_min, val_dataset.n_max
    m_min, m_max = val_dataset.m_min, val_dataset.m_max
    all_pairs   = [(n, m) for n in range(n_min, n_max + 1)
                           for m in range(m_min, m_max + 1)]
    in_range_set = set(all_pairs)
    q_uniform    = 1.0 / len(all_pairs)   # target probability per (n, m) pair

    kl_nm        = float('nan')
    frac_in_range = float('nan')
    if n_valid > 0:
        total_valid   = sum(valid_nm_counts.values())
        in_range      = sum(c for nm, c in valid_nm_counts.items() if nm in in_range_set)
        frac_in_range = in_range / total_valid

        # KL(P_empirical || Q_uniform) summed only over in-range pairs.
        # Out-of-range pairs where Q=0 contribute infinite KL; we track them
        # separately via frac_in_range.
        kl_nm = 0.0
        for pair, count in valid_nm_counts.items():
            if pair not in in_range_set:
                continue
            p = count / total_valid
            kl_nm += p * math.log(p / q_uniform)

        if log is not None:
            top5 = valid_nm_counts.most_common(5)
            log.info(
                f'  (n,m) distribution over {n_valid} valid seqs — '
                f'KL={kl_nm:.4f}  in-range={frac_in_range:.3f}\n'
                f'  top-5 (n,m): {top5}'
            )

    metrics = {
        'gen/dyck2_acc':   n_valid / n_eval,
        'gen/kl_nm':       kl_nm,
        'gen/frac_in_range': frac_in_range,
    }

    if log is not None:
        log.info(
            f'Generation eval ({n_eval} samples, grown from empty) — '
            f'dyck2_acc: {n_valid/n_eval:.3f}  kl_nm: {kl_nm:.4f}'
        )

    return metrics, table


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    # Dry-run overrides: minimal dataset / epochs just to exercise the pipeline
    if args.wandb_dry_run:
        args.train_size = 512
        args.val_size   = 128
        args.num_epochs = 2
        args.n_gen_eval = 64
        args.sample_every = 1   # force generation eval every epoch

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision('high')

    run_name = args.wandb_run_name or make_run_name(args)

    if args.wandb_offline:
        os.environ['WANDB_MODE'] = 'offline'

    # -------------------------------------------------------------------------
    # Local log file
    # -------------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, f'{run_name}.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s  %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger(__name__)
    log.info(f'Run:        {run_name}')
    log.info(f'Log file:   {log_path}')
    log.info(f'Args:       {vars(args)}')
    if args.wandb_dry_run:
        log.info('*** DRY RUN — run will be deleted from W&B after completion ***')

    # -------------------------------------------------------------------------
    # W&B initialisation
    # -------------------------------------------------------------------------
    tags = [
        f'n{args.n_min}-{args.n_max}',
        f'm{args.m_min}-{args.m_max}',
        f'L{args.n_layer}H{args.n_head}D{args.n_embd}',
        device,
    ]
    if args.wandb_dry_run:
        tags.append('dry-run')

    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config=vars(args),
        tags=tags,
    )

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------
    config = TopoDiffConfig(
        vocab_size   = VOCAB_SIZE,
        max_seq_len  = args.max_seq_len,
        n_layer      = args.n_layer,
        n_head       = args.n_head,
        n_embd       = args.n_embd,
    )
    model = TopoDiffModel(config).to(device)
    if args.compile:
        log.info('Compiling model with torch.compile ...')
        model = torch.compile(model)

    n_params = sum(p.numel() for p in model.parameters())
    log.info(f'Device:     {device}')
    log.info(f'Parameters: {n_params:,}')
    wandb.config.update({'n_params': n_params}, allow_val_change=True)
    wandb.watch(model, log='gradients', log_freq=100)

    # -------------------------------------------------------------------------
    # Data
    # -------------------------------------------------------------------------
    train_loader = get_dataloader(
        n_min=args.n_min, n_max=args.n_max, m_min=args.m_min, m_max=args.m_max,
        size=args.train_size, max_seq_len=args.max_seq_len,
        batch_size=args.batch_size, shuffle=True, seed=args.seed,
    )
    val_loader = get_dataloader(
        n_min=args.n_min, n_max=args.n_max, m_min=args.m_min, m_max=args.m_max,
        size=args.val_size, max_seq_len=args.max_seq_len,
        batch_size=args.batch_size, shuffle=False, seed=args.seed + 1,
    )
    # Bare dataset for generation eval (no padding, one sequence at a time)
    val_dataset = AnBmCnDmDataset(
        n_min=args.n_min, n_max=args.n_max, m_min=args.m_min, m_max=args.m_max,
        size=args.val_size, max_seq_len=args.max_seq_len, seed=args.seed + 1,
    )

    # -------------------------------------------------------------------------
    # Optimiser & scheduler
    # -------------------------------------------------------------------------
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup_epochs = min(args.warmup_epochs, args.num_epochs)
    cosine_epochs = max(args.num_epochs - warmup_epochs, 1)
    warmup_sched = LinearLR(optimizer, start_factor=1e-8 / args.lr, end_factor=1.0, total_iters=warmup_epochs)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=cosine_epochs, eta_min=args.lr * 0.1)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs])

    best_val_loss = float('inf')

    # -------------------------------------------------------------------------
    # Epoch-0 baseline eval (before any training)
    # -------------------------------------------------------------------------
    if args.sample_every > 0:
        gen_metrics, gen_table = generation_eval(
            model, val_dataset, device,
            epoch=0, n_eval=args.n_gen_eval, n_show=args.n_show, log=log,
        )
        log_payload = {**gen_metrics, 'gen/examples': gen_table, 'epoch': 0}
        wandb.log(log_payload, step=0)

    # -------------------------------------------------------------------------
    # Training loop
    # -------------------------------------------------------------------------
    for epoch in range(args.num_epochs):
        model.train()
        t0 = time.time()
        total_loss = total_ptr = total_tok = 0.0
        n_batches = 0

        for batch in train_loader:
            x            = batch['x'].to(device)
            padding_mask = batch['padding_mask'].to(device)
            valid_slots  = batch['valid_slots'].to(device)
            target_slot  = batch['target_slot'].to(device)
            target_token = batch['target_token'].to(device)

            slot_logits, token_logits = model(x, padding_mask)
            loss, l_ptr, l_tok = model.compute_loss(
                slot_logits, token_logits, target_slot, target_token, valid_slots
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            total_loss += loss.item()
            total_ptr  += l_ptr.item()
            total_tok  += l_tok.item()
            n_batches  += 1

        scheduler.step()
        t1 = time.time()
        epoch_time = t1 - t0
        lr_current = scheduler.get_last_lr()[0]

        val_metrics = evaluate(model, val_loader, device)

        train_metrics = {
            'train/loss':         total_loss / n_batches,
            'train/ptr_loss':     total_ptr  / n_batches,
            'train/token_loss':   total_tok  / n_batches,
            'train/grad_norm':    grad_norm.item(),
            'train/lr':           lr_current,
            'train/epoch_time_s': epoch_time,
            'epoch':              epoch + 1,
        }

        log.info(
            f'Epoch {epoch+1:3d}/{args.num_epochs} | '
            f'train {train_metrics["train/loss"]:.4f} '
            f'(ptr {train_metrics["train/ptr_loss"]:.4f} '
            f'tok {train_metrics["train/token_loss"]:.4f}) | '
            f'val {val_metrics["val/loss"]:.4f} | '
            f'slot_acc {val_metrics["val/slot_acc"]:.3f} '
            f'tok_acc {val_metrics["val/token_acc"]:.3f} | '
            f'lr {lr_current:.1e} | '
            f'{epoch_time:.1f}s'
        )

        # Generation eval (optional, controlled by --sample_every)
        log_payload = {**train_metrics, **val_metrics}
        if args.sample_every > 0 and (epoch + 1) % args.sample_every == 0:
            gen_metrics, gen_table = generation_eval(
                model, val_dataset, device,
                epoch=epoch + 1,
                n_eval=args.n_gen_eval,
                n_show=args.n_show,
                log=log,
            )
            log_payload.update(gen_metrics)
            log_payload['gen/examples'] = gen_table

        wandb.log(log_payload, step=epoch + 1)

        if val_metrics['val/loss'] < best_val_loss:
            best_val_loss = val_metrics['val/loss']
            ckpt_path = os.path.join(args.output_dir, f'{run_name}_best.pt')
            torch.save(
                {'config': config, 'model': model.state_dict(), 'args': args},
                ckpt_path,
            )
            wandb.save(ckpt_path)

    log.info(f'Training complete. Best val loss: {best_val_loss:.4f}')
    wandb.summary['best_val_loss'] = best_val_loss

    # -------------------------------------------------------------------------
    # Dry-run cleanup: delete the W&B run after finishing
    # -------------------------------------------------------------------------
    if args.wandb_dry_run:
        run_path = f'{wandb.run.entity}/{wandb.run.project}/{wandb.run.id}'
        log.info(f'Dry run complete — deleting W&B run: {run_path}')
        wandb.finish()
        try:
            wandb.Api().run(run_path).delete()
            log.info('W&B run deleted successfully.')
        except Exception as e:
            log.warning(f'Could not delete W&B run ({e}). Delete manually: {run_path}')
    else:
        wandb.finish()


if __name__ == '__main__':
    main()
