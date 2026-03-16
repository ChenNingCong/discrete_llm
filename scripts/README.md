# Scripts

All scripts are run from the repo root and activate the `minecraft` conda environment automatically.

| Script | Purpose |
|---|---|
| `test.sh` | Run unit tests |
| `dry_run.sh` | Smoke-test W&B pipeline, then auto-delete the run |
| `train.sh` | Full training run |
| `generate.sh` | Iterative generation from a saved checkpoint |

---

## `test.sh` — unit tests

```bash
bash scripts/test.sh            # run all 44 tests
bash scripts/test.sh -k rope    # filter by keyword (pytest syntax)
```

Covers RoPE correctness, bidirectional attention masking, GapHead shapes, full model forward/backward pass, data pipeline integrity, generation step, and integration tests (gradient descent, overfitting).

---

## `dry_run.sh` — W&B smoke test

```bash
bash scripts/dry_run.sh
```

Overrides dataset size to 512 / 128 and runs 2 epochs.  Exercises the complete logging pipeline — scalar metrics, gradient histograms, the generation `wandb.Table`, and checkpoint upload — then **automatically deletes the W&B run** so it does not appear in your project history.  Use this before every real training run to confirm W&B connectivity and table upload are working.

---

## `train.sh` — full training

```bash
bash scripts/train.sh                              # default hyperparams
bash scripts/train.sh --n_max 12 --m_max 12       # harder, longer sequences
bash scripts/train.sh --wandb_project my-project  # custom project
bash scripts/train.sh --compile 1                 # enable torch.compile
```

Extra flags after `--` are forwarded to `train.py`.  Key outputs:

- `checkpoints/<run_name>_best.pt` — best checkpoint (by val loss)
- `checkpoints/<run_name>.log` — timestamped local log (mirrors stdout)
- W&B run with scalar curves, gradient histograms, and `gen/examples` table

Generation eval (`--sample_every 5`) uploads a `wandb.Table` every 5 epochs with columns: `corrupted`, `generated`, `clean_ref`, `dyck2_valid`, `exact_match`.

---

## `generate.sh` — inference

```bash
bash scripts/generate.sh                                        # auto-picks newest checkpoint
bash scripts/generate.sh --start a,b,c --target_len 10
CHECKPOINT=checkpoints/my_run_best.pt bash scripts/generate.sh
```

Starts from a comma-separated list of tokens (`a`/`b`/`c`/`d`) and iteratively inserts tokens until `--target_len` is reached, printing each insertion step.
