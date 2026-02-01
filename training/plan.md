# Sparse Microstructure Model — Training Infrastructure

## Goal

Build a modular, sweep-friendly training infrastructure to find the **minimal viable RNN** that predicts 1-tick BTC price direction better than chance. Sparsity analysis is a separate downstream procedure — this plan covers only the training/experimentation phase.

## Repo Structure

```
sparse/
├── config.py        # Dataclass: every hyperparameter in one place
├── data.py          # Download, preprocess, feature registry, Dataset
├── model.py         # Parameterized RNN (hidden_dim, n_layers, bias, n_features)
├── train.py         # Single training run: config → metrics + artifacts
├── sweep.py         # Iterate over config variations, compare results
├── plot.py          # Read training_log.csv → dashboard.png
├── tests/
│   ├── test_config.py
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_train.py
│   └── test_plot.py
├── runs/            # Each run gets {run_name}/ with config.json, log, plots, checkpoints
└── data/            # Cached raw + processed data
```

## Module Specifications

### config.py

Single `@dataclass` that fully determines a run.

Fields:
- **Model**: `hidden_dim`, `n_layers`, `bias`, `features` (list of feature names)
- **Data**: `seq_len`, `dead_tick_threshold`, `train_ratio`, `val_ratio`
- **Training**: `lr`, `batch_size`, `epochs`, `patience`, `grad_clip`, `weight_decay`
- **Logging**: `run_name`, `plot_every`

Computed properties: `n_features`, `run_dir`.
Methods: `save(path)`, `Config.load(path)`.

A config serialized to JSON is the complete specification of a run.

### data.py

**Feature registry**: decorator-based. Each feature is a function `DataFrame → Series`. Config lists feature names; `data.py` maps names to functions.

Starting features (mutable — experimentation expected):
- `ret_1`: log(close_t / close_{t-1})
- `ret_5`: log(close_t / close_{t-5})
- `volume_norm`: volume / EMA(volume, 20)
- `spread`: (high - low) / close
- `imbalance`: (close - open) / (high - low + eps)
- `volatility`: rolling std of ret_1 over 10 steps

**Data source**: Binance BTC/USDT 1-minute klines from data.binance.vision.

**Pipeline**:
1. Download → cache in `data/raw/`
2. Compute features
3. Compute target: binary up/down at t+1
4. Filter dead ticks: drop where |ret_1| < threshold
5. Create sequences of length `seq_len`
6. Temporal split (no shuffle): train / val / test
7. Report class balance; compute `pos_weight` if needed

**Output**: PyTorch Datasets + DataLoaders, plus a class balance report dict.

### model.py

Single class `MicroRNN(n_features, hidden_dim, n_layers, bias)`.

- Uses `nn.RNN` with ReLU nonlinearity
- Output head: `nn.Linear(hidden_dim, 1, bias=bias)`
- Method: `count_parameters() → int`
- Everything parameterized via constructor args, nothing hardcoded

### train.py

Function `train(config: Config) → dict`:

1. Load data (calls `data.py`)
2. Build model (calls `model.py`)
3. Training loop:
   - BCEWithLogitsLoss (with pos_weight if class-imbalanced)
   - AdamW optimizer
   - Gradient clipping
   - Early stopping on val loss (patience from config)
   - Every epoch: log to CSV, optionally update dashboard
4. After training: evaluate on test set
5. Save: `config.json`, `training_log.csv`, `dashboard.png`, `model_best.pt`
6. Return results dict with final metrics

Console logging: one line per epoch with loss, accuracy, lr.

### plot.py

Reads `training_log.csv`, produces `dashboard.png`. 2×3 grid:

```
┌─────────────────┬─────────────────┬─────────────────┐
│   Loss Curves   │ Accuracy Curves │  Learning Rate  │
│ (train & val)   │ (train & val)   │   (if sched.)   │
├─────────────────┼─────────────────┼─────────────────┤
│   Overfit Gap   │  Weight Norms   │  Param Count /  │
│ (train-val acc) │ (per matrix)    │  Config Info    │
└─────────────────┴─────────────────┴─────────────────┘
```

### sweep.py

- Generates a list of `Config` objects varying target hyperparameters
- Calls `train()` for each
- Produces comparison plots: val loss vs model size, accuracy vs hidden_dim, etc.
- First sweep: `hidden_dim ∈ {4, 8, 12, 24, 48}`, `n_layers ∈ {1, 2}`

## Experimentation Strategy

**Phase 1**: Sweep model sizes with default features. Question: does loss decrease at all?

**Phase 2**: If signal exists, ablate features (drop one at a time, see impact). Ablate bias on/off.

**Phase 3**: Narrow to minimal viable model. Train with best config, evaluate on test set.

No autonomous pivoting — if nothing works, report what was tried and check in.

## Success Criteria

- Loss decreases over first 20 epochs for at least one model size
- Any model achieves val accuracy statistically distinguishable from 50% (binomial test)
- Infrastructure supports adding a feature or changing model size with only config changes
- Every module has passing tests

## Design Constraints

- No biases by default (ablation allowed)
- No L1 regularization during training (sparsity is a separate procedure)
- Temporal splits only (no shuffling)
- All randomness seeded via config for reproducibility
