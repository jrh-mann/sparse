"""
Sparsify the h16_L1 volatility model.

Loads pretrained checkpoint from training/runs_vol/vol_size_h16_L1/,
applies gradual magnitude pruning to 90% sparsity, then recovers.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "training"))

from config import Config
from data import download_klines, prepare_data
from model import MicroRNN
from sparsifier import MagnitudePruner
from run import sparsify

# Load the pretrained model
CHECKPOINT = Path(__file__).parent.parent / "training" / "runs_vol" / "vol_size_h16_L1" / "model_best.pt"

config = Config(
    hidden_dim=16, n_layers=1, bias=False,
    features=["rv_5", "rv_10", "rv_30", "rv_60", "spread", "volume_norm", "abs_ret_1", "ret_1"],
    task="volatility",
    seq_len=10, batch_size=256,
)

# Load model
model = MicroRNN(config)
model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
print(f"Loaded pretrained model: {model.count_parameters()} params from {CHECKPOINT}")

# Prepare data (same as training)
df = download_klines()
train_loader, val_loader, test_loader, balance = prepare_data(config, df=df)

# Sparsifier — only prune W_hh (256 params), leave W_ih and W_oh untouched
pruner = MagnitudePruner(
    model,
    target_sparsity=0.75,    # 75% of W_hh zeros → 64 active of 256
    prune_every=50,           # prune every 50 steps (~14 per epoch)
    prune_count=1,            # one weight at a time
    target_layers=["weight_hh"],
)

# Run
out_dir = Path(__file__).parent / "runs" / "h16_L1_mag90"
results = sparsify(
    model=model,
    sparsifier=pruner,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    lr=1e-4,
    epochs=80,
    grad_clip=1.0,
    plot_every_steps=1000,
    out_dir=out_dir,
)

print(f"\nDashboard: {out_dir / 'dashboard.png'}")
