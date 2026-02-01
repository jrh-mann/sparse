"""Quick sanity check of the trade data pipeline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data_trades import (
    load_aggtrades, compute_trade_features, compute_trade_target,
    build_sequences, available_trade_features, prepare_trade_data,
)

DATA_DIR = Path(__file__).parent.parent / "data" / "aggtrades"

# 1. Check available features
print("Available features:", available_trade_features())

# 2. Load 2 days
df = load_aggtrades(DATA_DIR, max_files=2)
print(f"\nShape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Price range: {df['price'].min():.2f} - {df['price'].max():.2f}")
print(f"Time span: {(df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]) / 3600_000:.1f} hours")

# 3. Compute all features
all_feats = available_trade_features()
feat_df = compute_trade_features(df, all_feats)
print(f"\nFeatures shape: {feat_df.shape}")
print("NaN counts:")
print(feat_df.isna().sum())
print("\nFeature stats (after warmup):")
print(feat_df.iloc[200:].describe().round(4))

# 4. Target
target = compute_trade_target(df, horizon=20)
print(f"\nTarget: {target.notna().sum():,} valid, {target.mean():.1%} positive (of valid)")

# 5. Build sequences
X, y = build_sequences(feat_df, target, seq_len=50, stride=10)
print(f"\nSequences: X={X.shape}, y={y.shape}")
print(f"y balance: {y.mean():.1%} positive")
print(f"X sample [0, -1, :]: {X[0, -1, :]}")

# 6. Full pipeline test (small)
print("\n--- Full pipeline test ---")
train_ld, val_ld, test_ld, balance = prepare_trade_data(
    DATA_DIR,
    features=["sign", "signed_qty", "log_qty", "log_return", "log_dt"],
    seq_len=50, horizon=20, stride=10, batch_size=256, max_files=2,
)
X_batch, y_batch = next(iter(train_ld))
print(f"Batch shapes: X={X_batch.shape}, y={y_batch.shape}")
print(f"X dtype: {X_batch.dtype}, y dtype: {y_batch.dtype}")
print(f"X range: [{X_batch.min():.2f}, {X_batch.max():.2f}]")
print(f"Balance: {balance}")
