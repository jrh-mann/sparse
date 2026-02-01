# MicroTransformer Pruning Results (FI-2010)

## Model
- Architecture: 1-layer, 1-head Transformer, d_model=32, dim_ff=128, no bias
- Total parameters: 16,928
- Prunable parameters: 13,664 (excludes pos_enc + LayerNorm)

## Baseline (dense model)
- Val accuracy:  65.27%
- Test accuracy: 64.17%

## Magnitude Pruning Curve

| Sparsity | Val Acc | Test Acc | Val Drop |
|----------|---------|----------|----------|
| 0% (dense) | 65.27% | 64.17% | +0.00% |
| 10% | 65.22% | 64.15% | +0.05% |
| 20% | 62.55% | 62.37% | +2.72% |
| 30% | 58.89% | 58.84% | +6.39% |
| 40% | 55.00% | 55.45% | +10.27% |
| 50% | 48.30% | 49.40% | +16.97% |
| 60% | 42.78% | 44.84% | +22.49% |
| 70% | 34.64% | 38.55% | +30.63% |
| 80% | 31.13% | 35.56% | +34.14% |
| 85% | 30.57% | 34.98% | +34.70% |
| 90% | 31.10% | 34.90% | +34.17% |
| 95% | 34.99% | 32.06% | +30.28% |

Break point (>5% val drop): ~30% sparsity

## Sensitivity-Aware Pruning

Threshold: 2% absolute val accuracy drop allowed.

### Per-Layer Sensitivity (avg |delta_loss| when zeroing each weight):

| Layer | Weights | Avg Sensitivity | Max Sensitivity |
|-------|---------|-----------------|-----------------|
| input_proj | 1280 | 0.003477 | 0.072224 |
| attn_qkv | 3072 | 0.000585 | 0.035269 |
| attn_out | 1024 | 0.001453 | 0.055319 |
| ffn_up | 4096 | 0.000864 | 0.031563 |
| ffn_down | 4096 | 0.000245 | 0.021882 |
| output | 96 | 0.002290 | 0.049551 |

### Final Pruned Model

- Overall sparsity (prunable): 0.1%
- Val accuracy:  63.28%  (baseline: 65.27%)
- Test accuracy: 60.80%  (baseline: 64.17%)
- Val drop: +2.00pp
- Test drop: +3.37pp

### Per-Layer Sparsity:

| Layer | Sparsity | Zeros/Total |
|-------|----------|-------------|
| input_proj | 0.5% | 7/1280 |
| attn_qkv | 0.0% | 1/3072 |
| attn_out | 0.2% | 2/1024 |
| ffn_up | 0.1% | 3/4096 |
| ffn_down | 0.0% | 0/4096 |
| output | 1.0% | 1/96 |

### Active weights: 16,914 / 16,928 (99.9%)
- Prunable active: 13,650 / 13,664
- Non-prunable (pos_enc, LayerNorm): 3,264

## Files
- `magnitude_curve.png` -- accuracy vs sparsity plot
- `sensitivity_results.json` -- per-layer sensitivity statistics
- `checkpoint_pruned.pt` -- final pruned model state dict
- `pruning_experiment.py` -- this experiment script (reproducible)
