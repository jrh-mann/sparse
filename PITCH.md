# Sparse: Make Big Models Small, Fast, and Interpretable

## One-liner
A tool that takes any PyTorch model, prunes it to find the minimal surviving network, compiles the sparse weights to native code, and shows you what the model actually learned.

## The Problem
Neural networks are overparameterized. A 2,400-param RNN has 90% dead weight. GPT-2's 124M parameters are ~50% redundant for any given task. This means:
- Inference is slow (computing multiply-by-zero thousands of times)
- Models are opaque (too many connections to reason about)
- Deployment is expensive (GPU memory, power, latency)

## What We Built

### 1. Prune — Find the minimal network
- Iterative magnitude pruning with finetuning between rounds
- Gradient-based sensitivity scoring to protect critical weights
- Works on any architecture: RNNs, Transformers, GPT-2

**Results:**
- RNN (FI-2010 LOB): 2,400 → 246 params (89.8% sparse), -3.7pp accuracy loss
- Transformer (FI-2010): 16,928 → 2,050 active params (85% sparse), -2.5pp loss — *accuracy improves at moderate sparsity*
- GPT-2 small: 124M → 51M active params (58.9% sparse), perplexity flat on in-distribution text

### 2. Compile — Turn sparse weights into fast native code
- Every surviving weight becomes a hardcoded multiply-add in C
- Zero overhead: no framework, no runtime, no wasted FLOPs
- NEON SIMD vectorization, operation fusion, attention windowing

**Results:**
- Sparse RNN: 2.6 us/sample compiled C (4.1x faster than PyTorch, 1.09 us with NEON batching)
- Sparse Transformer: 1.75 us/sample with attention window=20 (32x faster than PyTorch)
- Two-stage (symbolic fast-path + neural fallback): 0.67 us/sample at 64.6% accuracy

### 3. Interpret — See what the model actually does
- At 90% sparsity, you can read the surviving weight graph
- Discovered: the RNN learned exponential moving averages of volume imbalance + price momentum
- Feature engineering based on this insight: 60.6% accuracy at 0.031 us — beating the neural network it was derived from
- GPT-2 finding: pruning sacrifices out-of-distribution generalization to preserve in-domain performance. The model becomes a specialist.

## The Punchline
Sparsification is not just compression. It's a lens into what the model learned. And once you can see the algorithm, you can often replace the neural network with something simpler, faster, and more interpretable.

## Key Numbers

| Model | Dense → Sparse | Accuracy | Speedup |
|-------|---------------|----------|---------|
| RNN (2.4K params) | 100% → 10.2% active | 55.4% → 51.7% | 4.1x (NEON C) |
| Transformer (16.9K) | 100% → 15% active | 64.2% → 62.7% | 32x (compiled C) |
| GPT-2 small (124M) | 100% → 41.1% active | PPL 20.2 → 23.2 | TBD (GPU) |
| Feature eng (from interp) | No neural net | 60.6% | 84x vs compiled RNN |

## The Pareto Frontier
We mapped the full accuracy-vs-speed tradeoff across 40+ model variants:
- Dead path elimination, EMA substitution, reduced graphs, symbolic distillation
- Two-stage early-exit (cheap model screens, expensive model only when uncertain)
- Quantization (5-bit codebook: 5.8x memory compression, <1pp accuracy loss)
- Attention windowing (attend to last 20 steps instead of 100: 0.3pp loss, 1.3x speedup)

## Tech Stack
- Python/PyTorch for training and pruning
- Custom C code generator (sparse_compiler) for any architecture
- ARM NEON SIMD for vectorized inference
- Matplotlib dashboards for real-time training monitoring

## Demo Flow
1. Show dense model — accuracy, speed, parameter count
2. Live pruning curve — drag a slider, watch accuracy hold while params vanish
3. Surviving network graph — the 246 weights that matter, annotated
4. Compiled inference — sub-microsecond predictions in native C
5. GPT-2 at scale — same principle, 124M params, holds through 50% sparsity
6. The interpretability reveal — what the model actually learned, and the hand-coded replacement that beats it

## File Structure
```
sparse/
├── training/          # Model training (RNN, Transformer on FI-2010)
├── sparsify/          # Pruning pipeline (magnitude, sensitivity, iterative)
├── compiled/          # C compilation, benchmarks, Pareto frontier
├── sparse_compiler/   # General framework for any PyTorch model → C
├── data/fi2010/       # FI-2010 limit order book dataset
└── PITCH.md           # This file
```
