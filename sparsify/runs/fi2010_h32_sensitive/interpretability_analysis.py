#!/usr/bin/env python3
"""
Comprehensive interpretability analysis of sparse RNN on FI-2010 LOB data.
"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict

# Setup paths
ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "sparsify"))

from config import Config
from data_fi2010 import prepare_fi2010
from train_fi2010 import MicroRNN_MC, evaluate

DATA_DIR = ROOT / "data" / "fi2010"
OUT_DIR = Path(__file__).resolve().parent
MODEL_PATH = OUT_DIR / "model_sparse_final.pt"
MASK_PATH = OUT_DIR / "masks.pt"
DENSE_PATH = ROOT / "training" / "runs_fi2010" / "h32_k100_T100" / "model_best.pt"

# Feature names for FI-2010: 10 levels x 4 features
FEATURE_NAMES = []
for lvl in range(10):
    FEATURE_NAMES.extend([
        f"ask_p_{lvl}", f"ask_v_{lvl}", f"bid_p_{lvl}", f"bid_v_{lvl}"
    ])

FEATURE_TYPES = []
for lvl in range(10):
    FEATURE_TYPES.extend(["ask_price", "ask_vol", "bid_price", "bid_vol"])

CLASS_NAMES = ["Down", "Stationary", "Up"]

def load_model():
    config = Config(hidden_dim=32, n_layers=1, bias=False,
                    features=[f"lob_{i}" for i in range(40)], seq_len=100)
    model = MicroRNN_MC(config, n_classes=3)
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True, map_location="cpu"))
    model.eval()
    return model

def load_dense_model():
    config = Config(hidden_dim=32, n_layers=1, bias=False,
                    features=[f"lob_{i}" for i in range(40)], seq_len=100)
    model = MicroRNN_MC(config, n_classes=3)
    model.load_state_dict(torch.load(DENSE_PATH, weights_only=True, map_location="cpu"))
    model.eval()
    return model

def extract_weights(model):
    sd = model.state_dict()
    W_ih = sd["rnn.weight_ih_l0"].numpy()  # (32, 40)
    W_hh = sd["rnn.weight_hh_l0"].numpy()  # (32, 32)
    W_out = sd["output.weight"].numpy()     # (3, 32)
    return W_ih, W_hh, W_out

def get_active_units(W_hh):
    """Units that participate in any non-zero W_hh connection."""
    active_rows = set(np.where(np.any(W_hh != 0, axis=1))[0])
    active_cols = set(np.where(np.any(W_hh != 0, axis=0))[0])
    return sorted(active_rows | active_cols)

# ============================================================
# 1. NETWORK GRAPH ANALYSIS
# ============================================================
def analyze_network_graph(W_hh):
    print("\n" + "="*70)
    print("1. NETWORK GRAPH ANALYSIS")
    print("="*70)

    edges = []
    for i in range(32):
        for j in range(32):
            if W_hh[i, j] != 0:
                edges.append((j, i, W_hh[i, j]))  # (from, to, weight) — W_hh[i,j] means j->i

    print(f"\nTotal edges: {len(edges)}")

    # Node statistics
    in_degree = defaultdict(int)
    out_degree = defaultdict(int)
    self_loops = {}
    for src, dst, w in edges:
        if src == dst:
            self_loops[src] = w
        in_degree[dst] += 1
        out_degree[src] += 1

    active = get_active_units(W_hh)
    print(f"Active units: {active}")
    print(f"Self-loop units: {sorted(self_loops.keys())} ({len(self_loops)})")

    # Classify units
    classifications = {}
    for u in active:
        has_self = u in self_loops
        n_in = in_degree.get(u, 0)
        n_out = out_degree.get(u, 0)

        if has_self and n_in >= 3:
            role = "integrator+memory"
        elif has_self and n_in <= 2:
            role = "memory"
        elif n_in >= 3 and not has_self:
            role = "integrator"
        elif n_out >= 3 and n_in <= 1:
            role = "broadcaster"
        elif n_in <= 1 and n_out <= 1:
            role = "relay"
        else:
            role = "mixed"

        classifications[u] = {
            "role": role,
            "self_loop": self_loops.get(u, None),
            "in_degree": n_in,
            "out_degree": n_out,
        }
        sl_val = self_loops.get(u, None)
        sl_str = f"{sl_val:+.3f}" if sl_val is not None else "  -   "
        print(f"  Unit {u:2d}: in={n_in}, out={n_out}, self={sl_str} -> {role}")

    # Find chains and clusters
    print("\nEdge list (src -> dst, weight):")
    for src, dst, w in sorted(edges, key=lambda x: abs(x[2]), reverse=True):
        print(f"  {src:2d} -> {dst:2d}  w={w:+.3f}")

    return edges, classifications, self_loops

def plot_network_graph(W_hh, W_out, edges, classifications):
    """Plot the recurrent connectivity graph."""
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))

    active = get_active_units(W_hh)

    # Position nodes in a circle
    n = len(active)
    angles = np.linspace(0, 2*np.pi, n, endpoint=False)
    pos = {}
    for i, u in enumerate(active):
        pos[u] = (3 * np.cos(angles[i]), 3 * np.sin(angles[i]))

    # Color by output class influence
    unit_colors = {}
    for u in active:
        class_weights = W_out[:, u]
        dominant = np.argmax(np.abs(class_weights))
        if np.abs(class_weights[dominant]) < 0.05:
            unit_colors[u] = 'gray'
        elif dominant == 0:
            unit_colors[u] = '#e74c3c'  # red for down
        elif dominant == 1:
            unit_colors[u] = '#f39c12'  # orange for stationary
        else:
            unit_colors[u] = '#27ae60'  # green for up

    # Draw edges
    for src, dst, w in edges:
        if src == dst:
            continue
        if src not in pos or dst not in pos:
            continue
        x1, y1 = pos[src]
        x2, y2 = pos[dst]
        color = '#2980b9' if w > 0 else '#c0392b'
        alpha = min(1.0, abs(w) / 1.5)
        lw = max(0.5, abs(w) * 2)
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, alpha=alpha,
                                   connectionstyle="arc3,rad=0.15"))

    # Draw self-loops as circles
    for u, w in [(src, w) for src, dst, w in edges if src == dst]:
        if u not in pos:
            continue
        x, y = pos[u]
        angle = np.arctan2(y, x)
        dx, dy = 0.4 * np.cos(angle), 0.4 * np.sin(angle)
        circle = plt.Circle((x + dx, y + dy), 0.25, fill=False,
                           color='#2980b9' if w > 0 else '#c0392b',
                           lw=max(0.5, abs(w) * 2), alpha=0.7)
        ax.add_patch(circle)

    # Draw nodes
    for u in active:
        x, y = pos[u]
        size = 300 + classifications[u]["in_degree"] * 100 + classifications[u]["out_degree"] * 100
        marker = 's' if u in [k for k, v in classifications.items() if 'memory' in v['role']] else 'o'
        ax.scatter(x, y, s=size, c=unit_colors[u], marker=marker, edgecolors='black',
                  linewidth=1.5, zorder=5)
        ax.text(x, y, str(u), ha='center', va='center', fontsize=8, fontweight='bold', zorder=6)

    # Legend
    legend_patches = [
        mpatches.Patch(color='#e74c3c', label='Down-dominant'),
        mpatches.Patch(color='#f39c12', label='Stationary-dominant'),
        mpatches.Patch(color='#27ae60', label='Up-dominant'),
        mpatches.Patch(color='gray', label='Weak output'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='gray',
                   markersize=10, label='Memory (self-loop)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
                   markersize=10, label='No self-loop'),
    ]
    ax.legend(handles=legend_patches, loc='upper left', fontsize=9)
    ax.set_title("Sparse W_hh Connectivity Graph (42 edges, 32 hidden units)", fontsize=14)
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-4.5, 4.5)
    ax.set_aspect('equal')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(OUT_DIR / "network_graph.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved network_graph.png")


# ============================================================
# 2. W_ih ANALYSIS
# ============================================================
def analyze_wih(W_ih, W_hh):
    print("\n" + "="*70)
    print("2. W_ih (INPUT WEIGHTS) ANALYSIS")
    print("="*70)

    active = get_active_units(W_hh)

    print(f"\nPer-unit input analysis (active units only):")
    unit_specializations = {}

    for u in active:
        row = W_ih[u, :]  # (40,)
        top_k = 5
        top_idx = np.argsort(np.abs(row))[-top_k:][::-1]

        # Aggregate by feature type
        type_weights = {"ask_price": 0, "ask_vol": 0, "bid_price": 0, "bid_vol": 0}
        for i, name in enumerate(FEATURE_TYPES):
            type_weights[name] += abs(row[i])

        # Aggregate by level
        level_weights = [0.0] * 10
        for i in range(40):
            lvl = i // 4
            level_weights[lvl] += abs(row[i])

        dominant_type = max(type_weights, key=type_weights.get)
        dominant_level = np.argmax(level_weights)

        unit_specializations[u] = {
            "dominant_type": dominant_type,
            "dominant_level": dominant_level,
            "type_weights": type_weights,
            "level_weights": level_weights,
            "top_features": [(FEATURE_NAMES[i], row[i]) for i in top_idx],
            "total_input_weight": np.sum(np.abs(row)),
        }

        top_str = ", ".join([f"{FEATURE_NAMES[i]}={row[i]:+.3f}" for i in top_idx[:3]])
        print(f"  Unit {u:2d}: dominant={dominant_type} L{dominant_level} | {top_str}")

    # Aggregate: which feature types matter most across all active units
    print("\nFeature type importance (sum |W_ih| across active units):")
    agg_types = {"ask_price": 0, "ask_vol": 0, "bid_price": 0, "bid_vol": 0}
    for u in active:
        for t, w in unit_specializations[u]["type_weights"].items():
            agg_types[t] += w
    for t in sorted(agg_types, key=agg_types.get, reverse=True):
        print(f"  {t:12s}: {agg_types[t]:.3f}")

    print("\nLevel importance (sum |W_ih| across active units):")
    agg_levels = [0.0] * 10
    for u in active:
        for i, w in enumerate(unit_specializations[u]["level_weights"]):
            agg_levels[i] += w
    for i in range(10):
        bar = "#" * int(agg_levels[i] * 5)
        print(f"  Level {i}: {agg_levels[i]:6.3f} {bar}")

    return unit_specializations, agg_types, agg_levels

def plot_wih(W_ih, W_hh):
    active = get_active_units(W_hh)
    W_active = W_ih[active, :]

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # Heatmap of W_ih for active units
    ax = axes[0, 0]
    im = ax.imshow(W_active, aspect='auto', cmap='RdBu_r', vmin=-np.max(np.abs(W_active)),
                   vmax=np.max(np.abs(W_active)))
    ax.set_yticks(range(len(active)))
    ax.set_yticklabels([str(u) for u in active], fontsize=7)
    ax.set_xlabel("Input Feature Index")
    ax.set_ylabel("Hidden Unit")
    ax.set_title("W_ih for Active Hidden Units")
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Add vertical lines for level boundaries
    for i in range(1, 10):
        ax.axvline(i * 4 - 0.5, color='gray', lw=0.5, alpha=0.5)

    # Feature type importance
    ax = axes[0, 1]
    type_sums = {"ask_price": 0, "ask_vol": 0, "bid_price": 0, "bid_vol": 0}
    for u in active:
        for i, t in enumerate(FEATURE_TYPES):
            type_sums[t] += abs(W_ih[u, i])
    types = list(type_sums.keys())
    vals = [type_sums[t] for t in types]
    colors = ['#e74c3c', '#3498db', '#27ae60', '#f39c12']
    ax.bar(types, vals, color=colors)
    ax.set_title("Feature Type Importance (sum |W_ih|)")
    ax.set_ylabel("Sum of |weights|")

    # Level importance
    ax = axes[1, 0]
    level_sums = [0.0] * 10
    for u in active:
        for i in range(40):
            level_sums[i // 4] += abs(W_ih[u, i])
    ax.bar(range(10), level_sums, color='#2c3e50')
    ax.set_xlabel("LOB Level (0=best)")
    ax.set_ylabel("Sum of |weights|")
    ax.set_title("LOB Level Importance")
    ax.set_xticks(range(10))

    # Per-unit: price vs volume sensitivity
    ax = axes[1, 1]
    for u in active:
        price_w = sum(abs(W_ih[u, i]) for i in range(40) if FEATURE_TYPES[i].endswith("price"))
        vol_w = sum(abs(W_ih[u, i]) for i in range(40) if FEATURE_TYPES[i].endswith("vol"))
        color = '#e74c3c' if price_w > vol_w else '#3498db'
        ax.scatter(price_w, vol_w, s=80, c=color, edgecolors='black', lw=0.5)
        ax.annotate(str(u), (price_w, vol_w), fontsize=7, ha='center', va='bottom')
    maxv = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, maxv], [0, maxv], 'k--', alpha=0.3)
    ax.set_xlabel("Price sensitivity (sum |W_ih| for price features)")
    ax.set_ylabel("Volume sensitivity (sum |W_ih| for vol features)")
    ax.set_title("Unit Specialization: Price vs Volume")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "wih_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved wih_analysis.png")


# ============================================================
# 3. W_out ANALYSIS
# ============================================================
def analyze_wout(W_out, W_hh):
    print("\n" + "="*70)
    print("3. W_out (OUTPUT WEIGHTS) ANALYSIS")
    print("="*70)

    active = get_active_units(W_hh)

    for c in range(3):
        row = W_out[c, :]
        top_idx = np.argsort(np.abs(row))[-5:][::-1]
        top_str = ", ".join([f"h{i}={row[i]:+.3f}" for i in top_idx])
        print(f"\n  {CLASS_NAMES[c]:12s}: {top_str}")

        # Which active units contribute
        active_contrib = [(u, row[u]) for u in active if abs(row[u]) > 0.01]
        active_contrib.sort(key=lambda x: abs(x[1]), reverse=True)
        print(f"    Active contributors: {[(f'h{u}', f'{w:+.3f}') for u, w in active_contrib[:8]]}")

    # Class-specificity analysis
    print("\nClass specificity per active unit:")
    for u in active:
        weights = W_out[:, u]
        if np.max(np.abs(weights)) < 0.01:
            print(f"  Unit {u:2d}: INACTIVE in output")
            continue
        dominant = np.argmax(np.abs(weights))
        specificity = np.abs(weights[dominant]) / (np.sum(np.abs(weights)) + 1e-8)
        sign = "+" if weights[dominant] > 0 else "-"
        print(f"  Unit {u:2d}: D={weights[0]:+.3f} S={weights[1]:+.3f} U={weights[2]:+.3f} "
              f"-> {CLASS_NAMES[dominant]}({sign}) spec={specificity:.2f}")

    return None

def plot_wout(W_out, W_hh):
    active = get_active_units(W_hh)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Grouped bar chart
    ax = axes[0]
    x = np.arange(len(active))
    width = 0.25
    colors = ['#e74c3c', '#f39c12', '#27ae60']
    for c in range(3):
        vals = [W_out[c, u] for u in active]
        ax.bar(x + c * width, vals, width, label=CLASS_NAMES[c], color=colors[c], alpha=0.8)
    ax.set_xticks(x + width)
    ax.set_xticklabels([str(u) for u in active], fontsize=7)
    ax.set_xlabel("Hidden Unit")
    ax.set_ylabel("Output Weight")
    ax.set_title("W_out per Active Hidden Unit")
    ax.legend()
    ax.axhline(0, color='black', lw=0.5)

    # Heatmap
    ax = axes[1]
    W_active_out = W_out[:, active]
    im = ax.imshow(W_active_out, aspect='auto', cmap='RdBu_r',
                   vmin=-np.max(np.abs(W_active_out)), vmax=np.max(np.abs(W_active_out)))
    ax.set_yticks(range(3))
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xticks(range(len(active)))
    ax.set_xticklabels([str(u) for u in active], fontsize=7)
    ax.set_xlabel("Hidden Unit")
    ax.set_title("W_out Heatmap")
    plt.colorbar(im, ax=ax, shrink=0.8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "wout_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved wout_analysis.png")


# ============================================================
# 4. CIRCUIT TRACING
# ============================================================
def trace_circuits(W_ih, W_hh, W_out):
    print("\n" + "="*70)
    print("4. END-TO-END CIRCUIT TRACING")
    print("="*70)

    active = get_active_units(W_hh)
    circuits = {}

    for c in range(3):
        print(f"\n{'─'*50}")
        print(f"  {CLASS_NAMES[c].upper()} CIRCUIT")
        print(f"{'─'*50}")

        # Step 1: Which hidden units drive this class?
        w_out = W_out[c, :]
        contributors = [(u, w_out[u]) for u in active if abs(w_out[u]) > 0.02]
        contributors.sort(key=lambda x: abs(x[1]), reverse=True)

        print(f"\n  Output layer contributors:")
        for u, w in contributors:
            print(f"    h{u} -> class {CLASS_NAMES[c]}: w={w:+.3f}")

        # Step 2: For each contributor, what feeds it in W_hh?
        circuit_info = []
        for u, w_out_val in contributors[:5]:
            # W_hh inputs to u
            hh_inputs = [(j, W_hh[u, j]) for j in range(32) if W_hh[u, j] != 0 and j != u]
            self_loop = W_hh[u, u] if W_hh[u, u] != 0 else None

            # W_ih: top input features
            ih_row = W_ih[u, :]
            top_feat_idx = np.argsort(np.abs(ih_row))[-5:][::-1]
            top_feats = [(FEATURE_NAMES[i], ih_row[i]) for i in top_feat_idx if abs(ih_row[i]) > 0.01]

            print(f"\n    h{u} (out_w={w_out_val:+.3f}):")
            if self_loop:
                print(f"      Self-loop: {self_loop:+.3f} (decay={self_loop:.3f})")
            print(f"      W_hh inputs: {[(f'h{j}', f'{w:+.3f}') for j, w in hh_inputs]}")
            print(f"      Top input features: {top_feats[:5]}")

            # Step 3: For W_hh inputs, what are THEIR input features?
            for j, w_hh_val in hh_inputs[:3]:
                ih_j = W_ih[j, :]
                top_j = np.argsort(np.abs(ih_j))[-3:][::-1]
                feats_j = [(FEATURE_NAMES[k], ih_j[k]) for k in top_j if abs(ih_j[k]) > 0.01]
                if feats_j:
                    print(f"        h{j} (hh_w={w_hh_val:+.3f}) <- features: {feats_j[:3]}")

            circuit_info.append({
                "unit": u,
                "w_out": w_out_val,
                "self_loop": self_loop,
                "hh_inputs": hh_inputs,
                "top_feats": top_feats,
            })

        circuits[CLASS_NAMES[c]] = circuit_info

    return circuits


# ============================================================
# 5. ACTIVATION ANALYSIS
# ============================================================
def run_activation_analysis(model, test_loader, W_hh):
    print("\n" + "="*70)
    print("5. ACTIVATION ANALYSIS ON REAL DATA")
    print("="*70)

    active = get_active_units(W_hh)
    device = next(model.parameters()).device

    # Collect activations using hooks
    all_hidden = []
    all_labels = []
    all_preds = []

    # We need to extract hidden states at each timestep
    # For RNN: h_t = relu(W_ih @ x_t + W_hh @ h_{t-1})
    # The RNN output gives us all hidden states

    n_samples = 0
    max_samples = 5000

    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            out, _ = model.rnn(X)  # (B, T, H)
            logits = model.output(out[:, -1, :])
            preds = logits.argmax(dim=1)

            all_hidden.append(out.cpu().numpy())
            all_labels.append(y.numpy())
            all_preds.append(preds.cpu().numpy())
            n_samples += len(y)
            if n_samples >= max_samples:
                break

    hidden = np.concatenate(all_hidden, axis=0)[:max_samples]  # (N, T, H)
    labels = np.concatenate(all_labels)[:max_samples]
    preds = np.concatenate(all_preds)[:max_samples]

    correct = preds == labels
    print(f"Collected {len(labels)} samples, accuracy: {correct.mean():.1%}")

    # Per-unit activation statistics
    print(f"\nPer-unit activation statistics (final timestep):")
    final_h = hidden[:, -1, :]  # (N, H)
    unit_stats = {}
    for u in active:
        vals = final_h[:, u]
        unit_stats[u] = {
            "mean": vals.mean(),
            "std": vals.std(),
            "frac_active": (vals > 0).mean(),
            "max": vals.max(),
            "p95": np.percentile(vals, 95),
        }
        print(f"  Unit {u:2d}: mean={vals.mean():.4f} std={vals.std():.4f} "
              f"active={100*(vals>0).mean():.0f}% max={vals.max():.3f}")

    # Per-class activation differences
    print(f"\nPer-class mean activation (final timestep):")
    for c in range(3):
        mask = labels == c
        if mask.sum() == 0:
            continue
        class_h = final_h[mask, :]
        top_units = np.argsort(class_h.mean(axis=0))[-5:][::-1]
        print(f"  {CLASS_NAMES[c]:12s} (n={mask.sum()}): "
              f"top active = {[(f'h{u}', f'{class_h[:, u].mean():.3f}') for u in top_units if u in active]}")

    # Correct vs incorrect
    print(f"\nCorrect vs Incorrect (mean activation difference):")
    for u in active:
        correct_mean = final_h[correct, u].mean()
        incorrect_mean = final_h[~correct, u].mean()
        diff = correct_mean - incorrect_mean
        if abs(diff) > 0.01:
            print(f"  Unit {u:2d}: correct={correct_mean:.4f} incorrect={incorrect_mean:.4f} diff={diff:+.4f}")

    return hidden, labels, preds, correct, unit_stats

def plot_activations(hidden, labels, preds, correct, W_hh):
    active = get_active_units(W_hh)

    fig, axes = plt.subplots(3, 2, figsize=(16, 16))

    # 1. Mean activation heatmap by class (final timestep)
    ax = axes[0, 0]
    final_h = hidden[:, -1, :]
    class_means = np.zeros((3, len(active)))
    for c in range(3):
        mask = labels == c
        if mask.sum() > 0:
            class_means[c] = final_h[mask][:, active].mean(axis=0)
    im = ax.imshow(class_means, aspect='auto', cmap='viridis')
    ax.set_yticks(range(3))
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xticks(range(len(active)))
    ax.set_xticklabels([str(u) for u in active], fontsize=7)
    ax.set_xlabel("Hidden Unit")
    ax.set_title("Mean Activation by Class (final timestep)")
    plt.colorbar(im, ax=ax, shrink=0.8)

    # 2. Temporal dynamics for key units (sample sequences)
    ax = axes[0, 1]
    key_units = active[:min(6, len(active))]
    # Pick one sample from each class
    for c in range(3):
        idx = np.where((labels == c) & (preds == c))[0]
        if len(idx) == 0:
            continue
        sample_idx = idx[0]
        for u_idx, u in enumerate(key_units[:3]):
            ax.plot(range(100), hidden[sample_idx, :, u],
                   label=f"{CLASS_NAMES[c]}/h{u}" if c == 0 else None,
                   color=f"C{u_idx}", alpha=0.4 + 0.2 * c, linestyle=['-', '--', ':'][c])
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Activation")
    ax.set_title("Temporal Dynamics (sample per class)")
    ax.legend(fontsize=7, ncol=2)

    # 3. Fraction of time each unit is active
    ax = axes[1, 0]
    frac_active = (hidden[:, :, active] > 0).mean(axis=(0, 1))
    ax.bar(range(len(active)), frac_active, color='#2c3e50')
    ax.set_xticks(range(len(active)))
    ax.set_xticklabels([str(u) for u in active], fontsize=7)
    ax.set_xlabel("Hidden Unit")
    ax.set_ylabel("Fraction Active")
    ax.set_title("Unit Activity Rate (across all timesteps)")

    # 4. Correct vs incorrect activation difference
    ax = axes[1, 1]
    correct_h = final_h[preds == labels][:, active].mean(axis=0)
    incorrect_h = final_h[preds != labels][:, active].mean(axis=0)
    diff = correct_h - incorrect_h
    colors_diff = ['#27ae60' if d > 0 else '#e74c3c' for d in diff]
    ax.bar(range(len(active)), diff, color=colors_diff)
    ax.set_xticks(range(len(active)))
    ax.set_xticklabels([str(u) for u in active], fontsize=7)
    ax.set_xlabel("Hidden Unit")
    ax.set_ylabel("Activation Difference (correct - incorrect)")
    ax.set_title("Correct vs Incorrect Classification")
    ax.axhline(0, color='black', lw=0.5)

    # 5. Activation distribution per class for top discriminative units
    ax = axes[2, 0]
    # Find most discriminative unit
    class_var = np.var(class_means, axis=0)
    top_discrim = active[np.argmax(class_var)]
    for c in range(3):
        mask = labels == c
        if mask.sum() > 0:
            vals = final_h[mask, top_discrim]
            ax.hist(vals, bins=50, alpha=0.5, label=CLASS_NAMES[c],
                   color=['#e74c3c', '#f39c12', '#27ae60'][c], density=True)
    ax.set_xlabel(f"Activation of Unit {top_discrim}")
    ax.set_ylabel("Density")
    ax.set_title(f"Most Discriminative Unit (h{top_discrim})")
    ax.legend()

    # 6. Temporal mean activation evolution
    ax = axes[2, 1]
    for u_idx, u in enumerate(active[:8]):
        mean_over_time = hidden[:, :, u].mean(axis=0)  # (T,)
        ax.plot(range(100), mean_over_time, label=f"h{u}", alpha=0.8)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Mean Activation")
    ax.set_title("Mean Activation Over Time (all samples)")
    ax.legend(fontsize=7, ncol=2)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "activation_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved activation_analysis.png")


# ============================================================
# 6. HYPOTHESIS TESTING
# ============================================================
def test_hypotheses(model, test_loader, W_ih, W_hh, W_out):
    print("\n" + "="*70)
    print("6. HYPOTHESIS GENERATION & TESTING")
    print("="*70)

    active = get_active_units(W_hh)
    device = next(model.parameters()).device

    # Collect data and activations
    all_X = []
    all_hidden = []
    all_labels = []
    max_samples = 3000

    with torch.no_grad():
        n = 0
        for X, y in test_loader:
            X_d = X.to(device)
            out, _ = model.rnn(X_d)
            all_X.append(X.numpy())
            all_hidden.append(out.cpu().numpy())
            all_labels.append(y.numpy())
            n += len(y)
            if n >= max_samples:
                break

    X_data = np.concatenate(all_X)[:max_samples]      # (N, T, 40)
    hidden = np.concatenate(all_hidden)[:max_samples]  # (N, T, H)
    labels = np.concatenate(all_labels)[:max_samples]

    # ── Hypothesis 1: Self-loop units act as exponential moving averages ──
    print("\n--- Hypothesis 1: Self-loop units act as EMAs ---")
    self_loop_units = [(u, W_hh[u, u]) for u in active if W_hh[u, u] != 0]

    ema_correlations = {}
    for u, decay in self_loop_units:
        # The self-loop weight acts like a decay factor
        # An EMA with alpha = (1-decay) would be: ema_t = decay * ema_{t-1} + (1-decay) * input_t
        # Compute what a pure EMA of the unit's input would look like
        input_signal = X_data @ W_ih[u, :]  # (N, T) — raw input to unit u

        # Compute actual activation trajectory
        actual = hidden[:, :, u]  # (N, T)

        # Compute EMA of input signal
        alpha = 1 - abs(decay)
        ema = np.zeros_like(input_signal)
        ema[:, 0] = input_signal[:, 0]
        for t in range(1, 100):
            ema[:, t] = (1 - alpha) * ema[:, t-1] + alpha * input_signal[:, t]

        # Correlation between actual and EMA
        # Use final timestep correlations across samples
        from scipy.stats import pearsonr
        corr_final, p_final = pearsonr(actual[:, -1], ema[:, -1])

        # Also temporal correlation for random sample
        corr_temp, p_temp = pearsonr(actual[0, :], ema[0, :])

        ema_correlations[u] = {"corr_final": corr_final, "corr_temporal": corr_temp, "decay": decay}
        print(f"  Unit {u:2d} (decay={decay:.3f}): "
              f"corr_final={corr_final:.3f} (p={p_final:.1e}), "
              f"corr_temporal={corr_temp:.3f}")

    # ── Hypothesis 2: Model uses bid-ask spread ──
    print("\n--- Hypothesis 2: Spread-sensitive units ---")
    # Compute bid-ask spread at level 0 (best quotes)
    # Feature indices: ask_p_0=0, bid_p_0=2
    spread = X_data[:, :, 0] - X_data[:, :, 2]  # ask - bid, normalized

    for u in active:
        act = hidden[:, :, u]
        # Correlation between spread and activation
        corr_vals = []
        for t in [49, 74, 99]:  # middle, late, final
            c, _ = pearsonr(spread[:, t], act[:, t])
            corr_vals.append(c)
        mean_corr = np.mean(np.abs(corr_vals))
        if mean_corr > 0.1:
            print(f"  Unit {u:2d}: spread correlation = {corr_vals} (mean |r|={mean_corr:.3f})")

    # ── Hypothesis 3: Volume imbalance detection ──
    print("\n--- Hypothesis 3: Volume imbalance detection ---")
    # Volume imbalance at best level: (bid_vol - ask_vol) / (bid_vol + ask_vol)
    ask_vol_0 = X_data[:, :, 1]   # ask_v_0
    bid_vol_0 = X_data[:, :, 3]   # bid_v_0
    # Since data is normalized, we can still compute relative difference
    vol_imbalance = bid_vol_0 - ask_vol_0

    for u in active:
        act = hidden[:, -1, u]
        imb = vol_imbalance[:, -1]
        corr, p = pearsonr(act, imb)
        if abs(corr) > 0.1:
            print(f"  Unit {u:2d}: vol_imbalance corr = {corr:.3f} (p={p:.1e})")

    # ── Hypothesis 4: Price momentum detection ──
    print("\n--- Hypothesis 4: Price momentum / trend detection ---")
    # Mid-price proxy: (ask_p_0 + bid_p_0) / 2
    mid_price = (X_data[:, :, 0] + X_data[:, :, 2]) / 2
    # Momentum: change over last N steps
    for lookback in [5, 20, 50]:
        momentum = mid_price[:, -1] - mid_price[:, -1-lookback]
        for u in active:
            act = hidden[:, -1, u]
            corr, p = pearsonr(act, momentum)
            if abs(corr) > 0.15:
                print(f"  Unit {u:2d}: momentum_{lookback} corr = {corr:.3f} (p={p:.1e})")

    # ── Hypothesis 5: Depth-weighted features ──
    print("\n--- Hypothesis 5: Deeper LOB levels matter for specific units ---")
    for u in active:
        deep_w = sum(abs(W_ih[u, i]) for i in range(20, 40))  # levels 5-9
        shallow_w = sum(abs(W_ih[u, i]) for i in range(0, 20))  # levels 0-4
        total = deep_w + shallow_w
        if total > 0.1 and deep_w / total > 0.55:
            print(f"  Unit {u:2d}: deep_frac={deep_w/total:.2f} "
                  f"(deep={deep_w:.3f}, shallow={shallow_w:.3f})")

    # ── Hypothesis 6: Hub unit 21 is the key integrator ──
    print("\n--- Hypothesis 6: Unit 21 as central hub ---")
    # Count connections
    u21_out = [(i, W_hh[i, 21]) for i in range(32) if W_hh[i, 21] != 0]
    u21_in = [(j, W_hh[21, j]) for j in range(32) if W_hh[21, j] != 0]
    print(f"  Unit 21 feeds INTO: {[(f'h{i}', f'{w:+.3f}') for i, w in u21_out]}")
    print(f"  Unit 21 receives FROM: {[(f'h{j}', f'{w:+.3f}') for j, w in u21_in]}")
    print(f"  Output weights: D={W_out[0,21]:+.3f} S={W_out[1,21]:+.3f} U={W_out[2,21]:+.3f}")

    # Ablation: zero out unit 21 and measure accuracy drop
    print("\n  Ablation test (zero unit 21 at output):")
    original_out = W_out.copy()

    return ema_correlations

def plot_hypotheses(model, test_loader, W_ih, W_hh, W_out):
    active = get_active_units(W_hh)
    device = next(model.parameters()).device

    all_X, all_hidden, all_labels = [], [], []
    with torch.no_grad():
        n = 0
        for X, y in test_loader:
            out, _ = model.rnn(X.to(device))
            all_X.append(X.numpy())
            all_hidden.append(out.cpu().numpy())
            all_labels.append(y.numpy())
            n += len(y)
            if n >= 3000:
                break

    X_data = np.concatenate(all_X)[:3000]
    hidden = np.concatenate(all_hidden)[:3000]
    labels = np.concatenate(all_labels)[:3000]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 1. EMA comparison for a self-loop unit
    self_loop_units = [(u, W_hh[u, u]) for u in active if W_hh[u, u] != 0]
    if self_loop_units:
        ax = axes[0, 0]
        u, decay = self_loop_units[0]
        sample = 0
        input_signal = X_data[sample] @ W_ih[u, :]  # (T,)
        actual = hidden[sample, :, u]
        alpha = 1 - abs(decay)
        ema = np.zeros(100)
        ema[0] = input_signal[0]
        for t in range(1, 100):
            ema[t] = (1-alpha)*ema[t-1] + alpha*input_signal[t]
        ax.plot(input_signal, label="Raw input", alpha=0.5)
        ax.plot(actual, label=f"Actual h{u}", lw=2)
        ax.plot(ema, label=f"EMA (decay={decay:.2f})", lw=2, ls='--')
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Value")
        ax.set_title(f"Unit {u}: EMA vs Actual Activation")
        ax.legend()

    # 2. Volume imbalance correlation
    ax = axes[0, 1]
    ask_vol_0 = X_data[:, -1, 1]
    bid_vol_0 = X_data[:, -1, 3]
    vol_imb = bid_vol_0 - ask_vol_0
    # Find best correlated unit
    best_corr = 0
    best_u = active[0]
    for u in active:
        from scipy.stats import pearsonr
        c, _ = pearsonr(hidden[:, -1, u], vol_imb)
        if abs(c) > abs(best_corr):
            best_corr = c
            best_u = u
    ax.scatter(vol_imb, hidden[:, -1, best_u], alpha=0.1, s=5, c=labels, cmap='RdYlGn')
    ax.set_xlabel("Volume Imbalance (bid_vol - ask_vol, level 0)")
    ax.set_ylabel(f"h{best_u} activation")
    ax.set_title(f"Unit {best_u} vs Volume Imbalance (r={best_corr:.3f})")

    # 3. Class separation in hidden space (2D PCA)
    ax = axes[1, 0]
    from sklearn.decomposition import PCA
    final_h = hidden[:, -1, :][:, active]
    pca = PCA(n_components=2)
    proj = pca.fit_transform(final_h)
    colors = ['#e74c3c', '#f39c12', '#27ae60']
    for c in range(3):
        mask = labels == c
        ax.scatter(proj[mask, 0], proj[mask, 1], alpha=0.2, s=5,
                  c=colors[c], label=CLASS_NAMES[c])
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.set_title("Hidden State PCA (final timestep)")
    ax.legend(markerscale=5)

    # 4. Mid-price momentum vs prediction
    ax = axes[1, 1]
    mid_price = (X_data[:, :, 0] + X_data[:, :, 2]) / 2
    momentum_20 = mid_price[:, -1] - mid_price[:, -21]
    for c in range(3):
        mask = labels == c
        ax.hist(momentum_20[mask], bins=50, alpha=0.5, label=CLASS_NAMES[c],
               color=colors[c], density=True)
    ax.set_xlabel("Mid-price momentum (20-step)")
    ax.set_ylabel("Density")
    ax.set_title("Price Momentum Distribution by Class")
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUT_DIR / "hypothesis_tests.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved hypothesis_tests.png")


# ============================================================
# 7. ABLATION STUDY
# ============================================================
def run_ablation(model, test_loader, W_hh, criterion):
    print("\n" + "="*70)
    print("ABLATION STUDY: Per-unit importance")
    print("="*70)

    active = get_active_units(W_hh)
    device = next(model.parameters()).device

    # Baseline accuracy
    baseline = evaluate(model, test_loader, criterion, device)
    print(f"Baseline test accuracy: {baseline['acc']:.4f}")

    # Zero out each active unit's output and measure accuracy drop
    ablation_results = {}
    original_weight = model.output.weight.data.clone()

    for u in active:
        model.output.weight.data[:, u] = 0.0
        result = evaluate(model, test_loader, criterion, device)
        drop = baseline['acc'] - result['acc']
        ablation_results[u] = {"acc": result['acc'], "drop": drop}
        model.output.weight.data = original_weight.clone()
        if abs(drop) > 0.001:
            print(f"  Ablate h{u:2d}: acc={result['acc']:.4f} (drop={drop:+.4f})")

    # Also ablate groups
    print("\nGroup ablations:")
    self_loop_units = [u for u in active if W_hh[u, u] != 0]
    non_self = [u for u in active if W_hh[u, u] == 0]

    for label, units in [("self-loop units", self_loop_units), ("non-self-loop", non_self)]:
        for u in units:
            model.output.weight.data[:, u] = 0.0
        result = evaluate(model, test_loader, criterion, device)
        drop = baseline['acc'] - result['acc']
        print(f"  Ablate {label} ({len(units)} units): acc={result['acc']:.4f} (drop={drop:+.4f})")
        model.output.weight.data = original_weight.clone()

    return ablation_results

def plot_ablation(ablation_results, W_hh):
    active = get_active_units(W_hh)
    units_sorted = sorted(ablation_results.keys(), key=lambda u: ablation_results[u]["drop"], reverse=True)

    fig, ax = plt.subplots(figsize=(12, 5))
    drops = [ablation_results[u]["drop"] for u in units_sorted]
    colors = ['#e74c3c' if d > 0.005 else '#f39c12' if d > 0 else '#27ae60' for d in drops]
    ax.bar(range(len(units_sorted)), drops, color=colors)
    ax.set_xticks(range(len(units_sorted)))
    ax.set_xticklabels([str(u) for u in units_sorted], fontsize=8)
    ax.set_xlabel("Hidden Unit (sorted by importance)")
    ax.set_ylabel("Accuracy Drop when Ablated")
    ax.set_title("Per-Unit Ablation Study")
    ax.axhline(0, color='black', lw=0.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ablation_study.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved ablation_study.png")


# ============================================================
# MAIN
# ============================================================
def main():
    print("Loading model and data...")
    model = load_model()
    W_ih, W_hh, W_out = extract_weights(model)

    print(f"W_ih shape: {W_ih.shape}")
    print(f"W_hh shape: {W_hh.shape}")
    print(f"W_out shape: {W_out.shape}")
    print(f"W_hh non-zero: {np.count_nonzero(W_hh)}")

    # Load data
    train_ld, val_ld, test_ld, info = prepare_fi2010(
        DATA_DIR, horizon=100, T=100, batch_size=256, n_features=40,
    )

    criterion = nn.CrossEntropyLoss()

    # 1. Network graph
    edges, classifications, self_loops = analyze_network_graph(W_hh)
    plot_network_graph(W_hh, W_out, edges, classifications)

    # 2. W_ih analysis
    unit_specs, agg_types, agg_levels = analyze_wih(W_ih, W_hh)
    plot_wih(W_ih, W_hh)

    # 3. W_out analysis
    analyze_wout(W_out, W_hh)
    plot_wout(W_out, W_hh)

    # 4. Circuit tracing
    circuits = trace_circuits(W_ih, W_hh, W_out)

    # 5. Activation analysis
    hidden, labels, preds, correct, unit_stats = run_activation_analysis(model, test_ld, W_hh)
    plot_activations(hidden, labels, preds, correct, W_hh)

    # 6. Hypothesis testing
    ema_correlations = test_hypotheses(model, test_ld, W_ih, W_hh, W_out)
    plot_hypotheses(model, test_ld, W_ih, W_hh, W_out)

    # 7. Ablation
    ablation_results = run_ablation(model, test_ld, W_hh, criterion)
    plot_ablation(ablation_results, W_hh)

    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)

    # Return all results for report generation
    return {
        "W_ih": W_ih, "W_hh": W_hh, "W_out": W_out,
        "edges": edges, "classifications": classifications,
        "self_loops": self_loops, "unit_specs": unit_specs,
        "agg_types": agg_types, "agg_levels": agg_levels,
        "circuits": circuits, "hidden": hidden,
        "labels": labels, "preds": preds, "correct": correct,
        "unit_stats": unit_stats, "ema_correlations": ema_correlations,
        "ablation_results": ablation_results,
    }


if __name__ == "__main__":
    main()
