"""
Base class and implementations for model sparsification.

A Sparsifier wraps a model with persistent binary masks and provides
a step() method that the training loop calls after each optimizer step.
The sparsifier decides when and what to prune.
"""
import abc
from typing import Dict, List, Optional

import torch
import torch.nn as nn


class Sparsifier(abc.ABC):
    """
    Base class for sparsification strategies.

    Wraps a model's weight tensors with binary masks. After each optimizer
    step, call step() to potentially prune more weights. Masks are enforced
    after every step so pruned weights stay zero.

    Args:
        model: the model to sparsify (modified in-place)
        target_sparsity: fraction of *prunable* weights to be zero
        target_layers: list of layer name substrings to prune. If None, all
            layers are prunable. E.g. ["weight_hh"] targets only the recurrent
            matrix. A layer is prunable if any element in target_layers is a
            substring of its name.
    """

    def __init__(self, model: nn.Module, target_sparsity: float = 0.9,
                 target_layers: Optional[List[str]] = None):
        self.model = model
        self.target_sparsity = target_sparsity
        self.target_layers = target_layers
        self.global_step = 0

        # Build masks for ALL layers (for gradient masking on frozen pruned weights)
        # but only layers matching target_layers are prunable
        self.masks: Dict[str, torch.Tensor] = {}
        self._prunable: Dict[str, bool] = {}
        for name, param in model.named_parameters():
            self.masks[name] = torch.ones_like(param.data)
            self._prunable[name] = self._is_prunable(name)

    def _is_prunable(self, name: str) -> bool:
        if self.target_layers is None:
            return True
        return any(pattern in name for pattern in self.target_layers)

    def apply_masks(self):
        """Zero out pruned weights. Call after optimizer.step()."""
        for name, param in self.model.named_parameters():
            if name in self.masks:
                param.data.mul_(self.masks[name])

    def apply_mask_to_grads(self):
        """Zero out gradients for pruned weights. Call before optimizer.step()."""
        for name, param in self.model.named_parameters():
            if name in self.masks and param.grad is not None:
                param.grad.mul_(self.masks[name])

    def sparsity(self) -> float:
        """Fraction of *prunable* weights that are zero."""
        total = 0
        pruned = 0
        for name, mask in self.masks.items():
            if self._prunable[name]:
                total += mask.numel()
                pruned += (mask == 0).sum().item()
        return pruned / max(total, 1)

    def sparsity_overall(self) -> float:
        """Fraction of *all* weights that are zero (including non-prunable)."""
        total = 0
        pruned = 0
        for mask in self.masks.values():
            total += mask.numel()
            pruned += (mask == 0).sum().item()
        return pruned / max(total, 1)

    def sparsity_per_layer(self) -> Dict[str, float]:
        """Sparsity fraction per named parameter."""
        result = {}
        for name, mask in self.masks.items():
            n = mask.numel()
            z = (mask == 0).sum().item()
            result[name] = z / max(n, 1)
        return result

    def n_active(self) -> int:
        """Number of non-zero (active) weights across prunable layers."""
        return sum(int(m.sum().item()) for name, m in self.masks.items()
                   if self._prunable[name])

    def n_total(self) -> int:
        """Total weights in prunable layers."""
        return sum(m.numel() for name, m in self.masks.items()
                   if self._prunable[name])

    def n_active_all(self) -> int:
        """Active weights across ALL layers."""
        return sum(int(m.sum().item()) for m in self.masks.values())

    def n_total_all(self) -> int:
        """Total weights across ALL layers."""
        return sum(m.numel() for m in self.masks.values())

    def prunable_layers(self) -> List[str]:
        return [name for name, p in self._prunable.items() if p]

    @abc.abstractmethod
    def step(self):
        """
        Called after each training step (after optimizer.step() and apply_masks()).
        Implementations decide whether to prune on this step.
        Must update self.masks if pruning.
        """
        ...

    @abc.abstractmethod
    def should_stop_pruning(self) -> bool:
        """Return True if the pruning schedule is complete."""
        ...


class MagnitudePruner(Sparsifier):
    """
    Gradual magnitude pruning.

    Every `prune_every` steps, removes `prune_count` weights from prunable
    layers (the smallest magnitude). Stops when target_sparsity is reached
    on prunable layers, then continues training to recover performance.
    """

    def __init__(self, model: nn.Module, target_sparsity: float = 0.9,
                 prune_every: int = 100, prune_count: int = 1,
                 target_layers: Optional[List[str]] = None):
        super().__init__(model, target_sparsity, target_layers)
        self.prune_every = prune_every
        self.prune_count = prune_count
        self._pruning_done = False

    def step(self):
        self.global_step += 1

        if self._pruning_done:
            return

        if self.global_step % self.prune_every != 0:
            return

        if self.sparsity() >= self.target_sparsity:
            self._pruning_done = True
            return

        # Collect active weight magnitudes from PRUNABLE layers only
        candidates = []
        for name, param in self.model.named_parameters():
            if not self._prunable.get(name, False):
                continue
            mask = self.masks[name]
            active = mask.bool()
            if active.sum() == 0:
                continue
            magnitudes = param.data.abs()
            magnitudes = magnitudes.where(active, torch.tensor(float("inf"), device=magnitudes.device))
            candidates.append((name, magnitudes))

        if not candidates:
            self._pruning_done = True
            return

        all_mags = torch.cat([m.flatten() for _, m in candidates])
        n_to_prune = min(self.prune_count, int((all_mags < float("inf")).sum().item()))
        if n_to_prune == 0:
            self._pruning_done = True
            return

        threshold = torch.topk(all_mags, n_to_prune, largest=False).values[-1]

        for name, magnitudes in candidates:
            prune_here = magnitudes <= threshold
            self.masks[name][prune_here] = 0

        if self.sparsity() >= self.target_sparsity:
            self._pruning_done = True

    def should_stop_pruning(self) -> bool:
        return self._pruning_done


class SensitivityPruner(Sparsifier):
    """
    Sensitivity-aware magnitude pruning.

    Like MagnitudePruner, but before committing to removing a weight, runs a
    forward pass on a validation batch to check if the loss spikes. If removing
    the smallest-magnitude weight causes loss to increase by more than
    `loss_threshold` (relative), it skips that weight and tries the next
    smallest, and so on up to `max_candidates` attempts.

    This avoids catastrophic drops from removing structurally critical weights
    that happen to have small magnitude.

    Args:
        model: model to sparsify
        target_sparsity: target fraction of prunable weights to zero
        prune_every: steps between prune attempts
        prune_count: weights to prune per attempt
        target_layers: layer name patterns to prune
        loss_threshold: max relative loss increase to accept a prune
            (e.g. 0.05 = accept up to 5% loss increase)
        max_candidates: how many candidates to try before giving up
        val_batch: (X, y) tuple for sensitivity check — set via set_val_batch()
        criterion: loss function for evaluation
    """

    def __init__(self, model: nn.Module, target_sparsity: float = 0.9,
                 prune_every: int = 100, prune_count: int = 1,
                 target_layers: Optional[List[str]] = None,
                 loss_threshold: float = 0.05,
                 max_candidates: int = 50,
                 criterion: Optional[nn.Module] = None):
        super().__init__(model, target_sparsity, target_layers)
        self.prune_every = prune_every
        self.prune_count = prune_count
        self.loss_threshold = loss_threshold
        self.max_candidates = max_candidates
        self.criterion = criterion or nn.CrossEntropyLoss()
        self._pruning_done = False
        self._val_batch = None
        self._baseline_loss = None
        self._skipped = set()  # indices we've permanently skipped

    def set_val_batch(self, X: torch.Tensor, y: torch.Tensor):
        """Set the mini-batch used for sensitivity checks."""
        self._val_batch = (X, y)
        self._baseline_loss = None  # reset

    def _eval_loss(self) -> float:
        """Forward pass on val batch, return loss."""
        if self._val_batch is None:
            raise RuntimeError("Call set_val_batch() before pruning")
        X, y = self._val_batch
        device = next(self.model.parameters()).device
        X, y = X.to(device), y.to(device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(X)
            loss = self.criterion(logits, y).item()
        self.model.train()
        return loss

    def _get_sorted_candidates(self):
        """Get all active prunable weights sorted by magnitude (ascending)."""
        candidates = []
        for name, param in self.model.named_parameters():
            if not self._prunable.get(name, False):
                continue
            mask = self.masks[name]
            active = mask.bool()
            if active.sum() == 0:
                continue
            # Get indices and magnitudes of active weights
            flat_mask = active.flatten()
            flat_mags = param.data.abs().flatten()
            for idx in torch.where(flat_mask)[0]:
                candidates.append((name, idx.item(), flat_mags[idx].item()))

        # Sort by magnitude ascending
        candidates.sort(key=lambda x: x[2])
        return candidates

    def step(self):
        self.global_step += 1

        if self._pruning_done:
            return

        if self.global_step % self.prune_every != 0:
            return

        if self.sparsity() >= self.target_sparsity:
            self._pruning_done = True
            return

        # Get current baseline loss
        self._baseline_loss = self._eval_loss()

        candidates = self._get_sorted_candidates()
        if not candidates:
            self._pruning_done = True
            return

        pruned_this_step = 0
        tried = 0

        for name, flat_idx, mag in candidates:
            if pruned_this_step >= self.prune_count:
                break
            if tried >= self.max_candidates:
                break

            # Skip previously rejected candidates
            key = (name, flat_idx)
            if key in self._skipped:
                continue

            tried += 1

            # Temporarily zero out this weight
            mask = self.masks[name]
            shape = mask.shape
            flat_mask = mask.flatten()
            param = dict(self.model.named_parameters())[name]
            flat_param = param.data.flatten()

            old_mask_val = flat_mask[flat_idx].item()
            old_param_val = flat_param[flat_idx].item()

            flat_mask[flat_idx] = 0
            flat_param[flat_idx] = 0
            # Reshape back
            mask.data = flat_mask.reshape(shape)
            param.data = flat_param.reshape(shape)

            # Check loss
            new_loss = self._eval_loss()
            rel_increase = (new_loss - self._baseline_loss) / max(abs(self._baseline_loss), 1e-8)

            if rel_increase <= self.loss_threshold:
                # Accept this prune
                pruned_this_step += 1
                self._baseline_loss = new_loss  # update baseline for next candidate
            else:
                # Reject — restore weight and mask
                flat_mask = mask.flatten()
                flat_param = param.data.flatten()
                flat_mask[flat_idx] = old_mask_val
                flat_param[flat_idx] = old_param_val
                mask.data = flat_mask.reshape(shape)
                param.data = flat_param.reshape(shape)
                self._skipped.add(key)

        if self.sparsity() >= self.target_sparsity:
            self._pruning_done = True

    def should_stop_pruning(self) -> bool:
        return self._pruning_done
