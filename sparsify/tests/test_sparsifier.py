import sys
from pathlib import Path

import torch
import torch.nn as nn
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "training"))

from config import Config
from model import MicroRNN
from sparsifier import Sparsifier, MagnitudePruner


@pytest.fixture
def small_model():
    config = Config(hidden_dim=4, n_layers=1, bias=False, features=["a", "b"])
    return MicroRNN(config)


class TestSparsifierBase:
    def test_masks_initialized_to_ones(self, small_model):
        s = MagnitudePruner(small_model, target_sparsity=0.5)
        for mask in s.masks.values():
            assert (mask == 1).all()

    def test_initial_sparsity_is_zero(self, small_model):
        s = MagnitudePruner(small_model, target_sparsity=0.5)
        assert s.sparsity() == 0.0

    def test_n_active_equals_total_initially(self, small_model):
        s = MagnitudePruner(small_model, target_sparsity=0.5)
        assert s.n_active() == s.n_total()
        assert s.n_total() == small_model.count_parameters()

    def test_apply_masks_zeros_weights(self, small_model):
        s = MagnitudePruner(small_model, target_sparsity=0.5)
        # Manually set a mask entry to 0
        name = list(s.masks.keys())[0]
        s.masks[name][0, 0] = 0
        s.apply_masks()
        param = dict(small_model.named_parameters())[name]
        assert param.data[0, 0].item() == 0.0

    def test_apply_mask_to_grads(self, small_model):
        s = MagnitudePruner(small_model, target_sparsity=0.5)
        name = list(s.masks.keys())[0]
        s.masks[name][0, 0] = 0

        # Create a fake gradient
        x = torch.randn(1, 5, 2)
        y = torch.tensor([1.0])
        loss = nn.BCEWithLogitsLoss()(small_model(x), y)
        loss.backward()

        param = dict(small_model.named_parameters())[name]
        assert param.grad is not None
        s.apply_mask_to_grads()
        assert param.grad[0, 0].item() == 0.0

    def test_sparsity_per_layer(self, small_model):
        s = MagnitudePruner(small_model, target_sparsity=0.5)
        name = list(s.masks.keys())[0]
        n = s.masks[name].numel()
        # Zero out half the mask
        flat = s.masks[name].flatten()
        flat[:n // 2] = 0
        s.masks[name] = flat.reshape(s.masks[name].shape)

        per_layer = s.sparsity_per_layer()
        assert name in per_layer
        assert abs(per_layer[name] - 0.5) < 0.1  # approximately half


class TestMagnitudePruner:
    def test_no_pruning_before_prune_every(self, small_model):
        s = MagnitudePruner(small_model, target_sparsity=0.5,
                            prune_every=10, prune_count=1)
        for _ in range(9):
            s.step()
        assert s.sparsity() == 0.0

    def test_prunes_at_prune_every(self, small_model):
        s = MagnitudePruner(small_model, target_sparsity=0.5,
                            prune_every=10, prune_count=1)
        for _ in range(10):
            s.step()
        assert s.sparsity() > 0.0

    def test_prunes_smallest_magnitude(self, small_model):
        s = MagnitudePruner(small_model, target_sparsity=0.99,
                            prune_every=1, prune_count=1)
        # Set one weight to be very small
        name = list(s.masks.keys())[0]
        param = dict(small_model.named_parameters())[name]
        with torch.no_grad():
            # Make all weights large, one weight tiny
            param.data.fill_(10.0)
            param.data[0, 0] = 0.001
        s.step()
        assert s.masks[name][0, 0].item() == 0  # smallest got pruned

    def test_reaches_target_sparsity(self, small_model):
        total = small_model.count_parameters()
        target = 0.5
        s = MagnitudePruner(small_model, target_sparsity=target,
                            prune_every=1, prune_count=1)
        for _ in range(total):  # enough steps
            s.step()
        assert s.sparsity() >= target

    def test_stops_pruning_at_target(self, small_model):
        total = small_model.count_parameters()
        s = MagnitudePruner(small_model, target_sparsity=0.5,
                            prune_every=1, prune_count=1)
        for _ in range(total * 2):
            s.step()
        assert s.should_stop_pruning()
        # Sparsity should be at target, not beyond it significantly
        assert s.sparsity() >= 0.5
        # Active count should be roughly half
        assert s.n_active() <= total * 0.55

    def test_pruning_is_global(self):
        """Pruning selects globally across layers, not per-layer."""
        config = Config(hidden_dim=4, n_layers=1, bias=False, features=["a", "b"])
        model = MicroRNN(config)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "weight_ih" in name:
                    param.data.fill_(10.0)
                elif "weight_hh" in name:
                    param.data.fill_(0.001)
                else:
                    param.data.fill_(5.0)

        s = MagnitudePruner(model, target_sparsity=0.3,
                            prune_every=1, prune_count=4)
        for _ in range(20):
            s.step()

        per_layer = s.sparsity_per_layer()
        hh_sparsity = [v for k, v in per_layer.items() if "weight_hh" in k][0]
        ih_sparsity = [v for k, v in per_layer.items() if "weight_ih" in k][0]
        assert hh_sparsity > ih_sparsity


class TestTargetLayers:
    def test_only_targeted_layers_pruned(self):
        config = Config(hidden_dim=4, n_layers=1, bias=False, features=["a", "b"])
        model = MicroRNN(config)
        s = MagnitudePruner(model, target_sparsity=0.5,
                            prune_every=1, prune_count=2,
                            target_layers=["weight_hh"])
        for _ in range(50):
            s.step()

        per_layer = s.sparsity_per_layer()
        for name, sp in per_layer.items():
            if "weight_hh" in name:
                assert sp > 0, f"{name} should be pruned"
            else:
                assert sp == 0, f"{name} should NOT be pruned"

    def test_prunable_layers_list(self):
        config = Config(hidden_dim=4, n_layers=1, bias=False, features=["a", "b"])
        model = MicroRNN(config)
        s = MagnitudePruner(model, target_sparsity=0.5,
                            target_layers=["weight_hh"])
        prunable = s.prunable_layers()
        assert len(prunable) == 1
        assert "weight_hh" in prunable[0]

    def test_sparsity_only_counts_prunable(self):
        config = Config(hidden_dim=4, n_layers=1, bias=False, features=["a", "b"])
        model = MicroRNN(config)
        # W_hh is 16 params for h=4
        s = MagnitudePruner(model, target_sparsity=0.5,
                            prune_every=1, prune_count=1,
                            target_layers=["weight_hh"])
        assert s.n_total() == 16  # only W_hh
        assert s.n_total_all() == model.count_parameters()

        for _ in range(50):
            s.step()

        # Prunable sparsity should be ~50%
        assert s.sparsity() >= 0.5
        # Overall sparsity should be much less (only 16 of 28 total pruned)
        assert s.sparsity_overall() < s.sparsity()

    def test_none_target_layers_means_all(self):
        config = Config(hidden_dim=4, n_layers=1, bias=False, features=["a", "b"])
        model = MicroRNN(config)
        s = MagnitudePruner(model, target_sparsity=0.5, target_layers=None)
        assert s.n_total() == model.count_parameters()
        assert len(s.prunable_layers()) == len(list(model.named_parameters()))

    def test_multiple_target_patterns(self):
        config = Config(hidden_dim=4, n_layers=1, bias=False, features=["a", "b"])
        model = MicroRNN(config)
        s = MagnitudePruner(model, target_sparsity=0.5,
                            target_layers=["weight_hh", "weight_ih"])
        prunable = s.prunable_layers()
        assert len(prunable) == 2
        # Output layer should not be prunable
        assert not any("output" in p for p in prunable)
