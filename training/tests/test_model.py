import sys
from pathlib import Path

import torch
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config
from model import MicroRNN


class TestMicroRNN:
    def test_forward_shape(self):
        config = Config(hidden_dim=8, n_layers=1, features=["ret_1", "spread"])
        model = MicroRNN(config)
        x = torch.randn(4, 10, 2)  # batch=4, seq=10, features=2
        out = model(x)
        assert out.shape == (4,)

    def test_forward_shape_multilayer(self):
        config = Config(hidden_dim=8, n_layers=2, features=["ret_1", "spread", "volatility"])
        model = MicroRNN(config)
        x = torch.randn(2, 5, 3)
        out = model(x)
        assert out.shape == (2,)

    def test_count_parameters_no_bias(self):
        config = Config(hidden_dim=12, n_layers=1, bias=False,
                        features=["a", "b", "c", "d", "e", "f"])
        model = MicroRNN(config)
        # W_ih: 12*6=72, W_hh: 12*12=144, W_oh: 1*12=12 → 228
        assert model.count_parameters() == 228

    def test_count_parameters_with_bias(self):
        config = Config(hidden_dim=12, n_layers=1, bias=True,
                        features=["a", "b", "c", "d", "e", "f"])
        model = MicroRNN(config)
        # W_ih: 72, b_ih: 12, W_hh: 144, b_hh: 12, W_oh: 12, b_oh: 1 → 253
        assert model.count_parameters() == 253

    def test_count_parameters_2_layer(self):
        config = Config(hidden_dim=4, n_layers=2, bias=False, features=["a", "b"])
        model = MicroRNN(config)
        # Layer 0: W_ih: 4*2=8, W_hh: 4*4=16
        # Layer 1: W_ih: 4*4=16, W_hh: 4*4=16
        # Output: 1*4=4
        # Total: 8+16+16+16+4 = 60
        assert model.count_parameters() == 60

    def test_weight_norms_returns_dict(self):
        config = Config(hidden_dim=4, n_layers=1, features=["ret_1"])
        model = MicroRNN(config)
        norms = model.weight_norms()
        assert isinstance(norms, dict)
        assert len(norms) > 0
        for v in norms.values():
            assert isinstance(v, float)
            assert v >= 0

    def test_gradient_flows(self):
        config = Config(hidden_dim=4, n_layers=1, features=["ret_1", "ret_5"])
        model = MicroRNN(config)
        x = torch.randn(2, 5, 2)
        y = torch.tensor([1.0, 0.0])
        loss = torch.nn.BCEWithLogitsLoss()(model(x), y)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(p.grad).any(), f"NaN gradient in {name}"

    def test_single_sample_batch(self):
        config = Config(hidden_dim=4, features=["ret_1"])
        model = MicroRNN(config)
        x = torch.randn(1, 10, 1)
        out = model(x)
        assert out.shape == (1,)
