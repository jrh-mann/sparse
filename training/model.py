import torch
import torch.nn as nn

from config import Config


class MicroRNN(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.rnn = nn.RNN(
            input_size=config.n_features,
            hidden_size=config.hidden_dim,
            num_layers=config.n_layers,
            bias=config.bias,
            batch_first=True,
            nonlinearity="relu",
        )
        self.output = nn.Linear(config.hidden_dim, 1, bias=config.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        out, _ = self.rnn(x)
        logits = self.output(out[:, -1, :])  # last timestep
        return logits.squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def weight_norms(self) -> dict:
        norms = {}
        for name, param in self.named_parameters():
            norms[name] = param.data.norm().item()
        return norms
