from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
from typing import List, Optional


@dataclass
class Config:
    # Model
    hidden_dim: int = 12
    n_layers: int = 1
    bias: bool = False

    # Data
    task: str = "volatility"  # "volatility" or "direction"
    features: List[str] = field(
        default_factory=lambda: [
            "rv_5", "rv_10", "rv_30", "rv_60",
            "spread", "volume_norm", "abs_ret_1", "ret_1"
        ]
    )
    seq_len: int = 10
    dead_tick_threshold: float = 0.0001
    train_ratio: float = 0.70
    val_ratio: float = 0.15

    # Training
    lr: float = 1e-3
    batch_size: int = 256
    epochs: int = 100
    patience: int = 10
    grad_clip: float = 1.0
    weight_decay: float = 0.0
    seed: int = 42

    # Logging
    run_name: str = "default"
    plot_every: int = 1
    runs_dir: str = "runs"

    @property
    def n_features(self) -> int:
        return len(self.features)

    @property
    def run_dir(self) -> Path:
        return Path(self.runs_dir) / self.run_name

    def save(self, path: Optional[Path] = None):
        if path is None:
            path = self.run_dir / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "Config":
        with open(path) as f:
            return cls(**json.load(f))

    def to_dict(self) -> dict:
        return asdict(self)
