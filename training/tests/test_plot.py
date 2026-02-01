import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from plot import plot_dashboard


@pytest.fixture
def mock_log(tmp_path):
    """Create a minimal training_log.csv."""
    log_path = tmp_path / "training_log.csv"
    fieldnames = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc",
                  "lr", "norm_rnn.weight_ih_l0", "norm_rnn.weight_hh_l0",
                  "norm_output.weight"]
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(1, 11):
            writer.writerow({
                "epoch": i,
                "train_loss": 0.7 - i * 0.005,
                "val_loss": 0.7 - i * 0.004,
                "train_acc": 0.50 + i * 0.005,
                "val_acc": 0.50 + i * 0.004,
                "lr": 1e-3,
                "norm_rnn.weight_ih_l0": 1.0 + i * 0.1,
                "norm_rnn.weight_hh_l0": 2.0 + i * 0.05,
                "norm_output.weight": 0.5 + i * 0.02,
            })
    return log_path


class TestPlotDashboard:
    def test_creates_png(self, mock_log, tmp_path):
        out_path = tmp_path / "test_dashboard.png"
        plot_dashboard(mock_log, out_path, config_info="h=12 | L=1 | params=228")
        assert out_path.exists()
        assert out_path.stat().st_size > 0

    def test_default_output_path(self, mock_log):
        plot_dashboard(mock_log, config_info="test")
        default_out = mock_log.parent / "dashboard.png"
        assert default_out.exists()

    def test_handles_single_epoch(self, tmp_path):
        log_path = tmp_path / "short_log.csv"
        fieldnames = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "lr"]
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow({
                "epoch": 1, "train_loss": 0.693, "val_loss": 0.694,
                "train_acc": 0.50, "val_acc": 0.49, "lr": 1e-3,
            })
        out_path = tmp_path / "single.png"
        plot_dashboard(log_path, out_path)
        assert out_path.exists()
