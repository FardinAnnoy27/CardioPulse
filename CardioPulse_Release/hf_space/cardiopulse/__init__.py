from .preprocess import PulsePreprocessor
from .tree import HistTree, compute_bin_edges, bin_matrix
from .forest import ForestPulse
from .boost import GradPulse
from .linear import LinearPulse
from .calibration import PlattCalibrator
from .ensemble import CardioPulse
from .metrics import (
    confusion_matrix,
    roc_auc_score,
    pr_auc_score,
    brier_score,
    log_loss_score,
    classification_report,
)

__version__ = "1.0.0"
__all__ = [
    "PulsePreprocessor",
    "HistTree",
    "compute_bin_edges",
    "bin_matrix",
    "ForestPulse",
    "GradPulse",
    "LinearPulse",
    "PlattCalibrator",
    "CardioPulse",
    "confusion_matrix",
    "roc_auc_score",
    "pr_auc_score",
    "brier_score",
    "log_loss_score",
    "classification_report",
]
