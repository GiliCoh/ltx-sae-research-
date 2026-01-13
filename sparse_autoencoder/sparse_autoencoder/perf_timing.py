# perf_timing.py
from time import perf_counter
from dataclasses import dataclass

class SectionTimer:
    """CPU wall-clock timing with optional GPU sync (milliseconds)."""
    def __init__(self, sync_gpu=False):
        self.sync_gpu = sync_gpu
        self.dt = 0.0
    def __enter__(self):
        if self.sync_gpu:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        self.t0 = perf_counter()
        return self
    def __exit__(self, exc_type, exc, tb):
        if self.sync_gpu:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        self.dt = (perf_counter() - self.t0) * 1000.0  # milliseconds


class GPUTimer:
    """Accurate GPU timing using CUDA events (milliseconds)."""
    def __init__(self):
        import torch
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
    def __enter__(self):
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.start.record()
        return self
    def __exit__(self, exc_type, exc, tb):
        import torch
        self.end.record()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    def elapsed_ms(self):
        return self.start.elapsed_time(self.end)

# ===== Epoch aggregation & run-state (append this at the end of perf_timing.py) =====
from dataclasses import dataclass
from time import perf_counter
from typing import Optional, Dict, Any
import os, csv

@dataclass
class EpochAgg:
    steps: int = 0
    samples: int = 0
    sum_io_ms: float = 0.0
    sum_forward_ms: float = 0.0
    sum_loss_ms: float = 0.0
    sum_backward_ms: float = 0.0
    sum_comm_ms: float = 0.0
    sum_opt_ms: float = 0.0
    sum_ckpt_ms: float = 0.0
    sum_step_total_ms: float = 0.0
    max_mem_mb: float = 0.0

class RunState:
    """Keeps global run timing milestones and CSV logging."""
    def __init__(self, csv_path: str = "runs/epoch_summary.csv"):
        self.run_start_time: Optional[float] = None
        self.first_batch_ready_ms: Optional[float] = None
        self.first_step_done_ms: Optional[float] = None
        self.first_normalization_ms: Optional[float] = None
        self.total_train_ms: float = 0.0
        self.epochs_csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

    # ---- milestones ----
    def mark_run_start(self):
        self.run_start_time = perf_counter()

    def mark_first_batch_ready(self):
        if self.first_batch_ready_ms is None and self.run_start_time is not None:
            self.first_batch_ready_ms = (perf_counter() - self.run_start_time) * 1000.0

    def mark_first_step_done(self):
        if self.first_step_done_ms is None and self.run_start_time is not None:
            self.first_step_done_ms = (perf_counter() - self.run_start_time) * 1000.0

    def mark_first_normalization(self):
        if self.first_normalization_ms is None and self.run_start_time is not None:
            self.first_normalization_ms = (perf_counter() - self.run_start_time) * 1000.0

    def finalize_total_train(self):
        if self.run_start_time is not None:
            self.total_train_ms = (perf_counter() - self.run_start_time) * 1000.0

    # ---- CSV append ----
    def append_epoch_csv(self, report: Dict[str, Any]):
        path = self.epochs_csv_path
        file_exists = os.path.isfile(path)
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(report.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(report)

# Singleton-like instance
RUN_STATE = RunState()

# ---- tiny helper to read optional perf flags from cfg ----
def perf_flag(cfg, name: str, default: bool = True) -> bool:
    """Read a boolean perf flag from cfg, fallback to default if missing."""
    try:
        return bool(getattr(cfg, name, default))
    except Exception:
        return bool(default)