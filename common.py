"""Shared utilities for the DQN and PPO training scripts.

Kept deliberately small: seeding, CSV logging, config <-> CLI plumbing and a
running mean/std tracker. Nothing here is algorithm-specific.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


# --------------------------------------------------------------------------- #
# Reproducibility / device
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


# --------------------------------------------------------------------------- #
# Config dataclass  <->  argparse
# --------------------------------------------------------------------------- #
def _str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    if v.lower() in ("1", "true", "yes", "y", "t"):
        return True
    if v.lower() in ("0", "false", "no", "n", "f"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {v!r}")


def parse_config(cls, argv: Iterable[str] | None = None, description: str = ""):
    """Build an argparse CLI from a dataclass: every field becomes --field-name."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    hints = {f.name: f.type for f in dataclasses.fields(cls)}
    for f in dataclasses.fields(cls):
        default = f.default
        ftype = hints[f.name]
        ftype = ftype if isinstance(ftype, type) else type(default)
        arg = "--" + f.name.replace("_", "-")
        help_text = f.metadata.get("help", "")
        if ftype is bool:
            parser.add_argument(arg, type=_str2bool, default=default, help=help_text)
        elif default is None:
            parser.add_argument(arg, type=float, default=None, help=help_text)
        else:
            parser.add_argument(arg, type=ftype, default=default, help=help_text)
    ns = parser.parse_args(None if argv is None else list(argv))
    return cls(**vars(ns))


def save_config(cfg, run_dir: Path, extra: dict[str, Any] | None = None) -> None:
    payload = dataclasses.asdict(cfg)
    if extra:
        payload.update(extra)
    with open(run_dir / "config.json", "w") as fh:
        json.dump(payload, fh, indent=2)


def make_run_dir(out_dir: str, exp_name: str, seed: int) -> Path:
    run_dir = Path(out_dir) / f"{exp_name}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    # A stale DONE marker from a previous attempt must not survive a re-run.
    done = run_dir / "DONE"
    if done.exists():
        done.unlink()
    return run_dir


def mark_done(run_dir: Path, summary: dict[str, Any]) -> None:
    with open(run_dir / "DONE", "w") as fh:
        json.dump(summary, fh, indent=2)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
class CSVLogger:
    """Append-only CSV writer that fixes its header on the first row."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._fh = open(self.path, "w", newline="")
        self._writer: csv.DictWriter | None = None

    def log(self, row: dict[str, Any]) -> None:
        if self._writer is None:
            self._writer = csv.DictWriter(self._fh, fieldnames=list(row.keys()))
            self._writer.writeheader()
        self._writer.writerow({k: _fmt(v) for k, v in row.items()})
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _fmt(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.6g}"
    if isinstance(v, np.integer):
        return int(v)
    return v


class Timer:
    def __init__(self):
        self.start = time.time()

    def elapsed(self) -> float:
        return time.time() - self.start


def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h else f"{m:d}m{s:02d}s"


# --------------------------------------------------------------------------- #
# Running statistics (used by PPO for observation / reward normalisation)
# --------------------------------------------------------------------------- #
class RunningMeanStd:
    """Parallel (Chan et al.) running mean / variance, same as OpenAI baselines."""

    def __init__(self, shape: tuple[int, ...] = (), epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m2 = self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / tot
        self.mean, self.var, self.count = new_mean, m2 / tot, tot

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": self.count}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.mean = np.asarray(d["mean"], dtype=np.float64)
        self.var = np.asarray(d["var"], dtype=np.float64)
        self.count = float(d["count"])


def configure_torch_threads(n: int) -> None:
    if n > 0:
        torch.set_num_threads(n)
    # Avoid oversubscription warnings from MKL/OpenMP on small laptops.
    os.environ.setdefault("OMP_NUM_THREADS", str(torch.get_num_threads()))
