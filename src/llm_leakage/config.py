"""Typed, immutable run configuration loaded from a pre-registered YAML file.

The config is the pre-registration: universe, prediction dates, horizon and the
model's training cutoff are all fixed *before* any data is touched. Loading is
read-only and the dataclass is frozen so a run cannot silently mutate its own
hypothesis mid-flight.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import yaml

# Global reproducibility constants. Single-threaded by design: yfinance and the
# OpenAI client both have nondeterministic ordering under concurrency, which
# would make a cached run depend on scheduling.
SEED: int = 42
N_JOBS: int = 1


@dataclass(frozen=True)
class Config:
    """One locked experimental configuration."""

    model_name: str
    training_cutoff: date
    buffer_days: int
    universe: tuple[str, ...]
    pre_cutoff_dates: tuple[date, ...]
    post_cutoff_dates: tuple[date, ...]
    forward_horizon_days: int
    seed: int

    @property
    def buffer_start(self) -> date:
        """First date of the ambiguous window excluded around the cutoff."""
        return self.training_cutoff - timedelta(days=self.buffer_days)

    @property
    def buffer_end(self) -> date:
        """Last date of the ambiguous window excluded around the cutoff."""
        return self.training_cutoff + timedelta(days=self.buffer_days)

    def validate(self) -> None:
        """Fail fast if the pre-registration is internally inconsistent.

        Catching a mislabelled date here is cheap; catching it after a paid
        GPT-4o run is not.
        """
        for d in self.pre_cutoff_dates:
            if d >= self.buffer_start:
                raise ValueError(
                    f"pre-cutoff date {d} is not strictly before the buffer "
                    f"window start {self.buffer_start}"
                )
        for d in self.post_cutoff_dates:
            if d <= self.buffer_end:
                raise ValueError(
                    f"post-cutoff date {d} is not strictly after the buffer "
                    f"window end {self.buffer_end}"
                )
        if not self.universe:
            raise ValueError("universe is empty")
        if self.forward_horizon_days <= 0:
            raise ValueError("forward_horizon_days must be positive")

    @property
    def all_dates(self) -> tuple[date, ...]:
        """Pre- and post-cutoff prediction dates, chronologically ordered."""
        return tuple(sorted(self.pre_cutoff_dates + self.post_cutoff_dates))


def _as_dates(values: list[str]) -> tuple[date, ...]:
    return tuple(date.fromisoformat(v) for v in values)


def load_config(path: str | Path) -> Config:
    """Load and validate a pre-registered config from YAML."""
    raw = yaml.safe_load(Path(path).read_text())

    cfg = Config(
        model_name=str(raw["model_name"]),
        training_cutoff=date.fromisoformat(raw["training_cutoff"]),
        buffer_days=int(raw["buffer_days"]),
        universe=tuple(raw["universe"]),
        pre_cutoff_dates=_as_dates(raw["pre_cutoff_dates"]),
        post_cutoff_dates=_as_dates(raw["post_cutoff_dates"]),
        forward_horizon_days=int(raw["forward_horizon_days"]),
        seed=int(raw.get("seed", SEED)),
    )
    cfg.validate()
    return cfg
