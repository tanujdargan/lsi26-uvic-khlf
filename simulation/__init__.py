"""Synthetic event simulator for Upopolis.

Generates user-level session events that re-aggregate to the same shape as
the observed GA4 snapshot, calibrated against:

- Daily active users (from the reconstructed 57-day series in
  analysis/regime_detection/reconstructed_dau.csv)
- New users per day (approx 55/day, ~3,000 over 57 days)
- Channel mix (~55% Direct, ~40% Organic Search)
- Country mix (CA/US + bot contamination from CN/SG)
- Scope mix (Upopolis main vs Upopolis Island)
- Dual-outcome retention latent states (hospitalized/discharged/visitor)

The main entry point is `simulation.generate.generate_events()` which
returns a pandas DataFrame and writes it to `data/synthetic/events.parquet`.
"""

from .generate import generate_events, UserPopulation, EventTable
from .config import SimulationConfig, default_config

__all__ = [
    "generate_events",
    "UserPopulation",
    "EventTable",
    "SimulationConfig",
    "default_config",
]
