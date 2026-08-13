"""
Entrypoint for TRIAGE.

Usage:
    uv run python -m triage.train --config configs/triage/gowalla.yaml \
         --out-dir results/triage/seed_2022
"""

from common.training.cli import main
from triage import model  # noqa: F401

if __name__ == "__main__":
    main("triage")
