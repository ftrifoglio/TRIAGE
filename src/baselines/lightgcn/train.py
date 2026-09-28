"""
Entrypoint for LightGCN.

Usage:
    uv run python -m baselines.lightgcn.train --config configs/lightgcn/gowalla.yaml \
         --out-dir results/lightgcn/gowalla/seed_2022
    uv run python -m baselines.lightgcn.train --config configs/amssm/gowalla.yaml \
        --out-dir results/amssm/gowalla/seed_2022
    uv run python -m baselines.lightgcn.train --config configs/aurl/gowalla.yaml \
        --out-dir results/aurl/gowalla/seed_2022
"""

from baselines.lightgcn import model  # noqa: F401
from common.training.cli import main

if __name__ == "__main__":
    main("lightgcn")
