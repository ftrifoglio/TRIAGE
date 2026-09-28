"""
Hyperparameter search for popularity compensation (PC).

The search optimises for tail-recall under a recall constraint. With `D` search axes,
the budget is `30 + 15D` trials: the seed trials, if any, then `max(20, 10D)` random
trials, then TPE.

PC has no training phase, so each trial applies its `pc_a` and `pc_b` to every
eligible-window checkpoint (`band_ep*.pt`) in `--run-dir` and scores them on the val
split.

See `train_hpo.py` for hyperparameter search for TRIAGE and other trainable baselines.

Requires the `search` extra.

Usage:
    uv run --extra search python scripts/score_hpo.py \
        --run-dir results/lightgcn/gowalla/seed_2020 \
        --space pc_a=float:1e-4:8:log \
        --space pc_b=float:0:1 \
        --seed-trial pc_a=1e-4,pc_b=0 \
        --out-dir results/hpo/pc/gowalla
"""

import argparse
import functools
from pathlib import Path
from typing import Any

from baselines.popularity_compensation import popularity_compensation
from common.hpo.search import parse_seed_trial, parse_space, run_search
from common.training.checkpoints import load_eligible_checkpoints
from common.training.config import load_config


def main() -> None:
    """Run the search."""
    p = argparse.ArgumentParser()
    p.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="directory with config.json, metrics.json and band_ep*.pt checkpoints",
    )
    p.add_argument(
        "--space",
        action="append",
        required=True,
        help=(
            "one search axis as `key=float:lo:hi[:log]` or `key=int:lo:hi[:log]`, "
            "where `key` is `pc_a` or `pc_b`; repeatable, both are required"
        ),
    )
    p.add_argument(
        "--seed-trial",
        action="append",
        default=[],
        help="one configuration to evaluate before random sampling; repeatable",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=2020,
        help="the sampler seed",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="directory where trials are saved to",
    )
    args = p.parse_args()

    run_cfg = load_config(args.run_dir / "config.json")
    early_stop = run_cfg.training.early_stop
    if (
        early_stop.split,
        early_stop.metric,
        early_stop.mode,
        early_stop.secondary_metric,
        early_stop.secondary_mode,
    ) != (
        "val",
        "recall@20",
        "max",
        "recall@20_tail",
        "max",
    ):
        raise SystemExit(
            "the search optimises for validation tail-recall under a recall constraint"
        )
    secondary_metric = early_stop.secondary_metric
    assert secondary_metric is not None
    # Disable PRU computation during search
    run_cfg.eval.compute_pru = False
    dataset, evaluator, embeddings = load_eligible_checkpoints(run_cfg, args.run_dir)

    def evaluate(
        params: dict[str, Any], floor: float
    ) -> tuple[list[dict], dict[str, Any]]:
        """
        Score every checkpoint on the val split with PC applied.

        Parameters
        ----------
        params : dict[str, Any]
            The trial's `pc_a` and `pc_b`.
        floor : float
            Unused.

        Returns
        -------
        tuple[list[dict], dict[str, Any]]
            Epoch, and primary and secondary metric names and values, of each
            checkpoint, and no extra fields.

        """
        adjust = functools.partial(popularity_compensation, **params)
        checkpoints = []
        for epoch, user_emb, item_emb in embeddings:
            metrics = evaluator.evaluate(
                user_emb.to(run_cfg.device),
                item_emb.to(run_cfg.device),
                dataset.val_user_items,
                dataset.user_pos_items,
                score_adjust=adjust,
            )
            checkpoints.append(
                {
                    "epoch": epoch,
                    "selected_metric": secondary_metric,
                    "selected_value": metrics[secondary_metric],
                    "primary_metric": early_stop.metric,
                    "primary_value": metrics[early_stop.metric],
                }
            )
        return checkpoints, {}

    space = parse_space(args.space)
    if space.get("pc_a") is None or space.get("pc_b") is None:
        raise ValueError("set both --space pc_a and --space pc_b")
    run_search(
        evaluate,
        space,
        [parse_seed_trial(s, space) for s in args.seed_trial],
        early_stop.drift_tolerance,
        args.seed,
        args.out_dir,
    )


if __name__ == "__main__":
    main()
