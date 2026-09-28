"""
Hyperparameter search for TRIAGE and other trainable baselines.

The search optimises for tail-recall under a recall constraint. With `D` search axes,
the budget is `30 + 15D` trials: the seed trials, if any, then `max(20, 10D)` random
trials, then TPE.

See `score_hpo.py` for hyperparameter search for popularity compensation (PC).

Requires the `search` extra.

Usage:
    uv run --extra search python scripts/train_hpo.py \
        --config configs/simgcl/gowalla.yaml \
        --space model.cl_weight=float:1e-3:5:log \
        --space encoder.eps=float:1e-3:1:log \
        --seed-trial model.cl_weight=0.5,encoder.eps=0.1 \
        --override seed=2020 \
        --out-dir results/hpo/simgcl/gowalla
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from common.hpo.search import parse_seed_trial, parse_space, run_search
from common.training.config import apply_overrides, load_config


def to_overrides(params: dict[str, Any], model_cfg: dict[str, Any]) -> list[str]:
    """
    Convert trial parameters to config overrides.

    Parameters
    ----------
    params : dict[str, Any]
        Trial parameters.
    model_cfg : dict[str, Any]
        The config's `model` section, which provides `tau`.

    Returns
    -------
    list[str]
        `key=value` overrides.

    """
    params = dict(params)
    # `model.lambda2_eff` is replaced by `model.lambda2 = lambda2_eff / h(n2)`, where
    # `h(n2) = (n2 - 1) / (exp(1 / tau) + n2 - 1)`
    if "model.lambda2_eff" in params:
        if "model.tau" in params:
            raise ValueError("`model.lambda2_eff` requires a fixed `model.tau`")
        # Expect model.n2 alongside model.lambda2_eff
        n2 = int(params["model.n2"])
        h = (n2 - 1) / (math.exp(1.0 / model_cfg["tau"]) + n2 - 1)
        params["model.lambda2"] = params.pop("model.lambda2_eff") / h
    return [f"{k}={v}" for k, v in params.items()]


def main() -> None:
    """Run the search."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument(
        "--override",
        action="append",
        default=[],
        help="dotted-path config override(s); repeatable",
    )
    p.add_argument(
        "--space",
        action="append",
        required=True,
        help=(
            "one search axis as `key=float:lo:hi[:log]`, `key=int:lo:hi[:log]` "
            "or `key=cat:a,b,...`, where `key` is a dotted-path config; repeatable. "
            "The only accepted non-config key is `model.lambda2_eff` (TRIAGE only)."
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

    cfg = apply_overrides(load_config(args.config), args.override)
    early_stop = cfg.training.early_stop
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
    module = cfg.name if find_spec(cfg.name) else f"baselines.{cfg.name}"

    def evaluate(
        params: dict[str, Any], floor: float
    ) -> tuple[list[dict], dict[str, Any]]:
        """
        Train a configuration, unless already trained, and read its checkpoints.

        Parameters
        ----------
        params : dict[str, Any]
            Trial parameters.
        floor : float
            Admissibility floor passed to early stopping, if finite.

        Returns
        -------
        tuple[list[dict], dict[str, Any]]
            Epoch, and primary and secondary metric names and values, of each evaluated
            checkpoint, and the run directory.

        """
        overrides = [
            "eval.compute_pru=False",
            "training.early_stop.save_eligible_checkpoints=False",
            *args.override,
            *to_overrides(params, cfg.model),
        ]
        payload = "\n".join([args.config.read_text(), *overrides])
        digest = hashlib.sha1(payload.encode()).hexdigest()[:12]
        run_dir = args.out_dir / f"cfg_{digest}"
        if not (run_dir / "metrics.json").exists():
            if math.isfinite(floor):
                overrides.append(f"training.early_stop.admissibility_floor={floor}")
            cmd = [sys.executable, "-m", f"{module}.train"]
            cmd += ["--config", str(args.config), "--out-dir", str(run_dir)]
            for override in overrides:
                cmd += ["--override", override]
            subprocess.run(cmd, check=True)
        trace = map(json.loads, (run_dir / "trace.jsonl").read_text().splitlines())
        checkpoints = [
            {
                "epoch": r["epoch"],
                "selected_metric": secondary_metric,
                "selected_value": r["val"][secondary_metric],
                "primary_metric": early_stop.metric,
                "primary_value": r["val"][early_stop.metric],
            }
            for r in trace
        ]
        return checkpoints, {"run_dir": str(run_dir)}

    space = parse_space(args.space)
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
