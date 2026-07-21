"""
Apply popularity compensation (PC) to a trained run and select one checkpoint.

The PC config holds the per-dataset PC settings (`eval.pc_a`, `eval.pc_b`) and the
`dataset` they were tuned on. The source run is `--run-dir`. Its `dataset` must match
the PC config's, and every other setting comes from its `config.json`.

The candidates are the eligible-window checkpoints (`band_ep*.pt`) in the source run,
which it writes when `training.early_stop.save_eligible_checkpoints` is on. Each
candidate is scored on the val split with PC applied at the fixed `pc_a` and `pc_b`.

Selection uses the source run's early-stop settings, applied to the PC-scored val
metrics. After scoring all candidates, the best PC-scored primary metric sets an
internal peak. Any other candidate whose PC-scored primary is within `drift_tolerance`
from the peak is admissible. The candidate that sets the peak is always admissible. The
winner is the admissible candidate with the best PC-scored secondary metric.

Only the winner is scored on the test split. Its val and test metrics are written to
`metrics.json` in `--out-dir`.

Usage:
    uv run python scripts/pc.py --config configs/pc/gowalla.yaml \
        --run-dir results/lightgcn/gowalla/seed_2022 \
        --out-dir results/pc/gowalla/seed_2022
"""

import argparse
import functools
import json
from pathlib import Path

import torch
import yaml

from baselines.popularity_compensation import popularity_compensation
from common.training.checkpoints import load_eligible_checkpoints
from common.training.config import load_config


def main() -> None:
    """Score the window at frozen PC settings and select one checkpoint."""
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config",
        type=Path,
        required=True,
        help="PC config (YAML) with dataset, eval.pc_a and eval.pc_b",
    )
    p.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="directory with config.json, metrics.json and band_ep*.pt checkpoints",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="directory where metrics.json is written to",
    )
    args = p.parse_args()

    pc_cfg = yaml.safe_load(args.config.read_text())
    pc_a = pc_cfg["eval"]["pc_a"]
    pc_b = pc_cfg["eval"]["pc_b"]
    adjust = functools.partial(popularity_compensation, pc_a=pc_a, pc_b=pc_b)
    run_dir = args.run_dir
    out_dir = args.out_dir

    run_cfg = load_config(run_dir / "config.json")
    if run_cfg.dataset != pc_cfg["dataset"]:
        raise SystemExit(
            f"PC config is for dataset={pc_cfg['dataset']!r} but {run_dir} was trained "
            f"on dataset={run_cfg.dataset!r}"
        )
    split = run_cfg.training.early_stop.split
    metric = run_cfg.training.early_stop.metric
    mode = run_cfg.training.early_stop.mode
    secondary_metric = run_cfg.training.early_stop.secondary_metric
    assert secondary_metric is not None
    secondary_mode = run_cfg.training.early_stop.secondary_mode
    drift_tolerance = run_cfg.training.early_stop.drift_tolerance
    if split != "val":
        raise SystemExit(f"selection scores the val split; config has split={split!r}")

    dataset, evaluator, checkpoints = load_eligible_checkpoints(run_cfg, run_dir)
    print(
        f"PC: {run_cfg.name}/{run_cfg.dataset} seed {run_cfg.seed}, "
        f"{len(checkpoints)} checkpoints",
        flush=True,
    )

    embeddings: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    scored = []
    for epoch, user_emb, item_emb in checkpoints:
        embeddings[epoch] = (user_emb, item_emb)
        val_m = evaluator.evaluate(
            user_emb.to(run_cfg.device),
            item_emb.to(run_cfg.device),
            dataset.val_user_items,
            dataset.user_pos_items,
            score_adjust=adjust,
        )
        scored.append({"epoch": epoch, **{f"val_{k}": v for k, v in val_m.items()}})
        print(
            f"  ep{epoch:5d}  val {metric}={val_m[metric]:.5f} "
            f"{secondary_metric}={val_m[secondary_metric]:.5f}",
            flush=True,
        )

    pick = max if mode == "max" else min
    best_metric = pick(c[f"{split}_{metric}"] for c in scored)
    selections = {}

    if mode == "min":
        line = best_metric * (1.0 + drift_tolerance)
        admissible = [c for c in scored if c[f"{split}_{metric}"] <= line]
    else:
        line = best_metric * (1.0 - drift_tolerance)
        admissible = [c for c in scored if c[f"{split}_{metric}"] >= line]

    pick_secondary = max if secondary_mode == "max" else min
    win = pick_secondary(admissible, key=lambda c: c[f"{split}_{secondary_metric}"])

    user_emb, item_emb = (t.to(run_cfg.device) for t in embeddings[int(win["epoch"])])
    test_m = evaluator.evaluate(
        user_emb,
        item_emb,
        dataset.test_user_items,
        dataset.train_val_user_items,
        score_adjust=adjust,
    )
    print(
        f"  delta={drift_tolerance}: ep {win['epoch']} "
        f"val {secondary_metric}={win[f'{split}_{secondary_metric}']:.5f} "
        f"test {secondary_metric}={test_m[secondary_metric]:.5f}",
        flush=True,
    )

    selections[f"{drift_tolerance}"] = {
        "epoch": win["epoch"],
        **{k: v for k, v in win.items() if k != "epoch"},
        **{f"test_{k}": v for k, v in test_m.items()},
    }

    source_peak_epoch = json.load((run_dir / "metrics.json").open())["epoch"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "pc_a": pc_a,
                "pc_b": pc_b,
                "seed": run_cfg.seed,
                "source_run": str(run_dir),
                "source_run_peak_epoch": source_peak_epoch,
                "selections": selections,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {out_dir}/metrics.json", flush=True)


if __name__ == "__main__":
    main()
