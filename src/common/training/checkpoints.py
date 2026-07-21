"""Functions to manage existing checkpoints."""

import importlib
import os
from importlib.util import find_spec
from pathlib import Path

import torch

from .config import Config
from .data import InteractionDataset
from .evaluator import Evaluator
from .registry import build_model
from .seed import set_global_seed


def load_eligible_checkpoints(
    run_cfg: Config, run_dir: Path
) -> tuple[InteractionDataset, Evaluator, list[tuple[int, torch.Tensor, torch.Tensor]]]:
    """
    Load a run's dataset and the embeddings of its eligible-window checkpoints.

    Parameters
    ----------
    run_cfg : Config
        The run's configuration used to train the checkpoints.
    run_dir : Path
        Run directory holding the `band_ep*.pt` checkpoints.

    Returns
    -------
    tuple[InteractionDataset, Evaluator, list[tuple[int, Tensor, Tensor]]]
        Dataset, evaluator, and the epoch, user embeddings and item embeddings of each
        checkpoint, ordered by epoch. The embeddings are kept on the CPU.

    """
    set_global_seed(run_cfg.seed, deterministic=True)

    device = run_cfg.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"config requests device={run_cfg.device!r} but torch.cuda.is_available() "
            "is False; refusing to silently fall back to CPU."
        )

    val = run_cfg.training.val
    datasets_home = Path(os.environ.get("DATASETS_HOME", "datasets"))
    dataset = InteractionDataset.from_dir(
        datasets_home / run_cfg.dataset / run_cfg.split_path,
        val_ratio=val.ratio if val is not None else 0.0,
        val_seed=val.seed if val is not None else None,
        val_carve=val.carve if val is not None else "temporal",
    )
    module = run_cfg.name if find_spec(run_cfg.name) else f"baselines.{run_cfg.name}"
    importlib.import_module(f"{module}.model")
    bundle = build_model(run_cfg.name, run_cfg, dataset, device)
    evaluator = Evaluator(dataset, run_cfg.eval)

    paths = sorted(
        run_dir.glob("band_ep*.pt"),
        key=lambda q: int(q.stem.removeprefix("band_ep")),
    )
    if not paths:
        raise SystemExit(
            f"no band_ep*.pt in {run_dir}; re-run it with "
            "training.early_stop.save_eligible_checkpoints=true"
        )
    checkpoints = []
    for path in paths:
        ck = torch.load(path, map_location=device, weights_only=False)
        bundle.encoder.load_state_dict(ck["encoder_state"])
        bundle.encoder.to(device)
        bundle.encoder.eval()
        adj = bundle.neighbourhood_sampler.sample(0, {"encoder": bundle.encoder}).to(
            device
        )
        with torch.no_grad():
            user_emb, item_emb = bundle.encoder(adj)
        epoch = int(path.stem.removeprefix("band_ep"))
        checkpoints.append((epoch, user_emb.cpu(), item_emb.cpu()))
    return dataset, evaluator, checkpoints
