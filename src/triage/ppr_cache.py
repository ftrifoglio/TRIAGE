"""On-disk cache for the frozen PPR candidate pool."""

import ast
import hashlib
import os
import sys
from functools import cache
from pathlib import Path

import numpy as np
import scipy
import torch

from common.training.config import Config
from common.training.data import InteractionDataset

from . import ppr
from .ppr import PPRCandidates, PPRSolveCfg, precompute_ppr_candidates


def load_or_compute_ppr(
    cfg: Config, dataset: InteractionDataset, device: str
) -> PPRCandidates:
    """
    Load the frozen PPR candidate pool from the cache, computing it on a miss.

    Parameters
    ----------
    cfg : Config
        Run configuration supplying the `ppr_*` parameters, dataset and split path.
    dataset : InteractionDataset
        Train graph and index sizes to compute the PPR pool and key the cache.
    device : str
        Torch device onto which power iteration runs.

    Returns
    -------
    PPRCandidates
        Frozen all-items PPR candidate pool.

    """
    model = cfg.model
    q = float(model.get("ppr_q", 0.5))
    solve = PPRSolveCfg(
        alpha=float(model.get("ppr_alpha", 0.15)),
        n_iters=int(model.get("ppr_iters", 100)),
        tol=float(model.get("ppr_tol", 1.0e-8)),
        seed_block=int(model.get("ppr_seed_block", 1024)),
    )
    path, provenance = _ppr_cache_path(cfg, dataset, q, solve)
    if path.exists():
        z = np.load(path)
        print(f"triage: loaded PPR pool from {path}", flush=True)
        return PPRCandidates(
            cand_users=z["cand_users"],
            z_log_ppr=z["z_log_ppr"],
            valid=z["valid"],
        )

    print(
        f"triage: computing PPR pool...",
        flush=True,
    )
    cand = precompute_ppr_candidates(dataset, q=q, solve=solve, device=device)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        cand_users=cand.cand_users,
        z_log_ppr=cand.z_log_ppr,
        valid=cand.valid,
        code_digest=np.str_(provenance["code_digest"]),
        data_digest=np.str_(provenance["data_digest"]),
        dep_versions=np.str_(provenance["dep_versions"]),
    )
    print(
        f"triage: cached PPR pool to {path} (M={cand.m_pool}, "
        f"valid={cand.valid.mean():.3f})",
        flush=True,
    )
    return cand


@cache
def _ppr_code_digest() -> str:
    """
    Hash `triage.ppr`'s source, ignoring comments, docstrings, and formatting.

    The digest is taken over the AST dump with every module, class, and function
    docstring stripped; `ast.dump` omits line and column positions by default.

    Returns
    -------
    str
        SHA-256 hex digest of the normalised source.

    """
    tree = ast.parse(Path(ppr.__file__).read_text())
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        body = node.body
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()


def _ppr_data_digest(dataset: InteractionDataset) -> str:
    """
    Hash the train graph the PPR precompute reads.

    Parameters
    ----------
    dataset : InteractionDataset
        Source of `train_edges` and the index sizes.

    Returns
    -------
    str
        SHA-256 hex digest of the index sizes and the train edges.

    """
    edges = np.ascontiguousarray(dataset.train_edges)
    h = hashlib.sha256()
    h.update(
        f"{dataset.n_users},{dataset.n_items},{edges.dtype},{edges.shape}".encode()
    )
    h.update(edges.tobytes())
    return h.hexdigest()


def _ppr_dep_versions() -> str:
    """Major.minor versions of Python and the numeric libraries the precompute uses."""

    def mm(v: str) -> str:
        return ".".join(v.split(".")[:2])

    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    return (
        f"python={py},numpy={mm(np.__version__)},scipy={mm(scipy.__version__)},"
        f"torch={mm(torch.__version__)}"
    )


def _ppr_cache_path(
    cfg: Config,
    dataset: InteractionDataset,
    q: float,
    solve: PPRSolveCfg,
) -> tuple[Path, dict[str, str]]:
    """
    Resolve the on-disk cache file for a PPR precompute.

    The readable part of the name carries the pool parameters. The trailing tag is a
    digest of the `triage.ppr` source (AST, docstrings stripped), the train graph, and
    the major.minor dependency versions, so any change to the pool's semantics or
    inputs misses the cache.

    Parameters
    ----------
    cfg : Config
        Run configuration supplying dataset and split path.
    dataset : InteractionDataset
        Train graph the transition matrix is built from.
    q : float
        Residual-mass quantile that derives the pool width.
    solve : PPRSolveCfg
        PPR solve configurations; `seed_block` is not part of the key.

    Returns
    -------
    Path
        Cache file path under `<split_dir>/ppr_cache/`.
    dict of str to str
        Provenance (code digest, data digest, dependency versions) to store in the file.

    """
    datasets_home = Path(os.environ.get("DATASETS_HOME", "datasets"))
    provenance = {
        "code_digest": _ppr_code_digest(),
        "data_digest": _ppr_data_digest(dataset),
        "dep_versions": _ppr_dep_versions(),
    }
    tag = hashlib.sha256(
        "|".join(provenance[k] for k in sorted(provenance)).encode()
    ).hexdigest()[:12]
    name = f"q{q}_alpha{solve.alpha}_iters{solve.n_iters}_tol{solve.tol}_{tag}.npz"
    path = datasets_home / cfg.dataset / cfg.split_path / "ppr_cache" / name
    return path, provenance


# Module created by claude-opus-4-8 using prompt: Move load_or_compute_ppr from
# src/triage/model.py to its own module ppr_cache.py where instead of compiling a fixed
# path like
# {root}/{dataset}/{split_path}/ppr_cache/{q}_{alpha}_{n_iters}_{tol}_{carve}.npz
# it adds a hash of three digests: one for src/triage/ppr.py's source, ignoring
# comments, docstrings, and formatting, one for the train graph itself and one for the
# major.minor versions of Python and the numeric libraries the precompute uses. Also
# save the three digests in the .npz next to the pool, as a record of how it was
# produced.
