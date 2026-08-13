"""Personalised PageRank (PPR) candidate pool."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch

from common.training.data import InteractionDataset

_EPS = 1e-12


@dataclass
class PPRSolveCfg:
    """
    PPR solve configurations.

    Attributes
    ----------
    alpha : float
        Teleport (restart) probability.
    n_iters : int
        Maximum number of power-iteration steps.
    tol : float or None
        Early-stop threshold on the max coordinate change between iterates.
    seed_block : int
        Number of PPR vectors computed per block.

    """

    alpha: float
    n_iters: int
    tol: float | None
    seed_block: int


@dataclass
class PPRCandidates:
    """
    Frozen all-items PPR candidate pool.

    Attributes
    ----------
    cand_users : np.ndarray of shape (n_items, M), int64
        Top-M user idx by PPR mass, 1-hop neighbours excluded.
    z_log_ppr : np.ndarray of shape (n_items, M), float32
        Anchor-centred log-PPR divided by their standard deviation.
    valid : np.ndarray of shape (n_items, M), bool
        `False` where the candidate's mass is at or below its stationary share, or the
        candidate is a 1-hop user (only present when fewer than M other users exist).
        Use to slice `z_log_ppr` or to set invalid values to -inf.

    """

    cand_users: np.ndarray
    z_log_ppr: np.ndarray
    valid: np.ndarray

    @property
    def m_pool(self) -> int:
        """Pool width M."""
        return self.cand_users.shape[1]


@dataclass
class PPRPass:
    """
    Output of one PPR pass.

    Attributes
    ----------
    k_q : np.ndarray of shape (n_items,), int64
        PPR rank at which cumulative residual mass first reaches `q` of the anchor's
        total residual mass.
    cand_users : np.ndarray of shape (n_items, M), int64 or None
        Top-M user idx by PPR mass, where M is the `keep` of the pass. `None` when
        `keep` is `None` (first pass).
    ppr_mass : np.ndarray of shape (n_items, M), float64 or None
        Raw PPR mass of the pool (-inf on masked 1-hop users). `None` when `keep` is
        `None` (first pass).
    valid : np.ndarray of shape (n_items, M), bool or None
        `False` where the candidate's mass is at or below its stationary share, or the
        candidate is a 1-hop user (only present when fewer than M other users exist).
        `None` when `keep` is `None` (first pass).

    """

    k_q: np.ndarray
    cand_users: np.ndarray | None
    ppr_mass: np.ndarray | None
    valid: np.ndarray | None


def precompute_ppr_candidates(
    dataset: InteractionDataset,
    *,
    q: float,
    solve: PPRSolveCfg,
    device: str,
) -> PPRCandidates:
    """
    Precompute the PPR pool.

    Two passes over the same PPR recurrence using power iteration to convergence (`tol`)
    or up to `n_iters` each pass. The first pass only collects the per-anchor PPR rank
    at which cumulative residual mass first reaches `q` of the anchor's total residual
    mass; without materialising dense float64 objects of shape (n_items, n_users).

    After the first pass `M` is derived using a median heuristic (pool is wide enough
    for at least half the anchors to hold `q` of their self-attributable mass).

    The second pass materialises the top-`M` all-items PPR vectors.

    Finally, the PPR values are transformed to z-log scores.

    The transformed vectors contains non-finite values and are meant to be masked using
    `valid`.

    Parameters
    ----------
    dataset : InteractionDataset
        Train graph and index sizes.
    q : float
        Residual-mass quantile.
    solve : PPRSolveCfg
        PPR solve configurations.
    device : str
        Torch device onto which power iteration runs.

    Returns
    -------
    PPRCandidates
        Frozen all-items PPR candidate pool.

    """
    P = _build_transition(dataset).to(device)
    item_users = _item_to_users(dataset)
    anchors = np.arange(dataset.n_items, dtype=np.int64)
    first = _one_ppr_pass(
        dataset,
        P,
        item_users,
        anchors,
        q=q,
        keep=None,
        solve=solve,
        device=device,
    )
    k_pos = first.k_q[first.k_q > 0]
    if k_pos.size == 0:
        raise ValueError("no anchor carries PPR residual mass; cannot derive M")
    M = int(np.median(k_pos))
    second = _one_ppr_pass(
        dataset,
        P,
        item_users,
        anchors,
        q=q,
        keep=M,
        solve=solve,
        device=device,
    )
    assert second.cand_users is not None
    assert second.ppr_mass is not None and second.valid is not None
    return PPRCandidates(
        cand_users=second.cand_users,
        z_log_ppr=_z_log_ppr(second.ppr_mass, second.valid),
        valid=second.valid,
    )


def _one_ppr_pass(
    dataset: InteractionDataset,
    P: torch.Tensor,
    item_users: dict[int, np.ndarray],
    anchors: np.ndarray,
    *,
    q: float,
    keep: int | None,
    solve: PPRSolveCfg,
    device: str,
) -> PPRPass:
    """
    Run one PPR pass over `anchors` and return per-anchor residual-mass statistics.

    Parameters
    ----------
    dataset : InteractionDataset
        Train graph and index sizes.
    P : torch.Tensor of shape (n_users + n_items, n_users + n_items), float32
        Sparse column-stochastic transition AD^{-1}.
    item_users : dict[int, np.ndarray]
        Item to users mapping.
    anchors : np.ndarray of shape (n_items,), int64
        Item idx to seed the walk at.
    q : float
        Residual-mass quantile.
    keep : int or None
        Pool width to retain per anchor. `None` only returns the per-anchor PPR ranks at
        which cumulative residual mass first reaches `q` of the anchor's total residual
        mass.
    solve : PPRSolveCfg
        PPR solve configurations.
    device : str
        Torch device onto which power iteration runs.

    Returns
    -------
    PPRPass
        Per-anchor `k_q`, plus the retained pool when `keep` is set.

    """
    n_users, n_items = dataset.n_users, dataset.n_items
    n = n_users + n_items
    n_edges = int(dataset.train_edges.shape[0])
    seed_block = min(solve.seed_block, anchors.shape[0])
    deg = np.bincount(dataset.train_edges[:, 0].astype(np.int64), minlength=n_users)
    deg_t = torch.from_numpy(deg.astype(np.float64)).to(device)
    # Stationary share of the walk per user, d_u / 2|E|
    base = (deg_t / (2.0 * n_edges)).unsqueeze(1)  # (n_users, 1)
    q_t = float(q)
    k_chunks: list[np.ndarray] = []
    cand_chunks: list[np.ndarray] = []
    mass_chunks: list[np.ndarray] = []
    valid_chunks: list[np.ndarray] = []
    for start in range(0, anchors.shape[0], seed_block):
        block = anchors[start : start + seed_block]
        b = block.shape[0]
        cols = torch.arange(b, device=device)
        seed_rows = torch.from_numpy((n_users + block).astype(np.int64)).to(device)
        S = torch.zeros((n, b), device=device)
        # Initialize personalised vectors
        S[seed_rows, cols] = 1.0
        Pi = _power_iterate(P, S, solve)  # (n, b)
        user_mass = Pi[:n_users].clone()  # (n_users, b)
        del S, Pi
        # Set 1-hop users to -inf so cannot be selected
        mr, mc = _existing_edge_mask(block, item_users, device)
        if mr is not None:
            user_mass[mr, mc] = float("-inf")
        # Clamps to 0 so k in invariant to 1-hop users (-inf)
        user_residual = (user_mass.double() - base).clamp_(min=0.0)  # (n_users, b)
        order = torch.argsort(user_mass, dim=0, descending=True)
        anchor_cum_residual = torch.gather(user_residual, 0, order).cumsum(0)
        anchor_total_residual = user_residual.sum(0)
        reached = anchor_cum_residual >= (q_t * anchor_total_residual).unsqueeze(0)
        reached[-1, :] = True
        # First rank reaching q of the residual-mass
        k = reached.to(torch.int8).argmax(0) + 1
        k = torch.where(anchor_total_residual > 0.0, k, torch.zeros_like(k))
        k_chunks.append(k.cpu().numpy().astype(np.int64))
        del order, anchor_cum_residual, reached
        if keep is not None:
            ppr_val, cand = torch.topk(user_mass, k=min(keep, n_users), dim=0)
            ppr_val = ppr_val.t().contiguous()  # (b, k)
            cand = cand.t().contiguous()  # (b, k)
            cand_residual = ppr_val.double() - base[cand, 0]  # (b, k)
            # Rejects reached users at or below stationary share (0 < ppr_val <= base),
            # unreached users (ppr_val == 0) and 1-hop users (ppr_val = -inf).
            valid = cand_residual > 0.0
            cand_chunks.append(cand.cpu().numpy())
            mass_chunks.append(ppr_val.cpu().numpy().astype(np.float64))
            valid_chunks.append(valid.cpu().numpy())
        del user_mass, user_residual
    if keep is None:
        return PPRPass(
            k_q=np.concatenate(k_chunks),
            cand_users=None,
            ppr_mass=None,
            valid=None,
        )
    return PPRPass(
        k_q=np.concatenate(k_chunks),
        cand_users=np.concatenate(cand_chunks).astype(np.int64),
        ppr_mass=np.concatenate(mass_chunks),
        valid=np.concatenate(valid_chunks),
    )


def _power_iterate(
    P: torch.Tensor, S: torch.Tensor, solve: PPRSolveCfg
) -> torch.Tensor:
    """PPR power iteration from teleport columns `S`; returns the converged iterate."""
    alpha, tol = solve.alpha, solve.tol
    Pi = S.clone()
    for _ in range(solve.n_iters):
        Pi_next = (1.0 - alpha) * torch.sparse.mm(P, Pi) + alpha * S
        if tol is not None and torch.max(torch.abs(Pi_next - Pi)).item() < tol:
            return Pi_next
        Pi = Pi_next
    return Pi


def _z_log_ppr(ppr_mass: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Anchor-centred log-PPR over one global std, both estimated on `valid` entries."""
    log_ppr = np.log(np.clip(ppr_mass, _EPS, None))
    cnt = np.clip(valid.sum(axis=1), 1, None).astype(np.float64)
    mu = np.where(valid, log_ppr, 0.0).sum(axis=1) / cnt
    centred = log_ppr - mu[:, None]
    sigma_pi = float(np.std(centred[valid])) if valid.any() else 0.0
    return (centred / (sigma_pi + _EPS)).astype(np.float32)


def _build_transition(dataset: InteractionDataset) -> torch.Tensor:
    """Column-stochastic random-walk transition AD^{-1}."""
    n_users, n_items = dataset.n_users, dataset.n_items
    n = n_users + n_items
    rows = dataset.train_edges[:, 0]
    cols = dataset.train_edges[:, 1] + n_users
    all_rows = np.concatenate([rows, cols])
    all_cols = np.concatenate([cols, rows])
    data = np.ones(all_rows.shape[0], dtype=np.float32)
    a = sp.coo_matrix((data, (all_rows, all_cols)), shape=(n, n))
    deg = np.asarray(a.sum(axis=0)).ravel()
    deg_inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0).astype(
        np.float32
    )
    p = (a @ sp.diags(deg_inv)).tocoo()
    indices = torch.from_numpy(np.vstack([p.row, p.col]).astype(np.int64))
    values = torch.from_numpy(p.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, (n, n)).coalesce().to_sparse_csr()


def _item_to_users(dataset: InteractionDataset) -> dict[int, np.ndarray]:
    """Invert train edges to item to users mapping."""
    m: dict[int, list[int]] = defaultdict(list)
    for u, i in dataset.train_edges:
        m[int(i)].append(int(u))
    return {i: np.asarray(v, dtype=np.int64) for i, v in m.items()}


def _existing_edge_mask(
    block_items: np.ndarray, item_users: dict[int, np.ndarray], device: str
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Paired (user, block-item) indices of train edges, used to mask `user_mass`."""
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for local, j in enumerate(block_items):
        us = item_users.get(int(j))
        if us is not None and us.size:
            rows.append(us)
            cols.append(np.full(us.size, local, dtype=np.int64))
    if not rows:
        return None, None
    mr = torch.from_numpy(np.concatenate(rows)).to(device)
    mc = torch.from_numpy(np.concatenate(cols)).to(device)
    return mr, mc
