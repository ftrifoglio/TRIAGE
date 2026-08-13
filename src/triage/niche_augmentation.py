"""Niche augmentation."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from common.training.data import InteractionDataset

from .ppr import _EPS, PPRCandidates


@dataclass
class Augmentation:
    """
    Flat augmentation edge list.

    Attributes
    ----------
    users : torch.Tensor of shape (n_aug,), int64
        User idx in [0, n_users).
    items : torch.Tensor of shape (n_aug,), int64
        Item idx in [0, n_items).

    """

    users: torch.Tensor
    items: torch.Tensor


def select_topA(
    e0: torch.Tensor,
    dataset: InteractionDataset,
    cand: PPRCandidates,
    *,
    niche_items: np.ndarray,
    A: int,
    niche_block: int,
) -> Augmentation:
    """
    Select top-A users for niche augmentation from PPRCandidates.

    Parameters
    ----------
    e0 : torch.Tensor of shape (n_users + n_items, d), float32
        Joint layer-0 embedding table. Expected detached by the caller.
    dataset : InteractionDataset
        Train graph `cand` was computed from. `n_users` offsets the item block in `e0`;
        `train_edges` gives the per-user centroids and degrees of the coherence gate.
    cand : PPRCandidates
        Frozen all-items PPR candidate pool.
    niche_items : np.ndarray of shape (n_niche,), int64
        Niche anchor item idx to emit edges for.
    A : int
        Number of users to attach per anchor.
    niche_block : int
        Number of niche anchors whose semantic affinity is computed per block. Each
        block gathers `niche_block * M * d * 4` bytes of candidate embeddings, ~1 GB at
        4096 anchors, M ~ 1k and d = 64.

    Returns
    -------
    Augmentation
        Flat augmentation edge list.

    """
    device = e0.device
    n_users = dataset.n_users
    cand_users = torch.from_numpy(cand.cand_users[niche_items]).to(device)
    niche_items_t = torch.from_numpy(niche_items).to(device)
    Et = F.normalize(e0, p=2, dim=1)
    niche_emb = Et[n_users + niche_items_t]
    # Confidence-weighted semantic affinity
    user_gates = _coherence_gate(Et, dataset)[cand_users]
    n_niche, m_pool = cand_users.shape
    log_psi = torch.empty((n_niche, m_pool), device=device, dtype=Et.dtype)
    for start in range(0, n_niche, niche_block):
        end = min(start + niche_block, n_niche)
        cand_emb = Et[cand_users[start:end]]
        cos = torch.bmm(cand_emb, niche_emb[start:end].unsqueeze(2)).squeeze(2)
        sim = ((cos + 1.0) * 0.5).clamp(_EPS, 1.0)
        log_psi[start:end] = torch.log((user_gates[start:end] * sim).clamp(_EPS, 1.0))
        del cand_emb
    # Calculate zeta scores
    z_log_ppr = torch.from_numpy(cand.z_log_ppr[niche_items]).to(device)
    valid = torch.from_numpy(cand.valid[niche_items]).to(device)
    z_log_psi = _z_log_psi(log_psi, valid)
    zeta = (z_log_ppr + z_log_psi).masked_fill(~valid, float("-inf"))
    # Top-A selection
    a_eff = min(A, zeta.shape[1])
    top_zeta, top_idx = torch.topk(zeta, k=a_eff, dim=1)
    sel_users = torch.gather(cand_users, 1, top_idx)
    items = niche_items_t.unsqueeze(1).expand(-1, a_eff)
    keep = torch.isfinite(top_zeta)
    return Augmentation(users=sel_users[keep], items=items[keep])


def select_by_rank(
    cand: PPRCandidates,
    *,
    rank: np.ndarray,
    niche_items: np.ndarray,
    A: int,
) -> Augmentation:
    """
    Select the top-A valid pool users per niche anchor by `rank`.

    Parameters
    ----------
    cand : PPRCandidates
        Frozen all-items PPR candidate pool.
    rank : np.ndarray of shape (n_items, M), float32
        Score per pool entry, aligned with `cand.cand_users`.
    niche_items : np.ndarray of shape (n_niche,), int64
        Niche anchor item idx to emit edges for.
    A : int
        Number of users to attach per anchor.

    Returns
    -------
    Augmentation
        Flat augmentation edge list.

    """
    score = torch.from_numpy(rank[niche_items])
    valid = torch.from_numpy(cand.valid[niche_items])
    score = score.masked_fill(~valid, float("-inf"))
    a_eff = min(A, score.shape[1])
    top_score, top_idx = torch.topk(score, k=a_eff, dim=1)
    sel_users = torch.gather(torch.from_numpy(cand.cand_users[niche_items]), 1, top_idx)
    items = torch.from_numpy(niche_items).unsqueeze(1).expand(-1, a_eff)
    keep = torch.isfinite(top_score)
    return Augmentation(users=sel_users[keep], items=items[keep])


def _coherence_gate(Et: torch.Tensor, dataset: InteractionDataset) -> torch.Tensor:
    """
    Compute the per-user coherence gate sigma(-nu_hat).

    Parameters
    ----------
    Et : torch.Tensor of shape (n_users + n_items, d), float32
        L2-normalised joint embedding table.
    dataset : InteractionDataset
        Train graph giving the per-user item neighbourhoods.

    Returns
    -------
    torch.Tensor of shape (n_users,), float32
        Gate per user, in (0, 1).

    """
    device = Et.device
    n_users = dataset.n_users
    i_tilde = Et[n_users:]
    edges = dataset.train_edges
    edge_u = torch.from_numpy(edges[:, 0].astype(np.int64)).to(device)
    edge_i = torch.from_numpy(edges[:, 1].astype(np.int64)).to(device)
    deg = np.bincount(edges[:, 0], minlength=n_users).astype(np.float32)
    centroid = torch.zeros(n_users, Et.shape[1], device=device)
    centroid.index_add_(0, edge_u, i_tilde[edge_i])
    d = torch.from_numpy(deg).to(device).clamp(min=1.0)
    centroid /= d.unsqueeze(1)
    sigma2 = 1.0 - centroid.pow(2).sum(-1).clamp(0.0, 1.0)
    m_norm2 = i_tilde.mean(0).pow(2).sum()
    nu_null = (1.0 - 1.0 / d) * (1.0 - m_norm2)
    nu_hat = d.sqrt() * (sigma2 - nu_null)
    return torch.sigmoid(-nu_hat)


def _z_log_psi(log_psi: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Anchor-centred log-psi over one global std, both estimated on `valid` entries."""
    cnt = valid.sum(dim=1).clamp(min=1).to(log_psi.dtype)
    mu = log_psi.masked_fill(~valid, 0.0).sum(dim=1) / cnt
    centred = log_psi - mu.unsqueeze(1)
    sigma_psi = centred[valid].std(correction=0)
    return centred / (sigma_psi + _EPS)
