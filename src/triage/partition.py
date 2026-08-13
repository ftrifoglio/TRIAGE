"""Three-way item partition: head / niche / unpopular."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from common.training.data import InteractionDataset


@dataclass
class Partition:
    """
    Item-index arrays of the three-way partition.

    Attributes
    ----------
    head : np.ndarray of shape (n_head,), int64
        Item idx with degree at or above the head threshold.
    niche : np.ndarray of shape (n_niche,), int64
        Tail item idx with degree-debiased residual at or below the niche quantile.
    unpop : np.ndarray of shape (n_unpop,), int64
        Remaining tail item idx.

    """

    head: np.ndarray
    niche: np.ndarray
    unpop: np.ndarray


def three_way_partition(
    e0: torch.Tensor,
    dataset: InteractionDataset,
    *,
    head_quantile: float,
    niche_quantile: float,
) -> Partition:
    """
    Partition items into head / niche / unpopular.

    Parameters
    ----------
    e0 : torch.Tensor of shape (n_users + n_items, d), float32
        Joint layer-0 embedding table. Expected detached by the caller.
    dataset : InteractionDataset
        Train graph and index sizes.
    head_quantile : float
        Degree quantile separating head from tail items.
    niche_quantile : float
        Coherence quantile separating niche from unpopular items.

    Returns
    -------
    Partition
        Item-index arrays of the three-way partition. Items with no observed train
        interactions carry no neighbourhood statistic and are excluded from the tail
        groups.

    """
    device = e0.device
    n_users = dataset.n_users
    n_items = dataset.n_items
    u_tilde = F.normalize(e0[:n_users], dim=1)
    m = u_tilde.mean(dim=0)
    m_norm2 = (m * m).sum()
    edges = dataset.train_edges
    edge_u = torch.from_numpy(edges[:, 0].astype(np.int64)).to(device)
    edge_i = torch.from_numpy(edges[:, 1].astype(np.int64)).to(device)
    # `pop` (val-inclusive, as in the evaluator) sets the head/tail cut; `deg` (train
    # edges only) is the neighbourhood size used for the centroids and the null. They
    # differ when val_ratio > 0.
    deg = np.bincount(edges[:, 1], minlength=n_items).astype(np.float64)
    d = torch.from_numpy(deg).to(device).to(u_tilde.dtype)
    pop = dataset.item_degrees.astype(np.float64)
    # Calculate the degree-debiased residual (coherence statistic).
    centroid = torch.zeros(
        n_items, u_tilde.shape[1], device=device, dtype=u_tilde.dtype
    )
    centroid.index_add_(0, edge_i, u_tilde[edge_u])
    # Items with no edges get degree 1, `sigma2=1` and `nu_null=0` thus `residual=1`.
    # `deg > 0` excludes them before computing the threshold.
    centroid /= d.clamp(min=1.0).unsqueeze(1)
    sigma2 = 1.0 - (centroid * centroid).sum(dim=1)
    nu_null = (1.0 - 1.0 / d.clamp(min=1.0)) * (1.0 - m_norm2)
    residual = (sigma2 - nu_null).cpu().numpy().astype(np.float64)
    head_thr = np.quantile(pop, head_quantile)
    head_mask = pop >= head_thr
    tail_mask = (deg > 0) & ~head_mask
    tail_residual = residual[tail_mask]
    niche_thr = np.quantile(tail_residual, niche_quantile)
    niche_mask = tail_mask & (residual <= niche_thr)
    unpop_mask = tail_mask & ~niche_mask
    return Partition(
        head=np.flatnonzero(head_mask).astype(np.int64),
        niche=np.flatnonzero(niche_mask).astype(np.int64),
        unpop=np.flatnonzero(unpop_mask).astype(np.int64),
    )
