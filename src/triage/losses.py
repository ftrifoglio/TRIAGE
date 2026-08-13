"""
TRIAGE auxiliary losses: three-way MMD and niche contrastive loss.

Both are closure factories over the `TriageSampler` that holds the warm-up gate `g_t`
and the head/niche/unpop `partition` states. Each loss takes an independent uniform draw
over its partition(s) (decoupled from the BPR batch and from one another) so the
per-step value is an unbiased estimate of the partition-level objective. A loss returns
0 whenever the gate is closed or a partition it uses has fewer than two items.
"""

import numpy as np
import torch

from common.training.encoder import SimGCLEncoder
from common.training.losses import info_nce, mmd_stat_multikernel
from common.training.trainer import AuxLoss, BatchContext

from .sampler import TriageSampler


def _draw(rng: np.random.Generator, group: np.ndarray, n: int) -> np.ndarray:
    """
    Uniform sub-sample of `group` without replacement.

    Parameters
    ----------
    rng : np.random.Generator
        Generator driving the draw.
    group : np.ndarray of shape (n_group,), int64
        Item idx pool to draw from.
    n : int
        Requested sub-sample size.

    Returns
    -------
    np.ndarray of shape (min(n, n_group),), int64
        Item idx drawn without replacement.

    """
    return rng.choice(group, size=min(n, len(group)), replace=False)


def make_mmd_loss(
    sampler: TriageSampler,
    lambda1: float,
    gamma: float,
    n1: int,
    kernel_mul: float,
    kernel_num: int,
    seed: int,
) -> AuxLoss:
    """
    Build the three-way MMD auxiliary loss.

    Pulls the niche embedding distribution toward head geometry and repels it from the
    unpopular distribution, with stop-gradients ensuring niche is the only group the
    loss moves.

    When there is no unpopular group the repulsion term is dropped and the loss is the
    first term alone.

    Parameters
    ----------
    sampler : TriageSampler
        Epoch-state holder supplying `g_t` and `partition`.
    lambda1 : float
        Weight of the regulariser in the joint objective.
    gamma : float
        Weight of the repulsion.
    n1 : int
        Uniform sub-sample size per partition per step.
    kernel_mul : float
        Geometric ratio between consecutive kernel bandwidths.
    kernel_num : int
        Number of RBF kernels in the mixture.
    seed : int
        Seed of the sub-sampling generator, independent of the BPR sampler.

    Returns
    -------
    AuxLoss
        Loss callable returning the gated, weighted MMD term.

    """
    rng = np.random.default_rng(seed)

    def aux(ctx: BatchContext) -> torch.Tensor:
        part = sampler.partition
        if sampler.g_t == 0.0 or part is None:
            return torch.zeros((), device=ctx.item_emb.device)
        if min(len(part.head), len(part.niche)) < 2:
            return torch.zeros((), device=ctx.item_emb.device)

        device = ctx.item_emb.device
        head = ctx.item_emb[torch.from_numpy(_draw(rng, part.head, n1)).to(device)]
        niche = ctx.item_emb[torch.from_numpy(_draw(rng, part.niche, n1)).to(device)]
        if len(part.unpop) < 2:
            hn = mmd_stat_multikernel(head.detach(), niche, kernel_mul, kernel_num)
            return sampler.g_t * lambda1 * hn
        unpop = ctx.item_emb[torch.from_numpy(_draw(rng, part.unpop, n1)).to(device)]

        hn = mmd_stat_multikernel(head.detach(), niche, kernel_mul, kernel_num)
        nu = mmd_stat_multikernel(niche, unpop.detach(), kernel_mul, kernel_num)
        hu = mmd_stat_multikernel(head.detach(), unpop.detach(), kernel_mul, kernel_num)
        return sampler.g_t * lambda1 * (hn + gamma * torch.relu(hu - nu))

    return aux


def make_cl_loss(
    sampler: TriageSampler,
    encoder: SimGCLEncoder,
    lambda2: float,
    tau: float,
    n2: int,
    anchor_source: str,
    seed: int,
) -> AuxLoss:
    """
    Build the contrastive auxiliary loss.

    InfoNCE over two independently noise-perturbed encoder passes, anchored on a uniform
    draw of items with negatives restricted to the same draw.

    Parameters
    ----------
    sampler : TriageSampler
        Epoch-state holder supplying `g_t` and `partition`.
    encoder : SimGCLEncoder
        Encoder whose noisy propagation produces the two contrastive views.
    lambda2 : float
        Weight of the InfoNCE term.
    tau : float
        Temperature for the InfoNCE loss.
    n2 : int
        Sample size per step.
    anchor_source : str
        Where the `n2` anchors are drawn from. `"niche"` is a uniform draw from the
        niche partition. `"batch"` is a uniform draw from the BPR batch.
    seed : int
        Seed of the sub-sampling generator, independent of the BPR sampler.

    Returns
    -------
    AuxLoss
        Auxiliary-loss callable returning the gated, weighted InfoNCE term.

    """
    rng = np.random.default_rng(seed)
    if anchor_source not in ("niche", "batch"):
        raise ValueError(
            f"anchor_source must be 'niche' or 'batch', got {anchor_source!r}"
        )

    def aux(ctx: BatchContext) -> torch.Tensor:
        part = sampler.partition
        if sampler.g_t == 0.0 or part is None:
            return torch.zeros((), device=ctx.item_emb.device)
        device = ctx.item_emb.device
        if anchor_source == "batch":
            pool = torch.unique(ctx.pos_items)
            if pool.numel() < 2:
                return torch.zeros((), device=device)
            pick = _draw(rng, np.arange(pool.numel()), n2)
            anchors = pool[torch.from_numpy(pick).to(device)]
        else:
            if len(part.niche) < 2:
                return torch.zeros((), device=device)
            anchors = torch.from_numpy(_draw(rng, part.niche, n2)).to(device)
        e0 = encoder.initial_table()
        view1 = encoder.propagate(ctx.adj, e0, perturbed=True)
        view2 = encoder.propagate(ctx.adj, e0, perturbed=True)
        z1 = view1[encoder.n_users :][anchors]
        z2 = view2[encoder.n_users :][anchors]
        return sampler.g_t * lambda2 * info_nce(z1, z2, tau)

    return aux
