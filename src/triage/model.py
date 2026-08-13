"""TRIAGE bundle: encoder + TRIAGE sampler + aux MMD and CL losses."""

import numpy as np

from common.training.config import Config
from common.training.data import InteractionDataset, build_norm_adj
from common.training.encoder import SimGCLEncoder
from common.training.registry import ModelBundle, register_model

from .losses import make_cl_loss, make_mmd_loss
from .ppr_cache import load_or_compute_ppr
from .sampler import TriageSampler


@register_model("triage")
def build(cfg: Config, dataset: InteractionDataset, device: str) -> ModelBundle:
    """
    Build the TRIAGE bundle.

    Parameters
    ----------
    cfg : Config
        Full run configuration.
    dataset : InteractionDataset
        Train graph and index sizes used to size the encoder, build the initial
        normalised adjacency, load/compute the PPR pool and initialise the sampler.
    device : str
        Torch device onto which the normalised adjacency is moved and where PPR power
        iteration runs.

    Returns
    -------
    ModelBundle
        Bundle of the SimGCL encoder, the `TriageSampler`, and the auxiliary losses.

    """
    model = cfg.model
    # MMD parameters
    lambda1 = float(model.get("lambda1", 0.1))
    n1 = int(model.get("n1", 256))
    kernel_mul = float(model.get("kernel_mul", 2.0))
    kernel_num = int(model.get("kernel_num", 5))
    gamma = float(model.get("gamma", 0.5))
    # CL parameters
    lambda2 = float(model.get("lambda2", 0.5))
    n2 = int(model.get("n2", 256))
    tau = float(model.get("tau", 0.2))
    # Partition/augmentation parameters
    niche_quantile = float(model.get("niche_quantile", 0.5))
    top_a = int(model.get("top_A", 1))
    affinity_niche_block = int(model.get("affinity_niche_block", 4096))
    # Phasing parameters
    warmup_epochs = int(model.get("T_w", 10))
    ramp_epochs = int(model.get("T_r", 10))
    # Ablation switches
    use_mmd = bool(model.get("use_mmd", True))
    use_cl = bool(model.get("use_cl", True))
    use_aug = bool(model.get("use_aug", True))
    aug_select = str(model.get("aug_select", "zeta"))
    assert aug_select in ("zeta", "random"), f"triage: aug_select={aug_select!r}"
    swap_tail = bool(model.get("swap_tail", False))
    cl_anchors = str(model.get("cl_anchors", "niche"))
    assert cl_anchors in ("niche", "batch"), f"triage: cl_anchors={cl_anchors!r}"

    encoder = SimGCLEncoder(
        n_users=dataset.n_users,
        n_items=dataset.n_items,
        emb_dim=cfg.encoder.emb_dim,
        n_layers=cfg.encoder.n_layers,
        eps=cfg.encoder.eps,
        readout_ego=cfg.encoder.readout_ego,
    )
    base_adj = build_norm_adj(dataset).to(device)

    cand = None
    if use_aug:
        cand = load_or_compute_ppr(cfg, dataset, device)
        # top_A is clamped to M in the selectors, here we log how much freedom psi has
        # to influence top_A. If M = top_A, psi is inert.
        print(
            f"triage: PPR pool M={cand.m_pool}, top_A={top_a}, "
            f"M/top_A={cand.m_pool / top_a:.1f}",
            flush=True,
        )

    random_rank = None
    if aug_select == "random":
        assert cand is not None, "triage: aug_select='random' needs use_aug"
        rng = np.random.default_rng(cfg.seed + 3)
        random_rank = rng.random(cand.cand_users.shape, dtype=np.float32)

    sampler = TriageSampler(
        dataset,
        base_adj,
        cand,
        warmup_epochs=warmup_epochs,
        ramp_epochs=ramp_epochs,
        head_quantile=cfg.eval.head_quantile,
        niche_quantile=niche_quantile,
        top_a=top_a,
        affinity_niche_block=affinity_niche_block,
        needs_partition=use_mmd or use_cl or use_aug,
        swap_tail=swap_tail,
        random_rank=random_rank,
    )

    aux_losses = []
    if use_cl:
        aux_losses.append(
            make_cl_loss(
                sampler,
                encoder,
                lambda2,
                tau,
                n2,
                cl_anchors,
                cfg.seed + 1,
            )
        )
    if use_mmd:
        aux_losses.append(
            make_mmd_loss(
                sampler,
                lambda1,
                gamma,
                n1,
                kernel_mul,
                kernel_num,
                cfg.seed + 2,
            )
        )
    return ModelBundle(
        encoder=encoder,
        neighbourhood_sampler=sampler,
        aux_losses=aux_losses,
    )
