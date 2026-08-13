"""
TRIAGE per-epoch state: partition, warm-up gate, and augmented adjacency.

`TriageSampler` implements the `NeighbourhoodSampler` protocol, so it always returns a
sparse CSR propagation adjacency for the current epoch. Additionally, it holds the state
of the gate and partition that the auxiliary losses read.

At the start of each epoch it: (i) reads the layer-0 table from the encoder, (ii)
updates the three-way head/niche/unpopular partition, (iii) evaluates the deterministic
warm-up gate (iv) past the warm-up horizon, selects top-A augmentation users per niche
anchor from the frozen PPR pool.
"""

import numpy as np
import torch

from common.training.data import InteractionDataset, build_norm_adj

from .niche_augmentation import select_by_rank, select_topA
from .partition import Partition, three_way_partition
from .ppr import PPRCandidates


class TriageSampler:
    """Per-epoch partition + niche-augmented propagation adjacency."""

    def __init__(
        self,
        dataset: InteractionDataset,
        base_adj: torch.Tensor,
        cand: PPRCandidates | None,
        *,
        warmup_epochs: int,
        ramp_epochs: int,
        head_quantile: float,
        niche_quantile: float,
        top_a: int,
        affinity_niche_block: int,
        needs_partition: bool,
        swap_tail: bool,
        random_rank: np.ndarray | None,
    ) -> None:
        """
        Store the observed adjacency, the frozen PPR pool, and the knobs.

        Parameters
        ----------
        dataset : InteractionDataset
            Train graph and index sizes used to build the partitions, the coherence gate
            and the augmented adjacency.
        base_adj : torch.Tensor of shape (n_users + n_items, n_users + n_items), float32
            Sparse normalised adjacency of the train graph, returned during warm-up and
            always used for evaluation.
        cand : PPRCandidates or None
            Frozen all-items PPR candidate pool. `None` disables augmentation.
        warmup_epochs : int
            Warm-up horizon `T_w` shared by the gate and the augmentation onset.
        ramp_epochs : int
            Ramp length `T_r` of the gate; augmentation is not ramped.
        head_quantile : float
            Degree quantile separating head from tail items. `0.8` means the top 20% by
            degree counts as "head".
        niche_quantile : float
            Quantile of the degree-debiased residual separating niche from unpopular
            items.
        top_a : int
            Number of augmentation users attached per niche anchor.
        affinity_niche_block : int
            Number of niche anchors whose semantic affinity is computed per block.
        needs_partition : bool
            Whether any enabled module consumes the partition. `False` saves compute
            when MMD, CL and augmentation are all switched off.
        swap_tail : bool
            Exchange the niche and unpopular groups after the cut, so every partition
            consumer targets the less coherent tail group (size `1 - niche_quantile`).
            It changes target coherence and size together.
        random_rank : np.ndarray of shape (n_items, M), float32 or None
            Fixed score per pool entry, aligned with `cand.cand_users`. When used, each
            niche anchor's `A` users are its `top_a` valid pool entries by this score
            instead of by `zeta`. `None` selects by `zeta`.

        """
        if cand is not None and not needs_partition:
            raise ValueError(
                "triage: a PPR candidate pool was given but needs_partition=False; "
                "Set needs_partition=True whenever augmentation is enabled."
            )
        self.dataset = dataset
        self.base_adj = base_adj
        self.cand = cand
        self.warmup_epochs = warmup_epochs
        self.ramp_epochs = ramp_epochs
        self.niche_quantile = niche_quantile
        self.head_quantile = head_quantile
        self.top_a = top_a
        self.affinity_niche_block = affinity_niche_block
        self.needs_partition = needs_partition
        self.swap_tail = swap_tail
        self.random_rank = random_rank

        # Attributes read by the auxiliary losses after each `sample` call
        self.g_t = 0.0
        self.partition: Partition | None = None
        self.last_n_aug = 0

        # Set on the first epoch augmentation runs and never reset
        self._augmentation_active = False

    def sample(self, epoch: int, encoder_state: dict) -> torch.Tensor:
        """
        Return the propagation adjacency for `epoch`, refreshing epoch state.

        Parameters
        ----------
        epoch : int
            Current training epoch (0-indexed).
        encoder_state : dict
            Carries the live encoder under `"encoder"` whose layer-0 table drives the
            partition and the augmentation selection.

        Returns
        -------
        torch.Tensor of shape (n_users + n_items, n_users + n_items), float32
            The observed sparse normalised adjacency during warm-up (or whenever no
            module consumes the partition), or the augmented one past it.

        """
        self.g_t = _warmup_gate(epoch, self.warmup_epochs, self.ramp_epochs)
        if self.g_t == 0.0 or not self.needs_partition:
            self.partition = None
            self.last_n_aug = 0
            return self.base_adj

        # Detached to avoid building an autograd graph as e0 goes on to build the
        # partitions and select the top-A for augmentation. Both are discrete, so no
        # gradient could reach e0 anyway
        e0 = encoder_state["encoder"].initial_table().detach()
        self.partition = three_way_partition(
            e0,
            self.dataset,
            head_quantile=self.head_quantile,
            niche_quantile=self.niche_quantile,
        )
        if self.swap_tail:
            self.partition = Partition(
                head=self.partition.head,
                niche=self.partition.unpop,
                unpop=self.partition.niche,
            )
        if self.cand is None or len(self.partition.niche) == 0:
            self.last_n_aug = 0
            return self.base_adj

        # Top-A selection: proposed vs random (control)
        if self.random_rank is None:
            aug = select_topA(
                e0,
                self.dataset,
                self.cand,
                niche_items=self.partition.niche,
                A=self.top_a,
                niche_block=self.affinity_niche_block,
            )
        else:
            aug = select_by_rank(
                self.cand,
                rank=self.random_rank,
                niche_items=self.partition.niche,
                A=self.top_a,
            )
        extra_edges = np.stack(
            [aug.users.cpu().numpy(), aug.items.cpu().numpy()], axis=1
        )
        self.last_n_aug = len(extra_edges)
        if not self._augmentation_active:
            print(
                f"triage: augmentation active from epoch {epoch}: "
                f"{self.last_n_aug} edges over {len(self.partition.niche)} "
                f"niche anchors",
                flush=True,
            )
            self._augmentation_active = True
        return build_norm_adj(
            self.dataset,
            extra_edges=extra_edges,
        )

    def eval_adj(self) -> torch.Tensor:
        """
        Return the observed adjacency, so augmentation only affects training.

        Returns
        -------
        torch.Tensor of shape (n_users + n_items, n_users + n_items), float32
            The observed sparse normalised adjacency.

        """
        return self.base_adj


def _warmup_gate(epoch: int, warmup_epochs: int, ramp_epochs: int) -> float:
    """
    Deterministic warm-up gate g(t).

    The gate is 0 for `epoch <= warmup_epochs`, then raises linearly to 1.0 in
    `ramp_epochs` and stays at 1.0.

    Parameters
    ----------
    epoch : int
        Current training epoch (0-indexed).
    warmup_epochs : int
        Warm-up horizon T_w.
    ramp_epochs : int
        Ramp length T_r.

    Returns
    -------
    float
        Gate value in [0, 1].

    """
    if epoch <= warmup_epochs:
        return 0.0
    if ramp_epochs <= 0 or epoch > warmup_epochs + ramp_epochs:
        return 1.0
    return (epoch - warmup_epochs) / ramp_epochs
