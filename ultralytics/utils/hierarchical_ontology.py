"""Hierarchical ontology ignore masking & soft-weight BCE helpers for OpenGround-v3.

Prevents mutual suppression between hypernyms and hyponyms (e.g., ``akita`` vs ``dog`` vs
``canine``) even when their CLIP text cosine similarity sits below the flat synonym
threshold (e.g., ``0.55-0.75 < 0.82``), and supports continuous soft pseudo-label weights.
"""

from __future__ import annotations

from collections import deque

import torch
import torch.nn.functional as F


class HierarchicalOntologyMask:
    """Builds a conflict matrix ``M`` where ``M[pos, other] = True`` means ignore negative BCE on ``other``.

    Given a DAG of parent links ``parents[child] = [parent1, ...]``, if a box is labeled
    ``pos``, all ancestors (up to ``max_ancestor_hops``) and optionally descendants
    (up to ``max_descendant_hops``) are shielded from negative classification penalties.
    Can also be unioned with a flat cosine near-synonym threshold.
    """

    def __init__(
        self,
        num_classes: int,
        parents: dict[int, list[int]] | None = None,
        max_ancestor_hops: int = 3,
        max_descendant_hops: int = 2,
    ) -> None:
        """Initialize the hierarchical DAG mask builder."""
        self.num_classes = int(num_classes)
        self.parents: dict[int, list[int]] = {
            int(k): [int(p) for p in v if 0 <= int(p) < self.num_classes]
            for k, v in (parents or {}).items()
            if 0 <= int(k) < self.num_classes
        }
        self.children: dict[int, list[int]] = {}
        for child, p_list in self.parents.items():
            for p in p_list:
                self.children.setdefault(p, []).append(child)
        self.max_ancestor_hops = max(0, int(max_ancestor_hops))
        self.max_descendant_hops = max(0, int(max_descendant_hops))

    def _bfs(self, start: int, adj: dict[int, list[int]], max_hops: int) -> set[int]:
        if max_hops <= 0 or start not in adj:
            return set()
        visited: set[int] = set()
        q: deque[tuple[int, int]] = deque([(start, 0)])
        while q:
            node, depth = q.popleft()
            if depth >= max_hops:
                continue
            for nxt in adj.get(node, ()):
                if nxt != start and nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, depth + 1))
        return visited

    def build_conflict_matrix(
        self,
        device: torch.device | str = "cpu",
        prototypes: torch.Tensor | None = None,
        sem_neg_ignore_thr: float = 0.0,
    ) -> torch.Tensor:
        """Return float conflict matrix ``[Nc, Nc]`` (1.0 = ignore negative BCE on col given pos row)."""
        nc = self.num_classes
        mat = torch.zeros((nc, nc), dtype=torch.float32, device=device)
        for c in range(nc):
            ign = self._bfs(c, self.parents, self.max_ancestor_hops) | self._bfs(
                c, self.children, self.max_descendant_hops
            )
            if ign:
                idx = torch.tensor(sorted(ign), dtype=torch.long, device=device)
                mat[c, idx] = 1.0

        if prototypes is not None and sem_neg_ignore_thr > 0.0:
            p_norm = F.normalize(prototypes.detach().float().to(device), dim=-1)
            cos = torch.matmul(p_norm, p_norm.transpose(0, 1))
            sem_mat = (cos > float(sem_neg_ignore_thr)).to(dtype=torch.float32)
            sem_mat.fill_diagonal_(0.0)
            mat = torch.maximum(mat, sem_mat)
        return mat

    @staticmethod
    def compute_keep_mask(target_scores: torch.Tensor, conflict_matrix: torch.Tensor) -> torch.Tensor:
        """Return multiplicative keep mask ``[B, N, Nc]`` (0 = shielded negative, 1 = active loss).

        Args:
            target_scores (torch.Tensor): Positive target scores ``[B, N, Nc]`` in ``[0, 1]``.
            conflict_matrix (torch.Tensor): Output of :meth:`build_conflict_matrix`, shape ``[Nc, Nc]``.
        """
        pos_mask = target_scores > 0.0
        pos_f = pos_mask.to(dtype=conflict_matrix.dtype)
        # ignore[b, n, j] = any positive i in target_scores[b, n] with conflict_matrix[i, j] == 1
        ignore = (torch.matmul(pos_f, conflict_matrix) > 0.0) & (~pos_mask)
        return (~ignore).to(dtype=target_scores.dtype)


def apply_soft_weight_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    anchor_weights: torch.Tensor | None = None,
    keep_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute BCE loss weighted by per-anchor soft pseudo-label confidence and optional ignore mask.

    Args:
        logits (torch.Tensor): Raw class logits ``[B, N, Nc]``.
        targets (torch.Tensor): Soft targets ``[B, N, Nc]`` in ``[0, 1]``.
        anchor_weights (torch.Tensor | None): Optional ``[B, N]`` or ``[B, N, 1]`` soft confidence weights
            (e.g., ``1.0`` for human GT, ``0.2-0.85`` for recovered pseudo-boxes).
        keep_mask (torch.Tensor | None): Optional ``[B, N, Nc]`` multiplicative mask from
            :meth:`HierarchicalOntologyMask.compute_keep_mask`.
    """
    bce = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none")
    if keep_mask is not None:
        bce = bce * keep_mask.float()
    if anchor_weights is not None:
        w = anchor_weights.float()
        if w.ndim == bce.ndim - 1:
            w = w.unsqueeze(-1)
        bce = bce * w
    denom = targets.float().sum().clamp_min(1.0)
    return bce.sum() / denom
