"""Text-Guided Adaptive Dendrogram Cut (TG-ADC) v4.0 — single-pass top-down tree cut.

Core innovation: single-pass top-down dendrogram cut guided by per-leaf text-driven
thresholds. Each leaf declares its own merge tolerance τᵢ. The strictest constraint
propagates upward via min. Then a top-down recursive pass decides at each internal
node: if merge_height ≤ τ → merge entire subtree; else → split and recurse.

This replaces the v3.0 two-stage approach (coarse base cut + selective refinement)
with a clean single-pass algorithm.

Algorithm:
  1. Per frame: pairwise cosine distance → scipy agglomerative (average linkage)
  2. threshold[i] = sim_low + (1 - norm_attn[i]) * (sim_high - sim_low)
  3. Bottom-up: τ[node] = min(τ[left], τ[right])  ← finest granularity wins
  4. Top-down recursive cut: h ≤ τ → merge; h > τ → split + recurse
  5. Weighted-average merge within each cluster (segment softmax)
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


# ═══════════════════════════════════════════════════════════════
# Per-frame similarity
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_frame_similarities(
    hs_vis: torch.Tensor,        # [V, D] L2-normalized visual hidden states
    pos_t_ids: torch.Tensor,      # [V] T coordinate from position_ids[0,0,vis_range]
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Group visual tokens by frame (T position), compute pairwise cosine distance.

    Returns: dict mapping frame_t -> (local_indices [n_f], dist_matrix [n_f, n_f])
    """
    unique_frames, inverse = pos_t_ids.unique(return_inverse=True)
    result = {}

    for j, frame_t in enumerate(unique_frames.tolist()):
        frame_mask = inverse == j
        local_idx = frame_mask.nonzero(as_tuple=True)[0]
        n_f = len(local_idx)
        if n_f <= 1:
            continue

        hs_frame = hs_vis[local_idx]
        cos_sim = hs_frame @ hs_frame.T
        cos_sim = cos_sim.clamp(-1.0, 1.0)
        dist_matrix = 1.0 - cos_sim
        dist_matrix.fill_diagonal_(float('inf'))

        result[int(frame_t)] = (local_idx, dist_matrix)

    return result


# ═══════════════════════════════════════════════════════════════
# Per-token adaptive thresholds from text attention
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_per_token_thresholds(
    text_attn_scores: torch.Tensor,  # [V] text→visual attention per token
    sim_low: float,
    sim_high: float,
) -> torch.Tensor:
    """Map each token's text attention to a cosine-distance merge threshold.

    High attention → low threshold (strict, preserve detail).
    Low attention  → high threshold (aggressive, merge freely).

    Formula: threshold[i] = sim_low + (1 - norm_attn[i]) * (sim_high - sim_low)
    """
    if len(text_attn_scores) <= 1:
        return torch.ones_like(text_attn_scores) * sim_high

    attn_min = text_attn_scores.min()
    attn_max = text_attn_scores.max()
    attn_range = attn_max - attn_min

    if attn_range < 1e-8:
        return torch.full_like(text_attn_scores, (sim_low + sim_high) / 2.0)

    norm_attn = (text_attn_scores - attn_min) / attn_range
    thresholds = sim_low + (1.0 - norm_attn) * (sim_high - sim_low)
    return thresholds


# ═══════════════════════════════════════════════════════════════
# Adaptive Dendrogram Cut (the core TG-ADC algorithm)
# ═══════════════════════════════════════════════════════════════

def _collect_leaves_from_Z(node: int, n: int, Z: np.ndarray) -> List[int]:
    """Collect all leaf indices under a dendrogram node (Z-matrix based)."""
    if node < n:
        return [node]
    k = node - n
    left = int(Z[k, 0])
    right = int(Z[k, 1])
    return _collect_leaves_from_Z(left, n, Z) + _collect_leaves_from_Z(right, n, Z)


# Legacy adapter: _collect_leaves(node, children) used by recovery.py
def _collect_leaves(node: int, children: dict) -> List[int]:
    """Collect all leaf indices under a dendrogram node (dict-based, legacy)."""
    if node not in children:
        return [node]
    c1, c2 = children[node]
    return _collect_leaves(c1, children) + _collect_leaves(c2, children)


def text_guided_cut(
    Z: np.ndarray,          # [n-1, 4] scipy linkage matrix
    n: int,                  # number of leaf tokens
    tau: np.ndarray,         # [n] per-leaf cut thresholds (cosine distance)
) -> List[List[int]]:
    """Single-pass top-down dendrogram cut guided by per-leaf thresholds.

    Step 1 (Bottom-up): propagate τ via min — the strictest constraint wins.
        τ_node[k] = min(τ_node[left], τ_node[right])
        This means if ANY leaf in a subtree demands fine granularity (low τ),
        the entire subtree inherits that constraint.

    Step 2 (Top-down): recursive decision at each internal node.
        if merge_height ≤ τ_node → MERGE: output subtree as one cluster
        if merge_height > τ_node → SPLIT: recurse on left and right children

    This replaces the v3.0 two-stage approach (coarse base cut + selective
    refinement) with a single clean tree traversal. No percentile heuristics.
    Each leaf declares its need upfront; merge only happens when all leaves
    in the subtree agree.
    """
    if n <= 1:
        return [[0]] if n == 1 else []

    # Step 1: bottom-up min propagation
    tau_node = [0.0] * (2 * n - 1)
    for i in range(n):
        tau_node[i] = float(tau[i])

    for k in range(n - 1):
        left = int(Z[k, 0])
        right = int(Z[k, 1])
        tau_node[n + k] = min(tau_node[left], tau_node[right])

    # Step 2: top-down recursive cut
    def cut(node: int) -> List[List[int]]:
        if node < n:
            return [[node]]

        k = node - n
        h = float(Z[k, 2])

        if h <= tau_node[node] + 1e-8:
            return [_collect_leaves_from_Z(node, n, Z)]
        else:
            left = int(Z[k, 0])
            right = int(Z[k, 1])
            return cut(left) + cut(right)

    root = 2 * n - 2
    return cut(root)


# ─── Legacy v3.0 API (kept for recovery compatibility) ───

def dendrogram_cut_at_height(
    Z: np.ndarray,
    n: int,
    uniform_height: float,
) -> List[List[int]]:
    """Cut the entire dendrogram at a uniform height using scipy fcluster."""
    if n <= 1:
        return [[0]] if n == 1 else []
    labels = fcluster(Z, t=uniform_height, criterion='distance')
    clusters = {}
    for i, label in enumerate(labels):
        clusters.setdefault(label, []).append(i)
    return list(clusters.values())


def dendrogram_subtree_recut(
    Z_full: np.ndarray,      # full linkage for the frame [n-1, 4]
    n_full: int,              # total tokens in this frame
    member_indices: np.ndarray,  # [k] which leaf indices (local) belong to the over-merged cluster
    strict_factor: float,     # < 1.0 → stricter (lower cut height = finer)
) -> List[List[int]]:
    """Recovery: re-cut a cluster's members at a stricter (lower) height.

    Uses fcluster at a strict percentile-based height for robustness.
    (Recovery cannot use text_guided_cut because per-leaf τ values are
    not available at recovery time — only merged-token scores exist.)
    """
    k = len(member_indices)
    if k <= 1:
        return [list(range(k))]

    all_heights = Z_full[:, 2]
    low_pct = float(np.percentile(all_heights, 25))
    strict_h = max(0.005, low_pct * strict_factor)

    labels = fcluster(Z_full, t=strict_h, criterion='distance')

    member_list = [int(x) for x in member_indices]
    sub_groups = {}
    for leaf in member_list:
        label = labels[leaf]
        sub_groups.setdefault(label, []).append(leaf)

    member_to_local = {m: i for i, m in enumerate(member_list)}
    result = []
    for group in sub_groups.values():
        local_indices = [member_to_local[g] for g in group if g in member_to_local]
        if local_indices:
            result.append(local_indices)

    if len(result) <= 1:
        return [list(range(k))]

    return result


# ═══════════════════════════════════════════════════════════════
# Main merge graph builder (hierarchical, TG-ADC)
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def build_merge_graph(
    frame_sims: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    thresholds: torch.Tensor,  # [V]
    linkage_method: str = 'average',
) -> Tuple[List[List[int]], Dict[int, dict]]:
    """Build merge clusters using hierarchical agglomerative clustering + TG-ADC.

    For each frame:
      1. Extract pre-computed pairwise cosine distance matrix
      2. Run scipy agglomerative clustering → linkage Z
      3. Adaptive cut using per-token thresholds
      4. Save linkage + metadata for potential recovery

    Returns:
      clusters: list of clusters (each = list of global visual indices [0..V-1])
      dendro_state: {frame_t: {Z, n, local_idx, thresholds, hs_norm}}
        (saved for recovery — only populated for frames with >1 token)
    """
    V = len(thresholds)
    all_clusters = []
    dendro_state = {}

    for frame_t, (local_idx, dist_matrix) in frame_sims.items():
        n_f = len(local_idx)

        if n_f <= 1:
            # Singleton — no clustering needed
            for idx in local_idx:
                all_clusters.append([int(idx.item())])
            continue

        # Per-frame thresholds
        thresh_f = thresholds[local_idx]  # [n_f]

        # Convert distance matrix → scipy condensed form (upper triangle, no diagonal)
        dist_np = dist_matrix.cpu().numpy()
        i_upper = np.triu_indices(n_f, k=1)
        condensed = dist_np[i_upper[0], i_upper[1]]

        # Handle numerical issues: ensure no NaN or negative distances
        condensed = np.nan_to_num(condensed, nan=1.0, posinf=1.0, neginf=0.0)
        condensed = np.clip(condensed, 0.0, 2.0)

        # Run hierarchical clustering
        try:
            Z = linkage(condensed, method=linkage_method)
        except Exception:
            # Fallback: if linkage fails, keep all tokens as singletons
            for idx in local_idx:
                all_clusters.append([int(idx.item())])
            continue

        # TG-ADC v4.0: single-pass top-down text-guided cut
        sub_clusters = text_guided_cut(Z, n_f, thresh_f.cpu().numpy())

        # Map local-in-frame indices → global visual indices
        for sc in sub_clusters:
            global_cluster = [int(local_idx[i].item()) for i in sc]
            all_clusters.append(global_cluster)

        # Save dendrogram state for recovery
        dendro_state[int(frame_t)] = {
            'Z': Z,
            'n': n_f,
            'local_idx': local_idx.cpu(),
            'thresholds': thresh_f.cpu(),
        }

    # Add singleton clusters for tokens not in any multi-token frame
    assigned = set()
    for c in all_clusters:
        assigned.update(c)
    for i in range(V):
        if i not in assigned:
            all_clusters.append([i])

    return all_clusters, dendro_state


# ═══════════════════════════════════════════════════════════════
# Token merging within a cluster (batched — single GPU pass)
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_cluster_weights(
    hs_cluster: torch.Tensor,  # [k, D]
    centroid: torch.Tensor,    # [D]
) -> torch.Tensor:
    """Per-cluster merge weights: softmax of cosine similarity to centroid."""
    hs_norm = hs_cluster.float()
    hs_norm = hs_norm / hs_norm.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    centroid_norm = centroid.float()
    centroid_norm = centroid_norm / centroid_norm.norm(dim=-1).clamp(min=1e-8)
    cos_sim = (hs_norm * centroid_norm).sum(dim=-1)
    weights = F.softmax(cos_sim, dim=0)
    return weights.to(hs_cluster.dtype)


@torch.no_grad()
def _merge_mrope_positions(
    pos_ids_cluster: torch.Tensor,  # [3, k]
    weights: torch.Tensor,           # [k]
) -> torch.Tensor:
    """Per-cluster mRoPE merge."""
    w = weights.float()
    t_avg = (pos_ids_cluster[0].float() * w).sum()
    h_avg = (pos_ids_cluster[1].float() * w).sum()
    w_avg = (pos_ids_cluster[2].float() * w).sum()
    merged = torch.stack([
        torch.round(t_avg).to(pos_ids_cluster.dtype),
        h_avg.round().to(pos_ids_cluster.dtype),
        w_avg.round().to(pos_ids_cluster.dtype),
    ])
    return merged


@torch.no_grad()
def _build_cluster_index(clusters: List[List[int]], V: int, device) -> torch.Tensor:
    """Build cluster_of[v] = c_idx mapping for every visual token."""
    cluster_of = torch.empty(V, dtype=torch.long, device=device)
    for c_idx, members in enumerate(clusters):
        for v in members:
            cluster_of[v] = c_idx
    return cluster_of


@torch.no_grad()
def _segment_softmax(values: torch.Tensor, segments: torch.Tensor,
                     n_segments: int) -> torch.Tensor:
    """Softmax within each segment."""
    exp_v = torch.exp(values.float())
    exp_sum = torch.zeros(n_segments, dtype=torch.float32, device=values.device)
    exp_sum.index_add_(0, segments, exp_v)
    result = exp_v / exp_sum[segments].clamp(min=1e-12)
    return result.to(values.dtype)


# ═══════════════════════════════════════════════════════════════
# Main merge entry point (batched — single GPU pass per operation)
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def merge_tokens_by_clustering(
    hidden_states: torch.Tensor,       # [1, seq_len, D]
    vis_start: int,
    vis_count: int,
    clusters: List[List[int]],         # each cluster: list of local indices [0, V-1]
    position_ids: torch.Tensor,        # [3, 1, seq_len]
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],  # (cos, sin)
    causal_mask,
    cache_position: torch.Tensor,      # [seq_len]
) -> dict:
    """Merge visual tokens by cluster assignments. Each cluster → 1 merged token.

    All merges batched with scatter (index_add_) operations.
    """
    n_vis = vis_count
    seq_len = hidden_states.shape[1]
    vis_end = vis_start + n_vis
    n_clusters = len(clusters)

    if n_clusters == n_vis:
        return {
            "hidden_states": hidden_states,
            "causal_mask": causal_mask,
            "position_ids": position_ids,
            "cache_position": cache_position,
            "position_embeddings": position_embeddings,
            "vis_start": vis_start,
            "vis_count": n_vis,
            "n_vis": n_vis, "n_kept": n_vis, "n_pruned": 0,
            "clusters": clusters,
        }

    D = hidden_states.shape[2]
    cos, sin = position_embeddings
    head_dim = cos.shape[-1]
    device = hidden_states.device
    dtype = hidden_states.dtype

    # ── 1. Build cluster index ──
    cluster_of = _build_cluster_index(clusters, n_vis, device)

    # ── 2. Extract visual slices ──
    hs_vis = hidden_states[0, vis_start:vis_end].float()
    pos_vis = position_ids[:, 0, vis_start:vis_end].float()
    cos_vis = cos[:, 0, vis_start:vis_end, :]
    sin_vis = sin[:, 0, vis_start:vis_end, :]

    # ── 3. Centroids (unweighted mean) ──
    centroids = torch.zeros(n_clusters, D, dtype=torch.float32, device=device)
    centroids.index_add_(0, cluster_of, hs_vis)
    cluster_sizes = torch.zeros(n_clusters, dtype=torch.float32, device=device)
    cluster_sizes.index_add_(0, cluster_of, torch.ones(n_vis, dtype=torch.float32, device=device))
    centroids = centroids / cluster_sizes.unsqueeze(-1).clamp(min=1)

    # ── 4. Segment softmax weights ──
    hs_norm = hs_vis / hs_vis.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    centroid_norm = centroids / centroids.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    centroid_norm_exp = centroid_norm[cluster_of]
    cos_sim = (hs_norm * centroid_norm_exp).sum(dim=-1)
    weights = _segment_softmax(cos_sim, cluster_of, n_clusters)

    # ── 5. Batch merge hidden states ──
    merged_hs_f32 = torch.zeros(n_clusters, D, dtype=torch.float32, device=device)
    merged_hs_f32.index_add_(0, cluster_of, hs_vis * weights.unsqueeze(-1))

    # ── 6. Batch merge mRoPE positions ──
    merged_pos_f32 = torch.zeros(3, n_clusters, dtype=torch.float32, device=device)
    for d in range(3):
        merged_pos_f32[d].index_add_(0, cluster_of, pos_vis[d] * weights)
    merged_pos_f32 = merged_pos_f32.round()

    # ── 7. Batch merge position embeddings ──
    merged_cos_f32 = torch.zeros(3, n_clusters, head_dim, dtype=torch.float32, device=device)
    merged_sin_f32 = torch.zeros(3, n_clusters, head_dim, dtype=torch.float32, device=device)
    weights_exp = weights.unsqueeze(-1).to(torch.float32)
    for d in range(3):
        merged_cos_f32[d].index_add_(0, cluster_of, cos_vis[d].float() * weights_exp)
        merged_sin_f32[d].index_add_(0, cluster_of, sin_vis[d].float() * weights_exp)

    # ── 8. Assemble new sequence ──
    prefix_hs = hidden_states[:, :vis_start, :]
    suffix_hs = hidden_states[:, vis_end:, :]

    n_removed = n_vis - n_clusters
    new_seq_len = seq_len - n_removed

    new_hidden_states = torch.cat(
        [prefix_hs, merged_hs_f32.to(dtype).unsqueeze(0), suffix_hs], dim=1
    )

    # Position IDs
    prefix_pos = position_ids[:, :, :vis_start]
    suffix_pos = position_ids[:, :, vis_end:]
    new_position_ids = torch.cat(
        [prefix_pos,
         merged_pos_f32.to(position_ids.dtype).unsqueeze(1),
         suffix_pos],
        dim=2,
    )

    # Cache position
    new_cache_position = torch.arange(new_seq_len, dtype=cache_position.dtype, device=device)

    # Position embeddings
    prefix_cos = cos[:, :, :vis_start, :]
    suffix_cos = cos[:, :, vis_end:, :]
    prefix_sin = sin[:, :, :vis_start, :]
    suffix_sin = sin[:, :, vis_end:, :]

    new_cos = torch.cat(
        [prefix_cos, merged_cos_f32.to(cos.dtype).unsqueeze(1), suffix_cos], dim=2
    )
    new_sin = torch.cat(
        [prefix_sin, merged_sin_f32.to(sin.dtype).unsqueeze(1), suffix_sin], dim=2
    )
    new_pos_emb = (new_cos, new_sin)

    # Causal mask
    if causal_mask is not None:
        keep_mask = torch.ones(seq_len, dtype=torch.bool, device=device)
        drop_list = [
            vis_start + cluster[i]
            for cluster in clusters
            for i in range(1, len(cluster))
        ]
        if drop_list:
            keep_mask[torch.tensor(drop_list, dtype=torch.long, device=device)] = False
        new_causal_mask = causal_mask[:, :, keep_mask, :][:, :, :, keep_mask]
    else:
        new_causal_mask = None

    return {
        "hidden_states": new_hidden_states,
        "causal_mask": new_causal_mask,
        "position_ids": new_position_ids,
        "cache_position": new_cache_position,
        "position_embeddings": new_pos_emb,
        "vis_start": vis_start,
        "vis_count": n_clusters,
        "n_vis": n_vis, "n_kept": n_clusters, "n_pruned": n_removed,
        "clusters": clusters,
    }
