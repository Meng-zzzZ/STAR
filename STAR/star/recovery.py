"""Recovery mechanism v4.0 — Dendrogram Re-cut (post-merge only).

v4.0 drops pre-merge ICV refinement: the single-pass min-propagation in
text_guided_cut naturally prevents over-coarse merging, since if ANY leaf
in a subtree demands fine granularity, the entire subtree inherits that
constraint. ICV refinement was a workaround for the v3.0 two-stage algorithm.

POST-MERGE (Dendrogram Re-cut): at a downstream recovery layer (e.g., L7
after L5 merge), re-compute text attention. If attention to a merged cluster
has increased significantly (>SPIKE_RATIO), the saved dendrogram is re-cut
at a stricter height. The merged token is cloned and each clone gets a
different mRoPE position from the sub-cluster. Subsequent self-attention
layers naturally differentiate the clones.

Recovery does NOT re-merge from stale hidden states. Instead:
  - Re-cut the saved linkage matrix at stricter height → sub-clusters
  - Clone the CURRENT merged representation k times
  - Each clone gets a sub-cluster's mRoPE position
  - Let subsequent attention layers differentiate the clones
  - This avoids the L5→L7 hidden state distribution mismatch issue

Note: ICV functions (compute_cluster_variances, refine_high_variance_clusters)
are kept for reference but not used in v4.0 merge flow.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple, Dict

from .cluster import (
    compute_frame_similarities,
    compute_per_token_thresholds,
    build_merge_graph,
    compute_cluster_weights,
    _merge_mrope_positions,
    dendrogram_subtree_recut,
)
from .config import ATTENTION_SPIKE_RATIO, RECOVERY_STRICTNESS_BOOST

# Fraction of multi-token clusters to refine pre-merge (by intra-cluster variance)
ICV_TOP_FRACTION = 0.08


# ═══════════════════════════════════════════════════════════════
# Pre-merge ICV recovery
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_cluster_variances(
    hs_vis_norm: torch.Tensor,       # [V, D] L2-normalized visual hidden states
    clusters: List[List[int]],        # per-cluster member indices
) -> List[float]:
    """Intra-cluster cosine variance: 1 - mean(pairwise_cos_sim).

    High variance → semantically diverse tokens merged together → bad merge.
    """
    variances = []
    for cluster in clusters:
        k = len(cluster)
        if k <= 1:
            variances.append(0.0)
            continue
        hs_c = hs_vis_norm[cluster]
        cos_sim = hs_c @ hs_c.T
        triu_idx = torch.triu_indices(k, k, offset=1)
        mean_cos = cos_sim[triu_idx[0], triu_idx[1]].mean()
        variances.append(float((1.0 - mean_cos).item()))
    return variances


@torch.no_grad()
def detect_overmerged_by_variance(
    cluster_variances: List[float],
    cluster_sizes: List[int],
    top_fraction: float = ICV_TOP_FRACTION,
) -> List[int]:
    """Flag top-K% highest-variance multi-token clusters as over-merged."""
    candidates = [
        (i, v) for i, (v, s) in enumerate(zip(cluster_variances, cluster_sizes))
        if s > 1 and v > 0
    ]
    if not candidates:
        return []

    candidates.sort(key=lambda x: x[1], reverse=True)
    n_flag = max(1, int(len(candidates) * top_fraction))
    return [i for i, _ in candidates[:n_flag]]


@torch.no_grad()
def refine_high_variance_clusters(
    clusters: List[List[int]],
    cluster_variances: List[float],
    cluster_sizes: List[int],
    hs_vis_norm: torch.Tensor,       # [V, D] L2-normalized
    pos_t: torch.Tensor,              # [V] T coordinates
    attn_scores: torch.Tensor,        # [V] raw attention
    sim_low: float,
    sim_high: float,
    top_fraction: float = ICV_TOP_FRACTION,
    strictness_factor: float = RECOVERY_STRICTNESS_BOOST,
) -> List[List[int]]:
    """Pre-merge refinement: re-cluster high-variance clusters at stricter thresholds.

    Operates BEFORE merging. High-variance clusters are re-clustered using the
    same TG-ADC algorithm but with stricter (lower) thresholds.
    """
    to_refine = set(detect_overmerged_by_variance(
        cluster_variances, cluster_sizes, top_fraction
    ))

    if not to_refine:
        return clusters

    strict_low = max(0.005, sim_low * strictness_factor)
    strict_high = max(strict_low + 0.02, sim_high * strictness_factor)

    refined = []
    for c_idx, cluster in enumerate(clusters):
        if c_idx not in to_refine or len(cluster) <= 1:
            refined.append(cluster)
            continue

        members = cluster
        k = len(members)

        hs_c = hs_vis_norm[members]
        pos_c = pos_t[members]
        attn_c = attn_scores[members]
        attn_c_norm = attn_c / attn_c.sum().clamp(min=1e-8)

        frame_sims = compute_frame_similarities(hs_c, pos_c)
        thresholds = compute_per_token_thresholds(attn_c_norm, strict_low, strict_high)
        sub_clusters, _ = build_merge_graph(frame_sims, thresholds)

        # Force-split if still one cluster
        if len(sub_clusters) == 1 and k > 1:
            force_low, force_high = strict_low, strict_high
            for _ in range(5):
                force_low = max(0.001, force_low / 2.0)
                force_high = max(force_low + 0.005, force_high / 2.0)
                force_thresh = compute_per_token_thresholds(attn_c_norm, force_low, force_high)
                sub_clusters, _ = build_merge_graph(frame_sims, force_thresh)
                if len(sub_clusters) > 1:
                    break
            else:
                sub_clusters = [[i] for i in range(k)]

        for sub_c in sub_clusters:
            refined.append([members[i] for i in sub_c])

    return refined


# ═══════════════════════════════════════════════════════════════
# Post-merge Dendrogram Re-cut Recovery (v3.0)
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_per_cluster_attention(
    attn_scores: torch.Tensor,    # [V_current] text attention per visual token
    cluster_of: torch.Tensor,     # [V_current] cluster index per token
    n_clusters: int,
) -> torch.Tensor:
    """Aggregate per-token attention → per-cluster attention (sum)."""
    per_cluster = torch.zeros(n_clusters, dtype=torch.float32, device=attn_scores.device)
    per_cluster.index_add_(0, cluster_of, attn_scores.float())
    return per_cluster


@torch.no_grad()
def detect_attention_spike(
    attn_pre: torch.Tensor,     # [C] per-cluster attention before merge
    attn_post: torch.Tensor,    # [C] per-cluster attention at recovery layer
    spike_ratio: float = ATTENTION_SPIKE_RATIO,
    min_abs_attn: float = 1e-5,
    max_overmerged_frac: float = 0.15,  # cap: at most 15% of clusters flagged
) -> List[int]:
    """Detect clusters where attention has spiked → over-merged.

    Uses RELATIVE change: spike = attn_post / attn_pre.
    Caps flagged clusters to max_overmerged_frac to prevent sequence explosion.
    """
    spike_ratios = attn_post / (attn_pre + 1e-8)
    candidates = []
    for i in range(len(attn_post)):
        if attn_pre[i].item() < min_abs_attn:
            continue
        ratio = spike_ratios[i].item()
        if ratio > spike_ratio:
            candidates.append((i, ratio))
    if not candidates:
        return []

    # Cap: take top-N by spike ratio
    candidates.sort(key=lambda x: x[1], reverse=True)
    max_n = max(1, int(len(attn_post) * max_overmerged_frac))
    return [i for i, _ in candidates[:max_n]]


@torch.no_grad()
def recover_by_dendrogram_recut(
    hidden_states: torch.Tensor,            # [1, S, D] current (recovery layer)
    vis_start: int,
    vis_count: int,                          # current merged visual token count
    overmerged_indices: List[int],           # which clusters to re-cut
    saved_dendro_state: Dict[int, dict],     # {frame_t: {Z, n, local_idx, thresholds}}
    saved_clusters: List[List[int]],         # pre-merge cluster assignments (global indices)
    saved_vis_position_ids: torch.Tensor,    # [3, 1, V_orig] pre-merge mRoPE positions
    position_ids: torch.Tensor,              # [3, 1, S] current position IDs
    position_embeddings: Tuple,              # (cos, sin) current
    causal_mask,
    cache_position: torch.Tensor,            # [S] current
    strictness_factor: float = RECOVERY_STRICTNESS_BOOST,
) -> dict:
    """Recover over-merged clusters by re-cutting the saved dendrogram.

    For each over-merged cluster:
      1. Find its frame's saved dendrogram
      2. Re-cut the subtree at a stricter height
      3. Clone merged token → k sub-tokens
      4. Each clone gets a DISTINCT mRoPE position from saved pre-merge positions
         → subsequent self-attention can differentiate the clones
    """
    seq_len = hidden_states.shape[1]
    D = hidden_states.shape[2]
    cos, sin = position_embeddings
    head_dim = cos.shape[-1]
    device = hidden_states.device
    dtype = hidden_states.dtype

    overmerged_set = set(overmerged_indices)
    current_pos = vis_start

    new_vis_hs_parts = []
    new_vis_pos_parts = []
    new_vis_cos_parts = []
    new_vis_sin_parts = []
    new_vis_count = 0

    for c_idx in range(vis_count):
        global_pos = vis_start + c_idx

        if c_idx not in overmerged_set:
            # Keep as-is
            new_vis_hs_parts.append(hidden_states[:, global_pos:global_pos + 1, :])
            new_vis_pos_parts.append(position_ids[:, :, global_pos:global_pos + 1])
            new_vis_cos_parts.append(cos[:, :, global_pos:global_pos + 1, :])
            new_vis_sin_parts.append(sin[:, :, global_pos:global_pos + 1, :])
            new_vis_count += 1
            current_pos += 1
            continue

        # This cluster is over-merged → re-cut its dendrogram
        orig_members = saved_clusters[c_idx]
        k_orig = len(orig_members)

        if k_orig <= 1:
            # Can't split a singleton
            new_vis_hs_parts.append(hidden_states[:, global_pos:global_pos + 1, :])
            new_vis_pos_parts.append(position_ids[:, :, global_pos:global_pos + 1])
            new_vis_cos_parts.append(cos[:, :, global_pos:global_pos + 1, :])
            new_vis_sin_parts.append(sin[:, :, global_pos:global_pos + 1, :])
            new_vis_count += 1
            current_pos += 1
            continue

        # ── Find which frame this cluster belongs to ──
        # orig_members are global indices into original visual tokens [0, V_orig-1]
        # We need to find the frame-specific dendrogram
        sub_clusters = None

        for frame_t, dstate in saved_dendro_state.items():
            local_idx = dstate['local_idx']  # [n_f] global visual indices
            # Check if this cluster's members overlap with this frame
            local_idx_set = set(int(x) for x in local_idx)
            if not local_idx_set.issuperset(set(orig_members)):
                # Check if any members are in this frame
                if not local_idx_set.intersection(set(orig_members)):
                    continue

            # Map global indices → local frame indices
            global_to_local = {int(local_idx[i].item()): i for i in range(len(local_idx))}
            member_local = np.array([global_to_local[m] for m in orig_members if m in global_to_local])

            if len(member_local) == 0:
                continue

            # Re-cut the subtree at stricter height
            Z = dstate['Z']
            n_full = dstate['n']
            sub_clusters = dendrogram_subtree_recut(
                Z, n_full, member_local, strictness_factor
            )

            if sub_clusters and len(sub_clusters) > 1:
                # Map local (within member_local) back to global
                global_sub_clusters = []
                for sc in sub_clusters:
                    global_sub_clusters.append([orig_members[i] for i in sc if i < len(orig_members)])
                sub_clusters = global_sub_clusters
            break

        # ── If re-cut produced multiple sub-clusters, split the token ──
        if sub_clusters and len(sub_clusters) > 1:
            h_merged = hidden_states[0, global_pos, :]  # [D]

            for sc_global in sub_clusters:
                # Clone merged hidden state (identical representation)
                new_vis_hs_parts.append(h_merged.unsqueeze(0).unsqueeze(0))

                # Compute distinct mRoPE position from saved ORIGINAL positions
                # Each sub-cluster gets the average of its members' original positions
                if saved_vis_position_ids is not None and len(sc_global) > 0:
                    sc_positions = saved_vis_position_ids[:, 0, sc_global]  # [3, k]
                    sub_pos = sc_positions.float().mean(dim=1).round().to(position_ids.dtype)  # [3]
                    new_vis_pos_parts.append(sub_pos.unsqueeze(1).unsqueeze(1))
                else:
                    new_vis_pos_parts.append(
                        position_ids[:, :, global_pos:global_pos + 1]
                    )

                new_vis_cos_parts.append(cos[:, :, global_pos:global_pos + 1, :])
                new_vis_sin_parts.append(sin[:, :, global_pos:global_pos + 1, :])

                new_vis_count += 1
        else:
            # Re-cut failed → keep original
            new_vis_hs_parts.append(hidden_states[:, global_pos:global_pos + 1, :])
            new_vis_pos_parts.append(position_ids[:, :, global_pos:global_pos + 1])
            new_vis_cos_parts.append(cos[:, :, global_pos:global_pos + 1, :])
            new_vis_sin_parts.append(sin[:, :, global_pos:global_pos + 1, :])
            new_vis_count += 1

        current_pos += 1

    # ── Assemble new visual block ──
    new_vis_hs = torch.cat(new_vis_hs_parts, dim=1)
    new_vis_pos = torch.cat(new_vis_pos_parts, dim=2)
    new_vis_cos = torch.cat(new_vis_cos_parts, dim=2)
    new_vis_sin = torch.cat(new_vis_sin_parts, dim=2)

    # ── Rebuild full sequence ──
    old_vis_end = vis_start + vis_count
    prefix_hs = hidden_states[:, :vis_start, :]
    suffix_hs = hidden_states[:, old_vis_end:, :]
    new_hidden_states = torch.cat([prefix_hs, new_vis_hs, suffix_hs], dim=1)

    prefix_pos = position_ids[:, :, :vis_start]
    suffix_pos = position_ids[:, :, old_vis_end:]
    new_position_ids = torch.cat([prefix_pos, new_vis_pos, suffix_pos], dim=2)

    prefix_cos = cos[:, :, :vis_start, :]
    suffix_cos = cos[:, :, old_vis_end:, :]
    prefix_sin = sin[:, :, :vis_start, :]
    suffix_sin = sin[:, :, old_vis_end:, :]
    new_cos = torch.cat([prefix_cos, new_vis_cos, suffix_cos], dim=2)
    new_sin = torch.cat([prefix_sin, new_vis_sin, suffix_sin], dim=2)
    new_pos_emb = (new_cos, new_sin)

    new_seq_len = new_hidden_states.shape[1]
    new_cache_position = torch.arange(new_seq_len, dtype=cache_position.dtype, device=device)

    # Causal mask
    if causal_mask is not None:
        keep_mask = torch.ones(seq_len, dtype=torch.bool, device=device)
        keep_mask[vis_start:old_vis_end] = False
        keep_prefix = keep_mask[:vis_start]
        keep_suffix = keep_mask[old_vis_end:]
        new_vis_mask = torch.ones(new_vis_count, dtype=torch.bool, device=device)
        new_keep_mask = torch.cat([keep_prefix, new_vis_mask, keep_suffix])
        new_causal_mask = causal_mask[:, :, new_keep_mask, :][:, :, :, new_keep_mask]
    else:
        new_causal_mask = None

    delta = new_vis_count - vis_count

    return {
        "hidden_states": new_hidden_states,
        "causal_mask": new_causal_mask,
        "position_ids": new_position_ids,
        "cache_position": new_cache_position,
        "position_embeddings": new_pos_emb,
        "vis_start": vis_start,
        "vis_count": new_vis_count,
        "n_vis": vis_count,
        "n_kept": new_vis_count,
        "n_pruned": vis_count - new_vis_count,
        "n_overmerged": len(overmerged_indices),
        "delta_tokens": delta,
    }


# ═══════════════════════════════════════════════════════════════
# Legacy (kept for reference, not used in v3.0)
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def detect_overmerged_clusters(
    attn_pre_per_cluster: torch.Tensor,
    attn_post: torch.Tensor,
    V_orig: int,
    V_merged: int,
    spike_ratio: float = ATTENTION_SPIKE_RATIO,
    min_abs_attn: float = 1e-5,
    cluster_sizes: Optional[List[int]] = None,
) -> Tuple[List[int], torch.Tensor]:
    """(v2.1 legacy) Attention-spike detection with concentration normalization.

    Known issue: only flags singletons due to V_orig/V_merged normalization.
    Use detect_attention_spike() for v3.0 recovery.
    """
    concentration = V_orig / max(V_merged, 1)
    expected_post = attn_pre_per_cluster * concentration
    spike_ratios = attn_post / (expected_post + 1e-8)

    overmerged = []
    for i in range(len(attn_post)):
        if attn_post[i].item() < min_abs_attn:
            continue
        if cluster_sizes is not None and cluster_sizes[i] <= 1:
            continue
        if spike_ratios[i].item() > spike_ratio:
            overmerged.append(i)

    return overmerged, spike_ratios


@torch.no_grad()
def surgical_split_and_remerge(
    hidden_states, vis_start, vis_count, overmerged_indices,
    saved_vis_hidden, saved_clusters, saved_attn_scores,
    saved_position_ids_vis, saved_position_embeddings_vis,
    position_ids, position_embeddings, causal_mask, cache_position,
    sim_low, sim_high, strictness_factor=RECOVERY_STRICTNESS_BOOST,
) -> dict:
    """(v2.1 legacy) Surgical split using saved pre-merge hidden states.

    Known issue: mixes L5 hidden states with L7 text states → distribution mismatch.
    Kept for reference. Use recover_by_dendrogram_recut() for v3.0.
    """
    return {
        "hidden_states": hidden_states,
        "causal_mask": causal_mask,
        "position_ids": position_ids,
        "cache_position": cache_position,
        "position_embeddings": position_embeddings,
        "vis_start": vis_start,
        "vis_count": vis_count,
        "n_vis": vis_count,
        "n_kept": vis_count,
        "n_pruned": 0,
        "n_overmerged": len(overmerged_indices),
        "delta_tokens": 0,
    }
