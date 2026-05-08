"""Hard token pruning — actually deletes visual tokens to reduce sequence length."""

import torch

from .attention import compute_text2vis_attention


@torch.no_grad()
def prune_visual_tokens(
    hidden_states: torch.Tensor,
    vis_start: int,
    vis_count: int,
    attention_scores: torch.Tensor,
    theta: float,
    causal_mask,
    position_ids,
    cache_position,
    position_embeddings,
) -> dict:
    """Prune (DELETE) bottom `theta` fraction of visual tokens from ALL tensors.

    This reduces the actual sequence length, yielding real FLOPs savings
    in all subsequent attention layers.

    Returns a dict with all updated tensors and metadata.
    """
    n_vis = vis_count
    n_keep = max(1, int(n_vis * (1.0 - theta)))
    n_prune = n_vis - n_keep
    seq_len = hidden_states.shape[1]

    if n_prune <= 0:
        return {
            "hidden_states": hidden_states,
            "causal_mask": causal_mask,
            "position_ids": position_ids,
            "cache_position": cache_position,
            "position_embeddings": position_embeddings,
            "vis_start": vis_start,
            "vis_count": vis_count,
            "n_vis": n_vis, "n_kept": n_vis, "n_pruned": 0,
        }

    # Sort visual tokens by attention score (high attn → keep)
    sorted_idx = attention_scores.argsort(descending=True)
    keep_local = sorted_idx[:n_keep]  # [K] local indices within visual block
    keep_global = vis_start + keep_local  # [K] global sequence positions

    # Build keep mask for the FULL sequence
    keep_mask = torch.ones(seq_len, dtype=torch.bool, device=hidden_states.device)
    prune_local = sorted_idx[n_keep:]  # [P]
    prune_global = vis_start + prune_local
    keep_mask[prune_global] = False

    new_vis_count = n_keep
    new_seq_len = keep_mask.sum().item()

    # ── Prune hidden_states ──
    hidden_states = hidden_states[:, keep_mask, :]

    # ── Prune causal_mask (shape [B, 1, seq, seq] or [B, seq, seq]) ──
    if causal_mask is not None:
        causal_mask = causal_mask[:, :, keep_mask, :][:, :, :, keep_mask]

    # ── Prune position_ids (shape [3, B, seq]) ──
    if position_ids is not None and position_ids.dim() == 3:
        position_ids = position_ids[:, :, keep_mask]
    elif position_ids is not None:
        position_ids = position_ids[:, keep_mask]

    # ── Renumber cache_position ──
    cache_position = torch.arange(0, new_seq_len, dtype=cache_position.dtype, device=cache_position.device)

    # ── Prune position_embeddings (cos, sin) each [3, B, seq, head_dim] ──
    if position_embeddings is not None:
        cos, sin = position_embeddings
        cos = cos[:, :, keep_mask, :]
        sin = sin[:, :, keep_mask, :]
        position_embeddings = (cos, sin)

    return {
        "hidden_states": hidden_states,
        "causal_mask": causal_mask,
        "position_ids": position_ids,
        "cache_position": cache_position,
        "position_embeddings": position_embeddings,
        "vis_start": vis_start,
        "vis_count": new_vis_count,
        "n_vis": n_vis, "n_kept": n_keep, "n_pruned": n_prune,
    }


def score_visual_tokens(hidden_states, vis_start, vis_count, layer):
    """Compute text→visual attention scores for a given layer's hidden states.

    Returns attention_scores [vis_count], text_indices, vis_indices (global).
    """
    seq_len = hidden_states.shape[1]
    vis_end = vis_start + vis_count

    # Text tokens: up to 50 tokens AFTER the visual block
    text_after_start = vis_end
    n_text = min(50, seq_len - text_after_start)
    if n_text <= 0:
        return None, None, None

    text_indices = torch.arange(text_after_start, text_after_start + n_text,
                                device=hidden_states.device)
    vis_indices = torch.arange(vis_start, vis_end, device=hidden_states.device)

    q_weight = layer.self_attn.q_proj.weight
    q_bias = layer.self_attn.q_proj.bias if layer.self_attn.q_proj.bias is not None else None
    k_weight = layer.self_attn.k_proj.weight
    k_bias = layer.self_attn.k_proj.bias if layer.self_attn.k_proj.bias is not None else None

    hs_normed = layer.input_layernorm(hidden_states) if hasattr(layer, 'input_layernorm') else hidden_states

    attn_scores = compute_text2vis_attention(
        hs_normed, text_indices, vis_indices,
        q_weight, q_bias, k_weight, k_bias,
    )

    return attn_scores, text_indices, vis_indices


def merge_visual_tokens_by_attention(
    hidden_states: torch.Tensor,
    vis_indices: torch.Tensor,
    attention_scores: torch.Tensor,
    theta: float,
):
    """Merge bottom `theta` fraction of visual tokens via soft blending.

    Algorithm (aligned with ToMe bipartite_soft_matching, adapted for decoder LLM):
      1. Split visual tokens into "keep" (top 1-theta) and "merge" (bottom theta)
      2. For each merge token, find the nearest keep token by cosine similarity
      3. Soft-blend each merge token toward its nearest keep token

    Returns: modified hidden_states, keep_mask, merge_assignment, alpha, effective_tokens
    """
    n_vis = len(vis_indices)
    n_keep = max(1, int(n_vis * (1.0 - theta)))
    n_merge = n_vis - n_keep

    if n_merge <= 0:
        return (
            hidden_states,
            torch.ones(n_vis, dtype=torch.bool, device=hidden_states.device),
            torch.zeros(n_vis, dtype=torch.long, device=hidden_states.device),
            0.0,
            float(n_vis),
        )

    sorted_idx = attention_scores.argsort(descending=True)
    keep_idx = sorted_idx[:n_keep]
    merge_idx = sorted_idx[n_keep:]

    hs_vis = hidden_states[0, vis_indices].bfloat16()
    hs_keep = hs_vis[keep_idx]
    hs_merge = hs_vis[merge_idx]

    hs_keep_norm = hs_keep / hs_keep.norm(dim=-1, keepdim=True)
    hs_merge_norm = hs_merge / hs_merge.norm(dim=-1, keepdim=True)

    chunk_size = 512
    nearest = torch.zeros(n_merge, dtype=torch.long, device=hidden_states.device)
    for c_start in range(0, n_merge, chunk_size):
        c_end = min(c_start + chunk_size, n_merge)
        sim_chunk = hs_merge_norm[c_start:c_end] @ hs_keep_norm.T
        nearest[c_start:c_end] = sim_chunk.argmax(dim=-1)

    alpha = min(0.9, max(0.5, theta))

    for i, m_idx in enumerate(merge_idx):
        global_pos = vis_indices[m_idx]
        keep_val = hs_keep[nearest[i]].to(hidden_states.dtype)
        merge_val = hs_merge[i].to(hidden_states.dtype)
        hidden_states[0, global_pos] = alpha * keep_val + (1.0 - alpha) * merge_val

    del hs_vis, hs_keep_norm, hs_merge_norm, hs_keep, hs_merge

    keep_mask = torch.zeros(n_vis, dtype=torch.bool, device=hidden_states.device)
    keep_mask[keep_idx] = True

    merge_to_keep_global = keep_idx[nearest]
    merge_assignment = merge_to_keep_global

    effective_tokens = n_keep + n_merge * (1.0 - alpha)

    return hidden_states, keep_mask, merge_assignment, alpha, effective_tokens
