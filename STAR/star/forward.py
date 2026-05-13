"""Model forward-patch wrapper — controls the decoder layer loop for STAR v4.0.

Single-pass TG-ADC (Text-Guided Adaptive Dendrogram Cut) + Dendrogram Recovery.
v4.0: bottom-up min propagation of per-leaf τ, then top-down recursive cut.
"""

import logging

import torch
import torch.nn.functional as F

from .config import (
    MERGE_SCHEDULE, RECOVERY_LAYER, RECOVERY_LAYER_2,
    ATTENTION_SPIKE_RATIO,
    TASC_THRESHOLD, RECOVERY_BLEND_ALPHA,
)
from .state import get_star_state

log = logging.getLogger("STAR_MERGE")


def _make_star_model_forward(orig_forward, layers, star_config):
    """Wrap Qwen2_5_VLModel.forward with TG-ADC v4.0 merge + dendrogram recovery.

    v4.0 flow:
      Merge layers (L5, L12, L18, L26):
        1. Score tokens via text→visual attention
        2. Per-frame agglomerative clustering (scipy linkage)
        3. TG-ADC v4.0: single-pass top-down text-guided dendrogram cut
           - Bottom-up: τ[node] = min(τ[left], τ[right])
           - Top-down: h ≤ τ → merge subtree; h > τ → split + recurse
        4. Save dendrogram state for recovery (if needs_recovery)
        5. Merge tokens by cluster

      Recovery layers (L7 after L5, L20 after L18):
        1. Re-compute text attention on merged tokens
        2. Compare with saved pre-merge attention
        3. For over-merged clusters: re-cut saved dendrogram at stricter height
        4. Clone merged token → sub-tokens with different mRoPE positions
        5. Let subsequent self-attention differentiate the clones
    """

    def star_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        cache_position=None,
    ):
        # ── Setup (mirrors original Qwen2_5_VLModel.forward) ──
        output_attentions = (
            output_attentions if output_attentions is not None else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                _logging = logging.getLogger(__name__)
                _logging.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. "
                    "Setting `use_cache=False`..."
                )
                use_cache = False

        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            from transformers.cache_utils import DynamicCache
            past_key_values = DynamicCache()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.dim() == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        causal_mask = self._update_causal_mask(
            attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # ── Track visual token span ──
        state = get_star_state()
        vis_start = state.vis_start
        vis_count = state.vis_count

        if vis_start is not None and vis_count > 0 and hidden_states.shape[1] > 1:
            state.has_visual_tokens = True

        # ── Decoder layer loop with inter-layer pruning ──
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        merge_layers = set(star_config["merge_schedule"].keys())
        recovery_layer = star_config["recovery_layer"]
        recovery_layer_2 = star_config["recovery_layer_2"]

        for layer_idx, decoder_layer in enumerate(layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states, causal_mask, position_ids, past_key_values,
                    output_attentions, use_cache, cache_position, position_embeddings,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

            # ── TG-ADC v4.0: Single-pass hierarchical clustering + merge ──
            if layer_idx in merge_layers and vis_count > 0 and hidden_states.shape[1] > 1:
                cfg = star_config["merge_schedule"][layer_idx]
                _run_merge(
                    layer_idx, cfg, hidden_states, vis_start, vis_count,
                    position_ids, position_embeddings, causal_mask, cache_position,
                    decoder_layer, state,
                )
                # Update locals from mutation
                hidden_states = _last_merge_result["hidden_states"]
                causal_mask = _last_merge_result["causal_mask"]
                position_ids = _last_merge_result["position_ids"]
                cache_position = _last_merge_result["cache_position"]
                position_embeddings = _last_merge_result["position_embeddings"]
                vis_count = _last_merge_result["vis_count"]

            # ── Dendrogram Recovery: check for over-merging ──
            if layer_idx in (recovery_layer, recovery_layer_2) and vis_count > 0:
                # Determine which merge layer to check
                check_merge_layer = (
                    5 if layer_idx == recovery_layer else
                    18 if layer_idx == recovery_layer_2 else
                    None
                )

                if check_merge_layer is not None:
                    saved = state.get_merge_state(check_merge_layer)
                    if saved is not None and saved.dendro_state:
                        _run_recovery(
                            layer_idx, check_merge_layer, saved,
                            hidden_states, vis_start, vis_count,
                            position_ids, position_embeddings, causal_mask, cache_position,
                            decoder_layer, state,
                        )
                        hidden_states = _last_recovery_result["hidden_states"]
                        causal_mask = _last_recovery_result["causal_mask"]
                        position_ids = _last_recovery_result["position_ids"]
                        cache_position = _last_recovery_result["cache_position"]
                        position_embeddings = _last_recovery_result["position_embeddings"]
                        vis_count = _last_recovery_result["vis_count"]

        # ── Final norm and output ──
        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None

        if not return_dict:
            return tuple(
                v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None
            )
        from transformers.modeling_outputs import BaseModelOutputWithPast
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

    return star_forward


# ─── Module-level storage for merge/recovery results (avoids passing by reference) ───

_last_merge_result = {}
_last_recovery_result = {}


def _run_merge(layer_idx, cfg, hidden_states, vis_start, vis_count,
               position_ids, position_embeddings, causal_mask, cache_position,
               decoder_layer, state):
    """TG-ADC v4.0 merge: score → cluster → single-pass cut → merge → save state.

    v4.0 uses text_guided_cut: bottom-up min propagation of per-leaf τ,
    then top-down recursive decision (h ≤ τ → merge, h > τ → split).
    No ICV refinement needed — min propagation naturally prevents over-coarse merging.
    """
    global _last_merge_result

    from .prune import score_visual_tokens
    from .cluster import (
        compute_frame_similarities,
        compute_per_token_thresholds,
        build_merge_graph,
        merge_tokens_by_clustering,
    )

    # Step 1: text→visual attention scores
    scores, _, _ = score_visual_tokens(
        hidden_states, vis_start, vis_count, decoder_layer
    )

    if scores is None or len(scores) <= 1:
        _last_merge_result = {
            "hidden_states": hidden_states, "causal_mask": causal_mask,
            "position_ids": position_ids, "cache_position": cache_position,
            "position_embeddings": position_embeddings,
            "vis_start": vis_start, "vis_count": vis_count,
            "n_vis": vis_count, "n_kept": vis_count, "n_pruned": 0,
        }
        return

    sim_low = cfg.get("sim_low", 0.02)
    sim_high = cfg.get("sim_high", 0.12)
    needs_recovery = cfg.get("needs_recovery", False)

    # Step 2: per-frame similarity
    vis_end = vis_start + vis_count
    hs_vis = hidden_states[0, vis_start:vis_end]
    pos_t = position_ids[0, 0, vis_start:vis_end]
    hs_vis_norm = F.normalize(hs_vis.float(), dim=-1)
    frame_sims = compute_frame_similarities(hs_vis_norm, pos_t)

    # Step 3: per-token adaptive thresholds
    thresholds = compute_per_token_thresholds(scores, sim_low, sim_high)

    # Step 4: build merge graph (TG-ADC v4.0: scipy linkage + text_guided_cut)
    clusters, dendro_state = build_merge_graph(frame_sims, thresholds)

    # Step 5: save dendrogram state for recovery
    if needs_recovery:
        cluster_of = torch.zeros(vis_count, dtype=torch.long, device=scores.device)
        for c_idx, members in enumerate(clusters):
            for v in members:
                cluster_of[v] = c_idx
        from .recovery import compute_per_cluster_attention
        per_cluster_attn = compute_per_cluster_attention(
            scores, cluster_of, len(clusters)
        )

        state.save_merge_state(
            layer_idx,
            vis_start=vis_start,
            vis_count_orig=vis_count,
            clusters=clusters,
            per_cluster_attn=per_cluster_attn,
            dendro_state=dendro_state,
            vis_hidden=hs_vis.clone(),
            vis_position_ids=position_ids[:, :, vis_start:vis_end].clone(),
        )

    # Step 6: merge tokens
    result = merge_tokens_by_clustering(
        hidden_states, vis_start, vis_count, clusters,
        position_ids, position_embeddings, causal_mask, cache_position,
    )

    hidden_states = result["hidden_states"]
    causal_mask = result["causal_mask"]
    position_ids = result["position_ids"]
    cache_position = result["cache_position"]
    position_embeddings = result["position_embeddings"]
    vis_count = result["vis_count"]

    state.merge_stats[layer_idx] = {
        "n_vis": result["n_vis"], "n_kept": result["n_kept"],
        "n_pruned": result["n_pruned"],
        "n_clusters": len(clusters),
        "retention": result["n_kept"] / result["n_vis"] if result["n_vis"] > 0 else 1.0,
    }

    log.info(
        f"  [L{layer_idx}] TG-ADC v4.0: {result['n_vis']} tokens → "
        f"{len(clusters)} clusters → {result['n_kept']} merged "
        f"(pruned {result['n_pruned']}, "
        f"retention={result['n_kept']/result['n_vis']:.1%}, "
        f"seq_len now {hidden_states.shape[1]})"
    )

    _last_merge_result = {
        "hidden_states": hidden_states, "causal_mask": causal_mask,
        "position_ids": position_ids, "cache_position": cache_position,
        "position_embeddings": position_embeddings,
        "vis_start": vis_start, "vis_count": vis_count,
        "n_vis": result["n_vis"], "n_kept": result["n_kept"],
        "n_pruned": result["n_pruned"],
    }


def _run_recovery(layer_idx, merge_layer_idx, saved_state,
                  hidden_states, vis_start, vis_count,
                  position_ids, position_embeddings, causal_mask, cache_position,
                  decoder_layer, state):
    """Dendrogram re-cut recovery: detect attention spike → re-cut → clone/reposition."""
    global _last_recovery_result

    from .prune import score_visual_tokens
    from .recovery import (
        compute_per_cluster_attention,
        detect_attention_spike,
        recover_by_dendrogram_recut,
    )

    # Step 1: re-score current visual tokens
    scores, _, _ = score_visual_tokens(
        hidden_states, vis_start, vis_count, decoder_layer
    )

    if scores is None or len(scores) <= 1:
        _last_recovery_result = {
            "hidden_states": hidden_states, "causal_mask": causal_mask,
            "position_ids": position_ids, "cache_position": cache_position,
            "position_embeddings": position_embeddings,
            "vis_start": vis_start, "vis_count": vis_count,
        }
        return

    # Step 2: aggregate to per-cluster attention
    # Each current visual token corresponds to one pre-merge cluster
    cluster_of = torch.arange(vis_count, dtype=torch.long, device=scores.device)
    post_attn = compute_per_cluster_attention(scores, cluster_of, vis_count)

    # Step 3: compare with saved pre-merge attention
    pre_attn = saved_state.per_cluster_attn
    if pre_attn is None or len(pre_attn) != vis_count:
        _last_recovery_result = {
            "hidden_states": hidden_states, "causal_mask": causal_mask,
            "position_ids": position_ids, "cache_position": cache_position,
            "position_embeddings": position_embeddings,
            "vis_start": vis_start, "vis_count": vis_count,
        }
        return

    # Step 4: detect attention spikes
    overmerged = detect_attention_spike(
        pre_attn, post_attn, spike_ratio=ATTENTION_SPIKE_RATIO
    )

    if not overmerged:
        log.info(
            f"  [L{layer_idx}] Recovery check: 0/{vis_count} over-merged "
            f"(max spike={float((post_attn/(pre_attn+1e-8)).max()):.2f}x)"
        )
        _last_recovery_result = {
            "hidden_states": hidden_states, "causal_mask": causal_mask,
            "position_ids": position_ids, "cache_position": cache_position,
            "position_embeddings": position_embeddings,
            "vis_start": vis_start, "vis_count": vis_count,
        }
        return

    log.info(
        f"  [L{layer_idx}] Recovery TRIGGERED: {len(overmerged)}/{vis_count} clusters "
        f"over-merged → re-cutting dendrogram"
    )

    # Step 5: re-cut dendrogram and clone/reposition
    result = recover_by_dendrogram_recut(
        hidden_states, vis_start, vis_count, overmerged,
        saved_state.dendro_state,
        saved_state.clusters,
        saved_state.vis_position_ids,
        position_ids, position_embeddings,
        causal_mask, cache_position,
    )

    delta = result.get("delta_tokens", 0)
    log.info(
        f"  [L{layer_idx}] Recovery result: {vis_count}→{result['vis_count']} tokens "
        f"(+{delta}), over-merged={len(overmerged)}"
    )

    state.merge_stats[f"recovery_L{layer_idx}"] = {
        "n_overmerged": len(overmerged),
        "delta_tokens": delta,
        "vis_before": vis_count,
        "vis_after": result["vis_count"],
    }

    _last_recovery_result = result


# ─── Global patch state ───

_patched = False
_orig_model_forward = None


def apply_star_patches(model):
    """Wrap model.model.forward with STAR v4.0 (single-pass TG-ADC + dendrogram recovery)."""
    global _patched, _orig_model_forward

    if _patched:
        return

    _orig_model_forward = model.model.forward

    star_config = {
        "merge_schedule": MERGE_SCHEDULE,
        "recovery_layer": RECOVERY_LAYER,
        "recovery_layer_2": RECOVERY_LAYER_2,
        "tasc_threshold": TASC_THRESHOLD,
        "recovery_blend_alpha": RECOVERY_BLEND_ALPHA,
        "attn_spike_ratio": ATTENTION_SPIKE_RATIO,
    }

    wrapped = _make_star_model_forward(_orig_model_forward, model.model.layers, star_config)
    model.model.forward = wrapped.__get__(model.model)

    log.info("STAR v4.0 patches applied (single-pass TG-ADC + Dendrogram Recovery).")
    for layer_idx, cfg in MERGE_SCHEDULE.items():
        log.info(
            f"  L{layer_idx}: TG-ADC v4.0 merge, sim_low={cfg['sim_low']:.2f}, "
            f"sim_high={cfg['sim_high']:.2f}, "
            f"zone={cfg['zone']}, recovery={cfg.get('needs_recovery', False)}"
        )
    log.info(f"  Recovery: L{RECOVERY_LAYER} (check L5), L{RECOVERY_LAYER_2} (check L18)")
    log.info(f"  Target cumulative retention: ~20%")

    _patched = True


def remove_star_patches(model):
    """Restore original model forward function."""
    global _patched, _orig_model_forward

    if not _patched:
        return

    model.model.forward = _orig_model_forward
    _orig_model_forward = None
    _patched = False
    log.info("STAR patches removed.")
