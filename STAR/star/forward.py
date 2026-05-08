"""Model forward-patch wrapper — controls the decoder layer loop for STAR."""

import logging

import torch
import torch.nn.functional as F

from .config import MERGE_SCHEDULE, RECOVERY_LAYER, TASC_THRESHOLD, RECOVERY_BLEND_ALPHA
from .state import get_star_state

log = logging.getLogger("STAR_MERGE")


def _make_star_model_forward(orig_forward, layers, star_config):
    """Wrap Qwen2_5_VLModel.forward to prune visual tokens between merge layers.

    Replaces the per-layer hooks with a full forward-patch, giving us control
    over the layer loop to delete tokens and update all accompanying tensors
    (causal mask, position IDs, position embeddings, cache position).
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

            # ── Prune visual tokens after merge layers ──
            if layer_idx in merge_layers and vis_count > 0 and hidden_states.shape[1] > 1:
                cfg = star_config["merge_schedule"][layer_idx]
                theta = cfg["theta"]

                from .prune import score_visual_tokens, prune_visual_tokens
                scores, _, _ = score_visual_tokens(hidden_states, vis_start, vis_count, decoder_layer)

                if scores is not None and len(scores) > 1:
                    # Save pre-prune state for L5 recovery
                    if cfg.get("needs_recovery"):
                        vis_end = vis_start + vis_count
                        state.l5_vis_hidden = hidden_states[0, vis_start:vis_end].bfloat16().clone()
                        state.l5_vis_indices = torch.arange(vis_start, vis_end,
                                                            device=hidden_states.device)
                        state.l5_attention_scores = scores.clone()

                    # Prune
                    result = prune_visual_tokens(
                        hidden_states, vis_start, vis_count, scores, theta,
                        causal_mask, position_ids, cache_position, position_embeddings,
                    )

                    hidden_states = result["hidden_states"]
                    causal_mask = result["causal_mask"]
                    position_ids = result["position_ids"]
                    cache_position = result["cache_position"]
                    position_embeddings = result["position_embeddings"]
                    vis_count = result["vis_count"]

                    if cfg.get("needs_recovery"):
                        state.l5_keep_mask_global = torch.zeros(
                            result["n_vis"], dtype=torch.bool, device=hidden_states.device
                        )
                        sorted_idx = scores.argsort(descending=True)
                        state.l5_keep_mask_global[sorted_idx[:result["n_kept"]]] = True

                    state.merge_stats[layer_idx] = {
                        "n_vis": result["n_vis"], "n_kept": result["n_kept"],
                        "n_pruned": result["n_pruned"], "theta": theta,
                        "retention": result["n_kept"] / result["n_vis"] if result["n_vis"] > 0 else 1.0,
                    }

                    log.info(
                        f"  [L{layer_idx}] Pruned: {result['n_pruned']}/{result['n_vis']} vis tokens "
                        f"({result['n_pruned']/result['n_vis']:.1%}), "
                        f"kept {result['n_kept']}, total seq_len now {hidden_states.shape[1]}"
                    )

            # ── TASC recovery check ──
            if layer_idx == recovery_layer and state.l5_vis_hidden is not None and vis_count > 0:
                from .prune import score_visual_tokens
                scores_l7, _, _ = score_visual_tokens(hidden_states, vis_start, vis_count, decoder_layer)

                if scores_l7 is not None and state.l5_attention_scores is not None and len(scores_l7) == vis_count:
                    l5_sorted = state.l5_attention_scores.argsort(descending=True)
                    attn_l5_kept = state.l5_attention_scores[l5_sorted[:vis_count]]
                    attn_l5_kept = attn_l5_kept / attn_l5_kept.sum()

                    tasc_cos = F.cosine_similarity(
                        attn_l5_kept.unsqueeze(0).float(),
                        scores_l7.unsqueeze(0).float(),
                    ).item()
                    state.tasc_score = tasc_cos

                    log.info(
                        f"  [L{layer_idx}] TASC: cos_sim = {tasc_cos:.4f} "
                        f"(threshold={star_config['tasc_threshold']})"
                    )

                    if tasc_cos < star_config["tasc_threshold"]:
                        state.tasc_triggered = True
                        l7_sorted = scores_l7.argsort(descending=True)
                        n_recover = max(1, int(vis_count * 0.10))
                        recover_local = l7_sorted[-n_recover:]

                        l5_vis = state.l5_vis_hidden
                        for local_idx in recover_local:
                            global_pos = vis_start + local_idx
                            orig_l5_idx = l5_sorted[local_idx].item()
                            if orig_l5_idx < len(l5_vis):
                                l5_val = l5_vis[orig_l5_idx].to(hidden_states.dtype)
                                l7_val = hidden_states[0, global_pos]
                                hidden_states[0, global_pos] = (
                                    star_config["recovery_blend_alpha"] * l5_val +
                                    (1 - star_config["recovery_blend_alpha"]) * l7_val
                                )

                        log.info(f"  [L{layer_idx}] TASC TRIGGERED — recovered {len(recover_local)} tokens")
                    else:
                        log.info(f"  [L{layer_idx}] TASC stable — no recovery needed")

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


# ─── Global patch state ───

_patched = False
_orig_model_forward = None


def apply_star_patches(model):
    """Wrap model.model.forward with STAR pruning logic.

    Replaces the per-layer hooks with a single model-level wrapper that
    actually deletes visual tokens between merge layers, reducing sequence
    length and yielding real FLOPs savings.
    """
    global _patched, _orig_model_forward

    if _patched:
        return

    _orig_model_forward = model.model.forward

    star_config = {
        "merge_schedule": MERGE_SCHEDULE,
        "recovery_layer": RECOVERY_LAYER,
        "tasc_threshold": TASC_THRESHOLD,
        "recovery_blend_alpha": RECOVERY_BLEND_ALPHA,
    }

    wrapped = _make_star_model_forward(_orig_model_forward, model.model.layers, star_config)
    model.model.forward = wrapped.__get__(model.model)

    log.info("STAR patches applied (model-level forward wrapper).")
    for layer_idx, cfg in MERGE_SCHEDULE.items():
        log.info(
            f"  L{layer_idx}: prune θ={cfg['theta']:.2f}, "
            f"zone={cfg['zone']}, recovery={cfg['needs_recovery']}"
        )
    log.info(f"  L{RECOVERY_LAYER}: recovery check (TASC threshold={TASC_THRESHOLD})")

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
