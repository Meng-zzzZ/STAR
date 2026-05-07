"""
STAR Experiments — Determine optimal aggregation and recovery layers for LLM decoder token merging.

Based on: "Lifting the Veil on Visual Information Flow in MLLMs"
  H1 (shallow): image tokens primarily interact with instruction tokens — cross-modal
  H2 (deep):   interactions among image tokens are enhanced — intra-modal consolidation

Layer-specific evaluation instead of uniform metrics:
  - Shallow (H1): cross-modal (text↔visual) dominates → safety = cross-modal completion
  - Deep (H2):    intra-modal (visual↔visual) dominates → safety = redundancy + consolidation
  - Transition:   modality switch zone → recovery checks most critical here

Experiments:
  A: Intra-frame token redundancy (hidden-state cosine similarity)
  B: Cross-modal + Intra-modal attention concentration (3D mRoPE + GQA)
  D: Layer-to-layer attention pattern shift (JS divergence) → recovery placement

Run with: /root/autodl-tmp/videollama2_env/bin/python experiments.py --n-samples 50
"""
import os
import sys
import json
import math
import argparse
import logging
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = "/root/autodl-tmp/video-SALMONN-2/video-SALMONN-2"
STAR_ROOT = "/root/autodl-tmp/video-SALMONN-2/STAR"
CHECKPOINT_ROOT = os.path.join(PROJECT_ROOT, "checkpoints")
sys.path.insert(0, os.path.join(PROJECT_ROOT, "video_SALMONN2_plus"))

from transformers import AutoTokenizer, WhisperFeatureExtractor
from qwenvl.data.dataset import make_supervised_data_module
from qwenvl.data.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
from qwenvl.train.argument import DataArguments

from qwenvl.model.modeling_qwen2_5_vl import (
    apply_multimodal_rotary_pos_emb as _orig_apply_mrope,
    rotate_half,
)
from qwenvl.model.modeling_qwen2_5_vl import video_SALMONN2_plus

from liger_kernel.transformers.qwen2vl_mrope import liger_multimodal_rotary_pos_emb
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
from qwenvl.model import modeling_qwen2_5_vl

modeling_qwen2_5_vl.apply_multimodal_rotary_pos_emb = liger_multimodal_rotary_pos_emb
modeling_qwen2_5_vl.Qwen2RMSNorm = LigerRMSNorm
modeling_qwen2_5_vl.Qwen2MLP = LigerSwiGLUMLP

MODEL_PATH = os.path.join(CHECKPOINT_ROOT, "video_SALMONN2plus_7B_audioAlign")
PREPROCESSOR_PATH = os.path.join(CHECKPOINT_ROOT, "Qwen2.5-VL-7B-Instruct")
DATA_DIR = "/root/autodl-tmp/VideoLLaMA2/data/video-SALMONN_2_testset"

VIDEO_TOKEN_ID = 151656
AUDIO_TOKEN_ID = 151665

N_LAYERS = 28
N_Q_HEADS = 28
N_KV_HEADS = 4
HEAD_DIM = 128
HIDDEN_SIZE = 3584
MROPE_SECTION = [16, 24, 24]

N_VIS2VIS_FRAMES = 8  # sampled frames for intra-modal visual attention


def setup_logging():
    log_path = os.path.join(STAR_ROOT, "experiments.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger("STAR")


def load_model_and_data(n_samples=None):
    log = logging.getLogger("STAR")

    data_args = DataArguments()
    data_args.video_max_frames = 768
    data_args.video_min_frames = 16
    data_args.base_interval = 0.1
    data_args.max_pixels = 61250
    data_args.video_max_frame_pixels = 61250
    data_args.run_test = True
    data_args.image_processor = Qwen2VLImageProcessorFast.from_pretrained(PREPROCESSOR_PATH)
    data_args.audio_processor = WhisperFeatureExtractor(
        feature_size=data_args.feature_size, sampling_rate=data_args.sampling_rate,
        hop_length=data_args.hop_length, chunk_length=data_args.chunk_length,
    )
    data_args.model_type = "qwen2.5vl"

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, model_max_length=131072, padding_side="right", use_fast=False,
    )

    log.info("Loading model...")
    model = video_SALMONN2_plus.from_pretrained(
        MODEL_PATH, attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16, device_map="cpu",
    )
    model.cuda()
    model.eval()

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    dataset = data_module["train_dataset"]

    with open(os.path.join(DATA_DIR, "video_salmonn2_test.json")) as f:
        test_data = json.load(f)

    if n_samples:
        test_data = test_data[:n_samples]

    log.info(f"Model loaded. {len(test_data)} samples. "
             f"mrope_section={MROPE_SECTION}, Q_heads={N_Q_HEADS}, KV_heads={N_KV_HEADS}")
    return model, tokenizer, dataset, test_data


def prepare_input(dataset, video_path, prompt, use_audio=True):
    input_dict = {
        "video": video_path,
        "use_audio": use_audio,
        "conversations": [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": ""},
        ],
    }
    inputs = dataset._get_item(input_dict)
    for k in ["video", "image", "prompt", "ref", "audio", "use_audio", "should_use"]:
        inputs.pop(k, None)
    return inputs


def embed_and_prepare(model, inputs_gpu):
    input_ids = inputs_gpu["input_ids"]
    position_ids = inputs_gpu["position_ids"]

    input_embeds = model.model.embed_tokens(input_ids)
    if inputs_gpu.get("pixel_values_videos") is not None:
        input_embeds, _ = model.get_video_embeds(
            inputs_gpu["pixel_values_videos"], inputs_gpu["video_grid_thw"],
            input_ids, input_embeds,
        )
    if inputs_gpu.get("audio_feature") is not None:
        input_embeds, _ = model.get_audio_embeds(
            inputs_gpu["audio_feature"], input_ids, input_embeds,
        )

    position_embeddings = model.model.rotary_emb(input_embeds, position_ids)

    cache_position = torch.arange(0, input_embeds.shape[1], device=input_embeds.device)
    causal_mask = model.model._update_causal_mask(
        attention_mask=inputs_gpu.get("attention_mask"),
        input_tensor=input_embeds, cache_position=cache_position,
        past_key_values=None, output_attentions=False,
    )

    return input_embeds, position_ids, position_embeddings, causal_mask


def apply_3d_mrope_manual(x, pos_idx, cos_full, sin_full, mrope_section):
    mrope_doubled = [s * 2 for s in mrope_section]  # [32, 48, 48]

    cos = cos_full[:, 0, pos_idx, :].float()
    sin = sin_full[:, 0, pos_idx, :].float()

    cos_parts = cos.split(mrope_doubled, dim=-1)
    cos_cat = []
    for i, part in enumerate(cos_parts):
        cos_cat.append(part[i % 3])
    cos = torch.cat(cos_cat, dim=-1)

    sin_parts = sin.split(mrope_doubled, dim=-1)
    sin_cat = []
    for i, part in enumerate(sin_parts):
        sin_cat.append(part[i % 3])
    sin = torch.cat(sin_cat, dim=-1)

    x_float = x.float()
    x_rot = x_float * cos.unsqueeze(1) + rotate_half(x_float) * sin.unsqueeze(1)
    return x_rot.to(x.dtype)


# ═══════════════════════════════════════════════════════════
# Experiment A: Intra-Frame Token Redundancy
# ═══════════════════════════════════════════════════════════

def run_experiment_a(model, dataset, test_data, n_pair_samples=30):
    """Measure pairwise cosine similarity of visual tokens within each frame per layer."""
    log = logging.getLogger("STAR")
    log.info("=" * 60)
    log.info("Experiment A: Token Redundancy (intra-frame cos_sim)")
    log.info("=" * 60)

    layer_redundancy_mean = defaultdict(list)
    layer_redundancy_p95 = defaultdict(list)

    for item in tqdm(test_data, desc="Exp A"):
        video_path = os.path.join(DATA_DIR, item["video"])
        if not os.path.exists(video_path):
            continue

        prompt = item["conversations"][0]["value"].replace("<image>", "<video>")
        inputs = prepare_input(dataset, video_path, prompt, use_audio=True)
        inputs_gpu = {k: v.cuda() for k, v in inputs.items() if isinstance(v, torch.Tensor)}

        with torch.no_grad():
            hidden_states, position_ids, position_embeddings, causal_mask = \
                embed_and_prepare(model, inputs_gpu)

        input_ids = inputs_gpu["input_ids"][0].cpu()
        visual_mask = (input_ids == VIDEO_TOKEN_ID)
        vis_indices = visual_mask.nonzero(as_tuple=True)[0]
        pos_ids_cpu = position_ids[0].cpu()
        vis_pos_t = pos_ids_cpu[0, vis_indices]

        for layer_idx in range(N_LAYERS):
            layer = model.model.layers[layer_idx]
            with torch.no_grad():
                hidden_states = layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )[0]

            hs_vis = hidden_states[0, vis_indices].float()
            unique_ts = vis_pos_t.unique()
            frame_redundancies = []

            for t in unique_ts:
                t_mask = (vis_pos_t == t)
                t_hidden = hs_vis[t_mask]
                n_t = t_hidden.shape[0]
                if n_t < 4:
                    continue
                k = min(n_pair_samples, n_t * (n_t - 1) // 2)
                idx_i = torch.randint(0, n_t, (k,))
                idx_j = torch.randint(0, n_t, (k,))
                same = idx_i == idx_j
                idx_j[same] = (idx_j[same] + 1) % n_t

                cos_sims = F.cosine_similarity(t_hidden[idx_i], t_hidden[idx_j], dim=-1)
                frame_redundancies.append(cos_sims.mean().item())

            if frame_redundancies:
                layer_redundancy_mean[layer_idx].append(np.mean(frame_redundancies))
                layer_redundancy_p95[layer_idx].append(np.percentile(frame_redundancies, 95))

    result = {}
    for layer_idx in range(N_LAYERS):
        result[layer_idx] = {
            "mean": float(np.mean(layer_redundancy_mean[layer_idx]))
            if layer_redundancy_mean[layer_idx] else 0.0,
            "p95": float(np.mean(layer_redundancy_p95[layer_idx]))
            if layer_redundancy_p95[layer_idx] else 0.0,
        }

    log.info(f"A done. L0={result[0]['mean']:.4f}, L27={result[27]['mean']:.4f}")
    return result


# ═══════════════════════════════════════════════════════════
# Experiment B: Cross-modal + Intra-modal Attention
# ═══════════════════════════════════════════════════════════

def run_experiment_b(model, dataset, test_data):
    """
    Measure BOTH cross-modal (text→visual) and intra-modal (visual→visual)
    attention patterns at every layer.

    Paper-grounded metrics:
      H1 (shallow, cross-modal): text tokens heavily attend to visual tokens
        → high text→vis concentration, low vis→vis concentration
      H2 (deep, intra-modal): visual tokens attend to each other (consolidation)
        → low text→vis concentration, high vis→vis concentration

    Layer-specific output:
      - text2vis_top5: top-5% ratio of text→visual attention (cross-modal)
      - vis2vis_top5:  top-5% ratio of visual→visual intra-frame attention (intra-modal)
      - cross_modal_dominance: text2vis / (text2vis + vis2vis)
        > 0.5 → cross-modal dominant (H1 zone)
        < 0.5 → intra-modal dominant (H2 zone)
    """
    log = logging.getLogger("STAR")
    log.info("=" * 60)
    log.info("Experiment B: Cross-modal + Intra-modal Attention (H1/H2)")
    log.info("=" * 60)

    layer_text2vis_top5 = defaultdict(list)
    layer_text2vis_ent = defaultdict(list)
    layer_vis2vis_top5 = defaultdict(list)
    layer_vis2vis_ent = defaultdict(list)

    for idx, item in enumerate(tqdm(test_data, desc="Exp B")):
        video_path = os.path.join(DATA_DIR, item["video"])
        if not os.path.exists(video_path):
            continue

        prompt = item["conversations"][0]["value"].replace("<image>", "<video>")
        inputs = prepare_input(dataset, video_path, prompt, use_audio=True)
        inputs_gpu = {k: v.cuda() for k, v in inputs.items() if isinstance(v, torch.Tensor)}

        with torch.no_grad():
            hidden_states, position_ids, position_embeddings, causal_mask = \
                embed_and_prepare(model, inputs_gpu)

        input_ids = inputs_gpu["input_ids"][0]
        visual_mask = (input_ids == VIDEO_TOKEN_ID)
        vis_indices = visual_mask.nonzero(as_tuple=True)[0]
        device = hidden_states.device

        cos_full, sin_full = position_embeddings

        # Text tokens: after visual segment, before answer
        vis_end = vis_indices[-1].item() + 1 if len(vis_indices) > 0 else 0
        text_start = vis_end
        text_end = min(len(input_ids), text_start + 50)
        text_indices = torch.arange(text_start, text_end, device=device)

        # Sample frames for intra-modal (visual→visual) attention
        # Keep position info on device for indexing
        vis_pos_t = position_ids[0, 0, vis_indices]  # [V] on CUDA
        unique_ts = vis_pos_t.unique()
        n_vis2vis = min(N_VIS2VIS_FRAMES, len(unique_ts))
        perm = torch.randperm(len(unique_ts), device=device)[:n_vis2vis]
        sampled_ts = unique_ts[perm]

        if len(text_indices) == 0 or len(vis_indices) == 0:
            continue

        for layer_idx in range(N_LAYERS):
            layer = model.model.layers[layer_idx]

            with torch.no_grad():
                hs_normed = layer.input_layernorm(hidden_states)

                q_weight = layer.self_attn.q_proj.weight
                q_bias = layer.self_attn.q_proj.bias \
                    if layer.self_attn.q_proj.bias is not None else None
                k_weight = layer.self_attn.k_proj.weight
                k_bias = layer.self_attn.k_proj.bias \
                    if layer.self_attn.k_proj.bias is not None else None

                # ============================================================
                # CROSS-MODAL: Text → Visual attention
                # ============================================================
                q_text = F.linear(hs_normed[0, text_indices], q_weight, q_bias)
                q_text = q_text.view(-1, N_Q_HEADS, HEAD_DIM)  # [T, 28, 128]

                k_vis = F.linear(hs_normed[0, vis_indices], k_weight, k_bias)
                k_vis = k_vis.view(-1, N_KV_HEADS, HEAD_DIM)  # [V, 4, 128]

                q_text_rot = apply_3d_mrope_manual(q_text, text_indices,
                                                   cos_full, sin_full, MROPE_SECTION)
                k_vis_rot = apply_3d_mrope_manual(k_vis, vis_indices,
                                                   cos_full, sin_full, MROPE_SECTION)

                n_rep = N_Q_HEADS // N_KV_HEADS
                k_vis_exp = k_vis_rot.repeat_interleave(n_rep, dim=1)  # [V, 28, 128]

                attn_cross = torch.einsum('thd,vhd->htv', q_text_rot, k_vis_exp) \
                             / math.sqrt(HEAD_DIM)  # [28, T, V]
                attn_cross_flat = attn_cross.float().softmax(dim=-1) \
                                  .mean(dim=0).mean(dim=0)  # [V]

                n_vis = len(vis_indices)
                k_5pct = max(1, int(n_vis * 0.05))
                text2vis_top5 = attn_cross_flat.topk(k_5pct).values.sum().item()

                eps = 1e-10
                text2vis_ent = -(attn_cross_flat * torch.log(attn_cross_flat + eps)) \
                               .sum().item()

                # ============================================================
                # INTRA-MODAL: Visual → Visual attention (sampled frames)
                # ============================================================
                frame_top5_vals = []
                frame_ent_vals = []

                # Q for ALL visual tokens (needed for per-frame indexing)
                # Only project sampled frames to save compute
                for t_idx in sampled_ts:
                    t_val = t_idx.item()
                    t_mask = (vis_pos_t == t_val)
                    frame_local = t_mask.nonzero(as_tuple=True)[0]
                    frame_global = vis_indices[frame_local]
                    n_frame = len(frame_local)

                    if n_frame < 4:
                        continue

                    # Q for this frame's visual tokens
                    q_frame = F.linear(hs_normed[0, frame_global], q_weight, q_bias)
                    q_frame = q_frame.view(-1, N_Q_HEADS, HEAD_DIM)
                    q_frame_rot = apply_3d_mrope_manual(q_frame, frame_global,
                                                        cos_full, sin_full, MROPE_SECTION)

                    # K from already-computed k_vis_rot (index into it)
                    k_frame_rot = k_vis_rot[frame_local]  # [n_frame, 4, 128]
                    k_frame_exp = k_frame_rot.repeat_interleave(n_rep, dim=1)

                    # Intra-frame attention: [28, n_frame, n_frame]
                    attn_intra = torch.einsum('qhd,khd->hqk', q_frame_rot, k_frame_exp) \
                                 / math.sqrt(HEAD_DIM)
                    attn_intra_dist = attn_intra.float().softmax(dim=-1)

                    # Top-5% concentration (mean over heads and queries)
                    k_top = max(1, int(n_frame * 0.05))
                    top_vals = attn_intra_dist.topk(k_top, dim=-1).values
                    frame_top5_vals.append(top_vals.sum(dim=-1).mean().item())

                    # Entropy
                    intra_ent = -(attn_intra_dist * torch.log(attn_intra_dist + eps)) \
                                .sum(dim=-1).mean().item()
                    frame_ent_vals.append(intra_ent)

                vis2vis_top5 = float(np.mean(frame_top5_vals)) if frame_top5_vals else 0.0
                vis2vis_ent = float(np.mean(frame_ent_vals)) if frame_ent_vals else 0.0

            layer_text2vis_top5[layer_idx].append(text2vis_top5)
            layer_text2vis_ent[layer_idx].append(text2vis_ent)
            layer_vis2vis_top5[layer_idx].append(vis2vis_top5)
            layer_vis2vis_ent[layer_idx].append(vis2vis_ent)

            # Forward layer
            with torch.no_grad():
                hidden_states = layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )[0]

    result = {}
    for layer_idx in range(N_LAYERS):
        t2v_t5 = float(np.mean(layer_text2vis_top5[layer_idx])) \
                 if layer_text2vis_top5[layer_idx] else 0.0
        v2v_t5 = float(np.mean(layer_vis2vis_top5[layer_idx])) \
                 if layer_vis2vis_top5[layer_idx] else 0.0
        eps = 1e-8
        dominance = t2v_t5 / (t2v_t5 + v2v_t5 + eps)

        result[layer_idx] = {
            "text2vis_top5": round(t2v_t5, 6),
            "text2vis_entropy": round(float(np.mean(layer_text2vis_ent[layer_idx]))
                                      if layer_text2vis_ent[layer_idx] else 0.0, 4),
            "vis2vis_top5": round(v2v_t5, 6),
            "vis2vis_entropy": round(float(np.mean(layer_vis2vis_ent[layer_idx]))
                                     if layer_vis2vis_ent[layer_idx] else 0.0, 4),
            "cross_modal_dominance": round(dominance, 4),
        }

    log.info(f"B done. L0: text2vis={result[0]['text2vis_top5']:.4f}, "
             f"vis2vis={result[0]['vis2vis_top5']:.4f}, dom={result[0]['cross_modal_dominance']:.3f}")
    log.info(f"     L27: text2vis={result[27]['text2vis_top5']:.4f}, "
             f"vis2vis={result[27]['vis2vis_top5']:.4f}, dom={result[27]['cross_modal_dominance']:.3f}")
    return result


# ═══════════════════════════════════════════════════════════
# Experiment D: Layer-to-Layer Attention Pattern Shift
# ═══════════════════════════════════════════════════════════

def run_experiment_d(model, dataset, test_data):
    """
    Measure JS divergence of text→visual attention between consecutive layers.
    High JS div = model is reorganizing its visual focus = critical transformation.
    Recovery checks should be placed AFTER high-JS-div transitions.
    """
    log = logging.getLogger("STAR")
    log.info("=" * 60)
    log.info("Experiment D: Layer-to-Layer Attention Shift (JS divergence)")
    log.info("=" * 60)

    sample_attns = defaultdict(list)

    for idx, item in enumerate(tqdm(test_data, desc="Exp D collect")):
        video_path = os.path.join(DATA_DIR, item["video"])
        if not os.path.exists(video_path):
            continue

        prompt = item["conversations"][0]["value"].replace("<image>", "<video>")
        inputs = prepare_input(dataset, video_path, prompt, use_audio=True)
        inputs_gpu = {k: v.cuda() for k, v in inputs.items() if isinstance(v, torch.Tensor)}

        with torch.no_grad():
            hidden_states, position_ids, position_embeddings, causal_mask = \
                embed_and_prepare(model, inputs_gpu)

        input_ids = inputs_gpu["input_ids"][0]
        visual_mask = (input_ids == VIDEO_TOKEN_ID)
        vis_indices = visual_mask.nonzero(as_tuple=True)[0]
        device = hidden_states.device
        cos_full, sin_full = position_embeddings

        vis_end = vis_indices[-1].item() + 1 if len(vis_indices) > 0 else 0
        text_start = vis_end
        text_end = min(len(input_ids), text_start + 50)
        text_indices = torch.arange(text_start, text_end, device=device)

        if len(text_indices) == 0 or len(vis_indices) == 0:
            continue

        layer_attns = []

        for layer_idx in range(N_LAYERS):
            layer = model.model.layers[layer_idx]

            with torch.no_grad():
                hs_normed = layer.input_layernorm(hidden_states)

                q_weight = layer.self_attn.q_proj.weight
                q_bias = layer.self_attn.q_proj.bias \
                    if layer.self_attn.q_proj.bias is not None else None
                k_weight = layer.self_attn.k_proj.weight
                k_bias = layer.self_attn.k_proj.bias \
                    if layer.self_attn.k_proj.bias is not None else None

                q_text = F.linear(hs_normed[0, text_indices], q_weight, q_bias)
                q_text = q_text.view(-1, N_Q_HEADS, HEAD_DIM)

                k_vis = F.linear(hs_normed[0, vis_indices], k_weight, k_bias)
                k_vis = k_vis.view(-1, N_KV_HEADS, HEAD_DIM)

                q_text_rot = apply_3d_mrope_manual(q_text, text_indices,
                                                   cos_full, sin_full, MROPE_SECTION)
                k_vis_rot = apply_3d_mrope_manual(k_vis, vis_indices,
                                                   cos_full, sin_full, MROPE_SECTION)

                n_rep = N_Q_HEADS // N_KV_HEADS
                k_vis_exp = k_vis_rot.repeat_interleave(n_rep, dim=1)

                attn_scores = torch.einsum('thd,vhd->htv', q_text_rot, k_vis_exp) \
                              / math.sqrt(HEAD_DIM)
                attn = attn_scores.float().softmax(dim=-1).mean(dim=0).mean(dim=0)
                layer_attns.append(attn.cpu())

            with torch.no_grad():
                hidden_states = layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )[0]

        sample_attns[idx].extend(layer_attns)

    log.info("Computing layer-to-layer JS divergences...")
    layer_js_divs = defaultdict(list)

    for idx, attns in sample_attns.items():
        for l in range(N_LAYERS - 1):
            p = attns[l] + 1e-10
            q = attns[l + 1] + 1e-10
            p = p / p.sum()
            q = q / q.sum()
            m = 0.5 * (p + q)
            js_div = 0.5 * (p * (p / m).log()).sum().item() + \
                     0.5 * (q * (q / m).log()).sum().item()
            layer_js_divs[l].append(js_div)

    result = {}
    for layer_idx in range(N_LAYERS - 1):
        vals = layer_js_divs[layer_idx]
        result[f"{layer_idx}->{layer_idx+1}"] = {
            "js_divergence": float(np.mean(vals)) if vals else 0.0,
            "std": float(np.std(vals)) if vals else 0.0,
        }

    sorted_divs = sorted(
        [(k, v["js_divergence"]) for k, v in result.items()],
        key=lambda x: -x[1]
    )
    log.info(f"D done. Top 5 layer transitions: "
             f"{[(k, f'{v:.5f}') for k, v in sorted_divs[:5]]}")
    return result


# ═══════════════════════════════════════════════════════════
# Analysis: Layer-Specific Aggregation & Recovery Schedule
# ═══════════════════════════════════════════════════════════

def analyze_and_recommend(result_a, result_b, result_d):
    """
    Build aggregation + recovery schedule using text→visual saturation as the
    primary layer-specific safety signal.

    Paper-grounded logic (H1/H2 from "Lifting the Veil on Visual Information Flow"):
      H1 (shallow): text tokens are actively READING visual → text→vis concentration
                    is LOW and rapidly INCREASING. Merging here destroys info text needs.
      H2 (deep):    text has FINISHED reading → text→vis concentration is HIGH and STABLE.
                    Visual tokens are consolidating intra-modal. Merging is SAFE if A is high.

    Zone detection:
      - Compute text→vis saturation: t2v(L) / max(t2v)
      - Compute smoothed gradient of text→vis curve
      - "Reading zone" (H1): saturation < 0.7 or gradient > threshold
      - "Consolidation zone" (H2): saturation > 0.85 AND gradient is flat
      - "Transition": between the two

    Risk assessment per merge candidate:
      - Reading zone → DANGEROUS (text needs the visual token diversity)
      - Transition → MODERATE (extraction winding down)
      - Consolidation zone + high A → SAFE
    """
    log = logging.getLogger("STAR")

    # ── Extract data arrays ──
    a_vals = np.array([result_a[i]["mean"] for i in range(N_LAYERS)])
    b_t2v = np.array([result_b[i]["text2vis_top5"] for i in range(N_LAYERS)])
    b_v2v = np.array([result_b[i]["vis2vis_top5"] for i in range(N_LAYERS)])
    b_dom = np.array([result_b[i]["cross_modal_dominance"] for i in range(N_LAYERS)])
    d_vals = np.zeros(N_LAYERS)
    for k, v in result_d.items():
        l_from = int(k.split("->")[0])
        d_vals[l_from] = v["js_divergence"]

    # ── Compute text→vis saturation (how close to maximum concentration) ──
    t2v_max = b_t2v.max()
    t2v_saturation = b_t2v / (t2v_max + 1e-8)

    # ── Compute smoothed gradient of text→vis ──
    # Large gradient = text is still actively changing its visual focus = H1
    t2v_smooth = np.convolve(b_t2v, [0.2, 0.3, 0.3, 0.2], mode='same')
    t2v_smooth[:2] = b_t2v[:2]
    t2v_smooth[-2:] = b_t2v[-2:]
    t2v_gradient = np.gradient(t2v_smooth)
    t2v_gradient_norm = np.abs(t2v_gradient) / (np.abs(t2v_gradient).max() + 1e-8)

    # ── Identify modality zones: find the saturation "knee" ──
    # The knee is where text→vis concentration growth slows below 15% of max gradient
    # AND saturation has passed 0.70 (text has found key visual signals).
    #
    # Before knee = H1 Reading (text actively scanning visual)
    # After knee  = H2 Consolidation (visual↔visual dominates)
    gradient_threshold = 0.15

    # Find knee: first layer where gradient is flat AND saturation is meaningful
    knee = N_LAYERS - 3  # default late knee
    for i in range(5, N_LAYERS - 2):
        if t2v_gradient_norm[i] < gradient_threshold and t2v_saturation[i] > 0.70:
            knee = i
            break

    # 6-layer transition band centered on the knee
    reading_end = max(2, knee - 3)
    consolidation_start = min(N_LAYERS - 3, knee + 3)

    def zone_name(l):
        if l <= reading_end:
            return "H1_reading"
        elif l >= consolidation_start:
            return "H2_consolidation"
        else:
            return "Transition"

    log.info(f"\nModality Zones (saturation knee @ L{knee}):")
    log.info(f"  H1 Reading:       L0–L{reading_end}")
    log.info(f"  Transition:       L{reading_end+1}–L{consolidation_start-1}")
    log.info(f"  H2 Consolidation: L{consolidation_start}–L{N_LAYERS-1}")
    log.info(f"  t2v range: [{b_t2v[0]:.3f}, {b_t2v[-1]:.3f}], "
             f"sat@knee={t2v_saturation[knee]:.2f}, grad@knee={t2v_gradient_norm[knee]:.3f}")

    # ── Phase 1: Find A redundancy peaks as merge candidates ──
    a_threshold = max(0.46, a_vals.mean() + 0.3 * a_vals.std())
    a_peaks = []
    for i in range(2, N_LAYERS - 1):
        neighbors = [a_vals[i-2], a_vals[i-1]]
        if i + 1 < N_LAYERS:
            neighbors.append(a_vals[i+1])
        if i + 2 < N_LAYERS:
            neighbors.append(a_vals[i+2])
        if all(a_vals[i] > n for n in neighbors) and a_vals[i] > a_threshold:
            a_peaks.append(i)

    if len(a_peaks) < 2:
        a_threshold = max(0.44, a_vals.mean())
        a_peaks = []
        for i in range(2, N_LAYERS - 1):
            neighbors = [a_vals[i-2], a_vals[i-1]]
            if i + 1 < N_LAYERS:
                neighbors.append(a_vals[i+1])
            if i + 2 < N_LAYERS:
                neighbors.append(a_vals[i+2])
            if all(a_vals[i] > n for n in neighbors) and a_vals[i] > a_threshold:
                a_peaks.append(i)

    # Cluster nearby peaks
    clusters = []
    used = set()
    for p in a_peaks:
        if p in used:
            continue
        cluster = [p]
        for q in a_peaks:
            if q != p and abs(q - p) <= 3 and q not in used:
                cluster.append(q)
                used.add(q)
        used.add(p)
        best = max(cluster, key=lambda x: a_vals[x])
        clusters.append(best)
    clusters.sort()

    log.info(f"\nA peaks: {[f'L{l}(A={a_vals[l]:.3f})' for l in clusters]}")

    # ── Phase 2: Zone-specific risk assessment ──
    merge_candidates = []
    for l in clusters:
        zone = zone_name(l)
        a_score = a_vals[l]
        t2v_conc = b_t2v[l]
        v2v_conc = b_v2v[l]
        sat = t2v_saturation[l]
        grad_norm = t2v_gradient_norm[l]

        # Zone-specific risk assessment
        if zone == "H1_reading":
            # Text is still actively reading → merging risks losing info text needs
            if sat > 0.80 and grad_norm < 0.20:
                risk = "MODERATE"  # nearly done reading, gradient flat
            else:
                risk = "DANGEROUS"
            rationale = (f"H1 reading zone: sat={sat:.1%}, gradient={grad_norm:.2f} "
                         f"— text{' nearly done' if sat > 0.80 else ' actively'} extracting")
        elif zone == "Transition":
            if sat > 0.80:
                risk = "SAFE"  # extraction substantially complete
            elif sat > 0.70:
                risk = "MODERATE"
            else:
                risk = "DANGEROUS"
            rationale = (f"Transition zone: sat={sat:.1%}, gradient={grad_norm:.2f} "
                         f"— extraction {'winding down' if sat > 0.70 else 'ongoing'}")
        else:  # H2_consolidation
            if a_score > 0.50:
                risk = "SAFE"
            else:
                risk = "MODERATE"
            rationale = (f"H2 consolidation zone: sat={sat:.1%}, gradient={grad_norm:.2f} "
                         f"— intra-modal consolidation, A={a_score:.3f}")

        merge_candidates.append({
            "layer": l, "a": float(a_score),
            "text2vis": float(t2v_conc), "vis2vis": float(v2v_conc),
            "saturation": float(sat), "gradient_norm": float(grad_norm),
            "zone": zone, "risk": risk, "rationale": rationale,
        })

    # ── Phase 3: D peaks for recovery placement ──
    d_mean = d_vals[1:-1].mean()
    d_std = d_vals[1:-1].std()
    d_threshold = d_mean + 0.5 * d_std

    d_peaks = []
    for i in range(2, N_LAYERS - 2):
        if d_vals[i] > d_threshold and d_vals[i] > d_vals[i-1] and d_vals[i] > d_vals[i+1]:
            d_peaks.append(i)

    log.info(f"D significant transitions (>{d_threshold:.4f}): "
             f"{[(f'L{l}→L{l+1}', f'{d_vals[l]:.4f}') for l in d_peaks]}")

    # ── Phase 4: Build schedule ──
    log.info("\n" + "=" * 60)
    log.info("LAYER-SPECIFIC AGGREGATION & RECOVERY SCHEDULE")
    log.info("=" * 60)

    schedule = []
    for ap_idx, mc in enumerate(merge_candidates):
        l = mc["layer"]
        risk = mc["risk"]
        zone = mc["zone"]

        # Theta: zone-aware
        theta_map = {
            ("H2_consolidation", "SAFE"): 0.88,
            ("H2_consolidation", "MODERATE"): 0.80,
            ("Transition", "SAFE"): 0.82,
            ("Transition", "MODERATE"): 0.75,
            ("Transition", "DANGEROUS"): 0.65,
            ("H1_reading", "MODERATE"): 0.72,
            ("H1_reading", "DANGEROUS"): 0.60,
        }
        theta = theta_map.get((zone, risk), 0.75)

        # Find recovery check layer: use nearest D peak after merge, min delta=2
        check_l = l + 3  # default
        for dp in d_peaks:
            if dp >= l + 1 and dp <= l + 6:
                check_l = dp + 1  # check right after the D peak
                break
        check_l = max(check_l, l + 2)  # enforce minimum 2-layer delta
        check_l = min(check_l, N_LAYERS - 1)  # last valid layer index
        delta = check_l - l

        enable_tasc = risk != "SAFE"
        enable_recovery = risk == "DANGEROUS" or zone in ("Transition", "H1_reading")

        schedule.append({
            "ap": ap_idx + 1,
            "merge_layer": l,
            "check_layer": check_l,
            "delta": delta,
            "theta": theta,
            "risk": risk,
            "zone": zone,
            "tasc": enable_tasc,
            "recovery": enable_recovery,
            "a_redundancy": round(float(mc["a"]), 3),
            "text2vis": round(float(mc["text2vis"]), 3),
            "vis2vis": round(float(mc["vis2vis"]), 3),
            "saturation": round(float(mc["saturation"]), 3),
            "rationale": mc["rationale"],
        })

        features = []
        if enable_tasc:
            features.append("TASC")
        if enable_recovery:
            features.append("Recovery")
        feature_str = " + ".join(features) if features else "none"
        log.info(f"  AP{ap_idx+1}: L{l} [{zone}] ({risk}, θ={theta}) → "
                 f"check@L{check_l} [{feature_str}]")
        log.info(f"         A={mc['a']:.3f}, t2v={mc['text2vis']:.3f}, "
                 f"v2v={mc['vis2vis']:.3f}, sat={mc['saturation']:.3f}")
        log.info(f"         {mc['rationale']}")

    return {
        "modality_zones": {
            "reading_end": reading_end,
            "consolidation_start": consolidation_start,
            "h1_range": f"L0–L{reading_end}",
            "transition_range": f"L{reading_end+1}–L{consolidation_start-1}",
            "h2_range": f"L{consolidation_start}–L{N_LAYERS-1}",
        },
        "saturation_curve": [round(float(s), 4) for s in t2v_saturation],
        "gradient_curve": [round(float(g), 4) for g in t2v_gradient_norm],
        "merge_candidates": [
            {"layer": mc["layer"], "a_redundancy": mc["a"],
             "text2vis": mc["text2vis"], "vis2vis": mc["vis2vis"],
             "saturation": mc["saturation"], "gradient_norm": mc["gradient_norm"],
             "zone": mc["zone"], "risk": mc["risk"],
             "rationale": mc["rationale"]}
            for mc in merge_candidates
        ],
        "d_significant_transitions": [
            {"transition": f"{l}→{l+1}", "js_divergence": round(float(d_vals[l]), 5)}
            for l in d_peaks
        ],
        "schedule": schedule,
    }


# ═══════════════════════════════════════════════════════════
# Paper-quality plots
# ═══════════════════════════════════════════════════════════

def plot_results(all_results, output_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch
        import matplotlib.ticker as ticker
    except ImportError:
        return

    # ── Style: clean academic look ──
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        try:
            plt.style.use("seaborn-whitegrid")
        except Exception:
            pass

    # Color palette (colorblind-friendly, academic)
    CROSS_MODAL = "#D55E00"   # vermillion (text→visual)
    INTRA_MODAL = "#0072B2"   # deep blue (visual→visual)
    REDUNDANCY = "#009E73"    # green (A experiment)
    ATTENTION_SHIFT = "#CC79A7"  # purple (D experiment)
    SAFETY_SCORE = "#F0E442"  # yellow
    H1_BG = "#E8F0FE"         # light blue for H1 zone
    TRANS_BG = "#FFF3CD"      # light yellow for transition
    H2_BG = "#D4EDDA"         # light green for H2 zone

    layers = list(range(N_LAYERS))
    analysis = all_results.get("_analysis", {})
    zones = analysis.get("modality_zones", {})
    reading_end = zones.get("reading_end", 5)
    consolidation_start = zones.get("consolidation_start", 14)
    sat_curve = analysis.get("saturation_curve", [])
    grad_curve = analysis.get("gradient_curve", [])

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.subplots_adjust(hspace=0.30, wspace=0.28)

    # ═══════════════════════════════════════════
    # Panel 1: Experiment A — Redundancy with zone backgrounds
    # ═══════════════════════════════════════════
    ax = axes[0, 0]
    if "A_redundancy" in all_results:
        a = all_results["A_redundancy"]
        means = [a[i]["mean"] for i in range(N_LAYERS)]
        p95s = [a[i]["p95"] for i in range(N_LAYERS)]

        # Zone backgrounds
        ax.axvspan(0, reading_end + 0.5, facecolor=H1_BG, alpha=0.6, zorder=0)
        ax.axvspan(reading_end + 0.5, consolidation_start - 0.5, facecolor=TRANS_BG, alpha=0.6, zorder=0)
        ax.axvspan(consolidation_start - 0.5, N_LAYERS - 0.5, facecolor=H2_BG, alpha=0.6, zorder=0)

        ax.plot(layers, means, color=REDUNDANCY, linewidth=2, marker="o",
                markersize=3, label="Mean cosine similarity")
        ax.fill_between(layers, means, p95s, alpha=0.15, color=REDUNDANCY)

        # Mark A peaks if analysis exists
        if "merge_candidates" in analysis:
            for mc in analysis["merge_candidates"]:
                l = mc["layer"]
                ax.axvline(x=l, color="black", linestyle="--", alpha=0.4, linewidth=0.8)
                risk_color = {"SAFE": REDUNDANCY, "MODERATE": "#E69F00", "DANGEROUS": "#D55E00"}
                ax.annotate(f"L{l}\n{mc['risk'][:4]}",
                            (l, means[l]), fontsize=7, fontweight="bold",
                            color=risk_color.get(mc["risk"], "black"),
                            ha="center", va="bottom",
                            xytext=(0, 8), textcoords="offset points")

        ax.set_title("A: Intra-Frame Token Redundancy", fontsize=13, fontweight="bold")
        ax.set_xlabel("Decoder Layer", fontsize=11)
        ax.set_ylabel("Cosine Similarity", fontsize=11)
        ax.legend(fontsize=8, loc="lower right")
        ax.set_xlim(-0.5, N_LAYERS - 0.5)
        ax.grid(True, alpha=0.2)

    # ═══════════════════════════════════════════
    # Panel 2: Experiment B — Cross-modal + Intra-modal concentration
    # ═══════════════════════════════════════════
    ax = axes[0, 1]
    if "B_concentration" in all_results:
        b = all_results["B_concentration"]
        t2v = [b[i]["text2vis_top5"] for i in range(N_LAYERS)]
        v2v = [b[i]["vis2vis_top5"] for i in range(N_LAYERS)]
        dom = [b[i]["cross_modal_dominance"] for i in range(N_LAYERS)]

        # Zone backgrounds
        ax.axvspan(0, reading_end + 0.5, facecolor=H1_BG, alpha=0.6, zorder=0)
        ax.axvspan(reading_end + 0.5, consolidation_start - 0.5, facecolor=TRANS_BG, alpha=0.6, zorder=0)
        ax.axvspan(consolidation_start - 0.5, N_LAYERS - 0.5, facecolor=H2_BG, alpha=0.6, zorder=0)

        ax.plot(layers, t2v, color=CROSS_MODAL, linewidth=2, marker="s",
                markersize=3, label="Cross-modal: Text→Visual")
        ax.plot(layers, v2v, color=INTRA_MODAL, linewidth=2, marker="^",
                markersize=3, label="Intra-modal: Visual→Visual")

        # Saturation curve on secondary axis
        ax2 = ax.twinx()
        ax2.plot(layers, sat_curve if sat_curve else dom, color="black", linewidth=1.5,
                 linestyle=":", alpha=0.7, label="Text→Vis saturation")
        ax2.set_ylabel("Text→Vis Saturation", fontsize=10, alpha=0.7)
        ax2.set_ylim(-0.05, 1.05)
        ax2.axhline(y=0.88, color="#0072B2", linestyle="--", alpha=0.3, linewidth=0.8)
        ax2.axhline(y=0.70, color="#D55E00", linestyle="--", alpha=0.3, linewidth=0.8)

        # Combined legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="center right")

        ax.set_title("B: Cross-modal vs Intra-modal Attention (H1/H2)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Decoder Layer", fontsize=11)
        ax.set_ylabel("Top-5% Concentration Ratio", fontsize=11)
        ax.set_xlim(-0.5, N_LAYERS - 0.5)
        ax.grid(True, alpha=0.2)

    # ═══════════════════════════════════════════
    # Panel 3: Experiment D — Attention shift with recovery markers
    # ═══════════════════════════════════════════
    ax = axes[1, 0]
    if "D_attention_shift" in all_results:
        d = all_results["D_attention_shift"]
        transitions = [int(k.split("->")[0]) for k in d.keys()]
        js_vals = [v["js_divergence"] for v in d.values()]

        # Zone backgrounds (offset by 0.5 for transitions)
        ax.axvspan(0, reading_end + 0.5, facecolor=H1_BG, alpha=0.6, zorder=0)
        ax.axvspan(reading_end + 0.5, consolidation_start - 0.5, facecolor=TRANS_BG, alpha=0.6, zorder=0)
        ax.axvspan(consolidation_start - 0.5, N_LAYERS - 1.5, facecolor=H2_BG, alpha=0.6, zorder=0)

        colors = []
        for t in transitions:
            if t <= reading_end:
                colors.append(CROSS_MODAL)
            elif t >= consolidation_start:
                colors.append(INTRA_MODAL)
            else:
                colors.append("#E69F00")  # transition zone
        ax.bar(transitions, js_vals, color=colors, alpha=0.75, width=0.7)

        # Mark D peaks used for recovery
        if "schedule" in analysis:
            for s in analysis["schedule"]:
                if s["recovery"]:
                    cl = s["check_layer"]
                    ax.annotate(f"Recovery\nAP{s['ap']}",
                                (cl - 0.5, d_vals_at(cl, transitions, js_vals)),
                                fontsize=7, fontweight="bold", color="#CC79A7",
                                ha="center", va="bottom",
                                xytext=(0, 12), textcoords="offset points",
                                arrowprops=dict(arrowstyle="->", color="#CC79A7",
                                                alpha=0.6, lw=0.8))

        ax.set_title("D: Layer-to-Layer Attention Pattern Shift", fontsize=13, fontweight="bold")
        ax.set_xlabel("Layer Transition (L → L+1)", fontsize=11)
        ax.set_ylabel("JS Divergence", fontsize=11)
        ax.set_xlim(-1, N_LAYERS - 1)
        ax.grid(True, alpha=0.2, axis="y")

    # ═══════════════════════════════════════════
    # Panel 4: Combined zone-aware safety assessment
    # ═══════════════════════════════════════════
    ax = axes[1, 1]
    if "A_redundancy" in all_results and "B_concentration" in all_results:
        a = all_results["A_redundancy"]
        b = all_results["B_concentration"]
        a_vals_arr = np.array([a[i]["mean"] for i in range(N_LAYERS)])
        t2v_arr = np.array([b[i]["text2vis_top5"] for i in range(N_LAYERS)])
        v2v_arr = np.array([b[i]["vis2vis_top5"] for i in range(N_LAYERS)])
        dom_arr = np.array([b[i]["cross_modal_dominance"] for i in range(N_LAYERS)])

        # Zone backgrounds
        ax.axvspan(0, reading_end + 0.5, facecolor=H1_BG, alpha=0.6, zorder=0)
        ax.axvspan(reading_end + 0.5, consolidation_start - 0.5, facecolor=TRANS_BG, alpha=0.6, zorder=0)
        ax.axvspan(consolidation_start - 0.5, N_LAYERS - 0.5, facecolor=H2_BG, alpha=0.6, zorder=0)

        # Zone-specific safety score using saturation (+ gradient as secondary)
        t2v_sat_arr = np.array(sat_curve) if sat_curve else t2v_arr / (t2v_arr.max() + 1e-8)
        grad_arr = np.array(grad_curve) if grad_curve else np.zeros(N_LAYERS)
        a_norm = (a_vals_arr - a_vals_arr.min()) / (a_vals_arr.max() - a_vals_arr.min() + 1e-8)
        v2v_norm_arr = v2v_arr / (v2v_arr.max() + 1e-8)

        # Layer-specific safety: weighted by zone membership
        safety = np.zeros(N_LAYERS)
        for i in range(N_LAYERS):
            if i <= reading_end:
                # H1 Reading: safety from saturation (text extraction progress)
                safety[i] = 0.6 * t2v_sat_arr[i] + 0.2 * a_norm[i] + 0.2 * (1.0 - min(grad_arr[i], 1.0))
            elif i >= consolidation_start:
                # H2 Consolidation: safety from redundancy + intra-modal consolidation
                safety[i] = 0.5 * a_norm[i] + 0.3 * v2v_norm_arr[i] + 0.2 * t2v_sat_arr[i]
            else:
                # Transition: blend H1→H2
                progress = (i - reading_end) / max(1, consolidation_start - reading_end)
                h1_safety = 0.6 * t2v_sat_arr[i] + 0.2 * a_norm[i] + 0.2 * (1.0 - min(grad_arr[i], 1.0))
                h2_safety = 0.5 * a_norm[i] + 0.3 * v2v_norm_arr[i] + 0.2 * t2v_sat_arr[i]
                safety[i] = (1.0 - progress) * h1_safety + progress * h2_safety

        ax.plot(layers, a_norm, color=REDUNDANCY, alpha=0.4, linewidth=1,
                linestyle="--", label="Redundancy (norm)")
        ax.plot(layers, t2v_sat_arr, color=CROSS_MODAL, alpha=0.4, linewidth=1,
                linestyle="--", label="Text→Vis saturation")
        ax.plot(layers, safety, color="black", linewidth=2.5,
                label="Zone-aware safety score")

        # Mark recommended merge points
        if "schedule" in analysis:
            for s in analysis["schedule"]:
                l = s["merge_layer"]
                marker_map = {"SAFE": "o", "MODERATE": "s", "DANGEROUS": "D"}
                color_map = {"SAFE": REDUNDANCY, "MODERATE": "#E69F00", "DANGEROUS": "#D55E00"}
                ax.scatter(l, safety[l], marker=marker_map.get(s["risk"], "o"),
                          s=80, c=color_map.get(s["risk"], "black"),
                          edgecolors="black", linewidth=0.5, zorder=5)
                ax.annotate(f"AP{s['ap']}\n{s['risk'][:4]} θ={s['theta']}",
                            (l, safety[l]), fontsize=6.5, fontweight="bold",
                            ha="center", va="bottom",
                            xytext=(0, 12), textcoords="offset points")

        ax.set_title("Combined: Zone-Aware Aggregation Safety", fontsize=13, fontweight="bold")
        ax.set_xlabel("Decoder Layer", fontsize=11)
        ax.set_ylabel("Safety Score", fontsize=11)
        ax.legend(fontsize=7.5, loc="lower right")
        ax.set_xlim(-0.5, N_LAYERS - 0.5)
        ax.set_ylim(-0.05, 1.1)
        ax.grid(True, alpha=0.2)

    # ── Zone legend at bottom ──
    zone_labels = [
        ("H1 Reading (text→visual active)", H1_BG, "L0–L" + str(reading_end)),
        ("Transition", TRANS_BG, "L" + str(reading_end+1) + "–L" + str(consolidation_start-1)),
        ("H2 Consolidation (visual↔visual)", H2_BG, "L" + str(consolidation_start) + "–L" + str(N_LAYERS-1)),
    ]
    zone_text = " | ".join(f"{name} [{rng}]" for name, _, rng in zone_labels)
    fig.text(0.5, 0.01, zone_text, ha="center", fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgrey", alpha=0.5))

    # ── Schedule summary text ──
    if "schedule" in analysis:
        schedule_lines = ["Recommended Schedule:"]
        for s in analysis["schedule"]:
            features = []
            if s["tasc"]:
                features.append("TASC")
            if s["recovery"]:
                features.append("Recovery")
            feat_str = "+".join(features) if features else "—"
            schedule_lines.append(
                f"  AP{s['ap']}: merge@L{s['merge_layer']} [{s['zone']}] "
                f"→ check@L{s['check_layer']} θ={s['theta']} [{feat_str}]"
            )
        schedule_text = "\n".join(schedule_lines)
        fig.text(0.02, 0.97, schedule_text, ha="left", va="top", fontsize=7.5,
                 fontfamily="monospace",
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                           edgecolor="grey", alpha=0.9))

    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    logging.getLogger("STAR").info(f"Plot saved to {output_path}")


def d_vals_at(layer, transitions, js_vals):
    """Helper: get D value at a specific layer transition."""
    for t, v in zip(transitions, js_vals):
        if t == layer:
            return v
    return 0


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="STAR Experiments — Aggregation & Recovery Layer Selection")
    parser.add_argument("--n-samples", type=int, default=50,
                        help="Number of samples")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path")
    parser.add_argument("--skip-a", action="store_true")
    parser.add_argument("--skip-b", action="store_true")
    parser.add_argument("--skip-d", action="store_true")
    args = parser.parse_args()

    log = setup_logging()
    log.info("=" * 60)
    log.info("STAR Experiments — H1/H2 Layer-Specific Evaluation")
    log.info(f"n_samples={args.n_samples}")
    log.info(f"Paper: Lifting the Veil on Visual Information Flow in MLLMs")
    log.info("=" * 60)

    model, tokenizer, dataset, test_data = load_model_and_data(n_samples=args.n_samples)

    all_results = {}

    if not args.skip_a:
        result_a = run_experiment_a(model, dataset, test_data)
        all_results["A_redundancy"] = result_a
    else:
        log.info("Skipping Experiment A")

    if not args.skip_b:
        result_b = run_experiment_b(model, dataset, test_data)
        all_results["B_concentration"] = result_b
    else:
        log.info("Skipping Experiment B")

    if not args.skip_d:
        result_d = run_experiment_d(model, dataset, test_data)
        all_results["D_attention_shift"] = result_d
    else:
        log.info("Skipping Experiment D")

    if all(k in all_results for k in ["A_redundancy", "B_concentration", "D_attention_shift"]):
        analysis = analyze_and_recommend(
            all_results["A_redundancy"],
            all_results["B_concentration"],
            all_results["D_attention_shift"],
        )
        all_results["_analysis"] = analysis
    else:
        log.warning("Not all experiments complete — skipping analysis")

    output_path = args.output or os.path.join(STAR_ROOT, "star_experiments.json")
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log.info(f"Results saved to {output_path}")

    plot_path = output_path.replace(".json", ".png")
    plot_results(all_results, plot_path)


if __name__ == "__main__":
    main()
