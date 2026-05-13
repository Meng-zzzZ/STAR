"""
STAR Experiments — Determine merge layers and recovery layers.

Two experiments, each answering one question:
  1. Redundancy (cosine similarity between frame tokens) → WHERE to merge?
     High redundancy = tokens are similar = safe to merge without losing information.
  2. Attention shift (JS divergence between consecutive layers) → WHERE to recover?
     High shift = model is reorganizing its visual understanding = merge decisions
     from earlier layers may be wrong → recovery check should follow.

Run: conda activate videollama2_env && python STAR/exp/experiments.py --n-samples 50
"""

import os
import sys
import json
import math
import argparse
import logging
from collections import defaultdict

import torch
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

    log.info(f"Model loaded. {len(test_data)} samples.")
    return model, tokenizer, dataset, test_data


def prepare_input(dataset, video_path, prompt):
    input_dict = {
        "video": video_path,
        "use_audio": True,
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
    mrope_doubled = [s * 2 for s in mrope_section]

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
# Experiment 1: Token Redundancy → Merge Layers
# ═══════════════════════════════════════════════════════════

def run_redundancy_experiment(model, dataset, test_data, n_pair_samples=30):
    """Measure per-frame intra-token pairwise cosine similarity at every layer.

    High mean cosine similarity within a frame = tokens are redundant.
    Redundancy peaks are the best places to merge — similar tokens can
    be compressed with minimal information loss.

    Returns: per-layer {mean, p95, p25} of frame-average cosine similarity.
    """
    log = logging.getLogger("STAR")
    log.info("=" * 60)
    log.info("Experiment 1: Token Redundancy → Merge Layer Candidates")
    log.info("=" * 60)

    layer_mean = defaultdict(list)
    layer_p95 = defaultdict(list)

    for item in tqdm(test_data, desc="Exp 1 — Redundancy"):
        video_path = os.path.join(DATA_DIR, item["video"])
        if not os.path.exists(video_path):
            continue

        prompt = item["conversations"][0]["value"].replace("<image>", "<video>")
        inputs = prepare_input(dataset, video_path, prompt)
        inputs_gpu = {k: v.cuda() for k, v in inputs.items() if isinstance(v, torch.Tensor)}

        with torch.no_grad():
            hidden_states, position_ids, position_embeddings, causal_mask = \
                embed_and_prepare(model, inputs_gpu)

        input_ids_cpu = inputs_gpu["input_ids"][0].cpu()
        vis_indices = (input_ids_cpu == VIDEO_TOKEN_ID).nonzero(as_tuple=True)[0]
        pos_t = position_ids[0, 0, vis_indices]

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
            frame_cos_means = []

            for t in pos_t.unique():
                t_mask = (pos_t == t)
                t_hidden = hs_vis[t_mask]
                n_t = t_hidden.shape[0]
                if n_t < 4:
                    continue

                k = min(n_pair_samples, n_t * (n_t - 1) // 2)
                idx_i = torch.randint(0, n_t, (k,), device=t_hidden.device)
                idx_j = torch.randint(0, n_t, (k,), device=t_hidden.device)
                same = idx_i == idx_j
                idx_j[same] = (idx_j[same] + 1) % n_t

                cos_sims = F.cosine_similarity(t_hidden[idx_i], t_hidden[idx_j], dim=-1)
                frame_cos_means.append(cos_sims.mean().item())

            if frame_cos_means:
                layer_mean[layer_idx].append(float(np.mean(frame_cos_means)))
                layer_p95[layer_idx].append(float(np.percentile(frame_cos_means, 95)))

    result = {}
    for l in range(N_LAYERS):
        result[l] = {
            "mean": float(np.mean(layer_mean[l])) if layer_mean[l] else 0.0,
            "p95": float(np.mean(layer_p95[l])) if layer_p95[l] else 0.0,
        }

    log.info(f"  L0  mean={result[0]['mean']:.4f}, p95={result[0]['p95']:.4f}")
    log.info(f"  L27 mean={result[27]['mean']:.4f}, p95={result[27]['p95']:.4f}")
    return result


# ═══════════════════════════════════════════════════════════
# Experiment 2: Attention Pattern Shift → Recovery Layers
# ═══════════════════════════════════════════════════════════

def run_attention_shift_experiment(model, dataset, test_data):
    """Measure JS divergence of text→visual attention between consecutive layers.

    High JS divergence = the model is sharply reorganizing which visual tokens
    it attends to. If we merged tokens before this shift, the merge decisions
    may be invalidated by the new attention pattern. Recovery checks should
    be placed AFTER high-JS-divergence transitions.

    Returns: per-transition {js_divergence, std} for each L→L+1 pair.
    """
    log = logging.getLogger("STAR")
    log.info("=" * 60)
    log.info("Experiment 2: Attention Pattern Shift → Recovery Layer Candidates")
    log.info("=" * 60)

    sample_attns = defaultdict(list)

    for idx, item in enumerate(tqdm(test_data, desc="Exp 2 — Attention Shift")):
        video_path = os.path.join(DATA_DIR, item["video"])
        if not os.path.exists(video_path):
            continue

        prompt = item["conversations"][0]["value"].replace("<image>", "<video>")
        inputs = prepare_input(dataset, video_path, prompt)
        inputs_gpu = {k: v.cuda() for k, v in inputs.items() if isinstance(v, torch.Tensor)}

        with torch.no_grad():
            hidden_states, position_ids, position_embeddings, causal_mask = \
                embed_and_prepare(model, inputs_gpu)

        input_ids = inputs_gpu["input_ids"][0]
        vis_indices = (input_ids == VIDEO_TOKEN_ID).nonzero(as_tuple=True)[0]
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
                q_bias = layer.self_attn.q_proj.bias if layer.self_attn.q_proj.bias is not None else None
                k_weight = layer.self_attn.k_proj.weight
                k_bias = layer.self_attn.k_proj.bias if layer.self_attn.k_proj.bias is not None else None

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
    for l in range(N_LAYERS - 1):
        vals = layer_js_divs[l]
        result[f"{l}->{l+1}"] = {
            "js_divergence": float(np.mean(vals)) if vals else 0.0,
            "std": float(np.std(vals)) if vals else 0.0,
        }

    sorted_divs = sorted(
        [(k, v["js_divergence"]) for k, v in result.items()],
        key=lambda x: -x[1]
    )
    log.info(f"  Top 5 transitions: {[(k, f'{v:.5f}') for k, v in sorted_divs[:5]]}")
    return result


# ═══════════════════════════════════════════════════════════
# Analysis: determine merge layers and recovery layers
# ═══════════════════════════════════════════════════════════

def determine_layers(redun_result, shift_result):
    """From redundancy and attention shift data, pick merge and recovery layers.

    Merge layers:
      - Local peaks in the redundancy curve (cosine similarity within frame)
      - High redundancy = tokens look similar = safe to merge
      - Pick top 3–5 peaks, keeping minimum spacing of 3 layers

    Recovery layers:
      - Check layers placed right AFTER an attention shift peak
      - High JS divergence at L→L+1 means L+1 sees the world differently
      - A merge at Lx followed by an attention shift at Ly→Ly+1 means
        the merge may have been wrong → check at Ly+1 (or Ly+2 for safety)
    """
    log = logging.getLogger("STAR")

    # ── Extract redundancy per layer ──
    redun = np.array([redun_result[l]["mean"] for l in range(N_LAYERS)])

    # ── Find local maxima in redundancy ──
    # A local max is a layer whose redundancy exceeds its neighbors
    min_spacing = 3
    candidates = []
    for l in range(1, N_LAYERS - 1):
        # Compare to neighbors within ±2
        left = redun[max(0, l-2):l].max()
        right = redun[l+1:min(N_LAYERS, l+3)].max()
        if redun[l] > left and redun[l] > right:
            candidates.append((l, redun[l]))

    # Sort by redundancy value, then enforce spacing
    candidates.sort(key=lambda x: -x[1])
    merge_layers = []
    used_positions = set()
    for l, val in candidates:
        if len(merge_layers) >= 5:
            break
        if any(abs(l - used) < min_spacing for used in used_positions):
            continue
        merge_layers.append(l)
        used_positions.add(l)
    merge_layers.sort()

    log.info(f"\nRedundancy peaks (merge candidates): "
             f"{[(f'L{l}', f'{redun[l]:.4f}') for l in merge_layers]}")

    # ── Extract JS divergence per transition ──
    js_vals = np.zeros(N_LAYERS - 1)
    for l in range(N_LAYERS - 1):
        key = f"{l}->{l+1}"
        if key in shift_result:
            js_vals[l] = shift_result[key]["js_divergence"]

    # ── Find attention shift peaks ──
    js_mean = js_vals.mean()
    js_std = js_vals.std()
    js_threshold = js_mean + 0.5 * js_std

    shift_peaks = []
    for l in range(1, N_LAYERS - 2):
        if js_vals[l] > js_threshold and js_vals[l] > js_vals[l-1] and js_vals[l] > js_vals[l+1]:
            shift_peaks.append((l, js_vals[l]))

    shift_peaks.sort(key=lambda x: -x[1])
    log.info(f"Attention shift peaks (>{js_threshold:.5f}): "
             f"{[(f'L{p}→L{p+1}', f'{v:.5f}') for p, v in shift_peaks]}")

    # ── Pair merge layers with recovery layers ──
    # Rule: if an attention shift peak occurs within 2-6 layers after a merge,
    # place a recovery check right after the shift peak.
    recovery_checks = []
    for ml in merge_layers:
        best_shift = None
        best_dist = float('inf')
        for sp, sv in shift_peaks:
            delta = sp - ml
            if 1 <= delta <= 6:  # shift within window after merge
                if delta < best_dist:
                    best_dist = delta
                    best_shift = sp + 1  # check right after the shift peak

        if best_shift is not None and best_shift < N_LAYERS - 1:
            recovery_checks.append({
                "merge_layer": ml,
                "check_layer": best_shift,
                "shift_at": f"L{best_shift - 1}→L{best_shift}",
            })

    # ── Report ──
    log.info("\n" + "=" * 60)
    log.info("RECOMMENDED LAYERS")
    log.info("=" * 60)
    log.info(f"Merge layers:    {[f'L{l}' for l in merge_layers]}")
    recovery_str = ", ".join(
        f"L{rc['check_layer']} (check L{rc['merge_layer']})" for rc in recovery_checks
    )
    log.info(f"Recovery checks: [{recovery_str}]")

    for rc in recovery_checks:
        log.info(f"  Merge@L{rc['merge_layer']} → check@L{rc['check_layer']} "
                 f"(shift at {rc['shift_at']})")

    # Also print a simple text summary
    log.info("\n--- Schedule suggestion for config.py ---")
    log.info("MERGE_SCHEDULE = {")
    for ml in merge_layers:
        has_recovery = any(rc["merge_layer"] == ml for rc in recovery_checks)
        zone = "H1_reading" if ml <= 8 else "H2_consolidation" if ml >= 16 else "Transition"
        log.info(f"    {ml}: {{\"sim_low\": 0.01, \"sim_high\": 0.30, "
                 f"\"zone\": \"{zone}\", \"needs_recovery\": {has_recovery}}},")
    log.info("}")
    log.info(f"\nRECOVERY_LAYER = {recovery_checks[0]['check_layer'] if len(recovery_checks) > 0 else 7}")
    log.info(f"RECOVERY_LAYER_2 = {recovery_checks[1]['check_layer'] if len(recovery_checks) > 1 else 20}")

    return {
        "merge_layers": merge_layers,
        "recovery_checks": recovery_checks,
        "redun_at_merge": {l: round(float(redun[l]), 4) for l in merge_layers},
        "shift_peaks": [{"transition": f"{l}→{l+1}", "js_div": round(float(js_vals[l]), 5)}
                        for l, _ in shift_peaks],
    }


# ═══════════════════════════════════════════════════════════
# Plot: two-panel figure
# ═══════════════════════════════════════════════════════════

def plot_results(redun_result, shift_result, analysis, output_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        pass

    layers = list(range(N_LAYERS))
    merge_layers = analysis.get("merge_layers", [])
    recovery_checks = analysis.get("recovery_checks", [])

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.subplots_adjust(hspace=0.35)

    # ── Panel 1: Token Redundancy ──
    ax = axes[0]
    means = [redun_result[l]["mean"] for l in range(N_LAYERS)]
    p95s = [redun_result[l]["p95"] for l in range(N_LAYERS)]

    ax.plot(layers, means, color="#009E73", linewidth=2, marker="o", markersize=4,
            label="Mean intra-frame cosine similarity")
    ax.fill_between(layers, means, p95s, alpha=0.12, color="#009E73")

    for ml in merge_layers:
        ax.axvline(x=ml, color="#D55E00", linestyle="--", alpha=0.5, linewidth=1)
        ax.annotate(f"merge\nL{ml}", (ml, means[ml]), fontsize=8, fontweight="bold",
                    color="#D55E00", ha="center", va="bottom",
                    xytext=(0, 10), textcoords="offset points")

    ax.set_title("Token Redundancy → Merge Layer Candidates", fontsize=13, fontweight="bold")
    ax.set_xlabel("Decoder Layer", fontsize=11)
    ax.set_ylabel("Intra-Frame Cosine Similarity", fontsize=11)
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlim(-0.5, N_LAYERS - 0.5)
    ax.grid(True, alpha=0.2)

    # ── Panel 2: Attention Pattern Shift (diverging from threshold) ──
    ax = axes[1]
    js_vals = np.array([shift_result[f"{l}->{l+1}"]["js_divergence"]
                        for l in range(N_LAYERS - 1)])
    js_mean = float(js_vals.mean())
    js_std = float(js_vals.std())
    threshold = js_mean + 0.5 * js_std

    # Diverging bar chart: zero baseline = threshold
    # Above threshold → upward (significant shifts, warm colors)
    # Below threshold → downward (noise, cool gray)
    deviations = js_vals - threshold  # positive = above, negative = below

    above = deviations > 0
    below = ~above

    ax.bar(np.where(above)[0], deviations[above],
           color="#D55E00", alpha=0.85, width=0.7,
           label=f"Above threshold (significant)")
    ax.bar(np.where(below)[0], deviations[below],
           color="#94A3B8", alpha=0.55, width=0.7,
           label=f"Below threshold (noise)")

    # Zero line = threshold
    ax.axhline(y=0, color="#1A1A1A", linewidth=0.8, linestyle="-")

    # Y-axis labels: show the actual JS values, not the deviation
    y_ticks_dev = ax.get_yticks()
    y_ticks_actual = [f"{t + threshold:.4f}" for t in y_ticks_dev]
    ax.set_yticklabels(y_ticks_actual)

    ax.annotate(f"Threshold = μ+0.5σ\n({threshold:.4f})",
                xy=(0.02, 0.92), xycoords="axes fraction",
                fontsize=8, color="#1A1A1A", fontweight="bold",
                va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="#D1D5DB", alpha=0.9))

    # Mark recovery check layers only for significant transitions
    for rc in recovery_checks:
        cl = rc["check_layer"]
        bar_idx = cl - 1  # transition index
        if bar_idx >= 0 and bar_idx < len(deviations):
            dev = deviations[bar_idx]
            y_offset = 0.004 if dev > 0 else -0.004
            ax.annotate(f"L{cl}\n← L{rc['merge_layer']}",
                        (bar_idx, dev + y_offset),
                        fontsize=6.5, fontweight="bold", color="#CC79A7",
                        ha="center", va="bottom" if dev > 0 else "top")

    ax.set_title("Attention Pattern Shift → Recovery Layer Candidates", fontsize=13, fontweight="bold")
    ax.set_xlabel("Layer Transition (L → L+1)", fontsize=11)
    ax.set_ylabel("JS Divergence", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlim(-1, N_LAYERS - 1)
    ax.grid(True, alpha=0.15, axis="y")

    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    logging.getLogger("STAR").info(f"Plot saved to {output_path}")


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="STAR Experiments — Determine merge & recovery layers")
    parser.add_argument("--n-samples", type=int, default=50)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--skip-redundancy", action="store_true")
    parser.add_argument("--skip-shift", action="store_true")
    args = parser.parse_args()

    log = setup_logging()
    log.info("=" * 60)
    log.info("STAR Layer Analysis: Merge + Recovery Layer Selection")
    log.info(f"n_samples={args.n_samples}")
    log.info("=" * 60)

    model, tokenizer, dataset, test_data = load_model_and_data(n_samples=args.n_samples)

    redun_result = None
    shift_result = None

    if not args.skip_redundancy:
        redun_result = run_redundancy_experiment(model, dataset, test_data)

    if not args.skip_shift:
        shift_result = run_attention_shift_experiment(model, dataset, test_data)

    all_results = {}
    if redun_result:
        all_results["redundancy"] = redun_result
    if shift_result:
        all_results["attention_shift"] = shift_result

    if redun_result and shift_result:
        analysis = determine_layers(redun_result, shift_result)
        all_results["analysis"] = analysis
    else:
        analysis = None

    output_path = args.output or os.path.join(STAR_ROOT, "star_experiments.json")
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log.info(f"Results saved to {output_path}")

    if redun_result and shift_result:
        plot_path = output_path.replace(".json", ".png")
        plot_results(redun_result, shift_result, analysis or {}, plot_path)


if __name__ == "__main__":
    main()
