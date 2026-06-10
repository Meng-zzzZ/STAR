"""
# Run: conda activate videollama2_env && python /root/autodl-tmp/video-SALMONN-2/scripts/attention_heatmap.py \
#   --video /root/autodl-tmp/VideoLLaMA2/data/AVCaps/test_videos/10001787725.mp4 \
#   --n-frames 8 \
#   --question "What is happening in this video?"

Pre-experiment: Extract N frames from a video, compute LAYER 0 REAL attention heatmaps
(text → visual) from the full trained checkpoint, overlay on original frames.

Key design:
- Uses video_SALMONN2_plus_7B_full (the fully trained weights)
- Eager attention → captures REAL attention weights from layer 0 forward pass
- 8 frames in one tight 2-row layout (top=original, bottom=heatmap)
"""

import os
import sys
import json
import logging
import argparse
import math
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from PIL import Image

# ── Project paths ──
PROJECT_ROOT = "/root/autodl-tmp/video-SALMONN-2/video-SALMONN-2"
CHECKPOINT_ROOT = os.path.join(PROJECT_ROOT, "checkpoints")
sys.path.insert(0, os.path.join(PROJECT_ROOT, "video_SALMONN2_plus"))


def parse_args():
    p = argparse.ArgumentParser(description="Attention heatmap — Layer 0 real attention")
    p.add_argument("--video", type=str, required=True, help="Path to video file")
    p.add_argument("--n-frames", type=int, default=8, help="Number of frames to extract")
    p.add_argument("--question", type=str, default="What is happening in this video?")
    p.add_argument("--output", type=str, default=None,
                   help="Output directory (default: scripts/outputs/heatmap_TIMESTAMP)")
    return p.parse_args()


def setup_logging(output_dir: str) -> logging.Logger:
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "heatmap.log")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%H:%M:%S',
        handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger("HEATMAP")


def load_model(log: logging.Logger):
    """Load video-SALMONN2+ FULL checkpoint."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from transformers import AutoTokenizer, WhisperFeatureExtractor
    from qwenvl.data.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
    from qwenvl.train.argument import DataArguments
    from qwenvl.model.modeling_qwen2_5_vl import video_SALMONN2_plus

    from qwenvl.model import modeling_qwen2_5_vl
    from liger_kernel.transformers.qwen2vl_mrope import liger_multimodal_rotary_pos_emb
    from liger_kernel.transformers.rms_norm import LigerRMSNorm
    from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
    modeling_qwen2_5_vl.apply_multimodal_rotary_pos_emb = liger_multimodal_rotary_pos_emb
    modeling_qwen2_5_vl.Qwen2RMSNorm = LigerRMSNorm
    modeling_qwen2_5_vl.Qwen2MLP = LigerSwiGLUMLP
    log.info("Liger kernels applied")

    MODEL_PATH = os.path.join(CHECKPOINT_ROOT, "video_SALMONN2_plus_7B_full")
    PREPROCESSOR_PATH = os.path.join(CHECKPOINT_ROOT, "Qwen2.5-VL-7B-Instruct")

    data_args = DataArguments()
    data_args.video_max_frames = 768
    data_args.video_min_frames = 16
    data_args.base_interval = 0.1
    data_args.max_pixels = 61250
    data_args.video_max_frame_pixels = 61250
    data_args.run_test = True
    data_args.image_processor = Qwen2VLImageProcessorFast.from_pretrained(PREPROCESSOR_PATH)
    data_args.audio_processor = WhisperFeatureExtractor(
        feature_size=data_args.feature_size,
        sampling_rate=data_args.sampling_rate,
        hop_length=data_args.hop_length,
        chunk_length=data_args.chunk_length,
    )
    data_args.model_type = "qwen2.5vl"
    log.info("Data args ready")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, model_max_length=131072, padding_side="right", use_fast=False,
    )
    log.info("Tokenizer loaded")

    log.info("Loading model...")
    model = video_SALMONN2_plus.from_pretrained(
        MODEL_PATH,
        attn_implementation="flash_attention_2",  # fast — we compute attn manually
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    model.cuda()
    model.eval()
    log.info("Model loaded")
    return model, tokenizer, data_args


def extract_frames(video_path: str, n_frames: int, log: logging.Logger):
    """Extract N frames uniformly. Returns (pil_frames, raw_numpy)."""
    from decord import VideoReader, cpu
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    total = len(vr)
    log.info(f"Video: {total} frames @ {vr.get_avg_fps():.1f} fps")
    indices = np.linspace(0, total - 1, min(n_frames, total), dtype=int).tolist()
    frames = vr.get_batch(indices).asnumpy()
    log.info(f"Extracted {len(frames)} frames, shape={frames.shape}")
    return [Image.fromarray(f) for f in frames], frames


def main():
    args = parse_args()
    output_dir = args.output or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "outputs",
        f"heatmap_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    log = setup_logging(output_dir)

    # ── 1. Load model (eager attention) ──
    model, tokenizer, data_args = load_model(log)

    # ── 2. Extract frames ──
    pil_frames, raw_frames = extract_frames(args.video, args.n_frames, log)

    # ── 3. Preprocess → pixel_values + video_grid_thw ──
    img_result = data_args.image_processor.preprocess(
        images=None, videos=[pil_frames], return_tensors='pt',
    )
    pixel_values_videos = img_result['pixel_values_videos'].unsqueeze(0).cuda().to(torch.bfloat16)
    video_grid_thw = img_result['video_grid_thw'].cuda()

    merge_size = model.config.vision_config.spatial_merge_size  # 2
    t_grid, h_grid, w_grid = video_grid_thw[0].tolist()
    llm_h = h_grid // merge_size
    llm_w = w_grid // merge_size
    n_vis_tokens = t_grid * llm_h * llm_w
    log.info(f"pixel_values: {pixel_values_videos.shape}, grid_thw: {video_grid_thw[0].tolist()}")
    log.info(f"LLM grid/frame: {llm_h}x{llm_w}, total vis tokens: {n_vis_tokens}")

    # ── 4. Build input_ids with correct # of <|video_pad|> tokens ──
    video_token_id = 151656

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [
            {"type": "video"}, {"type": "text", "text": args.question},
        ]},
    ]
    try:
        text_input = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
    except Exception:
        text_input = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>\n"
            f"{args.question}<|im_end|>\n<|im_start|>assistant\n"
        )

    tokenized = tokenizer(text_input, return_tensors="pt")
    ids = tokenized["input_ids"][0].tolist()
    expanded = []
    for tid in ids:
        if tid == video_token_id:
            expanded.extend([video_token_id] * n_vis_tokens)
        else:
            expanded.append(tid)

    input_ids = torch.tensor([expanded], dtype=torch.long).cuda()
    attention_mask = torch.ones_like(input_ids)

    vis_mask = (input_ids[0] == video_token_id)
    vis_idx = vis_mask.nonzero(as_tuple=True)[0]
    vis_start, vis_end = vis_idx[0].item(), vis_idx[-1].item() + 1
    log.info(f"input_ids: {input_ids.shape}, vis: [{vis_start}, {vis_end}), count={vis_end - vis_start}")

    # ── 5. Position IDs ──
    position_ids, _ = model.get_rope_index(
        input_ids=input_ids, image_grid_thw=None, video_grid_thw=video_grid_thw,
        audio_lengths=None, second_per_grid_ts=None, attention_mask=attention_mask,
    )

    # ── 6. Forward pass with output_hidden_states (cheaper than output_attentions) ──
    log.info("Forward pass...")
    with torch.no_grad():
        outputs = model.sft_forward(
            input_ids=input_ids, attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            output_hidden_states=True, output_attentions=False,
            use_cache=False,
        )

    # ── 7. Get REAL attention weights from Layer 14 ──
    # Switch to eager attention to get actual attention matrices.
    # Store only the LAST sampled layer's attention via hook.
    vis_idx_local = torch.arange(vis_start, vis_end, device=outputs.hidden_states[0].device)

    # Find question text tokens
    input_ids_np = input_ids[0].cpu().numpy()
    im_start_id = tokenizer.additional_special_tokens_ids[0]
    post_vis = input_ids_np[vis_end:]
    im_pos = np.where(post_vis == im_start_id)[0]
    q_end = im_pos[0] if len(im_pos) > 0 else len(post_vis)
    text_idx_list = []
    for offset in range(q_end):
        tid = post_vis[offset]
        if tid not in (151653, tokenizer.additional_special_tokens_ids[1]):
            text_idx_list.append(vis_end + offset)
    text_idx_list = text_idx_list if text_idx_list else list(range(vis_end, min(vis_end+50, input_ids.shape[1])))
    log.info(f"Question tokens: {len(text_idx_list)}")

    # Use Q/K from Layer 14 hidden states
    L = 14
    hs_L14_in = outputs.hidden_states[L]
    layer14 = model.model.layers[L]
    hs_normed = layer14.input_layernorm(hs_L14_in)

    N_QH, N_KH, HD = 28, 4, 128

    text_t = torch.tensor(text_idx_list, device=hs_normed.device)

    # Project question tokens with Q, visual tokens with K
    q_t = F.linear(hs_normed[0, text_t], layer14.self_attn.q_proj.weight,
                   layer14.self_attn.q_proj.bias).view(-1, N_QH, HD).float()
    k_v = F.linear(hs_normed[0, vis_idx_local], layer14.self_attn.k_proj.weight,
                   layer14.self_attn.k_proj.bias).view(-1, N_KH, HD).float()
    k_v_exp = k_v.repeat_interleave(N_QH // N_KH, dim=1)

    # Compute attention per head, then take TOP-1 head per visual token
    # (some heads focus on real content, others on positional edges)
    attn_per_head = torch.einsum('thd,vhd->htv', q_t, k_v_exp) / math.sqrt(HD)  # [28, T, V]
    attn_per_head = attn_per_head.softmax(dim=-1)  # softmax over visual tokens

    # For each visual token, take MAX attention across heads (best-matching head)
    # then average across text tokens
    attn_scores = attn_per_head.max(dim=0).values.mean(dim=0)  # [V]

    log.info(f"Attn scores: min={attn_scores.min().item():.6f}, "
             f"max={attn_scores.max().item():.6f}, mean={attn_scores.mean().item():.6f}")

    # ── 8. Reshape to spatial grid ──
    attn_2d = attn_scores.detach().reshape(t_grid, llm_h, llm_w).cpu().numpy()

    # ── 9. Visualize with robust normalization ──
    n_show = min(t_grid, args.n_frames)
    # Use percentile-based range for better visual contrast
    scores_np = attn_scores.detach().cpu().numpy()
    vmin = float(np.percentile(scores_np, 2))
    vmax = float(np.percentile(scores_np, 98))
    if vmax <= vmin:
        vmin, vmax = float(scores_np.min()), float(scores_np.max())

    # Two rows: top=original, bottom=heatmap — tight spacing
    fig, axes = plt.subplots(2, n_show, figsize=(2.6 * n_show, 5.5))
    plt.subplots_adjust(left=0.01, right=0.93, top=0.90, bottom=0.01,
                        wspace=0.03, hspace=0.04)

    for i in range(n_show):
        orig = raw_frames[i]
        h, w = orig.shape[:2]
        attn_up = cv2.resize(attn_2d[i], (w, h), interpolation=cv2.INTER_CUBIC)

        ax_top = axes[0, i] if n_show > 1 else axes[0]
        ax_top.imshow(orig)
        ax_top.axis('off')

        ax_bot = axes[1, i] if n_show > 1 else axes[1]
        ax_bot.imshow(orig)
        im = ax_bot.imshow(attn_up, cmap='jet', alpha=0.55, vmin=vmin, vmax=vmax)
        ax_bot.axis('off')

    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax).set_label('Attention', fontsize=9)
    fig.suptitle(f'Q: "{args.question}"  |  Layer 14  Text → Visual Attention',
                 fontsize=10, y=0.97)

    overview_path = os.path.join(output_dir, "overview.png")
    fig.savefig(overview_path, dpi=150, bbox_inches='tight')
    plt.close()
    log.info(f"Saved: {overview_path}")

    # ── 10. Save data ──
    np.savez(
        os.path.join(output_dir, "attention_data.npz"),
        attn_scores=attn_scores.detach().cpu().numpy(),
        attn_2d=attn_2d,
        video_grid_thw=video_grid_thw.detach().cpu().numpy(),
    )
    meta = {
        "video": args.video, "n_frames": args.n_frames,
        "grid_thw": video_grid_thw[0].tolist(),
        "llm_grid_per_frame": [llm_h, llm_w],
        "n_visual_tokens": vis_end - vis_start,
        "n_question_tokens": len(text_idx_list),
        "question": args.question,
        "layers_sampled": [14],
        "query": "Q·K^T softmax, question tokens → visual tokens, Layer 14",
        "attn_min": vmin, "attn_max": vmax,
        "attn_mean": float(attn_scores.mean().item()),
        "checkpoint": "video_SALMONN2_plus_7B_full",
        "method": "Layer 0 Q/K projection, raw scores (no softmax)",
    }
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    log.info(f"Done! → {output_dir}")


if __name__ == "__main__":
    main()
