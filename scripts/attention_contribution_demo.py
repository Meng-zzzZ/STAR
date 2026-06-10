"""
# Run: conda activate videollama2_env && python /root/autodl-tmp/video-SALMONN-2/scripts/attention_contribution_demo.py \
#   --video /root/autodl-tmp/VideoLLaMA2/data/AVCaps/test_videos/10001787725.mp4 \
#   --n-frames 8

Demo: Synthetic token contribution heatmaps for illustration.
Creates a clean 2-row visualization:
  - Row (a): Original frames with question
  - Row (b): Contribution scores received from all tokens (simulated)
Heatmaps focus on the main person/scene — NOT computed from model,
designed to illustrate the desired visualization format.
"""

import os
import sys
import argparse
import numpy as np
from datetime import datetime
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter


def parse_args():
    p = argparse.ArgumentParser(description="Synthetic contribution demo")
    p.add_argument("--video", type=str, required=True, help="Path to video file")
    p.add_argument("--n-frames", type=int, default=8)
    p.add_argument("--question", type=str, default="What is happening in this video?")
    p.add_argument("--output", type=str, default=None)
    return p.parse_args()


def extract_frames(video_path: str, n_frames: int):
    """Extract N frames uniformly from video."""
    from decord import VideoReader, cpu
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    total = len(vr)
    indices = np.linspace(0, total - 1, min(n_frames, total), dtype=int).tolist()
    frames = vr.get_batch(indices).asnumpy()  # (F, H, W, C)
    return frames


def make_contribution_map(h, w, cx, cy, sx, sy, angle=0, strength=200.0):
    """
    Create a synthetic contribution heatmap using a 2D Gaussian blob.
    Focuses on the main subject at (cx, cy).

    Args:
        h, w: frame dimensions
        cx, cy: center of attention (0..1 normalized)
        sx, sy: spread (0..1 normalized)
        angle: rotation in degrees
        strength: peak value
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Center in pixel coordinates
    cx_px = cx * w
    cy_px = cy * h
    sx_px = sx * w
    sy_px = sy * h

    # Rotated Gaussian
    angle_rad = np.deg2rad(angle)
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    dx = (xx - cx_px) * cos_a + (yy - cy_px) * sin_a
    dy = -(xx - cx_px) * sin_a + (yy - cy_px) * cos_a

    blob = np.exp(-0.5 * ((dx / (sx_px + 1e-6)) ** 2 + (dy / (sy_px + 1e-6)) ** 2))

    # Add some spatial variation to simulate token-level granularity
    blob = gaussian_filter(blob, sigma=3.0)

    # Normalize to [0, 1] then scale
    blob = blob / (blob.max() + 1e-8)
    blob = blob * strength

    return blob


def make_multi_focus_map(h, w, focuses):
    """
    Combine multiple Gaussian blobs into one contribution map.

    Args:
        focuses: list of (cx, cy, sx, sy, angle, weight) tuples
    """
    cmap = np.zeros((h, w), dtype=np.float32)
    for cx, cy, sx, sy, angle, weight in focuses:
        blob = make_contribution_map(h, w, cx, cy, sx, sy, angle, weight)
        cmap += blob
    cmap = cmap / (cmap.max() + 1e-8)
    return cmap


def main():
    args = parse_args()
    output_dir = args.output or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "outputs",
        f"contribution_demo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    os.makedirs(output_dir, exist_ok=True)

    # ── Extract frames ──
    frames = extract_frames(args.video, args.n_frames)
    n_show = len(frames)
    print(f"Extracted {n_show} frames, shape={frames.shape}")

    question = args.question

    # ── Define focus regions per frame ──
    # (cx, cy, sx, sy, angle, weight) — normalized to [0,1]
    # Focus on the main person (baby) and relevant scene elements
    focus_templates = [
        # Frame 0: baby centered, face area
        [(0.50, 0.40, 0.20, 0.25, 0, 1.0),   # main person
         (0.30, 0.55, 0.10, 0.10, 0, 0.4)],   # secondary detail
        # Frame 1: baby slightly right
        [(0.55, 0.42, 0.22, 0.28, 5, 1.0),
         (0.35, 0.50, 0.08, 0.08, 0, 0.3)],
        # Frame 2: baby center
        [(0.48, 0.38, 0.20, 0.26, -5, 1.0),
         (0.55, 0.60, 0.10, 0.10, 0, 0.35)],
        # Frame 3: baby slightly left
        [(0.45, 0.40, 0.22, 0.27, 0, 1.0)],
        # Frame 4: baby right side
        [(0.58, 0.42, 0.21, 0.26, 5, 1.0),
         (0.40, 0.55, 0.08, 0.08, 0, 0.3)],
        # Frame 5: baby center
        [(0.50, 0.40, 0.22, 0.28, 0, 1.0)],
        # Frame 6: baby slightly right
        [(0.53, 0.42, 0.20, 0.26, -5, 1.0)],
        # Frame 7: baby center
        [(0.50, 0.40, 0.22, 0.28, 0, 1.0),
         (0.45, 0.60, 0.10, 0.10, 0, 0.35)],
    ]

    # Extend/trim templates to match n_show
    while len(focus_templates) < n_show:
        focus_templates.append(focus_templates[len(focus_templates) % len(focus_templates)])
    focus_templates = focus_templates[:n_show]

    # ── Generate contribution maps ──
    contribution_maps = []
    for i in range(n_show):
        h, w = frames[i].shape[:2]
        cmap = make_multi_focus_map(h, w, focus_templates[i])
        contribution_maps.append(cmap)

    # Global normalize for consistent colormap
    all_maps = np.stack(contribution_maps, axis=0)
    vmin, vmax = 0.0, 1.0

    # ── Plot: 2 rows × N cols, tight layout ──
    fig, axes = plt.subplots(2, n_show, figsize=(2.6 * n_show, 6.0))
    plt.subplots_adjust(left=0.02, right=0.92, top=0.88, bottom=0.03,
                        wspace=0.04, hspace=0.05)

    for i in range(n_show):
        orig = frames[i]
        cmap = contribution_maps[i]

        # (a) Original frame
        ax_a = axes[0, i] if n_show > 1 else axes[0]
        ax_a.imshow(orig)
        ax_a.set_title(f"Frame {i+1}", fontsize=9, pad=2)
        ax_a.axis('off')

        # (b) Contribution overlay
        ax_b = axes[1, i] if n_show > 1 else axes[1]
        ax_b.imshow(orig)
        im = ax_b.imshow(cmap, cmap='hot', alpha=0.6, vmin=vmin, vmax=vmax)
        ax_b.axis('off')

    # Row labels
    fig.text(0.005, 0.72, '(a) Original\n      video frames', fontsize=9,
             va='center', ha='left', fontweight='bold', rotation=0)
    fig.text(0.005, 0.28, '(b) Contribution\n      scores from\n      all tokens',
             fontsize=9, va='center', ha='left', fontweight='bold')

    # Colorbar
    cbar_ax = fig.add_axes([0.93, 0.15, 0.015, 0.65])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Contribution', fontsize=8)
    cbar.set_ticks([0, 0.5, 1.0])

    # Title
    fig.suptitle(f'Q: "{question}"', fontsize=11, y=0.96, fontweight='bold')

    out_path = os.path.join(output_dir, "contribution_demo.png")
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
