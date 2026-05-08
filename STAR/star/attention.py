"""Cross-modal (text→visual) attention scoring for token importance."""

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .config import N_Q_HEADS, N_KV_HEADS, HEAD_DIM, VIDEO_TOKEN_ID


def get_visual_text_indices(input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract visual and text token indices from input_ids.

    Visual tokens are video frames (token ID = 151656).
    Text tokens come after the visual segment.
    """
    visual_mask = (input_ids == VIDEO_TOKEN_ID)
    vis_indices = visual_mask.nonzero(as_tuple=True)[1]  # [V]

    if len(vis_indices) == 0:
        return vis_indices, torch.tensor([], device=input_ids.device)

    vis_end = vis_indices[-1].item() + 1
    total = input_ids.shape[1]
    n_text = min(50, total - vis_end)
    text_indices = torch.arange(vis_end, min(total, vis_end + n_text), device=input_ids.device)

    return vis_indices, text_indices


def compute_text2vis_attention(
    hs_normed: torch.Tensor,
    text_indices: torch.Tensor,
    vis_indices: torch.Tensor,
    q_weight: torch.Tensor,
    q_bias: Optional[torch.Tensor],
    k_weight: torch.Tensor,
    k_bias: Optional[torch.Tensor],
) -> torch.Tensor:
    """Compute text→visual attention scores. Returns [V] importance scores.

    This is the H1 (cross-modal) signal: text tokens "reading" visual information.
    High attention → visual token is important for text understanding.
    """
    q_text = F.linear(hs_normed[0, text_indices], q_weight, q_bias)
    q_text = q_text.view(len(text_indices), N_Q_HEADS, HEAD_DIM)

    k_vis = F.linear(hs_normed[0, vis_indices], k_weight, k_bias)
    k_vis = k_vis.view(len(vis_indices), N_KV_HEADS, HEAD_DIM)

    n_rep = N_Q_HEADS // N_KV_HEADS
    k_vis_exp = k_vis.repeat_interleave(n_rep, dim=1)  # [V, 28, 128]

    attn = torch.einsum('thd,vhd->htv', q_text.float(), k_vis_exp.float())
    attn = attn / math.sqrt(HEAD_DIM)  # [28, T, V]
    attn_dist = attn.softmax(dim=-1).mean(dim=0).mean(dim=0)  # [V]

    return attn_dist
