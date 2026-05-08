"""STAR state — thread-safe, per-forward-pass bookkeeping."""

from typing import Optional

import torch


class STARState:
    """Holds state shared across layers during a single forward pass.

    Set vis_start / vis_count before each generate() call so the forward
    wrapper knows which positions are visual tokens.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        # Saved from L5 (pre-prune)
        self.l5_vis_hidden: Optional[torch.Tensor] = None
        self.l5_vis_indices: Optional[torch.Tensor] = None
        self.l5_attention_scores: Optional[torch.Tensor] = None
        self.l5_keep_mask_global: Optional[torch.Tensor] = None

        # TASC metrics
        self.tasc_score: Optional[float] = None
        self.tasc_triggered: bool = False

        # Merge statistics per layer (layer_idx → dict)
        self.merge_stats: dict = {}

        # Visual token span — set externally before generate()
        self.vis_start: Optional[int] = None
        self.vis_count: int = 0

        # Bookkeeping
        self.has_visual_tokens: bool = False


# Global singleton
_star_state = STARState()


def get_star_state() -> STARState:
    return _star_state
