"""STAR state — thread-safe, per-forward-pass bookkeeping.

v3.0 adds dendrogram state storage for cross-layer recovery.
"""

from typing import Optional, Dict, Any, List
import torch


class MergeLayerState:
    """Saved state from a merge layer, used by downstream recovery layers."""

    def __init__(self):
        self.vis_start: int = 0
        self.vis_count_orig: int = 0
        self.clusters: List[List[int]] = []       # pre-merge cluster assignments
        self.per_cluster_attn: Optional[torch.Tensor] = None  # [C] pre-merge attn
        self.dendro_state: Dict[int, dict] = {}    # {frame_t: {Z, n, local_idx, thresholds}}
        self.vis_hidden: Optional[torch.Tensor] = None  # [V_orig, D] pre-merge hidden
        self.vis_position_ids: Optional[torch.Tensor] = None  # [3, 1, V_orig]


class STARState:
    """Holds state shared across layers during a single forward pass."""

    def __init__(self):
        self.reset()

    def reset(self):
        # ── v3.0: Dendrogram-based merge + recovery ──
        self.saved_merge_states: Dict[int, MergeLayerState] = {}

        # ── v2.x compat ──
        self.tasc_score: Optional[float] = None
        self.tasc_triggered: bool = False

        # Merge statistics per layer (layer_idx → dict)
        self.merge_stats: dict = {}

        # Visual token span — set externally before generate()
        self.vis_start: Optional[int] = None
        self.vis_count: int = 0

        # Bookkeeping
        self.has_visual_tokens: bool = False

    def save_merge_state(self, layer_idx: int, **kwargs):
        """Save merge state for later recovery."""
        state = MergeLayerState()
        for k, v in kwargs.items():
            if hasattr(state, k):
                setattr(state, k, v)
        self.saved_merge_states[layer_idx] = state

    def get_merge_state(self, layer_idx: int) -> Optional[MergeLayerState]:
        """Retrieve saved merge state for recovery."""
        return self.saved_merge_states.get(layer_idx)


# Global singleton
_star_state = STARState()


def get_star_state() -> STARState:
    return _star_state
