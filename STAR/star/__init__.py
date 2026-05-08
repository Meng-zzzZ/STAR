"""
STAR — Spatio-Temporal Attention Reduction for video-LLM decoder layers.

Hard token pruning with memory-gated recovery:
  - L5  (H1 reading):      prune 40% visual tokens, save state for recovery
  - L7  (recovery check):   TASC stability → blend back critical tokens if diverged
  - L18 (H2 consolidation): prune 50% visual tokens
  - L26 (H2 consolidation): prune 55% visual tokens

Reference:
  ToMe (ICLR 2023) — bipartite_soft_matching
  FastV (ECCV 2024) — attention-based pruning
  RecoverableCompression (AAAI 2025) — text-guided recovery
"""

from .config import (
    N_Q_HEADS, N_KV_HEADS, HEAD_DIM, HIDDEN_SIZE, MROPE_SECTION, VIDEO_TOKEN_ID,
    MERGE_SCHEDULE, RECOVERY_LAYER, TASC_THRESHOLD, RECOVERY_BLEND_ALPHA,
)
from .state import STARState, get_star_state
from .forward import apply_star_patches, remove_star_patches
from .model import load_model_and_data, prepare_input
from .utils import setup_logging, get_logger, reduce_repeated_words
