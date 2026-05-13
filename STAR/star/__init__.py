"""
STAR v4.0 — Single-pass TG-ADC + Dendrogram Recovery.

Single-pass top-down text-guided dendrogram cut + cross-layer recovery:
  - L5  (H1 reading):      TG-ADC merge, save dendrogram state
  - L7  (recovery check):   attention spike → re-cut dendrogram → clone/reposition
  - L12 (transition):       TG-ADC merge
  - L18 (H2 consolidation): TG-ADC merge, save dendrogram state
  - L20 (recovery check 2): attention spike → re-cut dendrogram
  - L26 (H2 consolidation): TG-ADC merge

v4.0 algorithm:
  Step 1 (Bottom-up): τ[node] = min(τ[left], τ[right]) — strictest constraint wins
  Step 2 (Top-down):  h ≤ τ → merge subtree; h > τ → split + recurse
"""

from .config import (
    N_Q_HEADS, N_KV_HEADS, HEAD_DIM, HIDDEN_SIZE, MROPE_SECTION, VIDEO_TOKEN_ID,
    MERGE_SCHEDULE, RECOVERY_LAYER, RECOVERY_LAYER_2, CLUSTER_LINKAGE,
    ATTENTION_SPIKE_RATIO, RECOVERY_STRICTNESS_BOOST,
    TASC_THRESHOLD, RECOVERY_BLEND_ALPHA,  # v1.0 compat
)
from .state import STARState, get_star_state
from .forward import apply_star_patches, remove_star_patches
from .model import load_model_and_data, prepare_input
from .utils import setup_logging, get_logger, reduce_repeated_words
