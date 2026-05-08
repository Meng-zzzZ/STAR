"""
STAR configuration constants and merge schedule.

Model constants derived from Qwen2.5-VL-7B architecture.
"""

# ─── Qwen2.5-VL-7B Architecture ───
N_Q_HEADS = 28
N_KV_HEADS = 4
HEAD_DIM = 128
HIDDEN_SIZE = 3584
MROPE_SECTION = [16, 24, 24]
VIDEO_TOKEN_ID = 151656

# ─── Merge schedule ───
#  Layer → {theta, zone, needs_recovery}
#  theta: fraction of visual tokens to prune at this layer
#  zone: semantic zone (H1_reading or H2_consolidation)
#  needs_recovery: whether to save state for downstream recovery
MERGE_SCHEDULE = {
    5:  {"theta": 0.40, "zone": "H1_reading",      "needs_recovery": True},
    18: {"theta": 0.50, "zone": "H2_consolidation", "needs_recovery": False},
    26: {"theta": 0.55, "zone": "H2_consolidation", "needs_recovery": False},
}

RECOVERY_LAYER = 7  # check layer for L5 saved state
TASC_THRESHOLD = 0.85  # cosine similarity: below → trigger recovery
RECOVERY_BLEND_ALPHA = 0.5  # blend ratio for recovered tokens
