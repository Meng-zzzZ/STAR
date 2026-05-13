"""
STAR v4.0 configuration — Single-pass TG-ADC + Dendrogram Recovery.

Target: ~20% cumulative token retention with minimal quality loss.

v4.0 replaces the two-stage TG-ADC (coarse base cut + selective refinement)
with a single-pass top-down tree cut: each leaf declares its merge tolerance,
the strictest constraint propagates upward via min, then a top-down recursive
pass decides merge/split at each internal node.
"""

# ─── Qwen2.5-VL-7B Architecture ───
N_Q_HEADS = 28
N_KV_HEADS = 4
HEAD_DIM = 128
HIDDEN_SIZE = 3584
MROPE_SECTION = [16, 24, 24]
VIDEO_TOKEN_ID = 151656

# ─── Merge schedule (v4.0: single-pass TG-ADC) ───
#  sim_low/sim_high: cosine DISTANCE bounds → per-token dendrogram cut thresholds
#    Each token: τᵢ = sim_low + (1 - norm_attn) * (sim_high - sim_low)
#    High attention → τ near sim_low (strict, preserve detail)
#    Low attention  → τ near sim_high (lenient, merge freely)
#  zone: semantic zone (H1_reading or H2_consolidation)
#  needs_recovery: save dendrogram state for downstream recovery check
#
#  Conservative-early, aggressive-late schedule:
#    L5  ~73%  (H1 reading)      — low sim_high, fine-grained preservation
#    L12 ~83%  (transition)      — moderate, bridging H1→H2
#    L18 ~51%  (H2 consolidation) — aggressive, bulk compression
#    L26 ~71%  (H2 consolidation) — final cleanup
#    Cumulative: ~21.9%
MERGE_SCHEDULE = {
    5:  {"sim_low": 0.01, "sim_high": 0.16, "zone": "H1_reading",       "needs_recovery": False},
    12: {"sim_low": 0.01, "sim_high": 0.20, "zone": "H2_consolidation", "needs_recovery": False},
    18: {"sim_low": 0.01, "sim_high": 0.30, "zone": "H2_consolidation", "needs_recovery": False},
    26: {"sim_low": 0.01, "sim_high": 0.28, "zone": "H2_consolidation", "needs_recovery": False},
}

# ─── Recovery (v4.0) ───
# After merge, downstream layers re-check attention. If a cluster's attention
# spikes > SPIKE_RATIO, the saved dendrogram is re-cut at a stricter height.
RECOVERY_LAYER = 100   # DISABLED for merge-only eval
RECOVERY_LAYER_2 = 101  # DISABLED for merge-only eval
ATTENTION_SPIKE_RATIO = 2.0   # attn_post / attn_pre > this → over-merged
RECOVERY_STRICTNESS_BOOST = 0.20  # multiply dendrogram cut height (lower = stricter = more splits)

# ─── Clustering kernel ───
CLUSTER_LINKAGE = "average"  # scipy linkage method
MAX_FRAME_MERGE_RATIO = 0.80  # max fraction of tokens a frame can merge away

# ─── v1.0/v2.0 compat (kept for reference) ───
TASC_THRESHOLD = 0.85
RECOVERY_BLEND_ALPHA = 0.5
