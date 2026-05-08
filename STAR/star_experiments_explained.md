# STAR Experiments Analysis — 4-Panel Figure Explained

## Overview

This document explains the four experiments shown in `star_experiments.png`, which guided the design of the STAR (Spatio-Temporal Attention Reduction) merge+recovery schedule.

**Paper foundation**: *"Lifting the Veil on Visual Information Flow in MLLMs"*
- **H1 (shallow layers)**: text tokens actively *read* visual tokens — cross-modal interaction dominates
- **H2 (deep layers)**: visual tokens consolidate among themselves — intra-modal interaction dominates
- **Transition**: the modality switch zone where attention patterns reorganize

---

## Panel 1: Experiment A — Intra-Frame Token Redundancy

### What it measures
Pairwise cosine similarity of visual tokens *within the same frame* at each decoder layer.

### Method
1. For each video sample, extract hidden states after each decoder layer
2. Group visual tokens by their temporal position (same frame)
3. Compute cosine similarity between random pairs of tokens within the same frame
4. Average across samples; report mean and 95th percentile

### Interpretation
- **High redundancy** = tokens within a frame are very similar → safe to merge
- **Low redundancy** = tokens carry diverse information → merging risks losing detail
- The **peaks** in this curve indicate layers where visual tokens have become most redundant

### Key finding
The first merge candidate (L5) was identified as a local peak in redundancy, though it sits in the **H1 reading zone** where text is still actively extracting visual information. This makes it **DANGEROUS** without recovery.

---

## Panel 2: Experiment B — Cross-modal vs Intra-modal Attention (H1/H2)

### What it measures
Two attention concentration metrics per layer:
- **Cross-modal (text→visual)**: how concentrated text tokens' attention is on visual tokens
- **Intra-modal (visual→visual)**: how concentrated visual tokens' attention is on other visual tokens within the same frame

### Method
1. **Cross-modal**: Project text-token queries and visual-token keys, compute attention scores, measure top-5% concentration ratio
2. **Intra-modal**: For sampled frames, project visual-token queries and keys, compute intra-frame attention, measure top-5% concentration
3. Also compute **text→visual saturation** (how close to maximum concentration)

### Interpretation
- **H1 zone** (left): text→visual is high and increasing → text is actively reading visual info
- **H2 zone** (right): visual→visual is high and stable → visual tokens consolidate among themselves
- The **saturation curve** (black dotted line) shows when text has "found" the visual information it needs

### Key finding
The saturation knee (where text→vis growth slows below 15% of max gradient) marks the boundary between H1 and H2. Layers before the knee are in the reading zone; layers after are in consolidation.

---

## Panel 3: Experiment D — Layer-to-Layer Attention Pattern Shift

### What it measures
Jensen-Shannon (JS) divergence of text→visual attention distributions between consecutive layers.

### Method
1. Compute text→visual attention distribution at each layer
2. Calculate JS divergence between layer *L* and layer *L+1*
3. High JS divergence = attention pattern is reorganizing significantly

### Interpretation
- **High JS divergence** = model is reorganizing its visual focus → critical transformation point
- **Low JS divergence** = attention pattern is stable
- Recovery checks should be placed **after** high-JS-divergence transitions

### Key finding
The most significant transitions occur around L5→L6 and L24→L25. The recovery check at L7 (after the L5 merge) is placed to catch any degradation caused by the early merge.

---

## Panel 4: Combined Zone-Aware Safety Assessment

### What it measures
A composite safety score per layer that considers:
- Text→visual saturation (progress of reading)
- Token redundancy (Experiment A)
- Intra-modal consolidation (Experiment B)
- Gradient of attention change (rate of reorganization)

### Method
1. Normalize each metric to [0, 1]
2. Apply zone-specific weighting:
   - **H1 Reading**: 60% saturation + 20% redundancy + 20% stability
   - **H2 Consolidation**: 50% redundancy + 30% intra-modal + 20% saturation
   - **Transition**: linear blend between H1 and H2 weights
3. Mark recommended merge points with risk level (SAFE / MODERATE / DANGEROUS)

### Interpretation
- **SAFE** (green): high redundancy + stable attention → aggressive merge (θ=0.88)
- **MODERATE** (orange): moderate redundancy + some risk → moderate merge (θ=0.72-0.82)
- **DANGEROUS** (red): low saturation + active reading → conservative merge (θ=0.60) with recovery

---

## Recommended Schedule (Derived from Experiments)

| AP | Merge Layer | Zone | Risk | θ | Check Layer | Features |
|---|---|---|---|---|---|---|
| 1 | L5 | H1_reading | DANGEROUS | 0.60 | L7 | TASC + Recovery |
| 2 | L18 | H2_consolidation | SAFE | 0.88 | L25 | None |
| 3 | L26 | H2_consolidation | SAFE | 0.88 | L27 | None |

### Rationale
- **L5**: High redundancy but text is still reading → conservative θ=0.60, with TASC check at L7 to recover if attention diverges
- **L18**: Deep in consolidation zone, text has finished reading → aggressive θ=0.88, no recovery needed
- **L26**: Same as L18, near end of network → aggressive θ=0.88, minimal risk

---

## Current Implementation (Tuned)

After empirical tuning on the benchmark:

| Layer | θ | Zone | Recovery |
|---|---|---|---|
| L5 | 0.40 | H1_reading | Yes (L7 check) |
| L18 | 0.50 | H2_consolidation | No |
| L26 | 0.55 | H2_consolidation | No |

The tuned θ values are **lower** than the experiment-derived recommendations (0.40 vs 0.60 at L5, 0.50 vs 0.88 at L18, 0.55 vs 0.88 at L26). This reflects a quality-first approach: preserving more tokens to maintain caption quality while still achieving ~98% FLOPs compression.
