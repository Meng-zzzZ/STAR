Professional ICML/CVPR-style figure showing Step 2 of the TG-ADC pipeline: text-guided adaptive dendrogram cutting. Clean vector graphics, white background, Helvetica, precise thin lines.

════════════════════════════════════════════════════════
FIGURE DIMENSIONS: 7 × 3.2 inches
════════════════════════════════════════════════════════

The figure reads top-to-bottom in three sub-stages, each occupying roughly one-third of the vertical space. The dendrogram from Step 1 is carried through.

────────────────────────────────────────────────────────
SUB-STAGE A (top): Text Attention → Per-Token Thresholds
────────────────────────────────────────────────────────

Left side: A text block styled as a prompt box (thin border, light gray fill #F3F4F6): "Describe the video." A thin arrow leads rightward.

Center: The same 4 selected tokens (v₁ dark blue, v₂ blue, v₃ amber, v₄ light amber) shown as small squares in a row. Below each token, a vertical bar representing its text attention value αᵢ:

- v₁ (glass rim): tall blue bar, α=0.82 — label "high"
- v₂ (glass body): medium-tall blue bar, α=0.71 — label "high"
- v₃ (table): short amber bar, α=0.15 — label "low"
- v₄ (wall): very short amber bar, α=0.05 — label "low"

The bars share a thin gray vertical axis on the left labeled "α".

Right side: The attention values are mapped to dendrogram cut thresholds. A simple visual mapping shown as two example tokens with their thresholds illustrated geometrically:

A small schematic: each token i has its threshold τᵢ drawn as a horizontal line segment at height τᵢ on a miniature vertical axis. 

- v₁ (high α=0.82): a short horizontal line near the bottom of the axis, labeled "τ₁ ≈ 0.04". Arrow annotation: "high attention → low threshold"
- v₄ (low α=0.05): a tall horizontal line near the top of the axis, labeled "τ₄ ≈ 0.28". Arrow annotation: "low attention → high threshold"

A tiny box showing the threshold bounds: "[sim_low … sim_high]" = "[0.01 … 0.30]"

No formula. The visual logic is: blue bars (attentive) push the cut line DOWN; amber bars (ignored) push the cut line UP.

────────────────────────────────────────────────────────
SUB-STAGE B (middle): Two-Stage Dendrogram Cut
────────────────────────────────────────────────────────

The same dendrogram from Step 1 (orthogonal tree, 7 leaves, v₁–v₄ colored, others gray). Now overlaid with cut operations.

**Stage 1 — Base Cut:**

A single horizontal red dashed line (#DC2626, 1pt, dash 5pt/3pt) spanning the full width of the tree at height h = 0.30. Label on the right: "Base cut: h = max(τᵢ)". 

Below this line, the tree fragments into clusters. Three semi-transparent colored overlays (15% opacity) cover the three resulting base clusters:

- Cluster 1 (blue tint): the subtree containing v₁, v₂, and one gray leaf. ~3 leaves.
- Cluster 2 (amber tint): the subtree containing v₃ and one gray leaf. ~2 leaves.  
- Cluster 3 (amber tint): the subtree containing v₄ and one gray leaf. ~2 leaves.

These are the "base clusters" — coarse, produced by the aggressive red cut.

**Stage 2 — Selective Refinement:**

The blue-tinted cluster (Cluster 1, containing v₁, v₂) is magnified or highlighted with a subtle dashed outline box. This cluster has HIGH attention tokens → needs refinement.

A second horizontal dashed line, blue (#2563EB, 1pt, dash 4pt/3pt), is drawn across ONLY the blue cluster's subtree, at a lower height h ≈ 0.06. Label: "Re-cut at h = (median τ + 0.4×h_base)/2".

Below this blue line, the blue cluster's subtree splits into 2 smaller sub-clusters (v₁ becomes its own singleton, v₂+gray_leaf remain together). 

The two amber clusters (Cluster 2 and Cluster 3) remain as they were — no second cut line, because their tokens have low attention. Small annotation nearby: "Low α → keep base cut."

A small legend in the corner:
- Red dashed line: "Stage 1: uniform base cut"
- Blue dashed line: "Stage 2: selective re-cut (high-α clusters only)"

Arrow annotation pointing from the blue cut line to the refined sub-clusters: "High attention → re-cut finer"

────────────────────────────────────────────────────────
SUB-STAGE C (bottom): Final Clusters & Merge
────────────────────────────────────────────────────────

The resulting clusters after both stages, shown two ways:

Left: The same dendrogram now with only the final cluster boundaries shown as colored outlines (no cut lines). Four clusters total:
- {v₁} — singleton, blue outline
- {v₂, gray₁} — pair, blue outline
- {v₃, gray₂} — pair, amber outline  
- {v₄, gray₃} — pair, amber outline

Right: A "before → after" token sequence diagram. A horizontal strip of 7 small squares (the 7 original tokens: v₁ blue, v₂ blue, three gray, v₃ amber, v₄ amber). An arrow. Then a shorter horizontal strip of 4 slightly larger squares: merged token from {v₁} still a blue square, merged token from {v₂,gray₁} a blue+gray blended square, merged token from {v₃,gray₂} an amber+gray blended square, merged token from {v₄,gray₃} an amber+gray blended square.

A small annotation: "7 tokens → 4 merged tokens"

Each merged token has a tiny label showing it as the weighted centroid of its cluster: a miniature equationless visual of N squares funneling into 1 square.

Bottom right corner: "TG-ADC Result: text-attended regions preserved fine-grained; ignored regions aggressively merged."

════════════════════════════════════════════════════════
STYLE SPECIFICATION
════════════════════════════════════════════════════════
- Background: #FFFFFF
- Dendrogram tree: #1A1A1A, 0.75pt, orthogonal lines
- De-emphasized branches: #D1D5DB, 0.5pt
- Red base cut line: #DC2626, 1pt, dashed (5pt on, 3pt off)
- Blue refinement cut line: #2563EB, 1pt, dashed (4pt on, 3pt off)
- Cluster overlays: 15% opacity fills (blue=#3B82F6, amber=#F59E0B)
- Attention bars: blue gradient (#1E3A5F to #93C5FD), amber gradient (#92400E to #FDE68A)
- Token squares: 8pt × 8pt with 1pt stroke
- Merged tokens: 11pt × 11pt with 1.5pt stroke
- Font: Helvetica Neue, labels 6-7pt, stage titles 8pt bold
- No drop shadows, no gradients except attention bars
- Figure caption: "(b) Text-Guided Adaptive Dendrogram Cut (TG-ADC)."
