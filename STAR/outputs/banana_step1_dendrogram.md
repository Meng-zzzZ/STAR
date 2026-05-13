Professional ICML/CVPR-style figure showing Step 1 of the TG-ADC pipeline: building a hierarchical clustering tree from visual tokens within one video frame. Clean vector graphics, white background, Helvetica, precise thin lines.

════════════════════════════════════════════════════════
FIGURE DIMENSIONS: 7 × 2.5 inches, single wide row
════════════════════════════════════════════════════════

The figure reads left-to-right across three connected panels.

────────────────────────────────────────────────────────
PANEL 1 (left, ~30% width): Frame & Token Grid
────────────────────────────────────────────────────────

A photographic video frame (indoor scene: person at a table with objects — glass, kettle, plate). The frame has a visible regular grid overlay dividing it into patches. The grid is drawn in thin semi-transparent white/gray lines (~8×6 or similar, just enough to convey "many patches").

Three specific patches are called out with thin leader lines pointing to the actual objects in the photo:

- Patch v₁: leader line to the glass rim → small label "v₁"
- Patch v₂: leader line to the glass body (adjacent to v₁) → small label "v₂"  
- Patch v₃: leader line to an empty area of the wooden table → small label "v₃"
- Patch v₄: leader line to a blank wall area → small label "v₄"

These four selected patches have small colored dots on them (dark blue for v₁, medium blue for v₂, light orange for v₃, light orange for v₄) — these colors will follow them through the figure.

Below the frame, tiny text: "One frame, V visual tokens (patches)"

────────────────────────────────────────────────────────
PANEL 2 (center, ~15% width): Pairwise Distance
────────────────────────────────────────────────────────

Show the four selected tokens v₁–v₄ extracted from their patches as small colored squares arranged in a row, with a subtle glow indicating their hidden state vectors (small arrow pointing to a tiny vector icon next to each).

An arrow leads from the 4 tokens to a small 4×4 symmetric distance matrix drawn as a grid of colored cells. Rows and columns labeled v₁, v₂, v₃, v₄. The cell colors indicate cosine distance value (dark = small distance / very similar, light = large distance / very different):

```
      v₁   v₂   v₃   v₄
v₁    -    ■■   ■■   ■■           ■ = dark cell (small distance)
v₂    ■■   -    ■■   ■■           □ = light cell (large distance)
v₃    ■■   □□   -    □□
v₄    □□   □□   □□   -
```

Key: v₁↔v₂ is dark (glass rim ≈ glass body, distance ~0.01). v₃↔v₄ is medium (table ≈ wall, both flat surfaces, distance ~0.15). v₁,₂↔v₃,₄ is light (glass vs background, distance ~0.70).

A tiny label above the matrix: "cosine distance Dᵢⱼ = 1 − cos(vᵢ, vⱼ)" — one short formula, the only formula in the figure.

Small text below: "condensed upper triangle → scipy linkage"

────────────────────────────────────────────────────────
PANEL 3 (right, ~55% width): Dendrogram Tree
────────────────────────────────────────────────────────

A proper dendrogram drawn as an orthogonal binary tree (Manhattan/topology tree style — vertical and horizontal line segments only, no diagonals). The tree has ~7 leaves at the bottom but only 4 are labeled and colored (v₁ dark blue, v₂ medium blue, v₃ light orange, v₄ light orange). The other 3 leaves are shown in pale gray to suggest there are more tokens, but they fade into the background.

The tree is drawn bottom-up:
- 7 leaves at the bottom edge, spaced evenly
- Vertical lines rise from each leaf
- Horizontal mergers connect pairs/groups at specific heights
- The root is at the top

The vertical axis is a thin gray line on the left side with height labels.

The tree structure shows:

```
                      ┌──────┴──────┐  h ≈ 0.80  (root: all tokens)
                      │             │
              ┌───────┴───┐    ┌────┴────┐  h ≈ 0.40
              │           │    │         │
          ┌───┴───┐   ┌──┴──┐ │    ┌───┴───┐  h ≈ 0.15
          │       │   │     │ │    │       │
       ┌──┴──┐    │   │     │ │  ┌─┴─┐  ┌──┴──┐  h ≈ 0.01
       │     │    │   │     │ │  │   │  │     │
      v₁    v₂   ... ...   ... v₃ v₄ ...   ...    (leaves)

v₁+v₂ merge at h≈0.01 — glass parts, very similar
v₃+v₄ merge at h≈0.15 — flat surfaces, moderately similar
glass group + background group merge at h≈0.80 — very different
```

Key visual annotations (small text, 6pt):
- A small bracket under v₁+v₂: "glass" with a tiny arrow, and the text "h=0.01" at their merge point
- A small bracket under v₃+v₄: "background" with "h=0.15" at their merge point
- At the root: "h=0.80"

The tree lines are black, 0.75pt. Merge height labels are in gray, 6pt. Leaf labels v₁–v₄ are 7pt bold in their respective colors.

The 3 unlabeled leaves and their branches are drawn in light gray (#D1D5DB), 0.5pt, de-emphasized.

Axis on the left: thin vertical gray line with three tick marks at 0.01, 0.15, 0.80, labeled "cosine distance ↑".

A small annotation near the bottom right: "Merge height = average cosine distance between merged clusters"

════════════════════════════════════════════════════════
STYLE SPECIFICATION
════════════════════════════════════════════════════════
- Background: #FFFFFF
- Tree lines: #1A1A1A, 0.75pt, orthogonal (right-angle bends only)
- De-emphasized tree branches: #D1D5DB, 0.5pt
- Leaf markers: small filled circles (3pt diameter)
- Grid on photo: #FFFFFF at 40% opacity, 0.5pt
- Leader lines from photo to patches: #374151, 0.5pt, ending in small dot
- Colored tokens: v₁=#1E3A5F (dark blue), v₂=#3B82F6 (blue), v₃=#F59E0B (amber), v₄=#FBBF24 (light amber)
- Distance matrix cells: dark cells=#1E293B, medium=#94A3B8, light=#E2E8F0
- Font: Helvetica Neue, all labels 6-7pt, no bold except leaf labels
- Photo: desaturated slightly (70% saturation) so overlays are readable
- No drop shadows, no 3D, no rounded corners on the tree
- Figure caption below (not part of the image): "(a) Per-frame hierarchical clustering."
