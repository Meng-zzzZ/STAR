A professional ICML/CVPR-style technical figure illustrating the TG-ADC (Text-Guided Adaptive Dendrogram Cut) algorithm. Vector graphics style, clean white background, precise thin lines, Helvetica font. The figure reads left-to-right, top-to-bottom as a computational pipeline.

════════════════════════════════════════════════════════
OVERALL LAYOUT
════════════════════════════════════════════════════════

A single wide figure (7 × 3.5 inches) divided into three horizontal stages connected by downward arrows. Each stage occupies roughly one-third of the vertical space.

════════════════════════════════════════════════════════
STAGE 1 (top): Per-Frame Hierarchical Clustering
════════════════════════════════════════════════════════

Left: A representative video frame (photographic, showing an indoor scene with a person handling objects on a table). Overlaid on the frame is a fine regular grid of small squares — the visual token grid. The grid cells are semi-transparent white lines so the photo is still visible underneath. Label below: "Visual tokens V = {v₁, v₂, ..., vₙ}"

Center: A schematic showing tokens grouped by frame. Three small rectangles side by side representing three frames (Frame t, Frame t+1, Frame t+2). Each rectangle contains a miniature grid. An X-shaped connector between frames labeled "Cross-frame merge: prohibited" in small text. An arrow points from each frame rectangle to a separate dendrogram icon.

Right: Three small dendrograms (one per frame), each a proper binary tree drawn with thin black orthogonal lines (Manhattan/right-angle tree style, not diagonal). Each tree has 6-8 leaves at the bottom and merges upward to a single root. The vertical axis of each tree is a thin gray line with tick marks labeled "0", "0.5", "1.0" and the axis title "cosine distance". One tree is highlighted with a subtle light gray bounding box.

Label: "Agglomerative clustering (average linkage) per frame"

════════════════════════════════════════════════════════
STAGE 2 (middle): Text-Guided Adaptive Cut
════════════════════════════════════════════════════════

This stage takes the highlighted dendrogram from Stage 1 and shows how text attention determines the cut.

Left side: A schematic of the cross-modal attention computation. A small text block reading "Prompt: Describe the video." with an arrow pointing to a simplified attention matrix visualization — a small grid where rows are text tokens (5-6 rows) and columns are visual tokens (many columns), with cell brightness indicating attention weight. A horizontal "mean" operation arrow produces a 1D bar chart: "per-token attention αᵢ". The bars vary in height.

Center: The key visual — mapping attention to cut thresholds. Show the same dendrogram from Stage 1, but now each leaf node is colored by its attention value (blue gradient: dark = high attention, light = low attention). A horizontal color bar legend: dark blue "α = high", pale blue "α = low".

To the right of the tree, a small inset panel:
- A tiny vertical bar chart showing per-token thresholds τᵢ for a few selected leaves, with their τ values labeled (τ=0.02, τ=0.08, τ=0.25). 
- A simple visual mapping: high attention leaf → τ near sim_low (shown as a blue token with a short threshold line); low attention leaf → τ near sim_high (shown as a pale token with a tall threshold line).

The two-stage cut is shown on the dendrogram itself:

Stage 1 cut: A single horizontal dashed red line across the entire tree at height h = sim_high, labeled "Base cut (aggressive)". This produces large coarse clusters — show 3-4 colored semi-transparent overlays on the tree indicating the base clusters.

Stage 2 cut: Zoom in on ONE specific base cluster (highlighted with a subtle box). Within this cluster, a SECOND horizontal dashed line is drawn at a lower height h = τ_median (shown in blue, dashed). The subtree below this blue line fragments into 2-3 smaller sub-clusters. An arrow annotation: "Re-cut high-attention clusters at finer height."

The non-highlighted base clusters remain as-is (no second cut).

Label: "TG-ADC: Base cut at max(τᵢ), then refine high-attention clusters"

════════════════════════════════════════════════════════
STAGE 3 (bottom): Token Merging
════════════════════════════════════════════════════════

Left: The original visual token sequence represented as a row of small colored squares (16-20 squares in a horizontal strip). Each square is one token.

Center: An overlay showing the cluster assignments from Stage 2. Brackets underneath the token row group tokens into clusters: some brackets span 1 token (singleton, kept), some span 2-3 tokens, one bracket spans 4-5 tokens.

Right: The merged output sequence — a shorter row of slightly larger squares. Each merged token is shown as a weighted blend operation: a small diagram of N small squares funneling into 1 larger square, with the word "Σwᵢ·vᵢ" inside a small box. The merged token carries the cluster centroid's position (T, H, W) shown as a small coordinate triplet.

A vertical arrow between the original and merged sequences shows the compression: "n tokens → k tokens (k < n)".

Bottom right corner: A concise summary badge with rounded corners:
"TG-ADC: hierarchical clustering + text-guided dendrogram cut"
"Compression rate determined per region by cross-modal attention"

════════════════════════════════════════════════════════
VISUAL STYLE SPECIFICATION
════════════════════════════════════════════════════════

- Background: pure white (#FFFFFF)
- Primary lines: dark gray (#333333), 0.75pt
- Secondary lines (grid, axes): medium gray (#999999), 0.5pt
- Dendrogram tree lines: black (#1A1A1A), 0.75pt, orthogonal (right-angle) style
- Dashed cut lines: red (#DC2626) for base cut, blue (#2563EB) for refined cut, 0.75pt, dash pattern 4pt on / 3pt off
- Attention heatmap gradient: white (#FFFFFF) → light blue (#BFDBFE) → medium blue (#3B82F6) → dark blue (#1E40AF)
- Cluster overlays: semi-transparent fills at 15% opacity
- Font: Helvetica Neue, consistent sizing (axis labels 6pt, annotations 7pt, stage labels 8pt bold, title 9pt bold)
- All arrows: thin (0.5pt), dark gray, with small triangular arrowheads (4pt)
- Bounding boxes: rounded rectangle (2pt radius), 0.5pt stroke
- No drop shadows, no gradients (except attention heatmap), no 3D effects
- All vector elements should look like they belong in a top-tier ML conference paper

════════════════════════════════════════════════════════
COLOR PALETTE
════════════════════════════════════════════════════════
- High attention: #1E40AF (dark blue)
- Medium attention: #3B82F6 (blue)  
- Low attention: #BFDBFE (light blue)
- Base cut line: #DC2626 (red)
- Refinement cut line: #2563EB (blue)
- Tree structure: #1A1A1A (black)
- Grid/axis: #9CA3AF (gray)
- Cluster highlights: transparent fills
- Text: #1F2937 (dark gray)
