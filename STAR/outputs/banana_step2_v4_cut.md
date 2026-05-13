Professional ICML/CVPR-style figure showing the single-pass top-down text-guided dendrogram cut algorithm. Clean vector graphics, white background, Helvetica, precise thin lines.

════════════════════════════════════════════════════════
FIGURE DIMENSIONS: 7 × 3.5 inches
════════════════════════════════════════════════════════

The figure has two halves connected by a downward arrow: TOP HALF shows bottom-up constraint propagation, BOTTOM HALF shows top-down recursive cut. The same dendrogram from Step 1 is used throughout.

────────────────────────────────────────────────────────
TOP HALF: Bottom-Up Constraint Propagation
────────────────────────────────────────────────────────

The dendrogram from Step 1 (orthogonal binary tree, 7 leaves, v₁ dark blue, v₂ blue, v₃ amber, v₄ amber, 3 gray leaves de-emphasized). 

Each LEAF has a small colored bar next to it representing its text-guided threshold τᵢ. The bar height is the threshold value (taller = higher τ = more willing to merge). The bar is drawn as a thin vertical line segment with a small horizontal cap:

- v₁ (glass rim, dark blue): very short bar (τ₁=0.04) — "I need fine detail"
- v₂ (glass body, blue): short bar (τ₂=0.06) — "I need fine detail"  
- v₃ (table, amber): tall bar (τ₃=0.25) — "I can be merged coarsely"
- v₄ (wall, light amber): very tall bar (τ₄=0.28) — "I can be merged coarsely"
- gray leaves: medium bars (τ~0.15), de-emphasized

Now the propagation. Moving upward from leaves to root, small arrows along the tree branches carry the τ values upward. At each INTERNAL node, a tiny label shows the min operation visually:

- Internal node merging v₁ and v₂ (h=0.01): two small incoming values 0.04 and 0.06, output label "min → 0.04". A small annotation: "τ = min(children)"
- Internal node merging v₃ and v₄ (h=0.15): incoming 0.25 and 0.28, output "min → 0.25"
- Root node (h=0.80): incoming 0.04 from left subtree and 0.25 from right subtree, output "min → 0.04"

The propagation is shown as a subtle upward wave: thin colored lines tracing from the leaves, converging at each merge point, with the minimum value "winning" upward. The winning τ at each node is displayed in a small rounded rectangle next to the node.

A small legend box: "τ at each node = the finest granularity demanded by any leaf in its subtree"

────────────────────────────────────────────────────────
BOTTOM HALF: Top-Down Recursive Cut
────────────────────────────────────────────────────────

The SAME dendrogram, now with the τ values already annotated at each node (from the top half). A downward red arrow indicates the direction of traversal.

The recursive logic is shown as a decision at EACH internal node:

For each node, a simple visual comparison:

```
  ┌─────────────────────────────┐
  │  merge_height ? τ_node      │
  │                             │
  │   if h ≤ τ:  → MERGE   ✓    │  (green checkmark)
  │   if h > τ:  → SPLIT   ✗    │  (red X)
  └─────────────────────────────┘
```

Walk through the root and its children, showing the decision at each:

**Root node (h=0.80, τ=0.04):**
- Visual: a large X over the root node in red
- 0.80 > 0.04 → SPLIT
- Red arrow: "recurse left, recurse right"
- The root is "broken" — shown as the left and right subtrees separating with a small gap

**Left child (glass subtree, h=0.01, τ=0.04):**
- Visual: a large ✓ over this node in green
- 0.01 ≤ 0.04 → MERGE
- The entire subtree under this node (v₁, v₂, one gray leaf) is enclosed in a single green rounded rectangle → CLUSTER 1
- Small label: "Cluster A (glass, fine)"

**Right child (background subtree, h=0.15, τ=0.25):**
- Visual: a large ✓ over this node in green
- 0.15 ≤ 0.25 → MERGE
- The entire subtree under this node (v₃, v₄, one gray leaf) is enclosed in a single amber rounded rectangle → CLUSTER 2
- Small label: "Cluster B (background, coarse)"

Because both children produced MERGE decisions, the recursion terminates. The final clusters are shown as the two colored rounded rectangles enclosing the leaves.

A small summary strip at the bottom shows the result: the dendrogram with two colored overlays (blue for Cluster A containing v₁,v₂,gray; amber for Cluster B containing v₃,v₄,gray). Next to it, a token strip: "7 tokens → 2 merged tokens".

────────────────────────────────────────────────────────
KEY INSIGHT CALLOUT
────────────────────────────────────────────────────────

A subtle annotation connecting the top and bottom halves, placed in the center gap:

"Constraint flows UP (min). Decision flows DOWN (h vs τ)."

With a small bidirectional arrow (↑ τ, ↓ cut).

────────────────────────────────────────────────────────
VISUAL STYLE
────────────────────────────────────────────────────────
- Background: #FFFFFF
- Dendrogram tree: #1A1A1A, 0.85pt, orthogonal lines (right-angle bends only)
- De-emphasized branches/leaves: #D1D5DB, 0.4pt
- τ bar at leaves: colored thin lines matching token color, 1pt
- τ value labels at nodes: small rounded rectangles (#F9FAFB fill, #E5E7EB border, 6pt text)
- Upward propagation arrows: thin (#9CA3AF), 0.5pt, curved following tree branches
- Red X (SPLIT): #DC2626, bold, 14pt
- Green checkmark (MERGE): #16A34A, bold, 14pt
- Cluster enclosures: rounded rectangles, 2pt radius, 1.5pt stroke
  - Cluster A: #3B82F6 stroke, #EFF6FF fill at 20%
  - Cluster B: #F59E0B stroke, #FFFBEB fill at 20%
- Decision box (h vs τ): #F3F4F6 fill, #D1D5DB border, 0.5pt
- Font: Helvetica Neue, labels 6-7pt, node labels 7pt bold, decision text 6pt
- Token squares at bottom: same style as Step 1
- No drop shadows, no gradients, no 3D
- Colors matching Step 1: v₁=#1E3A5F, v₂=#3B82F6, v₃=#D97706, v₄=#F59E0B

════════════════════════════════════════════════════════
FIGURE CAPTION (not part of image)
════════════════════════════════════════════════════════
"(b) Single-pass text-guided dendrogram cut. Bottom-up: each leaf's text-driven threshold τᵢ propagates upward via min. Top-down: at each node, if merge_height > τ, split and recurse; otherwise merge the entire subtree into one cluster."
