# STAR 配图 Banana Prompts

## 图 1：架构总览 — 28 层模型中的 Merge/Recovery 位置

```
A vertical technical diagram of a 28-layer Transformer decoder model for video understanding. The model is shown as a tall column of numbered blocks from L0 to L28. Four blocks are highlighted in orange (merge layers at L5, L12, L18, L26) and two blocks in blue (recovery layers at L7, L20). On the right side, a bar chart shows visual token count decreasing at each merge layer: L0=4224, L5=3076, L12=2558, L18=1308, L26=929.

Style: clean technical diagram, white background, dark gray text, sans-serif font. Color scheme: merge layers in warm orange (#E8752A), recovery layers in cool blue (#2B6CB0), normal layers in light gray (#E2E8F0). Arrows connect L5→L7 and L18→L20 showing cross-layer recovery relationship. Title at top: "STAR v3.0 Architecture — Merge & Recovery Schedule". No emoji, no cartoon elements, academic paper style.
```

## 图 2：层次聚类树（Dendrogram）与切割高度

```
A dendrogram (hierarchical clustering tree) diagram showing how a frame of 256 visual tokens is clustered. The tree is drawn bottom-up: 256 leaf nodes at the bottom representing individual visual tokens, merging upward through internal nodes until reaching a single root at the top. The vertical axis is labeled "Cosine Distance (merge height)" ranging from 0.0 to 1.0.

Three horizontal dashed cut lines are drawn at different heights:
- Cut at height 0.05: produces many small clusters (fine granularity), labeled "Fine: ~200 clusters"
- Cut at height 0.15: produces medium clusters, labeled "Medium: ~100 clusters"  
- Cut at height 0.30: produces few large clusters (coarse granularity), labeled "Coarse: ~50 clusters"

On the left side of the tree, small icon-like representations: at the fine cut, many small colored circles; at the coarse cut, fewer large merged circles. 

Style: academic paper figure, black lines for the tree, colored dashed lines for cut heights. Sans-serif labels. Clean white background. Title: "Hierarchical Agglomerative Clustering Dendrogram (Single Frame)". Professional, no cartoon elements.
```

## 图 3：TG-ADC 文本引导自适应切割

```
A two-panel comparison figure showing the TG-ADC algorithm workflow.

Left panel: A dendrogram tree with color-coded leaf nodes. Red leaves = high text attention tokens (object/details region). Blue leaves = low text attention tokens (background region). A dashed line at height 0.30 shows the "Stage 1: Aggressive Base Cut" producing large clusters. 

Right panel: The same tree after Stage 2 refinement. The red region (high attention) is now cut at a lower height (~0.08) producing multiple smaller sub-clusters. The blue region remains at the coarse cut. Labels explain: "High attn → low threshold → fine granularity (preserved)" and "Low attn → high threshold → coarse granularity (merged)".

A small formula box at the bottom: "threshold[i] = sim_low + (1 - norm_attn[i]) × (sim_high - sim_low)" with an arrow showing the mapping.

Style: clean academic figure, red/blue color scheme for high/low attention, dark gray dendrogram lines. White background. Sans-serif. Title: "TG-ADC: Text-Guided Adaptive Dendrogram Cut". Split into left/right halves with "Stage 1" and "Stage 2" labels.
```

## 图 4：Dendrogram Recovery 恢复机制四格流程

```
A four-panel flowchart illustrating the Dendrogram Recovery mechanism.

Panel 1 (top-left) — "L5: Save State": Shows a dendrogram tree being stored with a disk/save icon. Below it, a small bar chart icon labeled "per-cluster attention [C]" and a position grid icon labeled "mRoPE positions [V_orig]". Caption: "After merge at L5, save dendrogram Z + attention snapshot + original positions."

Panel 2 (top-right) — "L7: Detect Spike": Shows a comparison of two bar charts side by side — "pre-attn (L5)" vs "post-attn (L7)". One bar is dramatically taller in post-attn with a red upward arrow and "4.0× spike" label. Caption: "Re-score text→visual attention at L7. If post/pre > 2.0× → over-merged."

Panel 3 (bottom-left) — "L7: Re-cut Dendrogram": Shows a zoomed-in subtree being re-cut at a lower height. The original merged cluster (one block) is split into 3 smaller sub-clusters. A ruler icon shows "strict_height = p25 × 0.20". Caption: "Re-cut saved dendrogram at stricter height → k sub-clusters."

Panel 4 (bottom-right) — "L8-L10: Differentiation": Shows one merged token being cloned into 3 identical tokens, each assigned a different mRoPE position (labeled pos_A, pos_B, pos_C). An arrow points to the next layer where the 3 tokens have diverged into different colors/representations after self-attention. Caption: "Clone token k times, assign distinct mRoPE positions. Subsequent self-attention naturally differentiates clones via RoPE."

Arrows connect Panel 1→2→3→4 sequentially. 

Style: academic figure, clean white background, thin border boxes for each panel. Color scheme: green for save/state, red for detection, orange for re-cut action, blue for differentiation. Sans-serif font. Title: "Dendrogram Recovery: Cross-Layer Over-Merge Correction". No emoji, no cartoon style.
```

---

## 使用说明

把上面的 prompt 贴到 banana（或其他 AI 画图工具）里生成。四张图的配色保持统一：
- 合并/切割：橙色系 (#E8752A)
- 恢复/检测：蓝色系 (#2B6CB0)
- 文本注意力/高关注：红色系 (#DC2626)
- 低关注/背景：灰色系 (#6B7280)
- 正常层/中性：浅灰 (#E2E8F0)
