# STAR 项目进度报告

## 概览

STAR（Semantic Token Aggregation and Recovery）是一种面向视频理解大模型的视觉 token 压缩方法。核心思路是将视觉 token 按语义相似度层次聚类后合并，用文本注意力控制合并粒度，并引入恢复机制纠正过度合并。与传统的注意力打分删除方案（ToMe、FastV）不同，STAR 不丢弃信息，而是将相似 token 抽象为概念级表示。

当前版本 v3.0，在 Qwen2.5-VL-7B 上实现。累计 token 保留率 21.93%，FLOPs 压缩 95.2%，墙钟加速 29.5%，5 样本人工评估质量持平或更优。

## 问题定义

Qwen2.5-VL-7B 处理一段视频时，每帧被切分为图像 patch 并映射为视觉 token。以 128 帧、每帧 16×16 patch 为例，视觉 token 数量为 128 × 256 ≈ 32768。Transformer 的自注意力计算复杂度为 O(N²)，其中 N 为序列总长度。视觉 token 占序列的绝大部分，成为计算瓶颈。

Caption 场景下的实际表现：由于 prompt 是泛化的（"Describe this video in detail"），需要对视频中出现的所有事件都加以描述，相比之下，QA 场景下注意力集中在答案相关区域，关注区域两极分化，可以切掉大部分无用token，而caption任务不能这么做，所以使用token合并的方式而非删除token会有更好的表现。


STAR 的文本引导机制天然适应这种差异：QA 场景下注意力尖锐 → 阈值两极分化 → 高效压缩；Caption 场景下注意力平坦 → 阈值集中 → 均衡保留。同一套算法，文本内容自动决定了压缩策略，不需要为不同任务单独调参。

## 核心思路：语义聚类合并 vs 注意力打分删除

```
传统方案（ToMe/FastV）:
  hidden_states → 计算注意力分数 → 删除低分token → 序列变短
  本质：压缩（信息有损）

STAR 方案:
  hidden_states → 语义聚类 → 文本引导决定粒度 → 同类token加权合并 → 序列变短
  本质：抽象（语义保留）
```

合并优于删除的原因：删除一个 token 意味着它携带的信息彻底消失。合并则是将一组相似 token 加权平均，虽然丢失了组内细粒度差异，但保留了整体的语义方向和位置信息。如果后续发现合并太粗，还可以通过恢复机制拆分回去。

## 架构总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                      Qwen2.5-VL-7B (28 layers)                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  L1 ─ L4    正常前传                                                  │
│                                                                      │
│  L5         文本注意力评分 → 逐帧层次聚类 → TG-ADC 切割 → 合并        │
│             保存 dendrogram 状态用于恢复                               │
│                                                                      │
│  L6         正常前传                                                  │
│                                                                      │
│  L7         恢复检测：重算注意力 → 对比合并前 → 注意力暴涨则重切       │
│             dendrogram → 克隆token + 分配不同 mRoPE 位置              │
│                                                                      │
│  L8 ─ L11   正常前传（克隆体在自注意力中自然分化）                       │
│                                                                      │
│  L12        TG-ADC 合并（无恢复）                                      │
│                                                                      │
│  L13 ─ L17  正常前传                                                  │
│                                                                      │
│  L18        TG-ADC 合并（激进，保留约 51%）                            │
│             保存 dendrogram 状态                                       │
│                                                                      │
│  L19        正常前传                                                  │
│                                                                      │
│  L20        恢复检测（同 L7）                                          │
│                                                                      │
│  L21 ─ L25  正常前传                                                  │
│                                                                      │
│  L26        TG-ADC 合并（无恢复）                                      │
│                                                                      │
│  L27 ─ L28  正常前传 → 输出                                           │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**设计原则**：保守前期，激进后期（conservative-early, aggressive-late）。浅层（L5）的文本表征尚未发育成熟，文本到视觉的注意力信号噪声较大，因此 L5 保留约 73% token。深层（L18）的文本表征已充分训练，能准确识别与问题相关的视觉区域，此时做激进合并（保留约 51%）质量更高，且让最后 10 层（L19-L28）受益于更短的序列长度，最大化墙钟加速。

**配图建议**：画一个 28 层的纵向流程图，标注 4 个 merge 层和 2 个 recovery 层的位置。每层标出 token 数量的变化（4224 → 3076 → 2558 → 1308 → 929）。

## 计算流程详解

以下以 L5 为例，逐步骤说明完整的合并流程。

### 第一步：文本到视觉注意力评分

给定当前层的 hidden states，计算文本 token 对每个视觉 token 的注意力分数。

```
输入: hidden_states [1, seq_len, 3584]
      vis_start, vis_count（视觉 token 在序列中的位置和数量）

步骤:
  1. 取序列中 visual 区域之后的 50 个 token 作为 text token
  2. LayerNorm(hidden_states)
  3. Q = text_tokens × self_attn.q_proj  → [50, 28, 128]
     K = vis_tokens  × self_attn.k_proj  → [V, 4, 128]
     K → repeat_interleave(7) → [V, 28, 128]   (GQA: 4 KV heads → 28 Q heads)
  4. attn = einsum('thd,vhd->htv', Q, K) / sqrt(128)  → [28, 50, V]
     对每个 Q head 和每个 text token 取平均:
     attn_dist = softmax(dim=-1).mean(dim=0).mean(dim=0)  → [V]

输出: attn_scores [V]，每个视觉 token 被文本"关注"的程度
```

这一步的物理含义：文本查询向量（Q）与视觉键向量（K）的点积，度量了"文本在多大程度上试图从该视觉位置读取信息"。分数高的 token 可能与回答问题直接相关（如物体、文字），分数低的 token 可能是背景或冗余纹理。

### 第二步：逐帧构建距离矩阵

将视觉 token 按帧分组（同帧内 T 坐标相同），每帧独立计算 pairwise 余弦距离。

```
对每一帧（如帧 0，256 个 token）:
  hs_frame      = hs_vis[frame_mask]           # [256, 3584]
  hs_norm       = L2_normalize(hs_frame)       # 单位向量
  cos_sim       = hs_norm @ hs_norm.T          # [256, 256] 两两余弦相似度
  dist_matrix   = 1.0 - cos_sim                # [256, 256] 余弦距离
  dist_matrix[i,i] = inf                        # 对角线设无穷

  转为 scipy condensed 格式（上三角一维数组，长度 256×255/2 = 32640）
```

帧间不合并：不同帧的时间不同，语义必然不同。跨帧合并被显式禁止。

### 第三步：层次聚类构建树

对每帧的凝聚距离矩阵，使用 scipy 的 agglomerative clustering（average linkage）构建二叉树（dendrogram）。

```
Z = linkage(condensed_distances, method='average')

Z 是一个 [n-1, 4] 的矩阵，每行代表一次合并操作:
  Z[k] = [left_child, right_child, merge_height, cluster_size]

merge_height: 两个子 cluster 合并时的 average cosine distance
  - 高度 = 0.003 → 两个 cluster 几乎完全相同（如相邻背景 patch）
  - 高度 = 0.50  → 两个 cluster 视觉差异较大（如物体 vs 背景）
  - 高度 = 0.95  → 两个 cluster 差异很大（整个树合并到根）
```

**Z 矩阵就是树**。256 个叶子节点（原始 token），255 个内部节点（合并操作），根节点对应整帧。

```
树的结构:
                    ┌──────────────┴──────────────┐  height=0.95  (整帧)
                    │                              │
          ┌─────────┴─────────┐          ┌─────────┴─────────┐  height=0.40
          │                   │          │                   │
     ┌────┴────┐         ┌────┴────┐ ┌──┴──┐           ┌────┴────┐  height=0.15
     │         │         │         │ │     │           │         │
   ┌─┴─┐    ┌──┴──┐   ┌──┴──┐  ... ...   ...      ┌──┴──┐    ┌──┴──┐  height=0.01
   │   │    │     │   │     │                        │     │    │     │
   0   1    2     3   4     5   ...                250   251  252   253  ... leaves

树的纵轴 = cosine distance。越靠近叶子（底部），合并的 token 越相似。
在任意高度水平切一刀 = 得到该粒度下的 cluster 分组。
```

**配图建议**：画一棵从上到下的二叉树，标注不同的切割高度对应不同的 cluster 数量。高切割（0.3）→ 50 clusters（粗粒度），低切割（0.05）→ 200 clusters（细粒度）。

### 第四步：TG-ADC 文本引导自适应切割

这是 STAR 的核心算法。不是在整个树上用统一高度切割，而是让文本注意力决定每个区域的切割高度。

```
Step A: 逐 token 映射到切割阈值

  attn_min, attn_max = attn_scores.min(), attn_scores.max()
  norm_attn[i] = (attn[i] - attn_min) / (attn_max - attn_min)  # [0, 1]
  threshold[i] = sim_low + (1 - norm_attn[i]) × (sim_high - sim_low)

  以 L18 为例（sim_low=0.01, sim_high=0.30）:

  Token 类型          attn   norm_attn  threshold  含义
  ─────────────────────────────────────────────────────
  背景天空 patch      0.002  0.0        0.30        文本不关心 → 高阈值 → 容易合并
  桌面纹理 patch      0.023  0.5        0.155       中等关注 → 中等阈值
  水杯把手 patch      0.045  1.0        0.01        文本高度关注 → 低阈值 → 保留细粒度

Step B: 两阶段切割

  Stage 1 — 激进基底切割:
    base_cut = max(thresholds) = 0.30
    用 fcluster(Z, t=0.30, criterion='distance') 一刀切
    → 整帧约产生 50 个 base clusters（粗粒度）

  Stage 2 — 百分位选择性细化:
    只对文本关注度高的 cluster 做细化，不是全部细化。

    refine_threshold = 0.01 + (0.30 - 0.01) × 0.33 = 0.1057
    即取 sim_low 到 sim_high 范围的 bottom 33%

    对每个 base cluster:
      计算 cluster 内所有 token thresholds 的中位数
      如果 median_thresh < 0.1057:
        该 cluster 被文本关注 → 需要更细的粒度
        重新切割高度 = (median_thresh + 0.30 × 0.4) / 2
        例: (0.05 + 0.12) / 2 = 0.085
        在该 cluster 的子树内用 0.085 重新 fcluster
        → 原来 1 个大 cluster 拆成 2-5 个小 cluster
      否则:
        保持 Stage 1 的粗 cluster
```

最终效果: 文本关注的区域被拆分为细粒度 cluster，
文本不关注的背景区域保持粗粒度合并。


关于 mRoPE 合并：mRoPE 是 Qwen2.5-VL 使用的三维旋转位置编码（T, H, W）。合并时 T 坐标取加权平均后四舍五入（保持整数帧 ID），H 和 W 取加权平均（表示合并后的空间中心位置）。

## 恢复机制

### 为什么需要恢复

合并层（L5）在模型前传的中段做出合并决策，但此时文本表征尚未充分发育。随着后续层（L6-L7）的处理，模型对文本的理解会深化。一些在 L5 看起来合理的合并，到 L7 可能被证明过度了——模型发现需要被合并掉的细粒度信息。对 Caption 任务而言，这种风险更高：因为 prompt 是泛化的，L5 时模型尚未形成对视频内容的完整理解，容易把"看起来相似但事实细节不同"的 token 错误合并（例如把桌上的苹果和装饰球合并，它们视觉相似但事实语义不同）。到 L7 时模型理解了场景，注意力会集中到这些被错误合并的区域，触发恢复。

恢复机制的设计原则：不是"后悔并重来"（那样需要回到 L5 的状态，会引入 hidden state 分布不匹配），而是"在当前位置拆开，让后续层自然修正"。

### 第一道防线：合并前 ICV 检查

在 token 真正被合并之前，先检查每个 cluster 的质量。

```
compute_cluster_variances:
  对每个 cluster:
    取 cluster 内所有 token 的 pairwise 余弦相似度
    variance = 1.0 - mean(上三角 cosine similarity)

    例:
      cluster_A: 5 个相邻背景 token, 平均 cosine sim = 0.95 → variance = 0.05 (低 → 安全)
      cluster_B: 8 个 token 被强行合并, 平均 cosine sim = 0.40 → variance = 0.60 (高 → 危险)

detect_overmerged_by_variance:
  取方差最高的 8% cluster → 标记

refine_high_variance_clusters:
  对被标记 cluster:
    strict_low  = sim_low  × 0.20
    strict_high = sim_high × 0.20
    用更严格的阈值重新对该 cluster 做 TG-ADC → 可能拆成更细的子 cluster
    如果 5 轮降阈值后仍无法拆分 → 强制拆为 singleton
```

### 第二道防线：跨层 Dendrogram 重切

L5 合并后保留完整 dendrogram（Z 矩阵），到 L7 检查是否有 cluster 需要拆分。

```
L5 时保存的状态 (saved_merge_states[5]):
  - clusters:         每个 cluster 包含哪些原始 token
  - per_cluster_attn: 合并前每个 cluster 的文本注意力（如 cluster_3 = 0.003）
  - dendro_state:     每帧的 Z 矩阵（完整树结构）
  - vis_position_ids: 原始 mRoPE 位置 [3, 1, V_orig]

L7 恢复检测:
  Step 1: 在 L7 的 hidden states 上重新计算文本→视觉注意力
          此时 visual 区域有 C 个 token（合并后），每个对应一个 L5 cluster

  Step 2: 对比注意力变化
          对每个 cluster c:
            pre_attn  = saved_per_cluster_attn[c]  (L5 时)
            post_attn = current_attn[c]             (L7 时，按 cluster 聚合)
            spike = post_attn / (pre_attn + 1e-8)

            例: cluster_3 合并前 attn=0.003, L7 attn=0.012
                spike = 0.012/0.003 = 4.0× > 2.0 → 判定为 over-merged

  Step 3: 按 spike 排序，取 top-15%（防止 token 数量爆炸）

  Step 4: 对每个 over-merged cluster，从保存的 dendrogram 重新切割:
    dendrogram_subtree_recut:
      取该帧所有合并高度的 25th 百分位数
      strict_height = p25 × 0.20  (极低的高度 = 极细的粒度)
      fcluster(Z, t=strict_height) → 拆分为 k 个子 cluster

  Step 5: 克隆 + 重新定位
    将当前合并后的 token 复制 k 份（hidden state 完全相同）
    每份赋予不同的 mRoPE 位置:
      子 cluster 1 → 原始成员位置的均值 → (T=5, H=120, W=80)
      子 cluster 2 → 原始成员位置的均值 → (T=5, H=146, W=83)
      子 cluster 3 → 原始成员位置的均值 → (T=5, H=135, W=201)
```




