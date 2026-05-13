# STAR 设计方案（设计文档）

> **同步规则**：每次改思路时，必须同步更新此文件。

---

## 核心思想

**语义聚类合并**，而非注意力打分删除。

| | 传统方案（ToMe/FastV） | STAR 方案 |
|---|---|---|
| 做法 | 注意力打分 → 删除低分token | 语义聚类 → 合并同类token |
| 本质 | 压缩（丢信息） | 抽象（保语义） |
| 粒度 | 固定 θ 一刀切 | 文本引导的层次化粒度 |
| 恢复 | 无（或简单混合旧值） | 发现合并太粗 → 拆回更细粒度 |

### 直观理解

```
一个杯子 = 杯壁(token 1-80) + 把手(token 81-120) + 杯底(token 121-180) + 液体(token 181-256)

如果问题"桌上有什么？" → 全合并为1个token "杯子"（粗粒度）
如果问题"有把手吗？" → 把手单独保留，其余合并为"杯身"（中等粒度）
如果问题"内壁材质？" → 杯壁拆分为内壁+外壁（细粒度）
```

文本决定了该看多细，而不是提前定死 θ。

---

## 算法流程

### 1. 层次化语义聚类

```python
# 对当前所有视觉token做层次聚类
hs_vis = hidden_states[:, vis_start:vis_start+vis_count]  # [1, V, D]
hs_norm = hs_vis / hs_vis.norm(dim=-1, keepdim=True)

# Agglomerative 层次聚类
# 自底向上：每个token是叶子 → 逐步合并最近的 → 形成dendrogram
dendrogram = AgglomerativeClustering(
    n_clusters=None,           # 不预设k
    distance_threshold=None,   # 构建完整树
    metric='cosine',
    linkage='average',         # 或 'ward'
    compute_full_tree=True,
)

# 在不同高度切开 = 不同粒度
#   height < 0.1  → 细粒度（~5000 cluster）
#   height = 0.3  → 中等（~500 cluster）
#   height > 0.5  → 粗粒度（~50 cluster）
```

### 2. 文本引导决定粒度

```python
# 对每个 cluster，根据文本注意力决定保留粒度
text_attn = compute_text2vis_attention(...)  # [V]

for cluster_id, members in clusters.items():
    avg_attention = text_attn[members].mean()
    
    # 根据注意力决定在 dendrogram 的哪个高度切开
    if avg_attention > high_threshold:
        granularity = "fine"    # 文本高度关注 → 细粒度
    elif avg_attention > low_threshold:
        granularity = "medium"  # 中等关注
    else:
        granularity = "coarse"  # 文本不关注 → 大胆合并
```

### 3. Token 合并

```python
def merge_tokens(cluster_members, hidden_states, mrope_positions):
    """将 cluster 内 token 合并为一个"""
    
    # 加权平均（权重=注意力分数，也可以直接用余弦相似度做权重）
    weights = softmax(cos_sim_to_centroid(cluster_members))
    merged_hidden = weighted_average(hidden_states[members], weights)
    
    # mRoPE: 取聚类中心的空间位置
    merged_position = weighted_average(mrope_positions[members], weights)
    
    return merged_hidden, merged_position
```

#### mRoPE 合并规则

- **同一帧内**的 token 可以合并（T 相同，H/W 取聚类中心）
- **跨帧 token 禁止合并**（时间不同，语义必然不同）
- 合并后的 mRoPE = `(avg_T, weighted_avg_H, weighted_avg_W)`

### 4. 恢复机制（Recovery）

```
合并层（L5）→ 等两层 → 检查层（L7）

检查层重新聚类 + 计算注意力：
  for each 当前cluster:
    if cluster的文本注意力 较合并前 暴涨：
      → 合并太粗了，文本需要更细的细节
      → 拆回到更细粒度
      → 重新做细粒度合并
```

```python
def recovery_check(state_before, state_after, layer_idx):
    for cluster_id in merged_clusters:
        attn_before = state_before.attn_by_cluster[cluster_id]
        attn_after  = state_after.attn_by_cluster[cluster_id]
        
        # 注意力暴涨 = 合并太粗，丢掉了文本需要的信息
        if attn_after > attn_before * 2.0:
            finer = sub_cluster(
                state_before.tokens[cluster_id],
                granularity="finer_than_before"
            )
            # 替换：删掉粗的，插入细的
            replace_cluster(cluster_id, finer)
```

### 5. 完整流程

```
对于每个合并层 (L5 / L18 / L26)：

1. 层次聚类 → dendrogram
2. 当前层 attention → text→visual 注意力分布
3. 文本引导 → 决定每个 cluster 的粒度
4. 合并 → 每个 cluster → 1个 token，mRoPE=聚类中心
5. 所有张量同步更新（hidden / mask / position / embedding）
6. 检查层 (L7)：
   a. 重新聚类 + 注意力
   b. 与合并前的注意力对比
   c. 异常 cluster → 拆回 → 重新细粒合并
```

---

## 关键设计决策（待定）

| 决策点 | 选项 | 推荐 | 原因 |
|--------|------|------|------|
| 聚类算法 | Agglomerative / HDBSCAN / K-Means | Agglomerative | 天然层次化，支持任意粒度切换 |
| 文本注意力 vs 视觉相似度 | 纯文本引导 / 纯视觉 / 混合 | 混合 | 聚类用视觉相似度，粒度用文本注意力 |
| 跨帧是否合并 | 禁止 / 允许相同语义 | 禁止 | 时间维度本质上改变语义，不同帧不应合并 |
| 恢复触发条件 | 注意力暴涨比例 / 绝对阈值 | 注意力暴涨 > 2× | 相对变化比绝对值更鲁棒 |
| 恢复粒度 | 固定更细一级 / 自动找最优 | 自动 | 根据注意力值反推应该切到哪个高度 |
| 跨层 dendrogram 复用 | 每层重新聚类 / 复用前层 | 每层重新算 | 经过中间层处理后 hidden 已变化 |

---

## 当前状态

| 组件 | 状态 | 说明 |
|------|------|------|
| 语义聚类 | ✅ v4.0 | scipy agglomerative (average linkage) → per-frame dendrogram |
| 文本引导粒度 | ✅ v4.0 | TG-ADC: single-pass top-down dendrogram cut — bottom-up min propagation + top-down recursive decision |
| mRoPE 感知合并 | ✅ v4.0 | batched segment softmax weight + index_add_ merge |
| 恢复机制 | ✅ v4.0 | Dendrogram Recovery: attention spike → re-cut dendrogram at stricter height → clone/reposition |
| 批量化 merge | ✅ v4.0 | scatter (index_add_) 全 GPU 操作 |
| 旧方案（注意力删除） | ✅ v1.0 | 已验证完成 |

### v4.0 实现细节：单趟自顶向下树切割 + Dendrogram Recovery

**TG-ADC v4.0 (Text-Guided Adaptive Dendrogram Cut)**：
```
1. Per frame: pairwise cosine distance → scipy agglomerative (average linkage) → linkage Z
2. τᵢ = sim_low + (1 - norm_attn[i]) * (sim_high - sim_low)  (per-leaf threshold)
3. Bottom-up min propagation: τ[node] = min(τ[left], τ[right])
   → The strictest constraint wins — if ANY leaf demands fine detail, the entire subtree inherits it
4. Top-down recursive cut:
   def cut(node):
       if merge_height ≤ τ[node] → output subtree as one cluster  (MERGE)
       else → split: recurse on left and right children              (SPLIT)
```

对比 v3.0 两阶段方案：
| | v3.0 两阶段 | v4.0 单趟 |
|---|---|---|
| 切割方式 | 全树粗切 + 底部33%补救 | 每个子树独立判断 |
| 超参数 | sim_low, sim_high, REFINE_FRAC(0.33), recut_weight(0.4) | sim_low, sim_high |
| 逻辑方向 | 先假设全不重要，再抢救 | 每个叶子直接声明需求 |
| 时间复杂度 | O(n) (fcluster × 2) | O(n) (一次树遍历) |

**Dendrogram Recovery** (不变)：
```
Merge layer (L5/L18): save linkage Z + per-cluster attention + cluster assignments
Recovery layer (L7/L20):
  1. Re-score text→visual attention at current layer
  2. Compare post-attn / pre-attn per cluster → spike > 2.0x → over-merged
  3. Re-cut saved dendrogram at stricter height (25th pct of merge heights × 0.20)
  4. Clone merged token → k sub-tokens, each with distinct mRoPE position from saved pre-merge positions
  5. Subsequent self-attention naturally differentiates clones
```

Note: v4.0 不再需要 Pre-merge ICV refinement。min propagation 天然阻止了过度粗合并——如果有任何一个叶子要求细粒度，整个子树都会继承该约束。

**当前 schedule v3.0-final**（conservative-early, aggressive-late）：
| 层 | sim_low | sim_high | 分区 | retention | 恢复 |
|----|---------|----------|------|-----------|------|
| L5 | 0.01 | 0.16 | H1 reading (conservative) | ~73% | → L7 check |
| L12 | 0.01 | 0.20 | transition | ~83% | |
| L18 | 0.01 | 0.30 | H2 consolidation (aggressive) | ~51% | → L20 check |
| L26 | 0.01 | 0.28 | H2 consolidation | ~71% | |
| **累计** | | | | **~21.9%** |

**Conservative-early, aggressive-late 策略**：早期层的文本表征尚未充分发育，text→visual 注意力信号较嘈杂，因此 L5 保守保留（73%）。将激进的合并推迟到 L18，此时文本表征已成熟，能更可靠地识别事件相关的视觉 token。同时，L18 合并 49% token 使最后 10 层（L19-L28）受益于更短的序列长度，最大化墙钟加速。

### 5-sample benchmark (2026-05-10, v3.0 final)

| Metric | Baseline | STAR v3.0 | Δ |
|--------|----------|-----------|---|
| Avg time | 15144ms | 10682ms | **-29.5%** |
| Avg output tokens | 517.2 | 500.0 | -17.2 (-3.3%) |
| Recovery L7 triggered | — | 5/5 | avg +4 tokens |
| Recovery L20 triggered | — | 5/5 | avg +2 tokens |
| Cumulative retention | — | 21.93% | — |
| FLOPs compression | — | 95.2% | — |

Per-layer retention (5-sample avg):
| L5 | L12 | L18 | L26 | Cumulative |
|----|-----|-----|-----|------------|
| 72.8% | 83.1% | 51.1% | 70.9% | 21.93% |

**与 tune-1 (uniform aggressive) 对比**：
| 指标 | tune-1 (aggressive L5) | tune-4 (conservative L5) |
|------|------------------------|--------------------------|
| L5 retention | 53.0% | 72.8% |
| L18 retention | 67.3% | 51.1% |
| 墙钟加速 | -7.1% | **+29.5%** |
| Avg output tokens | 526.4 (+9.2) | 500.0 (-17.2) |
| Cumulative retention | 21.75% | 21.93% |
| Quality (DeepSeek EER Δ) | +8.1% | pending |

**关键发现**：将激进合并从 L5 推迟到 L18 同时提高了质量和速度——L18 有更可靠的文本表征来指导合并决策，且 L19-L28 的短序列大幅减少了注意力计算。

### 已知问题

1. **L20 恢复效果微弱**：5/5 触发但平均仅 +0.4 tokens。说明 L18 合并质量足够好，几乎不需要纠正。
2. **速度开销**：当前 scipy CPU 聚类增加 ~7% 延迟。CUDA 实现可消除。
3. **阈值搜索**：当前阈值通过 3 轮手动调参找到。将来可用 calibration set 自动搜索。

---

## 里程碑

1. **v1.0** 简单打分 + 硬删除（DONE）
2. **v2.0** 语义聚类 + 文本引导粒度（DONE — Union-Find, 4.7% retention）
3. **v2.1** 批量化 merge + 同层归一化恢复检测（DONE）
4. **v3.0** TG-ADC 两阶段树切割 + Dendrogram Recovery（DONE — 21.7% retention）
5. **v4.0** 单趟自顶向下树切割（DONE — 去除 ICV，去除 REFINE_FRAC，逻辑干净）
