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

| 组件 | 状态 |
|------|------|
| 层次聚类 | ❌ 未实现 |
| 文本引导粒度 | ❌ 未实现 |
| mRoPE 感知合并 | ❌ 未实现 |
| 恢复机制 | ❌ 未实现 |
| 旧方案（注意力删除 + 混合恢复） | ✅ 已实现（10 sample eval 完成，27.8% 加速） |

---

## 里程碑

1. **v1.0** 当前：简单打分 + 硬删除（DONE）
2. **v2.0** 语义聚类 + 文本引导粒度（NEXT）
3. **v3.0** 完整恢复机制 + DeepSeek benchmark 验证
