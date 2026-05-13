# STAR v4.0: 单趟自顶向下文本引导树切割

## 问题

v3.0 的 TG-ADC 是两阶段的：Stage 1 在 `max(τ)` 高度全树粗切，Stage 2 对 bottom 33% 高注意力 cluster 在更低高度修补。这个方法有两个缺陷：

1. **逻辑上是反的**：先假设所有 token 都不重要（粗切），再抢救重要的。应该反过来——每个 token 从一开始就声明自己的需求，合并只发生在所有人都同意的高度。

2. **多了一个超参**：33% 的 refinement fraction 没有理论依据，是手动调的。

## 新方案：单趟自顶向下切割

核心思想：每个叶子有一个文本注意力决定的切割阈值 τᵢ。τᵢ 的含义是"我最多接受在高度 τᵢ 被合并，比这更粗的合并我不答应"。这个约束自底向上传播到内部节点，然后自顶向下递归切割。

## 算法

### 输入

- Z: `[n-1, 4]` scipy linkage 矩阵
- τ: `[n]` 每个叶子的切割阈值，由文本注意力映射得到

```
τᵢ = sim_low + (1 - norm_attnᵢ) × (sim_high - sim_low)
```

### Step 1: 自底向上传播约束

从叶子开始，逐层向上计算每个内部节点的 τ：

```
对于叶子节点 i (i = 0 .. n-1):
    τ_node[i] = τᵢ

对于内部节点 k (k = n .. 2n-2, 对应 Z[k-n]):
    left  = int(Z[k-n, 0])
    right = int(Z[k-n, 1])
    τ_node[k] = min(τ_node[left], τ_node[right])
```

语义：一个内部节点包含的所有叶子中，只要有一个要求细粒度（τ 很小），这个节点就不能在高于 τ 的地方被切开。min 传播了最严格的约束。

### Step 2: 自顶向下切割

从根节点（最后一个合并操作产生的节点，编号 `2n-2`）开始递归：

```
def cut(node):
    h = merge_height(node)   # 该节点合并时的 cosine distance
    
    if h ≤ τ_node[node]:
        # 合并高度低于所有叶子能接受的阈值
        # → 所有人都同意在这个高度合并
        return [collect_leaves(node)]   # 输出一个 cluster
    else:
        # 合并太粗了，至少有一个叶子不答应
        # → 拆开，递归处理左右子
        left  = int(Z[node-n, 0])
        right = int(Z[node-n, 1])
        return cut(left) + cut(right)
```

根节点编号为 `2n-2`（Z 矩阵最后一行产生的内部节点）。

叶子节点的 merge_height 定义为 0（永远不会被拆开，递归终止）。

### 完整伪代码

```python
def text_guided_cut(Z, n, tau):
    # Z: [n-1, 4] linkage matrix
    # tau: [n] per-leaf cut thresholds
    
    # Step 1: bottom-up propagation
    tau_node = [0.0] * (2 * n - 1)
    for i in range(n):
        tau_node[i] = float(tau[i])
    
    for k in range(n - 1):
        left = int(Z[k, 0])
        right = int(Z[k, 1])
        node_id = n + k
        tau_node[node_id] = min(tau_node[left], tau_node[right])
    
    # Step 2: top-down recursive cut
    root = 2 * n - 2

    def cut(node):
        if node < n:
            # leaf
            return [[node]]
        
        k = node - n
        h = float(Z[k, 2])  # merge_height
        
        if h <= tau_node[node] + 1e-8:
            leaves = collect_leaves(node)
            return [leaves]
        else:
            left = int(Z[k, 0])
            right = int(Z[k, 1])
            return cut(left) + cut(right)
    
    return cut(root)
```

## 数值示例

```
4 个 token, Z 矩阵 3 行:

Row 0: Z[0] = [0, 1, 0.01, 2]     # v₀+v₁ 在 h=0.01 合并 (glass)
Row 1: Z[1] = [2, 3, 0.15, 2]     # v₂+v₃ 在 h=0.15 合并 (background)
Row 2: Z[2] = [4, 5, 0.80, 4]     # 根: glass+background 在 h=0.80

文本注意力阈值:
  v₀ (glass rim):  τ=0.04  (高注意力)
  v₁ (glass body): τ=0.06  (高注意力)
  v₂ (table):      τ=0.25  (低注意力)
  v₃ (wall):       τ=0.28  (低注意力)

Step 1 — 自底向上传播:
  τ_node[0] = 0.04   (v₀)
  τ_node[1] = 0.06   (v₁)
  τ_node[2] = 0.25   (v₂)
  τ_node[3] = 0.28   (v₃)
  τ_node[4] = min(0.04, 0.06) = 0.04     (Z[0] 的产物: v₀+v₁)
  τ_node[5] = min(0.25, 0.28) = 0.25     (Z[1] 的产物: v₂+v₃)
  τ_node[6] = min(0.04, 0.25) = 0.04     (Z[2] 的产物: root)

Step 2 — 自顶向下切割:
  cut(node 6, root):
    h=0.80, τ=0.04
    0.80 > 0.04 → 拆分
    
    cut(node 4, left):
      h=0.01, τ=0.04
      0.01 ≤ 0.04 → 合并!
      → cluster {v₀, v₁}  (glass, 细粒度保留)
    
    cut(node 5, right):
      h=0.15, τ=0.25
      0.15 ≤ 0.25 → 合并!
      → cluster {v₂, v₃}  (background, 粗粒度合并)

结果: 2 个 clusters — {v₀,v₁}(glass), {v₂,v₃}(background)
```

对比旧的两阶段方案：

```
旧方案:
  Stage 1: h=0.30 一刀切 → 3 个 base clusters (glass+部分背景混在一起)
  Stage 2: 检出高注意力 cluster → h=0.06 重新切 → 拆成 {v₀}, {v₁, gray}

  结果: {v₀}, {v₁, gray}, {v₂, gray₂}, {v₃, gray₃} → 4 clusters
  问题: glass 被拆成了 singleton + pair，而两个 gray token 被各自分配到了不同 cluster

新方案:
  一趟: 根节点 h=0.80 > τ=0.04 → 拆 → 左右子树各自判断
        左子树 h=0.01 ≤ τ=0.04 → 合并
        右子树 h=0.15 ≤ τ=0.25 → 合并
  
  结果: {v₀,v₁}, {v₂,v₃} → 2 clusters
  优势: 逻辑干净，glass 恰好合并在一起，background 也恰好合并在一起
```

## 与 v3.0 两阶段的对比

| | v3.0 两阶段 | v4.0 单趟 |
|---|---|---|
| 切割次数 | 全树一刀 + 局部补刀 (≤n) | 每个子树独立判断 (≤n) |
| 超参数量 | sim_low, sim_high, REFINE_FRAC (0.33), recut 权重 (0.4) | sim_low, sim_high |
| 逻辑方向 | 先假设全不重要，再抢救 | 每个叶子直接声明需求 |
| 高注意力 token | 先被误伤，再被 Stage 2 救回 | 一开始就阻止了粗合并 |
| 时间复杂度 | O(n) (fcluster × 2) | O(n) (一次树遍历) |
| 理论解释 | 经验性的两阶段启发式 | 约束传播 + 树搜索，有清晰语义 |

## Recovery 的适配

v4.0 的单趟切割让 recovery 更简单：

v3.0 Recovery 需要从保存的 dendrogram 重新 fcluster 再过滤，因为两阶段切割的状态难以精确恢复。

v4.0 的单趟切割只需要在 recovery 层：
1. 重新计算文本注意力 → 得到新的 τ' 数组
2. 对保存的 Z 矩阵重新执行 `text_guided_cut(Z, n, τ')`
3. 对比前后 cluster 划分 → 需要拆分的 cluster 做 clone + reposition

因为切割逻辑是确定性的、无状态的（只依赖 Z 和 τ），recovery 完全等价于"用更新后的文本注意力重新切一次"，逻辑上干净得多。

## 待讨论

1. 帧内 cluster 数量是否仍然需要 `MAX_FRAME_MERGE_RATIO` 上限？单趟方案的合并更克制，可能不需要。
2. sim_low/sim_high 是否还需要逐层不同？单趟方案的切割更精确，可能所有层可以用同一组参数。
