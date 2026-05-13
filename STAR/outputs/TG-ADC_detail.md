文本引导的树切割详解

## 前置：Z 矩阵就是树

一帧 256 个 token 做 scipy `linkage(method='average')`，输出 Z 矩阵 shape `[255, 4]`：

```
Z[k] = [node_a, node_b, merge_height, cluster_size]
```

每行代表一次合并。node_a 和 node_b 是子节点编号。merge_height等价于相似度，cluster_size为树/簇的节点个数

一个具体例子：

```
Row 0:   Z[0]   = [12,  87,  0.003, 2]      # token 12 和 87 距离仅 0.003，最先合并
Row 1:   Z[1]   = [43,  201, 0.005, 2]      # token 43 和 201 距离 0.005
Row 2:   Z[2]   = [256, 5,   0.009, 3]      # 内部节点 256(=Z[0]产生的cluster) 和 token 5 合并
Row 3:   Z[3]   = [3,   19,  0.012, 2]      # token 3 和 19
Row 4:   Z[4]   = [257, 99,  0.014, 4]      # 内部节点 257(=Z[1]) 和 token 99
...
Row 253: Z[253] = [508, 509, 0.87,  251]    # 倒数第二次合并
Row 254: Z[254] = [510, 253, 0.95,  256]    # 最后一次合并 → 整帧的根节点
```

merge_height 是 average linkage 下的平均 cosine distance。height=0.003 意味着两个东西几乎一样（相邻背景 patch），height=0.95 意味着差异极大
给定任意节点编号，向左子/右子递归就能到达所有叶子。

scipy 封装好了对树的查询。`fcluster(Z, t=h, criterion='distance')` 做的事情是：从根向下遍历，遇到 merge_height ≤ h 的节点就停下来，把这个内部节点的所有叶子归为一个 cluster。等价于在高度 h 处水平切一刀。

```
在 h=0.30 处水平切一刀:

               cut ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
                    │           │     │   │
                    A           B     C   D  ← 四个 cluster

cluster A 下面的叶子: {0,1,2,3,12,87,5,...}  共约 60 个 token
cluster B: {43, 99, 201,...}                  共约 50 个
cluster C: {100, 101, 150, 151,...}           共约 80 个
cluster D: {200, 201, 220, 221,...}           共约 66 个

fcluster(Z, t=0.30, criterion='distance') → labels:
  label[0]=1, label[1]=1, ... label[12]=1, label[87]=1, ... (全在 cluster A)
  label[43]=2, label[201]=2, ... (cluster B)
  ...
```

## 第一步：逐 token 映射到切割阈值

文本注意力分数 attn_scores[V] 来自 `score_visual_tokens()`。对每个 token 计算其专属的切割阈值：

```
attn_scores:  [0.002, 0.045, 0.023, ...]   256 个分数
                ↓
norm_attn:    [0.0,   1.0,   0.5,   ...]   归一化到 [0,1]
                ↓
threshold:    [0.30,  0.01,  0.155, ...]   sim_low + (1-norm) × (sim_high - sim_low)
```

以 L18 的参数为例（sim_low=0.01, sim_high=0.30）：

```
Token #3  (背景天空):  attn=0.002 → norm=0.00 → thresh=0.30  → "文本完全不关心"
Token #12 (水杯把手):  attn=0.045 → norm=1.00 → thresh=0.01  → "文本高度关注"
Token #99 (桌面):      attn=0.023 → norm=0.50 → thresh=0.155 → "中等关注"
```

拿到 256 个 threshold 后——注意现在只有 256 个数，还没有和树建立联系。核心问题是：**树上有 255 个内部节点，每个节点合并了一组 token。每个 token 都有一个期望的切割高度。一个内部节点应该在哪个高度被切开？**

## 第二步：把 token 级阈值传播到树节点

规则：**一个内部节点的切割高度 = 其子树内所有叶子阈值的最小值。**

```
         ┌─────┴─────┐  height=0.15, 含 tokens {3,12,99}
         │           │        leaf thresholds: {0.30, 0.01, 0.155}
    ┌────┴────┐      │        → node 阈值 = min(0.30, 0.01, 0.155) = 0.01
    │         │      │
  token3   token12  token99
  th=0.30  th=0.01  th=0.155
```

为什么取 min？因为这个节点包含了 token 12（水杯把手，期望切在 0.01）。如果这个节点在高于 0.01 的地方被切开，token 12 就会和其他东西合并——但 token 12 的文本注意力极高，说明文本需要它的细粒度信息，它不应该被合并掉。取 min 保证了：只要有一个叶子要求细粒度，整个包含它的子树就不能切太粗。


## 第三步：Stage 1 —— 基底合并

```
base_cut = max(thresholds) = 0.30

labels = fcluster(Z, t=0.30, criterion='distance')
```

`fcluster` 的内部逻辑：遍历树上每个叶子，找到该叶子往上第一个 merge_height > 0.30 的祖先节点，该祖先的所有叶子归为一个 cluster。

```
以 token 12 (水杯把手) 为例。它在树中的路径：

  token12 ─→ Z[0] (h=0.003, node 256) ─→ Z[2] (h=0.009, node 258)
          ─→ Z[10] (h=0.05, node 270) ─→ Z[50] (h=0.12, node 310)
          ─→ Z[120] (h=0.28, node 380) ─→ Z[180] (h=0.35, node 440)
                                            ↑
                                      第一个 > 0.30 的祖先

  → token 12 被分配到 node 440 这个 cluster
  → node 440 包含的叶子可能是 {12, 87, 5, 3, 19, 99, ...}，约 40 个 token
  → 其中既有水杯把手（token 12, thresh=0.01），也有天空背景（token 3, thresh=0.30）
```

Stage 1 的结果：256 个 token → 约 50 个 base clusters。每个 cluster 是树中某个内部节点下的全部叶子。。

## 第四步：Stage 2 —— 对高注意力 cluster 重切

只对包含高注意力 token 的 cluster 做细化。判断标准：**cluster 内所有 token thresholds 的中位数**。

```
REFINE_FRAC = 0.33
range_width = 0.30 - 0.01 = 0.29
refine_threshold = 0.01 + 0.29 × 0.33 = 0.1057

对每个 base cluster:
  med = median(cluster 内所有 token 的 thresholds)

  如果 med < 0.1057:
    → 这个 cluster 内有相当多的 token 期望低于 0.1057 的切割
    → 意味着文本关注这个 cluster 的细节
    → 需要更细地切
  否则:
    → 保持 Stage 1 的大 cluster 不变
```

**重切时对树的操作**：

```
对一个被标记为需要重切的 cluster，假设它包含 tokens {3,5,12,19,87,99}：

重切高度: recut_height = (med + base_cut × 0.4) / 2
                         = (0.05 + 0.30 × 0.4) / 2
                         = 0.085

注意: 不是 (med + base_cut) / 2 = 0.175
     而是 med 权重 0.5, base_cut 权重 0.2
     这确保重切高度偏向 med（保留更多细节），同时不会太极端

对整帧的 Z 矩阵做:
  labels = fcluster(Z, t=0.085, criterion='distance')

然后只取这个 cluster 内叶子对应的 labels:
  cluster 内叶子: {3,5,12,19,87,99}
  在 h=0.085 切割下 label[3]=1, label[5]=1, label[12]=2, label[19]=2, label[87]=2, label[99]=3
  → 拆成 3 个子 cluster:
    sub_A: {3, 5}          (label=1)
    sub_B: {12, 19, 87}    (label=2)
    sub_C: {99}            (label=3)

关键: token 12 (水杯把手) 现在和 token 19, 87 在一起
      token 3 (天空背景) 和 token 5 在一起
      水杯把手从原来 40 个 token 的大 cluster 中分离出来了
```

**高度钳制**：`recut_height` 最低不小于 0.005。如果 med 极小（比如 0.003），不加钳制的话所有叶子都成 singleton，树就没有意义了。0.005 保证了非常相似的 token 仍然合并在一起。

```
_recut_cluster_subtree 中的钳制:

effective_height = max(0.005, recut_height)

如果一个 cluster 在钳制高度下仍然只产生 1 个 sub-cluster（即所有叶子在 0.005 高度下都合并在一起）:
  → 这些 token 确实非常相似，不需要拆分
  → 直接返回原 cluster

如果产生 0 个 sub-cluster（极端情况）:
  → 返回原 cluster，防止数据丢失
```

## 第五步：最终 cluster 的组装

```
Stage 1 产生 50 个 base clusters，其中 bottom 33%（约 17 个）进入 Stage 2 重切。

假设 17 个 refinable clusters 中:
  - 12 个成功拆分为 2-5 个子 cluster（共约 40 个子 cluster）
  - 5 个在钳制高度下仍然只有 1 个子 cluster（合并质量好，不需要拆）

最终:
  33 个未 refined cluster + 40 个 refined 子 cluster + 5 个 refined-but-not-split cluster
  = 78 个 clusters

256 个原始 token → 78 个 merged token，保留率 = 78/256 = 30.5%
```



## 总结：树上的三个操作

| 操作 | 对树的动作 | 效果 |
|------|-----------|------|
| Stage 1 基底切割 | `fcluster(Z, t=0.30)` — 在高度 0.30 水平切 | 大 cluster，25-80 token/cluster |
| Stage 2 重切 | `fcluster(Z, t=0.085)` — 在更低高度切，只取感兴趣的部分 | 小 cluster，2-20 token/cluster |
| 高度钳制 | `max(0.005, recut_height)` — 禁止切到 0 | 防止全部拆成 singleton |

核心要点：**不会对树本身做修改**（Z 矩阵不变）。所有切割都是通过 `fcluster` 在树上做查询——给定高度，返回该高度下的 cluster 划分。同一个 Z 矩阵可以反复用不同高度查询，这正是 Recovery 能工作的基础：L5 保存 Z，L7 用更低的 `strict_height` 重新查询同一棵树。
