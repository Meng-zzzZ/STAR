# 视频LLM解码器内Token聚合与记忆门控恢复机制

## 概述

**目标模型**: Qwen2.5-VL-7B 解码器（28层, 3584维, GQA 28Q/4KV）

**问题**: 23842个视觉token vs 120个音频token（200:1），视觉token在自注意力中占绝对主导，计算量巨大。

**核心思路**: 在LLM解码器内部的多个关键层，将表示同一语义的视觉token聚合为一个token，逐步降低token数量。聚合前缓存状态，经过若干层后做健康检查；若发现信息损失，从缓存恢复。

**与现有工作的本质区别**: 现有方法（FastV、PruMerge等）要么直接删除token，要么在LLM外部压缩。本方案在LLM内部多层逐步做语义合并，且引入恢复机制保证安全性。

---

## 1. 确定聚合层的实验方案

四个实验均在478样本的benchmark上运行，每个实验产生一条28层曲线，四条曲线的"安全区"交集决定最终聚合点。

### 实验A: 帧内Token冗余度

**方法**: 对所有样本做前向传播。在每层输出处提取视觉token的hidden states。对每一帧（timestep），计算帧内所有视觉token间的成对cosine similarity。汇总所有帧的均值和95分位值。

**指标**: `redundancy(L) = mean_{视频, 帧}(mean_{i≠j} cos_sim(h_i^L, h_j^L))`

**画图**: 层索引(1-28) vs 冗余度。

**解读**: 浅层冗余度低（token编码的是各不相同的低级特征），深层冗余度升高（token向共享语义收敛）。冗余度超过阈值（如0.7）的层是候选聚合点。

### 实验B: 文本Token对视觉Token的注意力熵

**方法**: 在每一层，记录最后一个prompt token（答案前的最后一个文本token）对所有视觉token的自注意力分布。计算该分布的熵：`H(L) = -Σ p_i log(p_i)`，其中 `p_i = softmax(Q_last · K_i / √d)`。

**指标**: `attention_entropy(L)`，所有注意力头的均值。

**画图**: 层索引 vs H(L)。

**解读**: 低熵 = 模型已聚焦于少数关键视觉token。高熵 = 注意力均匀分散。熵从高到低的转换点表明模型正在构建语义聚焦——在熵下降之前做聚合会破坏模型尚未使用的信息，在熵下降之后做聚合更安全。

### 实验C: 单层聚合容忍度（消融实验）

**方法**: 对 L ∈ {2, 4, 6, ..., 26} 中的每一层，单独在该层做激进合并（固定阈值θ=0.8，只合并帧内相邻对），其他层不做任何操作。跑完整benchmark评估，记录EER。

**指标**: `EER(L)` — 仅在层L处合并后的EER。

**画图**: 层索引 vs EER，叠加无合并基线。

**解读**: EER(L)最接近基线的层是最安全的聚合点。EER显著升高的层说明发生了不可打断的关键计算。

### 实验D: 语义线性探针

**方法**: 对每层的hidden states，训练一个轻量线性分类器，预测每个视觉token对哪些ground-truth事件有贡献。用文本token对视觉token的注意力作为弱监督标签。

**指标**: `probe_accuracy(L)` — 线性探针在层L能解码出多少事件级语义信息。

**画图**: 层索引 vs 探针准确率。

**解读**: 准确率在浅层快速攀升后趋于平稳。平台期起点表明视觉token已转化为"语义上有意义"的表示。在平台期之前做聚合有风险。

### 综合：选定聚合层

叠加四条曲线，标记安全区：
- 冗余度高（实验A: cos_sim > 0.65）
- 熵已过转换点（实验B: 熵趋于稳定）
- 单层聚合容忍度高（实验C: EER在基线1%以内）
- 探针准确率已达平台（实验D: 在最终准确率5%以内）

根据典型transformer行为，预期的聚合点范围：**第4-6层、第10-14层、第18-22层**。但精确数值必须由上述实验决定，不可人为猜测。

---

## 2. 语义相似度算法

核心问题：给定层L的两个视觉token i 和 j，是否应该合并？

**不能只用hidden state的余弦相似度**——那捕捉的是低级特征相似性，不是语义冗余。必须用**Key空间的语义相似度**加空间先验。

### 2.1 主要指标：Key空间亲和度

在自注意力中，token i 的key向量 K_i 表示"我包含了什么信息可供其他token查询"。两个token的K向量相似 = 查询token可以无差别地从它们获取信息 = 语义冗余。

对于每个注意力头h，计算key向量：
```
K_i^h = W_K^h · h_i    (维度: head_dim = 128)
```

两个token在头h中的相似度：
```
S_h(i,j) = (K_i^h · K_j^h) / (||K_i^h|| · ||K_j^h||)
```

所有头的平均相似度（截断负值，负相关key不算相似）：
```
S_key(i,j) = (1/H) · Σ_h max(0, S_h(i,j))
```

**为什么有效**: K向量就是为注意力查询训练的内容表示。两个token的K相似，意味着任何query都会同等对待它们——它们承载相同信息。这比hidden state相似度更有理论依据。

### 2.2 辅助指标：注意力分布散度

token i 的"感受剖面"是它关注的所有token的分布。关注相同上下文的token大概率编码相同信息。

```
A_i = softmax(Q_i · K^T / √d)    (token i对所有token的注意力分布)
S_attn(i,j) = 1 - JS_divergence(A_i, A_j)    (Jensen-Shannon散度取反)
```

### 2.3 空间先验：时空邻近权重

同一空间区域在相邻帧的token比不同timestep的token更可能语义冗余。编码为权重：

```
W_spatial(i,j) = exp(-|t_i - t_j| / τ_t) · exp(-d_spatial(i,j) / τ_s)
```

其中：
- `t_i, t_j` 是时间维索引（87帧视频的取值范围为0..86）
- `d_spatial(i,j)` 是patch网格中的2D欧氏距离（h, w坐标）
- `τ_t, τ_s` 是温度参数（初始值 τ_t=2, τ_s=3）

同一timestep内空间邻近的token得到最高权重。跨timestep的token权重指数级衰减（跨时间合并风险大）。

### 2.4 综合相似度分数

```
S(i,j) = α₁ · S_key(i,j) + α₂ · S_attn(i,j) + α₃ · W_spatial(i,j)
```

默认权重: α₁=0.5, α₂=0.3, α₃=0.2（可在小验证集上网格搜索微调）。

当 **S(i,j) > θ_L** 时合并，θ_L 是该层的相似度阈值。

### 2.5 阈值调度

阈值随深度递减（浅层更严格，深层更激进）：

```
θ_L = θ_max - (θ_max - θ_min) · (L - L_first) / (L_last - L_first)
```

初始值: θ_max=0.90, θ_min=0.60。实验C后按实际效果调优。

---

## 3. Token合并操作

### 3.1 隐藏状态合并

将token i 和 j 合并为新token m：

```
w_i = ||h_i||₂ / (||h_i||₂ + ||h_j||₂)     (基于范数的权重)
w_j = ||h_j||₂ / (||h_i||₂ + ||h_j||₂)

h_m = w_i · h_i + w_j · h_j                 (加权平均)
```

原理：L2范数更大的token携带更多信息（激活更强）。按范数加权保留主导特征。

### 3.2 位置ID合并

3D mRoPE使用 (t, h, w) 位置ID。合并后的位置：

```
pos_m = round(w_i · pos_i + w_j · pos_j)
```

四舍五入到整数网格——合并后的token占据主导token的大致位置。RoPE直接使用 `pos_m`，与原position_ids格式一致。

### 3.3 注意力掩码更新

合并后token数从N减为M（M < N），注意力掩码从 [seq_len, seq_len] 缩小为 [seq_len-(N-M), seq_len-(N-M)]。对于causal mask，视觉token位于前缀（视觉token之间无因果约束，对文本token有因果约束）。合并后因果边界移动，需从更新后的token列表重建mask。

### 3.4 合并策略：逐帧贪心配对

为避免23842个token的二次复杂度，使用**逐帧贪心算法**：

```
对于每个 timestep t (0..T-1):
    tokens_t = 该timestep的所有视觉token
    计算 tokens_t 内所有pair的 S(i,j)
    按 S(i,j) 降序排列
    merged = set()
    对于有序列表中的每对 (i,j):
        如果 i in merged 或 j in merged: 跳过
        如果 S(i,j) > θ_L:
            merge(i, j) → 新token m
            merged.add(i); merged.add(j)
    未合并的token保持不变
```

复杂度: O(T · P_t²)，其中 P_t ≈ 273（每帧token数），T ≈ 87。每帧: 273² ≈ 7.4万对比较，总计: 87 × 7.4万 ≈ 640万对，GPU上约0.1秒可完成。

### 3.5 合并范围

- **合并**: 同一timestep内的视觉token (id=151656)
- **不合并**: 音频token (id=151665)、文本token、特殊token (`<|vision_start|>`, `<|vision_end|>`, `<|im_start|>`, `<|im_end|>`)
- **不跨timestep合并**: 时序信息对事件排序至关重要
- **不跨模态合并**: 音频token和视觉token携带不同类型的信息
- **V1暂不跨帧合并**: 跨时间合并需要更复杂的位置ID处理，留到后续版本

---

## 4. 记忆门控恢复机制

### 4.1 架构总览

```
┌─────────────────────────────────────────────────────────┐
│                     聚合流水线                              │
│                                                           │
│  第L_k层 ──→ [预缓存] ──→ [合并] ──→ 第L_k+1层              │
│                │                    │                     │
│                │    ┌───────────────┘                     │
│                │    │                                     │
│                ▼    ▼                                     │
│           [Token缓存]      第L_k+1层 ... 第L_k+m层          │
│           {h_i, pos_i,       │                            │
│            attn_mask_i}      ▼                            │
│                         [健康检查]                          │
│                              │                            │
│                     ┌────────┴────────┐                   │
│                     │                 │                   │
│                   通过              失败                    │
│                     │                 │                   │
│                     ▼                 ▼                    │
│              继续处理合并后       [恢复缓存]                  │
│              的token序列        重新运行L_k...L_k+m层         │
│                                不执行合并                    │
│                                标记该聚合点为"跳过"           │
└─────────────────────────────────────────────────────────┘
```

### 4.2 聚合点与检查窗口

定义A个聚合点 `AP₁, AP₂, ..., AP_A`。每个点有三个参数：
- `merge_layer`: 在哪一层执行合并
- `check_layer`: merge_layer + Δ（Δ=2或3层后检查）
- `θ_L`: 该聚合点的相似度阈值

默认调度表（由实验C调优）:
```
AP₁: 合并@第4层,  检查@第6层,  θ=0.90  (保守)
AP₂: 合并@第10层, 检查@第13层, θ=0.80
AP₃: 合并@第16层, 检查@第19层, θ=0.70
AP₄: 合并@第22层, 检查@第25层, θ=0.60
```

Δ=2层足以让注意力模式反映出合并后的token是否携带有效信息，同时即使恢复也不会浪费过多计算。

### 4.3 Token缓存结构

轻量级缓存——仅存储被合并的token，不缓存整个序列：

```python
cache = {
    "layer": L_k,                        # 缓存取自哪一层
    "pre_merge_hidden": [h_i, h_j, ...], # 待合并token的hidden states
    "pre_merge_pos": [pos_i, pos_j, ...],# 对应的3D位置ID
    "merged_indices": [(i, j), ...],     # 哪几对被合并了
    "merged_to_idx": m,                  # 合并后token的索引
    "original_seq_len": N,               # 合并前序列长度
    "restored_hidden_states": ... ,      # 完整序列的hidden states快照
    "restored_position_ids": ... ,       # 完整序列的position_ids快照
    "restored_attention_mask": ... ,     # 完整序列的attention_mask快照
}
```

内存成本: 每个AP约30-50%的视觉token被合并，约缓存8000个token × 3584维 × 2字节(bf16) ≈ 57 MB。4个AP共约230 MB。对7B模型（~14 GB）可接受。

### 4.4 健康检查指标

在 `check_layer` 计算两个指标，判断合并是否造成了信息损失：

#### 指标1: 注意力保持率 (Attention Preservation Ratio, APR)

文本token对视觉token组的注意力分布在合并前后应保持一致。

合并前（在merge_layer），记录最后一个prompt token对每个待合并token组的注意力之和：
```
attn_pre = Σ_{i ∈ group} A_text→i
```

合并后（在check_layer），记录对合并后token的注意力：
```
attn_post = A_text→m
```

某组的APR：
```
APR_g = min(attn_post / attn_pre, 1.0)    # 上界1.0
```

整体APR：
```
APR = mean_g(APR_g)
```

**阈值**: APR < 0.7 → 触发恢复（合并token丢失了超过30%的注意力份额）。

#### 指标2: 隐藏状态范数比 (Norm Ratio, NR)

合并token的范数消失说明信息已死亡（在表示空间中退化）。

```
NR = ||h_m^check|| / ||h_m^merge||
```

**阈值**: NR < 0.3 或 NR > 3.0 → 触发恢复（极端范数变化表明不稳定）。

#### 综合健康判定

```python
def health_check(apr, nr, threshold_apr=0.7, threshold_nr_low=0.3, threshold_nr_high=3.0):
    if apr < threshold_apr:
        return "恢复"  # 注意力塌缩
    if nr < threshold_nr_low or nr > threshold_nr_high:
        return "恢复"  # 范数不稳定
    return "通过"
```

### 4.5 恢复流程

```
1. 从缓存加载 pre_merge_hidden 和 pre_merge_pos
2. 重建未合并的hidden state序列
3. 重新运行第L_k层到第L_k+m层，在此聚合点不做合并
4. 标记该AP为"跳过"——该样本后续不再在此处尝试合并
5. 继续到下一个聚合点
```

恢复成本: 重算Δ层（2-3层）。对28层模型，每次失败的AP约增加7-10%计算量。4个AP配合保守阈值，预期恢复率<10%，总额外计算量<3%。

### 4.6 阈值自适应

如果某个AP在大量样本上持续触发恢复（如恢复率 > 20%），说明该AP的阈值θ_L过于激进。实现自动阈值调节：

```
如果 recovery_rate(AP_k) > 0.20:
    θ_k = min(θ_k + 0.05, 0.95)    # 收紧阈值，减少合并
    重置恢复计数器

如果 recovery_rate(AP_k) < 0.02:
    θ_k = max(θ_k - 0.02, 0.50)    # 放宽阈值，允许更多合并
```

实现无人工干预的自适应调节。

---

## 5. 完整流水线伪代码

```python
def forward_with_aggregation(model, input_embeds, position_ids, attention_mask, input_ids):
    """
    model: Qwen2_5_VLModel
    input_embeds: [B, seq_len, 3584]  (视频/音频token已替换为实际embedding)
    position_ids: [3, B, seq_len]     (3D mRoPE位置)
    """
    # 聚合调度表（由实验A-D确定）
    agg_schedule = [
        {"merge_layer": 4,  "check_layer": 6,  "theta": 0.90},
        {"merge_layer": 10, "check_layer": 13, "theta": 0.80},
        {"merge_layer": 16, "check_layer": 19, "theta": 0.70},
        {"merge_layer": 22, "check_layer": 25, "theta": 0.60},
    ]
    
    hidden_states = input_embeds
    position_embeddings = model.rotary_emb(hidden_states, position_ids)
    causal_mask = model._update_causal_mask(attention_mask, hidden_states, ...)
    
    caches = {}       # layer_idx -> token缓存
    skip_aps = set()  # 已跳过的AP索引（因触发过恢复）
    ap_idx = 0
    
    for layer_idx in range(28):
        layer = model.layers[layer_idx]
        
        # ===== 阶段1: 检查是否需要在此层执行恢复 =====
        for i, ap in enumerate(agg_schedule):
            if ap["check_layer"] == layer_idx and i not in skip_aps:
                cache = caches.get(ap["merge_layer"])
                if cache is not None:
                    apr = compute_apr(hidden_states, cache, attention_mask)
                    nr = compute_norm_ratio(hidden_states, cache)
                    if not health_check(apr, nr):
                        # 恢复：从缓存重建，重跑合并层到当前层，不做合并
                        hidden_states = cache["restored_hidden_states"]
                        position_ids = cache["restored_position_ids"]
                        attention_mask = cache["restored_attention_mask"]
                        for re_layer in range(ap["merge_layer"], layer_idx + 1):
                            hidden_states = model.layers[re_layer](
                                hidden_states, causal_mask, position_ids, ...
                            )[0]
                        skip_aps.add(i)
                        del caches[ap["merge_layer"]]
                        break
        
        # ===== 阶段2: 检查是否需要在当前层执行合并 =====
        current_ap = None
        for i, ap in enumerate(agg_schedule):
            if ap["merge_layer"] == layer_idx and i not in skip_aps:
                current_ap = ap
                ap_idx = i
                break
        
        if current_ap is not None:
            # 缓存合并前状态（仅被合并的token + 完整序列快照用于可能的恢复）
            visual_mask = (input_ids == VIDEO_TOKEN_ID)
            caches[layer_idx] = {
                "pre_merge_hidden": hidden_states[visual_mask].clone(),
                "pre_merge_pos": position_ids[:, :, visual_mask].clone(),
                "visual_mask": visual_mask.clone(),
                "restored_hidden_states": hidden_states.clone(),
                "restored_position_ids": position_ids.clone(),
                "restored_attention_mask": attention_mask.clone() if attention_mask is not None else None,
            }
            
            # 执行token聚合
            hidden_states, position_ids, attention_mask = aggregate_tokens(
                hidden_states, position_ids, attention_mask,
                theta=current_ap["theta"],
                layer_idx=layer_idx,
                model=model,
            )
        
        # ===== 阶段3: 标准层前向 =====
        hidden_states = layer(
            hidden_states, causal_mask, position_ids,
            position_embeddings=position_embeddings, ...
        )[0]
    
    return hidden_states


def aggregate_tokens(hidden_states, position_ids, attention_mask, theta, layer_idx, model):
    """
    在每个timestep内合并语义冗余的视觉token。
    返回更新后的 hidden_states, position_ids, attention_mask。
    """
    B, N, D = hidden_states.shape
    
    # 获取key向量用于相似度计算（使用当前层的K投影矩阵）
    K = model.layers[layer_idx].self_attn.k_proj(hidden_states)  # [B, N, H*head_dim]
    H = model.layers[layer_idx].self_attn.num_heads
    K = K.view(B, N, H, -1)  # [B, N, H, head_dim]
    
    for b in range(B):
        timesteps = get_unique_timesteps(position_ids[:, b, :])
        
        all_kept_hidden = []
        all_kept_pos = []
        index_map = []  # old_idx -> new_idx (用于更新attention mask)
        
        for t in timesteps:
            t_mask = (position_ids[0, b, :] == t)
            t_indices = t_mask.nonzero(as_tuple=True)[0]
            t_hidden = hidden_states[b, t_indices]   # [P_t, D]
            t_pos = position_ids[:, b, t_indices]      # [3, P_t]
            t_K = K[b, t_indices]                       # [P_t, H, head_dim]
            
            # 计算key空间相似度矩阵 [P_t, P_t]
            K_norm = t_K / (t_K.norm(dim=-1, keepdim=True) + 1e-8)
            S = torch.einsum('ihd,jhd->ij', K_norm, K_norm) / H
            S = torch.clamp(S, min=0)  # 只保留正相似度
            
            # 贪心合并
            merged_out = set()       # 被合并掉的token索引
            kept_tokens = []
            kept_pos = []
            
            # 上三角pair按相似度降序
            triu_idx = torch.triu_indices(len(t_indices), len(t_indices), offset=1)
            pairs = [(S[i, j].item(), i.item(), j.item()) for i, j in triu_idx.T]
            pairs.sort(key=lambda x: -x[0])
            
            for score, i, j in pairs:
                if score < theta:
                    break
                if i in merged_out or j in merged_out:
                    continue
                
                # 合并 i 和 j
                w_i = t_hidden[i].norm() / (t_hidden[i].norm() + t_hidden[j].norm() + 1e-8)
                w_j = 1.0 - w_i
                t_hidden[i] = w_i * t_hidden[i] + w_j * t_hidden[j]
                t_pos[:, i] = torch.round(w_i * t_pos[:, i] + w_j * t_pos[:, j])
                merged_out.add(j)
            
            # 收集未被合并的token
            for idx in range(len(t_indices)):
                if idx not in merged_out:
                    kept_tokens.append(t_hidden[idx])
                    kept_pos.append(t_pos[:, idx])
                    index_map.append(t_indices[idx].item())
            
            all_kept_hidden.append(torch.stack(kept_tokens))
            all_kept_pos.append(torch.stack(kept_pos, dim=1))
        
        hidden_states[b] = torch.cat(all_kept_hidden, dim=0)
        position_ids = torch.stack(all_kept_pos, dim=1)
    
    # 更新注意力掩码（移除被合并token对应的行和列）
    if attention_mask is not None:
        keep_indices = torch.tensor(index_map, device=attention_mask.device)
        attention_mask = attention_mask[:, :, keep_indices, :][:, :, :, keep_indices]
    
    return hidden_states, position_ids, attention_mask
```

---

## 6. 评估方案

### 6.1 实验顺序

1. **实验A+B+D**（冗余度、熵、探针）：约2小时，无需修改模型，纯分析
2. 分析结果，选定4个候选聚合点
3. **实验C**（单层消融）：约4小时，对每个候选层单独测试
4. 根据实验C最终确定聚合调度表
5. **完整聚合评估**: 4个AP + 恢复机制，测量EER、%Miss、%Hall
6. **消融**: 关闭恢复机制单独测试，量化恢复机制的贡献

### 6.2 成功标准

- EER在无聚合基线的3%以内
- 最终层token数减少50%以上（视觉token从23842 → <12000）
- 每个AP的恢复率 < 10%（恢复机制在有效工作而非频繁误触发）
- 推理加速 > 30%（token数减少 → 注意力计算量二次方下降）

### 6.3 基线对比

| 方法 | 描述 | 目的 |
|------|------|------|
| 无聚合 | 当前模型原始输出 | EER上界 |
| 随机丢弃 | 在第4层随机丢弃50%视觉token | 负对照 |
| FastV风格剪枝 | 在第2层按注意力分数删除token | 现有删除方法对比 |
| 均匀合并 | 每对相邻token直接合并，不用相似度指标 | 简单合并基线 |
| 本方案(无恢复) | 仅合并，不启用缓存/恢复 | 量化恢复贡献 |
| 本方案(完整) | 4 AP + 恢复 + 自适应阈值 | 最终方案 |

---

## 7. 实现注意事项

### 7.1 代码集成点

聚合逻辑插入到 `Qwen2_5_VLModel.forward()` 的 `for decoder_layer in self.layers:` 循环内部（`modeling_qwen2_5_vl.py` 第1258行附近）。

关键修改：
- 在每层前向传播之间插入聚合逻辑和健康检查
- 将缓存字典和健康检查函数添加为模型属性
- Token ID常量: `video_token_id=151656`, `audio_token_id=151665`

### 7.2 位置编码处理

合并后 position_ids 必须保持一致。当前 `get_rope_index` 函数（第1660行）在前向传播前一次性计算所有 position_ids。合并后需更新受影响的position_ids。RoPE使用 `position_embeddings = self.rotary_emb(hidden_states, position_ids)` 在第1251行计算一次并在各层间共享。需选择：
- (a) 每次合并后重新计算 `position_embeddings`（只重算变化的位置），或
- (b) 每层传递更新后的 position_ids 并重新调用 `rotary_emb`

方案(a)更简洁且计算开销小（只需对合并后token重新计算RoPE嵌入）。

### 7.3 注意力掩码

causal mask在第1244行计算一次。合并后序列变短，需重建mask。`_update_causal_mask` 函数支持变长序列，可用更新后的token列表再次调用。

### 7.4 V1已知限制

- **不跨帧合并**: V1仅在帧内合并。跨时间合并需要更复杂的位置ID处理
- **不合并音频token**: 音频token仅120个，合并收益极小
- **FlashAttention兼容性**: 合并后序列长度变化。批处理中不同样本可能合并不同数量的token，导致序列不等长，需使用 `flash_attn_varlen_func`

---

## 参考文献

- Bolya et al., "Token Merging: Your ViT But Faster", ICLR 2023 — ViT编码器内的token合并
- Chen et al., "FastV: A Plug-and-Play Method for Video Inference Acceleration", 2024 — 在LLM第2层按注意力分数删除token
- Shang et al., "PruMerge: Adaptive Token Reduction for Efficient LLM Inference", 2024 — LLM之前做自适应剪枝
- Ryoo et al., "TokenLearner: Adaptive Space-Time Tokenization for Videos", NeurIPS 2021 — 学习式token聚合
