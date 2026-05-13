# STAR v4.0 仅合并评估结果（5 样本，无恢复机制）

**日期**：2026-05-13  
**配置**：merge-only，RECOVERY_LAYER=100（禁用），RECOVERY_LAYER_2=101（禁用）  
**合并策略**：conservative-early, aggressive-late（L5 保守，L18/L26 激进）  
**质量评估**：DeepSeek-Reasoner

---

## 1. 整体对比

| | **Baseline** | **STAR v4.0** | **Δ** | **相对变化** |
|---|---|---|---|---|
| **Correct（正确）** | 81 | 75 | −6 | — |
| **Missed（遗漏）** | 82 | 90 | +8 | — |
| **Incorrect（错误）** | 11 | 9 | −2 | — |
| **Hallucination（幻觉）** | 30 | 38 | +8 | — |
| **EER（错误率）** | 70.7% | 78.7% | +8.1pp | **+11.4%** |
| | | | | |
| **Token 保留率** | 100% | 23.6% | — | — |
| **FLOPs 压缩率** | 0% | **94.4%** | — | — |
| **推理时间** | 10271ms | 9559ms | −712ms | **−6.9%** |
| **输出 Token 数** | 517.2 | 475.4 | −41.8 | −8.1% |

---

## 2. 逐层合并统计

| **层** | **输入 Token** | **输出 Token** | **保留率** | **FLOPs 节省** | **分区** | **sim_low** | **sim_high** |
|---|---|---|---|---|---|---|---|
| L5 | 4224 | 3024 | 71.6% | 48.8% | H1 读取期 | 0.01 | 0.16 |
| L12 | 3024 | 2539 | 84.0% | 29.5% | H2 整合期 | 0.01 | 0.20 |
| L18 | 2539 | 1305 | 51.4% | 73.6% | H2 整合期 | 0.01 | 0.30 |
| L26 | 1305 | 997 | 76.4% | 41.6% | H2 整合期 | 0.01 | 0.28 |

累计保留率 = 0.7159 × 0.8395 × 0.5139 × 0.7639 = **23.6%**  
FLOPs 减少 = 1 − (1 − 0.4875) × (1 − 0.2952) × (1 − 0.7359) × (1 − 0.4164) = **94.4%**

---

## 3. 逐样本详情

### 3.1 样本 0：光学幻觉合集

| | Correct | Missed | Incorrect | Hall. | EER |
|---|---|---|---|---|---|
| Baseline | 22 | 11 | 2 | 5 | 51.4% |
| STAR | 20 | 13 | 2 | 7 | 62.9% |

合并轨迹：L5(67.7%) → L12(82.9%) → L18(47.5%) → L26(77.4%)，累计保留 20.6%

### 3.2 样本 1：小孩下楼梯

| | Correct | Missed | Incorrect | Hall. | EER |
|---|---|---|---|---|---|
| Baseline | 13 | 17 | 0 | 7 | 68.0% |
| STAR | 13 | 16 | 1 | 11 | 75.7% |

合并轨迹：L5(68.0%) → L12(83.2%) → L18(53.8%) → L26(80.4%)，累计保留 24.5%

### 3.3 样本 2：训狗

| | Correct | Missed | Incorrect | Hall. | EER |
|---|---|---|---|---|---|
| Baseline | 16 | 17 | 3 | 3 | 63.2% |
| STAR | 16 | 16 | 3 | 3 | 57.9% |

合并轨迹：L5(74.3%) → L12(85.2%) → L18(49.3%) → L26(73.2%)，累计保留 22.9%

> 唯一 STAR 优于 Baseline 的样本。

### 3.4 样本 3：自行车比赛

| | Correct | Missed | Incorrect | Hall. | EER |
|---|---|---|---|---|---|
| Baseline | 17 | 12 | 1 | 8 | 55.6% |
| STAR | 15 | 15 | 1 | 7 | 60.5% |

合并轨迹：L5(73.1%) → L12(83.1%) → L18(51.3%) → L26(74.6%)，累计保留 23.2%

### 3.5 样本 4：羽毛球教学

| | Correct | Missed | Incorrect | Hall. | EER |
|---|---|---|---|---|---|
| Baseline | 13 | 25 | 5 | 7 | 84.2% |
| STAR | 11 | 30 | 2 | 10 | 93.3% |

合并轨迹：L5(74.8%) → L12(85.2%) → L18(54.9%) → L26(76.6%)，累计保留 26.8%

> 质量最差的样本，EER 接近天花板。Ground truth 事件多达 44 个，合并丢失了大量细节。

---

## 4. 关键发现

### 4.1 FLOPs 压缩达标

94.4% FLOPs 减少，23.6% token 保留率，与 v4.0 设计目标（~22% cumulative）基本吻合。

### 4.2 推理加速有限

仅 6.9% 墙钟加速。原因：scipy CPU 层次聚类开销约占总时间的 ~7%，抵消了 L19–L28 短序列带来的注意力计算节省。DESIGN.md 已指出 CUDA 实现可消除此开销。

### 4.3 质量退化明显，恢复机制必要

- **遗漏 +8（82 → 90）**：L18 合并了 49% 的 token，视觉信息被过度聚合
- **幻觉 +8（30 → 38）**：粗粒度合并引入语义漂移，模型"脑补"了不存在的内容
- 恢复机制（L7/L20 注意力尖峰检测 + dendrogram 重切）直接针对遗漏问题——检测到 cluster 注意力暴涨后拆回更细粒度

### 4.4 恢复机制的预期效果

| 问题 | 根因 | 恢复如何修正 |
|---|---|---|
| 遗漏 +8 | L18 合并了文本关注的 token | L20 检测注意力尖峰 → 重切 dendrogram → 拆分 cluster |
| 幻觉 +8 | 粗粒度 token 语义漂移 | 拆分后 token 语义更精确，减少模型猜测 |
| Incorrect −2 | 合并消除了一些矛盾 token | 轻微正面效果，维持即可 |

---

## 5. LaTeX 表格（会议格式，可直接使用）

### 表1：整体对比

```latex
\begin{table}[t]
\centering
\caption{STAR v4.0 (merge-only, no recovery) vs.\ Baseline on video-SALMONN-2 (5 samples).}
\label{tab:star_v4_merge}
\begin{tabular}{lcccc}
\toprule
& \textbf{Baseline} & \textbf{STAR v4.0} & \textbf{$\Delta$} & \textbf{Rel.} \\
\midrule
\textbf{Correct}       & 81 & 75 & $-6$  & --- \\
\textbf{Missed}        & 82 & 90 & $+8$  & --- \\
\textbf{Incorrect}     & 11 & 9  & $-2$  & --- \\
\textbf{Hallucination} & 30 & 38 & $+8$  & --- \\
\midrule
\textbf{EER}           & 70.7\% & 78.7\% & $+8.1$pp & \textbf{$+11.4\%$} \\
\midrule
\textbf{Token Retention} & 100\% & 23.6\%    & --- & --- \\
\textbf{FLOPs Compress.} & 0\%   & \textbf{94.4\%} & --- & --- \\
\textbf{Wall-clock}      & 10271\,ms & 9559\,ms & $-712$\,ms & \textbf{$-6.9\%$} \\
\textbf{Output Tokens}   & 517.2 & 475.4 & $-41.8$ & $-8.1\%$ \\
\bottomrule
\end{tabular}
\end{table}
```

### 表2：逐层合并统计

```latex
\begin{table}[t]
\centering
\caption{Per-layer merge statistics (STAR v4.0, merge-only).}
\label{tab:star_v4_per_layer}
\begin{tabular}{lccccc}
\toprule
\textbf{Layer} & \textbf{Tokens In} & \textbf{Tokens Out} & \textbf{Retention} & \textbf{FLOPs Saved} & \textbf{Zone} \\
\midrule
L5  & 4224 & 3024 & 71.6\% & 48.8\% & H1 reading \\
L12 & 3024 & 2539 & 84.0\% & 29.5\% & H2 consolidation \\
L18 & 2539 & 1305 & 51.4\% & 73.6\% & H2 consolidation \\
L26 & 1305 &  997 & 76.4\% & 41.6\% & H2 consolidation \\
\bottomrule
\end{tabular}
\end{table}
```
