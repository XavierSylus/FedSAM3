# FedSAM3 parameter-wise 聚合机制审计

## 1. 审计目的

本报告利用已有 aggregation audit、training history 和 parameter diagnostics，对 FedSAM3 的逐参数聚合机制进行只读复核，不重新训练、不执行模型推理或前向/反向计算。

审计重点覆盖当前证据中的四类参数组：

- `TEXT_PARAMS`
- `IMAGE_PARAMS`
- `VISION_ADAPTER`
- `FUSION_PARAMS`（fusion/multimodal 相关参数）

主要统计 active clients、actual uploaders、U-FedAvg 下实际上传者权重和、理论更新缩放因子、N-FedAvg 重归一化权重，以及 N-FedAvg 与 R-FedAvg 的实际 eligible uploader 集合差异。

## 2. 证据范围

主审计采用 seed 3407 的同 seed U/N/R 证据：

- U/R aggregation audit：60 轮、每种聚合 482 个参数，共 57,840 条逐参数记录。
- N training history：60 轮、每轮 482 个参数。
- N–R 对齐检查：60 × 482 = 28,920 个同轮同参数配对，缺失配对为 0。

同时使用 seed 3408、3409 的 N-FedAvg training history 和 parameter diagnostics 复核 N 的 uploader、eligible uploader 与归一化权重结构是否跨 seed 稳定。

证据文件：

- `deliverables/fedsam3_aggregation_audit/seed3407/aggregation_audit.jsonl`
- `deliverables/fedsam3_aggregation_audit/seed3407/manifest.json`
- `H:/新增实验/fedsam3_seed3407_n_fedavg_denominator_diagnostic_evidence_v1.tar.gz`
- `deliverables/N-FedAvg_seed3408_seed3409_完整证据包/01_seed3408_N-FedAvg_完整证据/experiments/logs/fedsam3_denominator_diagnostic_seed3408/n_fedavg/checkpoints/training_history.json`
- `deliverables/N-FedAvg_seed3408_seed3409_完整证据包/02_seed3409_N-FedAvg_完整证据/experiments/logs/fedsam3_denominator_diagnostic_seed3409/n_fedavg/checkpoints/training_history.json`

## 3. 统计口径

三个活动客户端及其模态为：

| 客户端 | 模态 | 样本权重 |
|---|---|---:|
| `client_1` | `text_only` | 86 |
| `client_2` | `image_only` | 86 |
| `client_3` | `multimodal` | 86 |

记：

- \(C\)：本轮 active client 集合；
- \(A_p\)：实际上传参数 \(p\) 的客户端集合；
- \(E_p\)：聚合规则下参数 \(p\) 的实际 eligible uploader 集合；
- \(n_k\)：客户端 \(k\) 的 FedAvg 样本权重；
- \(\Delta_{k,p}\)：客户端 \(k\) 对参数 \(p\) 的本地更新。

U-FedAvg 将全部活动客户端纳入分母，未上传参数的客户端按零更新处理：

\[
\Delta_p^{U}
=
\sum_{k\in A_p}
\frac{n_k}{\sum_{j\in C}n_j}\Delta_{k,p}.
\]

N-FedAvg 仅按实际上传者重归一化，不读取模态白名单：

\[
\Delta_p^{N}
=
\sum_{k\in A_p}
\frac{n_k}{\sum_{j\in A_p}n_j}\Delta_{k,p}.
\]

因此，在 U 与 N 接收完全相同本地增量的理论条件下：

\[
\Delta_p^{U}=s_p\Delta_p^{N},
\qquad
s_p=
\frac{\sum_{k\in A_p}n_k}{\sum_{j\in C}n_j}.
\]

R-FedAvg 先取实际上传者，再应用参数组模态白名单：

\[
E_p=A_p\cap W_p,
\qquad
\Delta_p^{R}
=
\sum_{k\in E_p}
\frac{n_k}{\sum_{j\in E_p}n_j}\Delta_{k,p},
\]

其中 \(W_p\) 为参数组允许的客户端模态集合。若实际 eligible uploader 为空，则保持该轮聚合前的全局参数。

“actual uploader”按客户端上传结果中是否存在该参数键判定，不要求该参数的数值增量非零；上传了数值零增量的客户端仍属于 actual uploader 和相应分母。

## 4. 参数组审计结果

| 参数组/参数子集 | 参数数 | active clients | actual uploaders | U 下实际上传者权重和 | U/N 理论缩放因子 \(s_p\) | N 重归一化权重 | R 实际 eligible uploader及权重 | N–R 集合差异参数数 |
|---|---:|---|---|---:|---:|---|---|---:|
| `TEXT_PARAMS` | 3 | c1, c2, c3 | c1, c3 | 2/3 | 2/3 | c1=0.5, c3=0.5 | c1=0.5, c3=0.5 | 0 |
| `IMAGE_PARAMS`：存在上传者 | 274 | c1, c2, c3 | c2, c3 | 2/3 | 2/3 | c2=0.5, c3=0.5 | c2=0.5, c3=0.5 | 0 |
| `IMAGE_PARAMS`：无上传者 | 194 | c1, c2, c3 | 空集 | 0 | 0，不产生更新 | 无；保持全局参数 | 无；保持全局参数 | 0 |
| `VISION_ADAPTER` | 2 | c1, c2, c3 | c2, c3 | 2/3 | 2/3 | c2=0.5, c3=0.5 | c2=0.5, c3=0.5 | 0 |
| `FUSION_PARAMS` | 9 | c1, c2, c3 | c2, c3 | 2/3 | 2/3 | c2=0.5, c3=0.5 | c3=1.0 | 9 |
| **合计** | **482** | — | — | — | — | — | — | **9** |

### 4.1 U-FedAvg 与 N-FedAvg

在 288 个存在实际上传者的参数上，actual uploader 均为两个等样本权重客户端，因此：

- U 下实际上传者归一化权重和均为 \(2/3\)；
- N 将这两个上传者重新归一化为 0.5/0.5；
- 在相同本地增量条件下，U 的逐参数更新等于 N 的 \(2/3\)。

这一结论描述的是聚合算子的理论机制差异，不表示分别训练所得的 U/N 参数轨迹可以直接按 \(2/3\) 数值换算；不同全局轨迹会进一步改变后续轮次的本地增量。

### 4.2 IMAGE_PARAMS 的无上传者子集

468 个 `IMAGE_PARAMS` 中：

- 274 个存在实际上传者，占 58.55%；
- 194 个连续 60 轮没有实际上传者，占 41.45%。

这 194 个参数占本次全部 482 个参数键的 40.25%。其名称包括 `sam3_model.dot_prod_scoring.*`、`sam3_model.geometry_encoder.*` 等参数。在现有上传契约下，U/N/R 均不会从任何客户端接收到这些参数的更新，因此服务器保持轮前全局值。

该结果只证明“聚合输入中没有这些参数键”，不能单凭 aggregation audit 推断客户端侧这些参数是冻结、未进入优化器，还是被上传边界排除；若要进一步判定原因，需要另行对照 named parameter、优化器参数组与客户端上传构造证据。

## 5. N-FedAvg 与 R-FedAvg eligible uploader 差异

逐轮、逐参数对齐结果为：

- eligible uploader 集合不同的 round-parameter 记录：540；
- 差异参数：9 个；
- 全部 482 个参数中的比例：\(9/482=1.867\%\)；
- 仅在 288 个存在实际上传者的参数中计算：\(9/288=3.125\%\)；
- 差异全部位于 `FUSION_PARAMS`；
- `TEXT_PARAMS`、`IMAGE_PARAMS`、`VISION_ADAPTER` 的 N/R eligible uploader 集合完全一致。

9 个差异参数为：

```text
fusion_head._fusion_gate.0.weight
fusion_head._fusion_gate.1.bias
fusion_head._fusion_gate.1.weight
fusion_head._fusion_gate.3.weight
fusion_head._text_projection.weight
text_prompt_encoder.down_proj.bias
text_prompt_encoder.down_proj.weight
text_prompt_encoder.up_proj.bias
text_prompt_encoder.up_proj.weight
```

对上述参数：

- N-FedAvg 不读取模态白名单，因此实际 eligible uploader 为 `client_2` 和 `client_3`，权重为 0.5/0.5；
- R-FedAvg 将 fusion 参数限制为 multimodal，因此排除 `image_only client_2`，仅保留 `multimodal client_3`，权重为 1.0。

因此，N→R 的机制增量不是广泛改变全部参数的分母，而是只对 9 个 fusion/multimodal 参数执行更严格的语义路由。

## 6. 跨轮与跨 seed 稳定性

seed 3407 的 60 轮审计结果：

- U-FedAvg 中跨轮 actual uploader/eligible uploader 签名发生变化的参数：0；
- N-FedAvg 中跨轮 actual uploader/eligible uploader 签名发生变化的参数：0；
- R-FedAvg 中跨轮 actual uploader/eligible uploader 签名发生变化的参数：0。

seed 3408、3409 的 N-FedAvg training history 也分别覆盖 60 轮，每轮 482 个参数，并复现以下完全相同的结构：

- 9 个 `FUSION_PARAMS`：c2/c3，权重 0.5/0.5；
- 274 个有效 `IMAGE_PARAMS`：c2/c3，权重 0.5/0.5；
- 194 个无上传者 `IMAGE_PARAMS`：保持全局参数；
- 3 个 `TEXT_PARAMS`：c1/c3，权重 0.5/0.5；
- 2 个 `VISION_ADAPTER`：c2/c3，权重 0.5/0.5；
- 跨轮签名发生变化的参数：0。

## 7. 审计结论

1. **U→N 是分母缩放机制。** 对全部 288 个有实际上传者的参数，U 将一个未上传客户端的样本权重保留在分母中，使更新相对 N 理论缩放为 \(2/3\)；N 将实际上传者恢复为 0.5/0.5。
2. **N→R 是窄范围 fusion 路由机制。** N 与 R 只在 9 个 `FUSION_PARAMS` 上存在 eligible uploader 差异，占全部参数的 1.867%；R 排除了 image-only uploader，只保留 multimodal uploader。
3. **TEXT、有效 IMAGE 与 VISION_ADAPTER 不贡献 N–R 差异。** 这些参数的实际上传集合已经天然符合 R 的模态白名单，因此 N/R 权重完全相同。
4. **194 个 IMAGE_PARAMS 不参与实际聚合更新。** 三种机制均保持其全局值；应将其与 274 个有效上传的 `IMAGE_PARAMS` 分开统计，避免把“参数组总数”误写成“实际更新参数数”。
5. **机制签名稳定。** seed 3407 的 U/N/R 在全部 60 轮均无参数级集合切换；seed 3408、3409 的 N 证据复现了相同结构。

## 8. 证据边界

- seed 3407 的 N 归档包含完整 training history，但原始归档未包含独立 `parameter_group_diagnostics.csv/jsonl` 和正式验证目录；本报告的 N 参数级集合来自 training history 内保存的 aggregation audit。
- seed 3408、3409 的 N 完整证据包包含 parameter diagnostics，可作为 N 参数结构的独立跨 seed 复核。
- 本报告未重新运行任何训练、推理或模型计算。
- 所有比例均按参数键数量统计，不按参数张量元素数量 `numel` 加权。
