# FedSAM3 2/3 客户端比例实验交接

更新时间：2026-08-18（Asia/Shanghai）

## 0. 最新完成任务：代码对齐 2×2 主实验图（Figure 2）

### 已完成内容

- 仅读取已完成归档中的 `final_metrics.csv`；未训练、未 smoke run、未重新推理或重算预测。
- 已使用 3 个固定随机种子（3407、3408、3409）和完整 2×2 设计（U/R × FedAvg/FedProx）的 12 条最终记录绘图。每条记录均为第 60 轮、32 例测试集的 Dice、IoU、HD95（mm，3d_case），并共享同一测试数据 manifest。
- 图中保留所有种子级配对值：细线连接同一种子下的 U 与 R；菱形和误差线为均值 ± sample SD（n = 3）。三个指标在两种聚合方法和三个种子中均呈 R 相对 U 的一致方向改善；图中不展示 p 值或显著性星号。
- 已交付并保存生成脚本、配置、数据来源哈希与 manifest：

```text
data_processing/generate_fedsam3_2x2_main_experiment_figure.py
configs/fedsam3_2x2_main_experiment_figure_config.json
figures/fedsam3_2x2_main_experiment/fedsam3_2x2_main_experiment.png
figures/fedsam3_2x2_main_experiment/fedsam3_2x2_main_experiment.svg
figures/fedsam3_2x2_main_experiment/fedsam3_2x2_main_experiment.pdf
figures/fedsam3_2x2_main_experiment/fedsam3_2x2_main_experiment_manifest.json
```

- 当前最终文字与编码：标题为 `Restricted routing improves the code-aligned 2×2 main experiment`；HD95 轴为 `HD95 ↓ (mm)`；灰色表示 unrestricted routing（U），蓝绿色表示 restricted routing（R）；圆、方、三角依次表示 seeds 3407、3408、3409。
- 已在最终 PDF 页面核验标题、a/b/c 子图标签和水平纵轴标签没有重叠；PDF 最小文字为 6.2 pt。SVG 为纯矢量，无嵌入位图或 `foreignObject`，保留可编辑文字。

### 当前卡点

- 无数据、训练、代码或图件阻塞。
- 仅有一份临时 PDF 渲染检查图待用户明确同意后删除：`C:\Users\73648\.codex\visualizations\2026\08\17\01a00fb0-184c-70d3-a635-4d877cf96a09\fedsam3_2x2_main_experiment_pdf_render.png`。

### 下一步计划

1. 若将 Figure 2 放入论文正文，必须先在正文中引用，再插入图与已保存的图注；未经用户要求，不改写论文其他部分。
2. 用户确认后删除上述临时 PDF 渲染检查图；PNG、SVG、PDF、脚本、配置和 manifest 均为正式交付物，不得删除。
3. 如后续新增种子或实验单元，重新从其归档的 `final_metrics.csv` 读取完整设计后再作图，不能手工补写图中数值。

### 已踩过的坑

1. 直接用 `tarfile.getmember()` 会建立整个 `.tar.gz` 成员索引，导致不必要地扫描大型 checkpoint 归档；绘图脚本改为顺序读取前部的目标 `final_metrics.csv` 后立即停止。
2. 仅依赖 Matplotlib 默认/约束布局时，标题可与 a/b/c 子图标签在最终 PDF 页面发生重叠；现在由配置定义独立标题安全区和子图区域，必须以渲染后的 PDF 复核。
3. 纵轴标签默认旋转不符合本图要求；当前三个纵轴均使用水平左置排版，并在最终 PDF 页面确认未侵入相邻面板。
4. 静态图件检查不会推断配置中的 600 dpi、7.2 英寸宽度，也会因未交付 TIFF 给出警告；本图的正式交付契约为 PNG、SVG、PDF，相关豁免已记录在 manifest，不能将警告误判为数据或渲染失败。

## 1. 当前任务

在既有正式 2×2 实验之外，新增一个最小的 2/3 客户端参与/模态组成条件：只启用 `client_2`（image-only）和 `client_3`（multimodal），禁用 `client_1`（text-only）。在三个随机种子下比较 U-FedAvg 与 R-FedAvg，并按参数组分析 update conflict 与 parameter drift。

该实验共有 6 个训练单元：

| 服务器 | seed | 单元 | 配置文件 | 状态 |
|---|---:|---|---|---|
| 1 | 3407 | U-FedAvg | `fedsam3_ratio_2of3_seed3407_u_fedavg.yaml` | 已通过预检并返回 PID `1961`；运行完成状态尚待日志确认。 |
| 2 | 3407 | R-FedAvg | `fedsam3_ratio_2of3_seed3407_r_fedavg.yaml` | 已在 `b61caba` 通过预检；未收到本轮有效 PID/日志确认。 |
| 3 | 3408 | U-FedAvg | `fedsam3_ratio_2of3_seed3408_u_fedavg.yaml` | 已在 `b61caba` 通过预检，日志目录当时为空；未收到 PID/日志确认。 |
| 4 | 3408 | R-FedAvg | `fedsam3_ratio_2of3_seed3408_r_fedavg.yaml` | 已在 `b61caba` 通过预检；此前一次旧版本启动失败，失败日志需保留；未收到本轮有效 PID/日志确认。 |
| 5 | 3409 | U-FedAvg | `fedsam3_ratio_2of3_seed3409_u_fedavg.yaml` | 仅已提供执行方案，尚未收到服务器输出。 |
| 6 | 3409 | R-FedAvg | `fedsam3_ratio_2of3_seed3409_r_fedavg.yaml` | 曾在日志目录误运行预检；已要求返回仓库根目录，尚未收到成功预检。 |

实验目的与边界：

- 验证 U/R 路由结论在 `client_2 + client_3` 这一 2/3 活跃客户端组成下是否仍成立。
- 量化视觉共享参数的跨客户端更新冲突与漂移；区分只有单客户端有效更新的文本/融合参数组。
- 该设置同时改变了活跃客户端数量和活跃集合中的缺模态组成：总参与比例为 `2/3`，活跃客户端中缺模态比例为 `1/2`。因此它是联合组成条件，不能表述为“纯缺模态比例”的因果实验。
- 不修改训练源码、`core_projects/`、SAM3 原始编码器、数据加载源码包 `data/` 或既有正式 2×2 配置；本批次仅新增配置与 manifest。
- 本地不启动训练、smoke run 或模型前向/反向验证。

## 2. 已完成内容

### 2.1 评审问题与实验契约

已根据评审意见确定：补充至少一种客户端比例/缺模态组成设置，并提供参数组级 update conflict 与 parameter drift 分析。已固定以下契约：

- 三客户端总体为：`client_1` text-only、`client_2` image-only、`client_3` multimodal；新增条件启用后两者。
- 每个 seed 均运行 U-FedAvg 和 R-FedAvg，训练轮数、数据、模型、损失、优化器、调度器、代理客户端、确定性配置保持与既有契约一致。
- U：unrestricted routing，零更新规则 `include_zero`；R：restricted routing，零更新规则 `exclude_and_renormalize`；两者均为 FedAvg，`mu=0`。
- `VISION_ADAPTER` 与 `IMAGE_PARAMS` 有 `client_2`、`client_3` 两个有效贡献者，可报告 pairwise update conflict、客户端到服务器 drift 和聚合权重。
- `TEXT_ADAPTER`、`TEXT_PARAMS` 与 `FUSION_PARAMS` 仅 `client_3` 有效更新；pairwise conflict 为“未定义/不适用”，不得记为零。可报告单客户端 drift、聚合权重和零更新稀释。
- 第 1 轮 U/R 的本地客户端更新和 conflict 预计相同；由于零更新处理不同，服务器端 drift 尤其在文本/融合组可能不同。

### 2.2 已新增并静态验证的文件

新增 9 个配置/manifest 文件：

```text
configs/fedsam3_ratio_2of3_seed3407_u_fedavg.yaml
configs/fedsam3_ratio_2of3_seed3407_r_fedavg.yaml
configs/fedsam3_ratio_2of3_manifest_seed3407.json
configs/fedsam3_ratio_2of3_seed3408_u_fedavg.yaml
configs/fedsam3_ratio_2of3_seed3408_r_fedavg.yaml
configs/fedsam3_ratio_2of3_manifest_seed3408.json
configs/fedsam3_ratio_2of3_seed3409_u_fedavg.yaml
configs/fedsam3_ratio_2of3_seed3409_r_fedavg.yaml
configs/fedsam3_ratio_2of3_manifest_seed3409.json
```

已在本地完成 YAML/manifest 契约解析检查，以及：

```text
python -m pytest tests/test_experiment_matrix_contract.py -p no:cacheprovider
10 passed
```

未在本地执行训练或模型计算。

### 2.3 Git 与备份证据

配置提交：

| Commit | 内容 |
|---|---|
| `d474374` | 新增 seed3407 的 2/3 U/R 配置与 manifest。 |
| `4d30cb9` | 新增 seed3408 的 2/3 U/R 配置与 manifest。 |
| `6c11441` | 新增 seed3409 的 2/3 U/R 配置与 manifest。 |
| `b61caba` | 服务器命令交互规则文档更新。 |

远端配置分支：

```text
origin/codex/ratio-2of3-config-20260816 -> b61caba
```

本次 `HANDOFF.md` 更新前备份已推送：

```text
origin/codex/backup-pre-ratio-handoff-20260816-b61caba -> b61caba
```

所有备份与修改提交仅推送到：

```text
origin -> XavierSylus/FedSAM3
```

禁止推送到 `segsam3`。

## 3. 输出位置与证据

原始数据只读使用：

```text
/autodl-fs/data/FedSAM3-Cream/datasets/federated_split
```

训练输出分别位于：

```text
/root/autodl-tmp/FedSAM3-Cream/experiments/logs/fedsam3_ratio_2of3_seed3407/u_fedavg/
/root/autodl-tmp/FedSAM3-Cream/experiments/logs/fedsam3_ratio_2of3_seed3407/r_fedavg/
/root/autodl-tmp/FedSAM3-Cream/experiments/logs/fedsam3_ratio_2of3_seed3408/u_fedavg/
/root/autodl-tmp/FedSAM3-Cream/experiments/logs/fedsam3_ratio_2of3_seed3408/r_fedavg/
/root/autodl-tmp/FedSAM3-Cream/experiments/logs/fedsam3_ratio_2of3_seed3409/u_fedavg/
/root/autodl-tmp/FedSAM3-Cream/experiments/logs/fedsam3_ratio_2of3_seed3409/r_fedavg/
```

每个单元应保留：`console.log`、训练 checkpoint、最终指标、轮级指标，以及 `parameter_group_diagnostics.csv/jsonl`。训练完成后，需从仓库根目录使用对应 YAML 运行 `scripts/server_verify_formal_cell.py`，并保存 verifier 输出。

## 4. 当前卡点

无代码或配置阻塞。当前阻塞是六台服务器的实际训练状态尚未全部以 PID、日志结束状态和正式复核结果确认。

尤其需要确认：

- 服务器 1 的 PID `1961` 是否仍在运行或已正常结束。
- 服务器 2、3、4 是否已按预检通过后的命令真正启动。
- 服务器 5 是否已切到指定远端分支并完成预检。
- 服务器 6 是否已从 `experiments/logs` 返回仓库根目录并完成预检。
- 服务器 4 的旧配置失败日志必须作为失败证据保留为 `console.failed_missing_config.log`；不可混入新的正确训练日志。

## 5. 下一步计划

1. 在每台服务器监控对应 `console.log`，记录 PID，确认无 Traceback、无异常退出，并完成全部轮数。
2. 每个单元结束后，使用对应 YAML 执行正式复核；确认状态、完成轮数、指标复评一致性与诊断文件齐全。
3. 不覆盖任何非空训练目录。若目录只包含已确认的失败启动残留，先将失败日志改为独立文件名后再启动正确单元。
4. 将六个单元的结果、诊断 CSV/JSONL 和 verifier 证据归档/下载；归档位置需先沿用用户确认的历史位置或再次确认，禁止自行指定新目录。
5. 以 seed 为配对单位，汇总 U-FedAvg 与 R-FedAvg 的 Dice、IoU、HD95 和参数组诊断；报告均值、样本标准差、配对差异及逐参数组结论。
6. 论文中将该补充实验表述为对 2/3 客户端参与/模态组成的鲁棒性检查，不扩大为纯缺模态比例因果结论。

## 6. 已踩过的坑

1. **含 `exit 1` 的目录保护块会关闭当前 SSH shell。** 目录非空时该命令会主动退出，表现为终端“闪退”。后续服务器操作使用逐条可见命令；不再给出 `set -e`、`test` 断言或自动 `exit` 的多命令块。
2. **预检失败不会自动阻止后续 `nohup`。** 若把预检和启动连续粘贴，`nohup` 仍可能返回一个 PID，但训练会马上因缺配置失败。必须先看到预检的 `"status": "ready"`，再启动。
3. **不能使用 `FETCH_HEAD` 切换版本。** 它是易被后续 fetch 改写的临时指针；服务器 4 曾因此切到 `e88eeae` 旧提交而缺少 YAML。固定使用：`origin/codex/ratio-2of3-config-20260816`，并确认 `HEAD` 为 `b61caba`。
4. **必须从仓库根目录运行脚本。** 服务器 6 曾位于 `.../experiments/logs`，导致找不到 `scripts/server_preflight.py`。先 `cd /root/autodl-tmp/FedSAM3-Cream`。
5. **`tail -f` 在训练尚未创建 `console.log` 时会报文件不存在。** 先启动训练，再监控；该报错本身不表示模型或数据问题。
6. **比例实验不使用正式 2×2 runner。** `scripts/server_run_2x2_matrix.py` 固定服务于四个 U/R × FedAvg/Prox 正式单元；新增比例实验使用 YAML、`server_preflight.py`、`main.py` 和结束后的 verifier。
7. **失败启动残留不能被静默覆盖。** 服务器 4 的错误日志必须单独保留；其他日志目录出现非空内容时，先确认其性质再处理。

## 7. 临时文件与清理状态

- 本地未创建训练产物；未触碰 `data/`、`core_projects/` 或 SAM3 编码器。
- 工作树中已有未跟踪 `output/`，为既有用户文件，未修改、未暂存。
- 当前无经批准可删除文件。服务器上的失败日志、训练日志、checkpoint 和归档在结果下载及复核完成前均不得删除。
