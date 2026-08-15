# FedSAM3 seed3409 实验交接

更新时间：2026-08-15（Asia/Shanghai）

## 1. 当前任务

在既有 seed3407、seed3408 正式 2×2 联邦实验基础上，完成 seed3409 的四个实验单元，并将四台 AutoDL 服务器上的完整训练产物分别压缩、下载到本地，随后进行三随机种子的联合统计分析。

四个实验单元为：

| 单元 | routing mode | 聚合基线 | 服务器输出子目录 |
|---|---|---|---|
| U-FedAvg | unrestricted | FedAvg | `u_fedavg` |
| U-FedProx | unrestricted | FedProx, `mu=0.01` | `u_fedprox` |
| R-FedAvg | restricted | FedAvg | `r_fedavg` |
| R-FedProx | restricted | FedProx, `mu=0.01` | `r_fedprox` |

必须保持的实验边界：

- 不修改 seed3407、seed3408 的配置、manifest、脚本或结果。
- 不修改 `core_projects/`、SAM3 原始编码器及几何编码逻辑。
- 四个单元使用同一数据、模型、优化器、调度器和评估契约，仅改变 manifest 声明的 2×2 因素与随机种子。
- seed3409 的输出目录必须独立，任何已有非空目录都不得被覆盖。
- 本地不执行训练、smoke run 或模型前向/反向验证。

## 2. 已完成内容

### 2.1 seed3407 与 seed3408 数据分析

已只读分析 8 个归档中的正式指标、60 轮曲线、日志、参数组诊断和正式复核记录。

| 实验单元 | seed3407 Dice / HD95 | seed3408 Dice / HD95 |
|---|---:|---:|
| R-FedAvg | 0.787953 / 26.656 mm | 0.581745 / 48.535 mm |
| R-FedProx | 0.787697 / 26.242 mm | 0.582840 / 48.789 mm |
| U-FedAvg | 0.661708 / 44.242 mm | 0.528731 / 54.987 mm |
| U-FedProx | 0.660960 / 43.373 mm | 0.531669 / 55.639 mm |

主要结论：

- 两个 seed 的所有单元均完成 60 轮，正式复核状态为 `PASS`，重新评估指标与历史指标完全一致。
- R 在两个 seed、两种聚合基线下均优于 U。
- FedAvg 与 FedProx 的最终差异很小且优劣方向随 seed 改变，现阶段不能声称 FedProx 存在稳定优势。
- seed3408 相比 seed3407 的 Dice 下降约 0.129 至 0.206，HD95 增加约 10.7 至 22.5 mm；随机种子效应很大，因此必须补充第三个 seed。
- seed3408 四个单元出现少量 `adapter_norm=inf` 诊断，但 `nan_or_inf_steps=0`、参数更新诊断有限、最终模型可复评且指标一致。该现象尚无模型污染证据，但三种子分析时必须继续检查。
- seed3407 R-FedProx 曾因 `No module named 'src'` 首次正式复核失败，之后修复 verifier 的仓库导入路径并重新复核通过；当前代码已包含该修复。

### 2.2 seed3409 正式文件

已新增且验证：

- `configs/fedsam3_2x2_seed3409_u_fedavg.yaml`
- `configs/fedsam3_2x2_seed3409_u_fedprox.yaml`
- `configs/fedsam3_2x2_seed3409_r_fedavg.yaml`
- `configs/fedsam3_2x2_seed3409_r_fedprox.yaml`
- `configs/fedsam3_experiment_manifest_seed3409.json`

验证结果：

- 四份 YAML 相对 seed3408 只改变 `seed`、`logging.log_dir` 和 `experiment_name`。
- manifest 相对 seed3408 只改变 seed 和四个配置路径。
- 四个 `logging.log_dir` 互不相同。
- `data_root` 固定为 `/autodl-fs/data/FedSAM3-Cream/datasets/federated_split`。
- Linux 绝对路径与矩阵契约静态检查通过。
- `python -m pytest tests/test_server_2x2_runner_contract.py -q`：`10 passed`。

### 2.3 四服务器训练

四台服务器分别使用同一个 seed3409 manifest，通过 `--cell` 各运行一个单元：

```bash
python scripts/server_run_2x2_matrix.py --manifest configs/fedsam3_experiment_manifest_seed3409.json --cell U-FedAvg
python scripts/server_run_2x2_matrix.py --manifest configs/fedsam3_experiment_manifest_seed3409.json --cell U-FedProx
python scripts/server_run_2x2_matrix.py --manifest configs/fedsam3_experiment_manifest_seed3409.json --cell R-FedAvg
python scripts/server_run_2x2_matrix.py --manifest configs/fedsam3_experiment_manifest_seed3409.json --cell R-FedProx
```

用户已报告四台服务器训练完成。当前尚未把 seed3409 产物下载到本地，因此“训练完成”仍需用每台服务器的以下证据做最终核验：

- `_supervisor_logs/<cell>/<run_id>/runner_result.json` 顶层 `status` 为 `COMPLETE`。
- `<cell>/formal_verification/formal_verification.json` 的 `status` 为 `PASS`。
- `metrics_match` 为 `true`。
- `completed_rounds`、`validation_records`、`round_metrics_csv_rows` 均为 60。

正式验证返回 `PASS` 前会自动把 `formal_verification.json`、`final_metrics.csv` 和 `round_metrics.csv` 写入对应服务器单元目录，但不会自动下载到本地。若补充验证发生在旧压缩包生成之后，必须重新生成一个不覆盖旧包的新归档，才能把补充证据带回本地。

### 2.4 归档位置确认

seed3408 的服务器归档实际位于：

```text
/root/autodl-tmp
```

已确认 seed3409 必须继续压缩到同一目录，不能改到 `/autodl-fs/.../exports`。

## 3. 当前卡点

没有代码或训练逻辑阻塞。当前唯一未完成环节是四台服务器的归档、下载与本地复核：

- 尚未收到四个 seed3409 `.tar.gz` 文件。
- 尚未收到对应 `.sha256` 文件。
- 尚未独立确认 seed3409 四个 `formal_verification.json` 全部为 `PASS`。
- 尚未检查 seed3409 是否继续出现 `adapter_norm=inf`、非有限指标或异常退出。
- 尚未进行 seed3407、3408、3409 的三种子均值、标准差和配对效应统计。

执行限制：助手无法直接访问四台 AutoDL 服务器，需要用户在每台服务器执行压缩和下载操作。

## 4. 下一步计划

### 4.1 每台服务器压缩自己的单元

四台服务器分别设置：

```bash
# U-FedAvg 服务器
CELL=u_fedavg

# U-FedProx 服务器
CELL=u_fedprox

# R-FedAvg 服务器
CELL=r_fedavg

# R-FedProx 服务器
CELL=r_fedprox
```

每台服务器随后在前台执行：

```bash
cd /root/autodl-tmp/FedSAM3-Cream

SOURCE_ROOT=experiments/logs/fedsam3_2x2_seed3409
ARCHIVE_DIR=/root/autodl-tmp
ARCHIVE_NAME=fedsam3_seed3409_${CELL}_full_v1.tar.gz

du -sh "$SOURCE_ROOT/$CELL"
df -h "$ARCHIVE_DIR"

if [ ! -f "$SOURCE_ROOT/$CELL/formal_verification/formal_verification.json" ]; then
  echo "正式复核文件不存在，停止压缩：$CELL"
elif [ ! -d "$SOURCE_ROOT/_supervisor_logs/$CELL" ]; then
  echo "Supervisor 证据目录不存在，停止压缩：$CELL"
elif [ -e "$ARCHIVE_DIR/$ARCHIVE_NAME" ] || [ -e "$ARCHIVE_DIR/$ARCHIVE_NAME.sha256" ]; then
  echo "目标归档已经存在，未覆盖：$ARCHIVE_DIR/$ARCHIVE_NAME"
else
  if tar -czf "$ARCHIVE_DIR/$ARCHIVE_NAME" \
    "$SOURCE_ROOT/$CELL" \
    "$SOURCE_ROOT/_supervisor_logs/$CELL"
  then
    if tar -tzf "$ARCHIVE_DIR/$ARCHIVE_NAME" > /dev/null
    then
      cd "$ARCHIVE_DIR"
      sha256sum "$ARCHIVE_NAME" | tee "$ARCHIVE_NAME.sha256"
      ls -lh "$ARCHIVE_NAME" "$ARCHIVE_NAME.sha256"
    else
      echo "归档完整性检查失败；未生成校验文件。"
    fi
  else
    echo "压缩失败，请检查磁盘空间；未生成校验文件。"
  fi
fi
```

预期生成：

```text
/root/autodl-tmp/fedsam3_seed3409_u_fedavg_full_v1.tar.gz
/root/autodl-tmp/fedsam3_seed3409_u_fedprox_full_v1.tar.gz
/root/autodl-tmp/fedsam3_seed3409_r_fedavg_full_v1.tar.gz
/root/autodl-tmp/fedsam3_seed3409_r_fedprox_full_v1.tar.gz
```

每个归档必须先通过 `tar -tzf` 完整性检查，随后在旁边生成同名 `.sha256` 文件。

### 4.2 下载与本地校验

建议将四个归档及四个 `.sha256` 文件下载到 `H:\`，保持与 seed3407、seed3408 相同的本地布局。不要覆盖任何已有归档。

下载后执行只读校验：

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath H:\fedsam3_seed3409_u_fedavg_full_v1.tar.gz
Get-FileHash -Algorithm SHA256 -LiteralPath H:\fedsam3_seed3409_u_fedprox_full_v1.tar.gz
Get-FileHash -Algorithm SHA256 -LiteralPath H:\fedsam3_seed3409_r_fedavg_full_v1.tar.gz
Get-FileHash -Algorithm SHA256 -LiteralPath H:\fedsam3_seed3409_r_fedprox_full_v1.tar.gz
```

将输出与服务器生成的 `.sha256` 内容逐一比较。

### 4.3 seed3409 与三种子分析

归档校验通过后：

1. 只读提取四个 `final_metrics.csv`、`round_metrics.csv`、`formal_verification.json`、`console.log` 和 supervisor 证据。
2. 核验四个单元的 seed、Git commit、配置哈希、数据 manifest 哈希、SAM3 checkpoint 哈希和最终模型哈希。
3. 检查 60 轮完整性、正式复核状态、指标复评一致性、Traceback/Error、非有限数和 `adapter_norm=inf`。
4. 汇总 seed3407、3408、3409 的每单元 Dice、IoU、HD95、WT/TC/ET 指标。
5. 计算三种子的均值、样本标准差、R-U 配对差异和 FedProx-FedAvg 配对差异。
6. 判断 R 的优势是否跨三个 seed 一致，以及 FedProx 是否仍缺少稳定效应。
7. 不重新推理；全部分析基于已有归档结果。

## 5. 踩过的坑

### 5.1 seed 编号曾写错

最初把第三个 seed 理解为 3809，后经用户确认应为 3409。所有正式新增文件均使用 3409，未生成 3809 文件。

### 5.2 错误理解为单服务器顺序训练

最初给出了一台服务器顺序运行四个单元的命令。实际部署是四台服务器各运行一个单元，必须使用 `--cell`，否则会重复计算完整矩阵。

### 5.3 归档目录曾被错误假定

曾自行建议把 seed3409 归档写到 `/autodl-fs/data/FedSAM3-Cream/exports/seed3409`。用户要求沿用 seed3408 位置后，通过只读 `find` 确认正确位置为 `/root/autodl-tmp`。后续不得再自行改变归档目录。

### 5.4 Windows 无法直接验证 Linux 绝对路径

在 Windows 本地调用 runner 的 `_matrix_definition` 时，`pathlib.Path('/root/...').is_absolute()` 会返回不符合 Linux 语义的结果。这是本地操作系统路径差异，不是服务器配置错误。已用 `PurePosixPath` 和结构比较完成静态验证，未修改 runner。

### 5.5 大归档读取与哈希耗时

8 个 seed3407/3408 归档合计约 80 GB。一次性计算完整 SHA-256 会超时；分析时采用 tar 流式读取小型指标文件。R-FedProx 的日志位于大 checkpoint 之后，需要完整顺序扫描归档才能读取。

### 5.6 seed3408 的瞬时梯度范数溢出

seed3408 四个单元均出现少量 `adapter_norm=inf`，但未出现 Cream 非有限步、参数诊断非有限值或最终模型复评失败。该现象不能直接等同于模型损坏，但必须在 seed3409 中复查。

### 5.7 正式复核导入路径历史问题

seed3407 R-FedProx 首次正式复核因从非仓库根目录启动而出现 `ModuleNotFoundError: No module named 'src'`。当前 verifier 已将项目根目录加入 `sys.path`，seed3408 的复核未再出现该问题。

### 5.8 GitHub TLS 偶发失败

部分 `git push`、`git ls-remote` 首次出现 TLS `unexpected eof while reading`，重试后成功。不能把首次网络失败误判为提交或远端引用不存在，必须以最终远端引用查询为准。

## 6. Git 与备份证据

关键提交：

| Commit | 内容 |
|---|---|
| `5a7ad062` | seed3408 manifest 基线 |
| `bbd49b51` | 新增 seed3409 两份 U 配置并记录规则 |
| `32a26cb9` | 新增 seed3409 两份 R 配置和 manifest |
| `722c2fe0` | 记录四服务器独立 `--cell` 前台运行规则 |
| `658eeecd` | 记录必须确认并沿用历史归档位置的规则 |

已推送的修改前备份引用：

```text
origin/backup/pre-seed3409-batch1-20260810-001
origin/backup/pre-seed3409-batch2-20260810-001
origin/backup/pre-four-server-seed3409-rule-20260810-001
origin/backup/pre-archive-location-rule-20260815-001
origin/backup/pre-seed3409-handoff-20260815-001
```

仓库 remote 必须继续使用：

```text
origin -> XavierSylus/FedSAM3
```

禁止推送到 `segsam3`。

## 7. 临时文件与清理状态

- 本轮本地分析未创建解压目录、临时脚本或训练产物。
- 当前无待删除文件。
- 四台服务器完成下载后，不得立即删除服务器归档或原始实验目录；必须先确认本地 SHA-256 一致、归档可读且正式证据齐全，再单独列出待删除清单并征得用户批准。
