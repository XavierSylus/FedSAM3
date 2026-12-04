# FedSAM3-Hetero

**Disentangling Actual-Uploader Normalization and Modality Admission in Role-Heterogeneous Federated Brain Tumor Segmentation**

Research code associated with ICASSP 2027 submission **3272**.

This study examines how two server aggregation decisions affect a role-heterogeneous federated segmentation system: which clients enter a parameter's normalization denominator, and which uploaded parameters are admitted according to client modality. The paper compares three operators, **U**, **N**, and **R**, on BraTS 2020 with TextBraTS annotations.

The contribution is a controlled U/N/R comparison and an audit of executed aggregation behavior. Actual-uploader averaging itself is not presented as a new averaging algorithm.

## Release status

The public repository currently contains the earlier **U/R × FedAvg/FedProx** implementation, configurations, and validation utilities. Some source files and paths retain the development name **FedSAM3-Cream**.

| Component | Status in this public checkout |
|---|---|
| U and R aggregation | Implemented in `src/server.py` |
| U/R FedAvg and FedProx configurations | Available for seeds 3407, 3408, and 3409 |
| N training implementation and configurations | Not included in the current public checkout |
| U/N/R results summarized below | Reported experimental results; the table does not imply that all three operators can be rerun from this checkout |
| Three-seed U/N/R round-level CSVs and corresponding paper audit packages | Not bundled with this release |
| BraTS/TextBraTS data and pretrained SAM3 weights | Must be obtained separately |
| SAM3 dependency source | Expected externally; see Setup |

**This checkout is a partial code release, not yet a complete reproduction package for the paper's U/N/R study.** In particular, selecting a new routing string in a YAML file is not sufficient to run N: the current server validates and implements U/R only.

## Study design

The main paper protocol uses three clients, one per supervision role:

| Client | Role | Task objective in the public implementation |
|---|---|---|
| `client_1` | Text-only | Prototype-logistic text supervision |
| `client_2` | Image-only | Segmentation loss |
| `client_3` | Multimodal | Segmentation loss plus CREAM loss |

The main U/N/R study uses one fixed client partition, equal client case weights, full participation, 60 communication rounds, and three paired random seeds: **3407, 3408, 3409**. Evaluation uses a fixed 32-case test set with image-only inputs.

The roles are constructed from benchmark data. They represent a controlled simulation of heterogeneous supervision, rather than a validated deployment across independently participating hospitals.

## Aggregation operators

Let:

- \(C_t\) be the set of active clients in round \(t\);
- \(A_{t,p}\subseteq C_t\) be the clients whose uploaded payload contains parameter key \(p\);
- \(M_p\) be the client modalities permitted for parameter \(p\);
- \(B_{t,p}=\{k\in A_{t,p}:m_k\in M_p\}\);
- \(n_k>0\) be the client's private-case weight;
- \(\delta_{k,p}=\theta^{\mathrm{local}}_{k,p}-\theta^t_p\).

For the same received client payloads:

| Operator | Normalization set | Admitted contributions |
|---|---|---|
| **U — unrestricted** | All active clients \(C_t\) | All uploaded updates; an absent key contributes zero |
| **N — actual-uploader normalization** | Actual uploaders \(A_{t,p}\) | All uploaded updates |
| **R — modality-restricted admission** | Admitted uploaders \(B_{t,p}\) | Uploaded updates allowed by the modality contract |

\[
\Delta^U_{t,p}=
\frac{\sum_{k\in A_{t,p}}n_k\delta_{k,p}}
{\sum_{k\in C_t}n_k},
\qquad
\Delta^N_{t,p}=
\frac{\sum_{k\in A_{t,p}}n_k\delta_{k,p}}
{\sum_{k\in A_{t,p}}n_k},
\qquad
\Delta^R_{t,p}=
\frac{\sum_{k\in B_{t,p}}n_k\delta_{k,p}}
{\sum_{k\in B_{t,p}}n_k}.
\]

An empty contributor set leaves the global parameter unchanged. The additive server update is

\[
\theta^{t+1}_p=\theta^t_p+\eta_s\Delta_{t,p}.
\]

The public U/R implementation adds the aggregate directly, corresponding to \(\eta_s=1\); it does not expose a separate server-learning-rate option.

**Payload membership and numerical activity are different.** A key present in an upload remains an actual-uploaded key even if its numerical update is zero. Optimizer membership, payload-key presence, and nonzero update status should therefore be audited separately. Named buffers are server-owned and are not uploaded or averaged.

### Interpretation of the evaluated setting

In the audited main configuration, each of the 288 uploaded parameter keys has two equal-weight uploaders among three active clients. Thus, for identical received payloads,

\[
\Delta^N_{t,p}=\frac{3}{2}\Delta^U_{t,p}.
\]

Consequently, U with \(\eta_s=1.5\) matches N with \(\eta_s=1\) on the same input payloads. The reported U/N comparison does not isolate normalization from this effective-step-size explanation. A fixed-input identity also does not imply that separately trained U and N trajectories are scalar multiples.

For the nine audited fusion keys, the image-only client's update is zero. N averages that upload with the multimodal contribution, whereas R admits only the multimodal contribution. With equal weights, R doubles the fusion update relative to N on identical payloads. This is a denominator effect; it does not demonstrate the removal of harmful nonzero updates.

Under matching equal-weight, full-participation conditions, N overlaps mathematically with contributor-wise averaging in selective-aggregation methods such as FedSubAvg and FedRolex. The focus here is the distinction between active-client normalization, actual payload membership, and modality admission in the evaluated supervision-role setting.

## Reported results

The following are **round-60 results from the associated three-seed U/N/R experiments**, summarized as mean ± sample standard deviation. They are reported here for reference; N and the full original result artifacts are not included in this public checkout.

| Operator | Dice ↑ | IoU ↑ | HD95, mm ↓ |
|---|---:|---:|---:|
| U | 0.5440 ± 0.1108 | 0.5081 ± 0.1108 | 55.7342 ± 11.8830 |
| N | 0.6464 ± 0.1262 | 0.6113 ± 0.1267 | 42.6171 ± 14.4374 |
| R | 0.6411 ± 0.1279 | 0.6059 ± 0.1285 | 43.8671 ± 15.4172 |

| Paired contrast | Dice difference | IoU difference | HD95 difference, mm |
|---|---:|---:|---:|
| N − U | +0.1024 ± 0.0399 | +0.1031 ± 0.0402 | −13.12 ± 5.24 |
| R − N | −0.0053 ± 0.0030 | −0.0053 ± 0.0030 | +1.25 ± 1.09 |

N improves all three metrics relative to U in each paired seed. R provides no additional improvement over N in this protocol. These observations do not establish superiority over learning-rate-matched U, convergence advantages, or a general conclusion that modality admission is unnecessary.

The three seeds share one data partition; they are not three independently sampled client partitions.

## Public experiment configurations

The public U/R matrix includes FedAvg and same-task-loss FedProx controls.

| Experiment | Seed-3407 configuration |
|---|---|
| U-FedAvg | [configs/fedsam3_2x2_u_fedavg.yaml](configs/fedsam3_2x2_u_fedavg.yaml) |
| R-FedAvg | [configs/fedsam3_2x2_r_fedavg.yaml](configs/fedsam3_2x2_r_fedavg.yaml) |
| U-FedProx | [configs/fedsam3_2x2_u_fedprox.yaml](configs/fedsam3_2x2_u_fedprox.yaml) |
| R-FedProx | [configs/fedsam3_2x2_r_fedprox.yaml](configs/fedsam3_2x2_r_fedprox.yaml) |

Seed-3408 and seed-3409 variants are provided under `configs/` with the seed in the filename. Additional two-client U/R configurations retain the image-only and multimodal clients. Those experiments change the participating clients and available data/modalities together; they are not isolated controls for nonuniform uploader coverage.

Representative U-FedAvg settings:

| Setting | Value |
|---|---|
| Communication rounds / local epochs per round | 60 / 1 |
| Batch size / gradient accumulation | 1 / 4 |
| Effective batch size | 4 |
| Base / segmentation-head / adapter learning rates | 5e-5 / 1e-3 / 1e-4 |
| Scheduler | Cosine, 5 warmup rounds, minimum 1e-6 |
| Segmentation objective | Dice + BCE, weights 1 and 1 |
| CREAM coefficient / temperature | 0.1 / 0.07 |
| Text-supervision temperature | 0.07 |
| Global-representation EMA coefficient | 0.9 |
| Segmentation output channels | WT, TC, ET |

The base learning rate is a **client optimizer** setting, not a server update coefficient. Use each configuration as the source of truth for its run.

FedProx adds

\[
L_{\mathrm{local}}=L_{\mathrm{task}}
+\frac{\mu}{2}\sum_{p\in O_k}\|\theta_{k,p}-\theta^t_p\|^2,
\]

where \(O_k\) is the client's optimizer parameter set. It does not change the task loss, forward path, upload scope, or server aggregation rule.

## Setup

The supplied launch scripts target a Linux CUDA server.

### 1. Obtain the code and install Python dependencies

```bash
git clone https://github.com/XavierSylus/FedSAM3.git
cd FedSAM3
python -m pip install -r requirements.txt
```

Install a PyTorch build compatible with the target CUDA environment. The dependency file contains version ranges; it is not an exact lockfile for the historical paper runs.

### 2. Provide the SAM3 dependency and checkpoint

The component loader expects the external SAM3 source tree at:

```text
core_projects/sam3-main/
```

That source tree and the pretrained checkpoint are not bundled in this release. The loader imports SAM3 model-builder functions and model components, including private builder functions, so compatibility with an arbitrary upstream revision is not guaranteed. Record the dependency revision and checkpoint hash when running experiments.

Set `model.sam3_checkpoint` in the selected YAML to the checkpoint location.

### 3. Prepare the data and manifests

Obtain BraTS 2020 and the associated TextBraTS annotations under their respective access conditions. Prepare the heterogeneous client split and external dataset manifests expected by the data loader.

Relevant paths in each YAML include:

- `data_root`;
- `federated.clients[*].data_source`;
- `model.sam3_checkpoint`;
- `logging.log_dir`.

The checked-in YAML files retain historical absolute server paths, including paths under `/autodl-fs/` and `/root/autodl-tmp/`. Adapt them to the target machine before execution. A newly constructed split is a new experiment unless its case membership matches the original experiment manifest.

## Validate and run the available U/R implementation

The training entry point is [main.py](main.py). Protocol and validation details are documented in:

- [Experiment protocol](docs/FEDSAM3_EXPERIMENT_PROTOCOL.md)
- [Training readiness workflow](docs/TRAINING_READINESS_WORKFLOW_SPEC.md)

After preparing the dependency, data, checkpoint, and YAML paths, run the server preflight:

```bash
python scripts/server_preflight.py \
  --config configs/fedsam3_s2_three_client_preflight.yaml
```

A focused subset of the contract checks is:

```bash
python -m pip install pytest
python -m pytest -q \
  tests/test_parameterwise_aggregation.py \
  tests/test_optimizer_upload_contract.py \
  tests/test_metrics_contract.py
```

Complete the readiness checks in the workflow before formal training. Then run an individual available cell, for example:

```bash
python main.py --config configs/fedsam3_2x2_u_fedavg.yaml
```

The existing multi-experiment launcher is:

```bash
FEDSAM3_TRAINING_APPROVED=1 bash run_experiments.sh
```

This launcher runs the earlier U/R experiment collection; it does **not** run the paper's U/N/R comparison. Check its selected configurations and output directories before use.

## Evaluation and run artifacts

WT, TC, and ET denote whole tumor, tumor core, and enhancing tumor. Dice and IoU measure regional overlap; physical-spacing-based HD95 measures boundary disagreement. The paper uses image-only test inputs and reports WT/TC/ET summaries with volumetric HD95.

Exact MRI sequence handling, slice-to-volume reconstruction, Dice/IoU reduction order, and empty-mask conventions must match the evaluator used for each historical run. This README does not substitute generic metric defaults for those run-specific details. A standalone evaluation script should not be assumed to reproduce the paper table without verifying that correspondence.

The current training workflow is designed to write artifacts under the selected YAML's `logging.log_dir`, including:

- model checkpoints, training history, and run metadata;
- parameter-group effectiveness and update diagnostics;
- TensorBoard summaries and configured segmentation outputs;
- aggregation membership and normalized-weight audits.

For a verifiable reproduction, retain the exact training commit, configuration, dependency revisions, checkpoint identity, data case IDs and manifest hash, random seed, evaluator, and round-level metrics. Passing contract tests does not establish that a new run reproduces the historical paper results.

## Implementation map

| File | Responsibility |
|---|---|
| [main.py](main.py) | Training entry point |
| [src/config_manager.py](src/config_manager.py) | Configuration validation |
| [src/federated_trainer.py](src/federated_trainer.py) | Federated scheduling, validation, and run artifacts |
| [src/client.py](src/client.py) | Client objectives, optimizer-scoped uploads, and FedProx |
| [src/server.py](src/server.py) | Public U/R aggregation, proxy generation, and audits |
| [src/parameter_groups.py](src/parameter_groups.py) | Parameter classification and modality allowlists |
| [src/update_diagnostics.py](src/update_diagnostics.py) | Parameter drift and update diagnostics |
| [data/heterogeneous_dataset_loader.py](data/heterogeneous_dataset_loader.py) | Heterogeneous client data loading |

Shared parameter groups are `TEXT_ADAPTER`, `TEXT_PARAMS`, `VISION_ADAPTER`, `IMAGE_PARAMS`, and `FUSION_PARAMS`.

## Scope and limitations

- Evidence is limited to one benchmark, one fixed three-role partition, equal case weights, full participation, three seeds, and a 60-round training budget.
- The main U/N configuration has uniform uploader coverage; its fixed-input difference is reproducible by a single server update coefficient.
- The reported experiments do not include learning-rate-matched U, a server-step-size sweep, longer-training convergence controls, or a nonuniform-coverage U/N/R setting.
- Existing round-level trajectories do not establish that all methods have converged.
- The R/N fusion comparison concerns zero-valued excluded updates.
- Retrospective segmentation metrics do not demonstrate clinical benefit or deployment readiness.
- Full reproduction additionally requires the missing N training release and correspondence between historical training revisions, dependencies, data manifests, and evaluators.

## Citation and third-party components

When referring to this study, use:

> Qiwei Xiao, Huan Liu, Shuang Zhang, Hongbo Ji, and Yuhan Shen.  
> *Disentangling Actual-Uploader Normalization and Modality Admission in Role-Heterogeneous Federated Brain Tumor Segmentation.*  
> ICASSP 2027 submission, Paper 3272.

This identifies a submission and does not imply acceptance or publication. SAM3 source and weights, BraTS, TextBraTS, and other dependencies remain subject to their respective licenses and access terms. This README does not grant rights to redistribute those components.

