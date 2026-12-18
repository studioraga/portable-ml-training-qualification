# Portable ML Training and Qualification

**Status: concept baseline, not a production-qualified training implementation.** This repository blueprint extends existing MonitorMe, Portable Agentic AI Governance, AI Platform Setup V3 and native ranked-cache research to the complete ML model lifecycle.

## Start here

| Document | Purpose |
|---|---|
| [instruction.md](instruction.md) | Requirements R01–R20, scope, milestones, evidence and approval |
| [Architecture.md](Architecture.md) | GitHub Mermaid architecture A01–A10 and interfaces |
| [Validation.md](Validation.md) | Experiments, mathematical references, test methodology and gates V01–V20 |
| [configs/acceptance.example.json](configs/acceptance.example.json) | Proposed lab smoke thresholds; not production-approved |
| [scripts/verify_baseline.py](scripts/verify_baseline.py) | Executable standard-library document and synthetic evidence checker |
| [scripts/run_baseline.sh](scripts/run_baseline.sh) | One-command baseline verification |

## Goal

Build a reproducible, portable, human-governed lifecycle from data to a qualified model release. Train and compare a baseline with regularized candidates; freeze selection using validation only; evaluate an independent test; export and compare CPU/GPU/NPU inference; qualify resources, concurrency and security; promote only after independent evidence and human approval.

## Prior implementation and gaps

The four reviewed snapshots contained 445 Python files: MonitorMe 82, governance 351, platform setup 12, ranked-cache 0. Existing capabilities include decorators, protocols, dependency injection, context management, reference/copy behavior, frame queues, streaming hashing, session reuse, asyncio I/O, sync bridges, locks/semaphores and native subprocess integration. Applied ML includes motion gating, tensor preprocessing, confidence, NMS, vector normalization, model inference, false-positive feedback and evidence grounding. Governance includes data provenance, tenant-aware retrieval, model locks and fixed specialist workflows.

The previous review parsed all Python files and performed four targeted checks only. It did not establish full training, overfitting prevention, statistical leakage controls, full hardware qualification or production readiness. See [I-01](instruction.md#i-01-existing-baseline-and-scope-of-evidence) for actual source paths.

## Quick start — available now

Requires Python 3.10+ and Bash; no GPU, network, package installation or model weights needed for this concept baseline.

```bash
cd portable-ml-training-qualification
bash scripts/run_baseline.sh
```

The command checks documents/requirement coverage, executes synthetic positive and negative checks, and writes `evidence/concept-smoke/report.json`. The report explicitly marks training and target qualification PENDING. Do not use this report as a release approval.

Inspect:

```bash
python3 -m json.tool evidence/concept-smoke/report.json
```

## Repository layout (initial versus planned)

```text
portable-ml-training-qualification/
  instruction.md
  README.md
  Architecture.md
  Validation.md
  configs/acceptance.example.json
  scripts/run_baseline.sh
  scripts/verify_baseline.py
  # planned implementation:
  src/ml_lifecycle/{data,train,models,evaluate,export,runtime,governance}/
  tests/{unit,integration,negative,hardware}/
  configs/{dataset,training,acceptance,devices}.json
  scripts/{prepare_dataset,train,evaluate,export,qualify,release}.sh
  evidence/<run-id>/
  governance/{model-lock,release-manifest,approval}/
```

Only the six documentation/config/automation items plus README are included now. Future commands in Validation are contracts for implementation, not available endpoints.

## Architecture overview

```mermaid
flowchart TD
    D[Data and provenance] --> S[Frozen grouped splits]
    S --> T[Training and ablation]
    T --> V[Validation selection]
    V --> F[Frozen checkpoint]
    F --> E[Independent test]
    E --> X[Export and equivalence]
    X --> H[Target qualification]
    H --> G[Governance and human approval]
    G --> R[Controlled release]
    R --> O[Operator feedback]
    O --> D
```

Full interfaces and diagrams: [Architecture.md](Architecture.md).

## Implementation milestones

| ID | Output | Requirements |
|---|---|---|
| ML-M0 | Baseline and provenance | R01,R03,R19 |
| ML-M1 | Grouped split freeze | R02 |
| ML-M2 | Actual reproducible training | R04 |
| ML-M3 | Regularization and ablation | R05 |
| ML-M4 | Independent test and detection metrics | R06,R14 |
| ML-M5 | Export and numerical equivalence | R07,R08 |
| ML-M6 | CPU/GPU/NPU qualification | R08,R12 |
| ML-M7 | Resource and concurrency stability | R09–R13 |
| ML-M8 | AI and governance integration | R15–R18 |
| ML-M9 | Controlled release and rollback | R19,R20 |

First experiment: a small supervised classifier with baseline vs dropout/weight decay/augmentation/early stopping; detection mode as separate profile. Lab mapping: workstation GPU for training, Jetson GPU for edge inference, FRDM i.MX93 Ethos-U65 for compatible quantized artifacts only. Use CPU reference and adapter interfaces. No model compatibility or performance guarantee before target evidence.

## Validation and governance

Read [Validation.md](Validation.md) for metric formulas, nearest-neighbor duplicate checks, calibration, AP/mAP, numeric tolerances, reproducibility, memory math, timing, concurrency, security and automated verification. All release decisions must use actual executed results, a versioned acceptance policy and signed human approval. Protect final test from tuning and keep secrets/raw private data outside public Git.

## Maintenance

Use a branch per milestone; PRs must cite R/A/V IDs, changes to contracts and traceable evidence. Pin dependencies and record code/dataset/checkpoint digests. Review threshold changes before experiments. Separate synthetic unit tests from hardware evidence. Review and approve the instruction before ML-M0. See [instruction.md](instruction.md) for authority and deadlines. No license selected yet; owner to approve licensing prior to distribution.
