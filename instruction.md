# Instruction — Portable Model Training and Qualification Lifecycle

Version: 0.1.0-concept | Status: DRAFT — human review required | Owner: Studioraga Labs (proposed)

## I-00. Purpose and authority

Build an original, portable, hardware-aware ML lifecycle that complements the existing Agentic Embedded Systems Platform. The platform must make training, generalization, inference, numerical equivalence, resource behavior and release decisions reproducible and auditable. AI may propose experiments; deterministic code validates evidence; human approvers retain release authority. No autonomous model promotion, uncontrolled hardware side effects or fabricated PASS results.

This is a concept specification, not an assertion that training already exists. The human owner must review, edit and approve the requirements, deadlines, data permissions, risk-specific thresholds and release policy before using it as an authoritative task instruction. If a governing task requires independent human authorship, use this as a review outline rather than copying it as the human-authored specification.

Normative terms: MUST = mandatory, SHOULD = preferred, MAY = optional. All proposed thresholds in [configs/acceptance.example.json](configs/acceptance.example.json) are lab defaults pending owner approval; they are not production claims.

Companion documents: [README](README.md), [Architecture](Architecture.md), [Validation](Validation.md). Requirement IDs below remain stable across revisions. Every implementation PR MUST reference its requirement, architecture component, validation gate, evidence and milestone.

## I-01. Existing baseline and scope of evidence

The previous source assessment parsed 445 Python files across four supplied snapshots (MonitorMe 82, Portable Agentic AI Governance M29 351, AI Platform Setup V3 12, RC Program 0); 207 decorated definitions and 19 async function definitions. Four targeted probes passed: eight-thread rate limit (10/100 allowed), cross-tenant rejection, synthetic NMS, evidence-absence/unsupported-claim guard. This was not full suite, live model, accelerator or native benchmark qualification.

| Snapshot | Existing capability to preserve | Source evidence (relative to original snapshot) |
|---|---|---|
| MonitorMe 4a0ceb48 | Decorators, inference, camera, memory, async, governance | `monitor_me/mcp_gateway.py:40–80,195–289`; `mcp_client.py:152–182,227–310`; `local_capture.py:196–255,452–474,675–681`; `object_capture_watcher.py:241–257,268–337,440–441`; `db.py:22–37`; `hash_utils.py:7–12`; `yolo_onnx.py:61–273`; `assistant_summary.py:51–90`; `fact_guard.py:35–64`; `tracker_tools.py:6–17`; `non_llm_gpu_lab.py:654–678`; `scripts/mcp/monitorme_model_gateway.py:42–107` |
| Portable Agentic AI Governance M29 | Approval, fixed topology, provenance, retrieval, model locks, budgets | Under `src/portable_ai_governance/`: `kernel/budgets.py:7–22`; `security/rate_limit.py:14–37`; `multi_agent/workflow.py:13–49`; `ai_security/provenance.py:4–16`; `retrieval.py:10–22`; `embeddings.py:5–18`; `model_governance.py:5–16`; `evaluation.py:4–14` |
| AI Platform Setup V3 | FastAPI/Pydantic, vector persistence and numerical reference | `labs/python-api/platform_demo.py:7–18`; `scripts/verify_qdrant_persistence.py:9–32`; Redis/Compose verification scripts |
| RC Program Stage 28 | Native stable pool, hash/AVL/lazy/indexed heap, benchmark design | `cmp_alternative/ranked_cached_cmp_alternative_stage28.c:520–582`; `ranked_cache.c:1086–1118` |

Training-time regularization, independent data partitioning, backpropagation, custom training, statistical leakage tests, loss monitoring, GC tuning and custom CPython allocator were not evidenced. Security leakage controls are not statistical leakage controls. Model inference confidence/NMS, feedback and FactGuard are not overfitting prevention. Preserve this distinction in README, reports and interviews.

## I-02. Platform boundaries and exemplar workload

Start with a small, original supervised image classifier on legally obtained or synthetic labelled data. Provide binary/multiclass classification first; object detection is a separate qualification profile (boxes, IoU, mAP, NMS). Demonstrate a deliberately overfit-capable baseline versus regularized candidate on identical data. Generalize adapters rather than claim all models run everywhere.

Reference lab profile: GPU workstation (training/reference), Jetson-class GPU edge (inference), accelerator-enabled MCU/SoC (compatible quantized model only). Node1 RTX 5060 Ti, Node2 Jetson Orin Nano and FRDM i.MX93 Ethos-U65 are example local mappings, not mandatory vendor dependencies. NPU compiler/operator coverage and firmware/runtime validation are independently gated; no universal ONNX-to-NPU guarantee. CPU is reference path, not always bit-exact for quantized accelerators.

## I-03. Functional and nonfunctional requirements

| ID | Requirement / rationale | Architecture | Validation |
|---|---|---|---|
| R01 | Document every data record's source, consent/license, tenant, classification, label provenance, group, time, SHA-256; deny unknown/unauthorized data. | A01 | V01 |
| R02 | Freeze disjoint group-aware train/validation/test partitions before fitting; reject cross-split exact duplicates and investigate near duplicates; fit transforms on train only. Seal final test until selection is frozen. | A01,A02 | V02 |
| R03 | Implement dataset iterator/batches, typed Protocols, dataclass configs, dependency injection, factories, static helpers, decorators with metadata preservation, Pydantic API validation. No custom decorator merely for decoration. | A02,A03,A05 | V03 |
| R04 | Implement actual forward, loss, optimizer zero-grad/backward/step, train/eval modes; checkpoints, seeds, dependency versions, model/data hashes. | A03 | V04 |
| R05 | Compare unregularized baseline against dropout, L2/weight decay, train-only augmentation, early stopping, optional LR scheduling and grouped CV; no test-driven tuning. Record ablations and paired seeds. | A03,A04 | V05 |
| R06 | Evaluate unseen labels using confusion, precision, recall, F1, accuracy, per-class support, macro/micro averages; detection mode uses one-to-one matching/AP/mAP and NMS. Calibrate threshold on validation, freeze prior to test. | A04 | V06 |
| R07 | Implement image preprocessing (letterbox for detection, RGB, dtype, normalization, NCHW), safe output parsing, finite checks, coordinate inverse, canonical class mapping and bounded candidates. Motion gating measured independently for missed stationary events. | A05 | V07 |
| R08 | Export approved checkpoint to ONNX and/or target artifact, preserve preprocessing/labels/quantization contract; compare scalar/CPU reference against exported and target outputs; prove actual accelerator dispatch. | A05,A06 | V08 |
| R09 | Bound frame queues by count AND bytes/time, reuse inference sessions, avoid unnecessary copies, use chunked hashing, context managers and finally cleanup on success/failure. Measure RSS and device allocations; distinguish interpreter vs native memory. | A05,A06 | V09 |
| R10 | Use synchronous deterministic execution for capture and training steps; async HTTP for I/O; avoid blocking async loops; controlled sync-to-async adapters; cancellation, timeout and cleanup. | A05,A07 | V10 |
| R11 | Define resource ownership; per-device concurrency cap, scoped locks/RLock, event-driven shutdown, queue backpressure and rate limiting with finite key retention. Test thread safety and multi-process exclusivity separately. | A05,A07 | V11 |
| R12 | Delegate native CPU/GPU compute through adapters; subprocess timeouts, bounded logging, validated return codes, no shell injection; distinguish GIL from hardware parallelism; document process vs thread choice. | A06,A07 | V12 |
| R13 | Benchmark stable pools, linear/hash/AVL/lazy/indexed heap alternatives where cache is justified; compare measured p50/p95/p99, occupancy, allocations and scaling against reference. No claims from complexity only. | A06 | V13 |
| R14 | Capture operator-labelled false positives AND false negatives; review and deduplicate before future dataset versioning, never auto-retrain/promote. | A01,A08 | V14 |
| R15 | Implement evidence-grounded summaries, bounded media/token requests, structured output validation, trusted citations and deterministic fallback; separately test semantic hallucinations and unsupported claims. | A07,A08 | V15 |
| R16 | Enforce pre-retrieval tenant/classification/role checks in actual query integration; provenance, embedding dimension/model/chunk digest, metadata policy; test vector normalization and persistence. | A08 | V16 |
| R17 | Bind model, dataset, preprocessing, compiler, environment, evaluation, release manifest by digest; signed approval and replay protection; no direct promotion by agent. | A09 | V17 |
| R18 | Fixed workflow specialist/control/assurance ordering and budgets; no unapproved tool execution; append-only evidence, bounded output and traceable human decisions. | A09 | V18 |
| R19 | Build milestone-based CI/qualification, positive/negative tests, fail closed on missing evidence, separate synthetic from live; PASS/FAIL/PENDING/NOT_APPLICABLE defined. | A10 | V19 |
| R20 | Document portability, threat model, privacy, supply chain, resource ceilings, rollback; production gate remains pending until measured on target and independent approval. | A09,A10 | V20 |

## I-04. Python implementation rules

- Route/MCP decorators register interfaces; dataclasses define typed configs and evidence; frozen is shallow, use immutable nested types where needed. A custom timing decorator MUST preserve signatures/metadata via functools.wraps and distinguish sync/async. Use property for meaningful derived fields and classmethod for config factories; staticmethod for pure calculations.
- Protocol-based dataset, model and device adapters; inject clocks, frame sources, storage and fake inference for deterministic tests. Prefer composition to inheritance.
- Iterators/generator expressions for lazy processing; avoid building complete datasets in memory. Use explicit with/async with, AsyncExitStack when needed, exception chaining and finally. No blanket BaseException swallowing; preserve cancellation and original failures.
- Explicit memory contract: raw queue budget N*W*H*C*B; per-device model, activations, temporary tensors, runtime and KV cache tracked separately; queue admission must honor limits. Reuse sessions; buffer copies only when ownership demands. Use tracemalloc for Python heap and RSS/native/GPU telemetry separately; GC experiments optional and measured, not a claimed baseline capability.
- Sync vs async: CPU-bound pure Python under conventional GIL requires a suitable process/native strategy, not more threads by default. Async network calls do not accelerate model compute. Do not block an existing event loop with thread.join; use async API/await or an explicit worker boundary.
- Protect read-modify-write operations, document lock ordering and multi-process ownership. Rate-limit buckets must expire or be capped; per-backend semaphore alone is not exclusive physical-device ownership. Bound worker queue and reject/cancel according to policy.

## I-05. Dataset and ML experiment contract

Each run MUST archive dataset version, per-record manifest, group/split, label mapping, data transformations, config, code revision, environment and hardware, seed, optimizer, scheduler, epoch, losses, metrics, checkpoint digest and elapsed time. Define training loss reduction and metric averaging before comparison. Dataset group is the source capture/session/person/site (as appropriate), not a random frame ID; correlated adjacent frames from same session must not straddle splits. Record temporal split when deployment distribution is temporal. Check hash collisions/duplicate IDs, near duplicates and label quality. Preserve an independently labelled, frozen test dataset; reserve a separate audit/shift set if repeated releases would overfit the test set.

Experiment pairs: E0 no regularization baseline; E1 dropout; E2 weight decay (explicit distinction between L2 penalty and decoupled AdamW); E3 augmentation on training only; E4 early stopping and best validation checkpoint; E5 selected combined candidate; E6 grouped CV if useful; E7 distribution-shift/negative example evaluation; E8 export and target numerical equivalence. Compare identical partitions and paired seeds, report individual scores plus mean/std; do not choose based on test set. Specify primary metric, minimum practically meaningful improvement and tolerances before runs. If improvement is absent, report honestly and do not claim overfitting solved.

## I-06. Milestones and output contracts

| Milestone | Output | Exit evidence | Owner gate |
|---|---|---|---|
| ML-M0 | Engineering baseline / data provenance | source/config/manifest inventory | Owner approves scope and data license |
| ML-M1 | Frozen grouped splits | duplicate and leakage checks, split hashes | Data steward |
| ML-M2 | Baseline training | reproducible loss logs/checkpoint | ML engineer |
| ML-M3 | Controlled interventions | ablation table, best validation epoch, seeds | ML reviewer |
| ML-M4 | Independent evaluation | sealed test results, per-class metrics, limitations | Independent reviewer |
| ML-M5 | Model export | ONNX/artifact, CPU reference equivalence | Runtime reviewer |
| ML-M6 | Deployment profiles | device/compiler identity and actual dispatch, accuracy | Hardware reviewer |
| ML-M7 | Runtime robustness | resource/time/concurrency/negative tests | Systems reviewer |
| ML-M8 | Signed governance | digest-bound result manifest, signed approval | Authorized human |
| ML-M9 | Controlled release | deployment, rollback, release manifest, monitoring | Release owner |

Suggested timeline for a first CPU/GPU classifier qualification: weeks 1–2 M0–M1, weeks 3–4 M2–M3, week 5 M4, week 6 M5, weeks 7–8 M6–M7, weeks 9–10 M8–M9. This is an estimate; owner must set actual deadlines, hardware availability, responsibilities and thresholds before approving. NPU qualification may require separate schedule.

## I-07. Evidence contract and release policy

Use run-specific immutable `evidence/<run-id>/` with manifest.json, dataset-manifest.json, split-manifest.json, config.json, environment.json, metrics.json, epoch-log.jsonl, model/checkpoint files, comparison.json, resource.jsonl, tests.json, release-manifest.json, approval signature. All times UTC ISO-8601; durations monotonic; byte units explicit; seed values integer; results finite numeric; SHA-256 lowercase hex of bytes. Never store secrets or raw personally identifiable evidence in public Git; publish sanitized aggregate results and digests only.

PASS requires actual executed, independently checked evidence satisfying named threshold with units. FAIL = measured violation or invalid evidence; PENDING = missing/incomplete or unexecuted gate; NOT_APPLICABLE requires reason and authorized scope approval. A synthetic smoke PASS is never production PASS. A missing gate blocks promotion. Record actual exit codes, failure causes and remediation without overwriting previous evidence. Release requires all required applicable gates and signed human decision bound to exact release manifest and policy version; defined rollback restores prior qualified artifact.

## I-08. Documentation and governance

README explains scope, baseline vs planned work, setup, examples, repository layout, milestones, evidence and known gaps. Architecture describes control/data/compute paths with Mermaid fenced blocks and requirement IDs. Validation is authoritative for formulas, input units, methods, tolerances, commands, expected evidence and negative tests. Update all four on scope changes; CI checks links and requirement-to-gate traceability. Commit source and docs together; no unreviewed thresholds. Reference original snapshots by path and pin actual revision/tar digest at M0.

Out of scope until separately approved: foundation-model pretraining, production certification, automatic personalization/retraining, actual third-party cloud provisioning, unverified hardware execution, unauthorized data ingestion. See [Validation](Validation.md) for staged automation and the baseline verifier's explicit limits.

## I-09. Owner review checklist

- [ ] Scope, model family, label ontology, data rights and partitions approved.
- [ ] Per-gate thresholds, devices, deadlines and independent reviewer named.
- [ ] Evidence path, retention, redaction, security and rollback reviewed.
- [ ] Test isolation and human approval policy confirmed.
- [ ] README, Architecture and Validation traceability reviewed.
- [ ] Concept approved; implementation begins at ML-M0 only.
