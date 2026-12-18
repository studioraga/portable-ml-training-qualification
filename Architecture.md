# Architecture — Portable ML Training and Qualification

Status: proposed architecture; interfaces are contracts, not implemented services unless explicitly indicated. Source basis and requirements: [instruction.md](instruction.md). Tests: [Validation.md](Validation.md). Getting started: [README.md](README.md).

## 1. Design principles

Separate learning from deterministic qualification; separate control, data and compute planes. Training cannot see the sealed test; inference cannot alter training artifacts; a model or agent cannot grant itself authority. Native runtime/hardware remains responsible for actual execution. Adapter contracts allow different hardware without changing evidence schema. Every stage emits immutable versioned evidence; failure blocks propagation.

## 2. Logical components

| ID | Component | Interface / responsibility | Requirements |
|---|---|---|---|
| A01 | Data registry and feedback | ingest, review, hash, group, classify, license, seal version | R01,R02,R14 |
| A02 | Dataset engine | split, leakage detector, iterator, train-only fitted transforms | R02,R03 |
| A03 | Training engine | config, model, optimizer, epoch, checkpoint, seed | R03,R04,R05 |
| A04 | Evaluation and experiment registry | validation selection, metrics, ablation, independent test, shift set | R05,R06 |
| A05 | Inference contract | preprocess, predict, decode, model session lifecycle | R03,R07,R08,R09,R10,R11 |
| A06 | Device/native adapters | CPU reference, GPU, NPU, native cache / profiler | R08,R09,R12,R13 |
| A07 | Runtime scheduler and gateway | bounded work, synchronous/async bridge, timeouts, locks, policy | R10,R11,R12,R15 |
| A08 | Evidence/feedback/RAG | stored results, feedback, trusted citations, embedding/query authorization | R14,R15,R16 |
| A09 | Governance | lock manifests, specialist/control/assurance, signed approval and release | R17,R18,R20 |
| A10 | Qualification and CI | gates, redaction, reproducibility, fault injection, rollback | R19,R20 |

## 3. End-to-end lifecycle and control gates

```mermaid
flowchart TD
    A01[ A01 Data registry ] --> A02[A02 Freeze and split]
    A02 --> G1{Leakage gate V02}
    G1 -->|Fail| Q[Quarantine and report]
    G1 -->|Pass| A03[A03 Train baseline and ablations]
    A03 --> A04[A04 Validation selection]
    A04 --> F[Freeze checkpoint and threshold]
    F --> E[Independent sealed test]
    E --> G2{Metrics gates V05 V06}
    G2 -->|Fail| Q
    G2 -->|Pass| A05[A05 Export and inference contract]
    A05 --> A06[A06 CPU GPU NPU adapters]
    A06 --> A07[A07 Runtime resource controls]
    A07 --> A08[A08 Evidence registry]
    A08 --> A10[A10 Qualification gates]
    A10 --> G3{All required applicable gates pass}
    G3 -->|No| Q
    G3 -->|Yes| A09[A09 Signed human release approval]
    A09 --> G4{Approval valid}
    G4 -->|No| Q
    G4 -->|Yes| R[Controlled release]
    R --> O[Reviewed operator feedback]
    O --> A01
```

A late test failure is not a license to tune on the same test; record failure, revise training/validation under a new experiment and establish a new independent test/audit set if necessary.

## 4. Data isolation and ML experimental design

```mermaid
flowchart LR
    D[Versioned labelled data] --> G[Group and deduplicate]
    G --> TR[Train groups]
    G --> VA[Validation groups]
    G --> TE[Sealed test groups]
    TR --> TF[Fit transforms on train]
    TF --> B[Baseline and interventions]
    VA --> VS[Validation metric and threshold]
    B --> VS
    VS --> CK[Freeze checkpoint]
    CK --> IT[Independent evaluator]
    TE --> IT
    IT --> EV[Signed metric evidence]
```

Train-only augmentation and fit of normalization/scaler. Validation transforms use frozen train parameters. Test is read-only and accessed by independent role after selection. Partition by capture session, subject, site or time as appropriate. Near-duplicate grouping and metadata leakage review are explicit gates. Split manifest maps record digest, group and label to split; content digests do not establish legal authenticity alone.

## 5. Training and checkpoint sequence

```mermaid
sequenceDiagram
    participant O as Experiment controller
    participant D as Dataset adapter
    participant M as Model and optimizer
    participant V as Validation evaluator
    participant C as Checkpoint store
    O->>D: Load frozen training partition
    loop Epochs until stopping rule
        D->>M: Batch with train-only transform
        M->>M: Forward loss backward optimizer step
        O->>V: Evaluate in eval mode without gradients
        V-->>O: Validation metric and loss
        alt Improvement per frozen criterion
            O->>C: Store checkpoint and digest
        else Patience exhausted
            O->>C: Restore best checkpoint
        end
    end
    O->>C: Freeze selected checkpoint and config
```

Deep learning library adapter defines train/eval mode, loss reduction, optimizer, gradient handling and seeding. Record deterministic exceptions and hardware/library versions; deterministic settings do not guarantee cross-device bitwise identity.

## 6. Interfaces and ownership

Proposed typed Python boundary (pseudocode, not implemented):
```python
from typing import Protocol, Iterable, Any

class Dataset(Protocol):
    def batches(self, split: str, seed: int) -> Iterable[Any]: ...

class TrainBackend(Protocol):
    def train_epoch(self, batches: Iterable[Any]) -> dict: ...
    def evaluate(self, batches: Iterable[Any]) -> dict: ...
    def save_checkpoint(self, path: str) -> str: ...

class InferenceBackend(Protocol):
    def open(self, artifact: str, contract: dict) -> None: ...
    def predict(self, tensor: Any) -> Any: ...
    def close(self) -> None: ...

class Gate(Protocol):
    def verify(self, evidence: dict, policy: dict) -> dict: ...
```

Pydantic at service boundaries, frozen data contracts, Protocols for substitution, dependency injection for clocks and fake device tests; custom decorators for measured timing/audit metadata with wraps. Avoid nested mutable frozen configs. Use generator-based batch streaming and explicit resource context lifetime. All path inputs constrained to run root, hashes validated and artifact signatures checked.

## 7. Runtime concurrency and native integration

```mermaid
flowchart LR
    API[API or MCP async input] --> Q[Bounded queue and admission]
    Q --> W[Device-owned worker]
    W --> S[Reusable model session]
    S --> C[CPU reference]
    S --> G[GPU adapter]
    S --> N[NPU adapter]
    W --> E[Evidence writer]
    E --> DB[(SQLite or evidence store)]
    STOP[Cooperative stop] --> Q
    STOP --> W
```

- One owner per physical accelerator (default 1 active job; configurable for qualified hardware). Process-wide queue and cross-process lease or service-owned device; semaphore alone within one event loop is insufficient.
- Async I/O for remote calls; synchronous ordered capture and training kernels may execute in isolated worker. Avoid join on event-loop thread; bridge only at explicit sync boundary. Cancellation propagates and releases all resources.
- Use RLock for shared reentrant DB access, ordinary Lock for atomic state/rate counters, Event for stop, timeout and bounded queues. TTL/cap on buckets. Avoid deadlocks through documented lock order.
- Native adapters via stable typed bindings or subprocess argument lists, validated JSON, bounded stdout/stderr, timeout and termination. Pure Python CPU operations do not obtain multicore bytecode parallelism merely by adding threads under conventional GIL.
- Frame buffering bound by count, bytes, age; data copy only for ownership, queue drop/reject logged; chunked hashing; persistent sessions; explicit close; track Python heap, RSS, GPU VRAM, target CMA/thermal independently.
- Device profiles identify actual model format, operators, datatype, inputs/outputs, compiler/runtime, CPU fallback and dispatch trace. Ethos-U Vela artifact requires custom operator delegate/runtime; compare original uncompiled CPU model and calibrated quantized contract, not ordinary CPU execution of converted custom op.

## 8. Feedback, retrieval and evidence grounding

```mermaid
flowchart TD
    IN[Inference prediction] --> EV[Digest-bound event evidence]
    EV --> OP[Human review FP and FN]
    OP --> ST[Review deduplicate label and version]
    ST --> DATA[Future training dataset]
    EV --> AUTH[Pre-retrieval authorization]
    AUTH --> IDX[(Tenant-scoped vector index)]
    IDX --> LLM[Bounded LLM or VLM proposal]
    LLM --> FG{Structured validation and fact guard}
    FG -->|Accept| OUT[Evidence-linked summary]
    FG -->|Reject| FALL[Deterministic fallback or rejection]
```

No unrestricted vector retrieval; query adapter must enforce tenant and classification before search. Embed only approved data, store source/chunk/model digest and permitted metadata. Validate summaries with trusted event IDs, policy and schema. Feedback is not automatic retraining. FactGuard is a heuristic; semantic evaluation required separately.

## 9. Governance and release

```mermaid
stateDiagram-v2
    [*] --> Draft
    Draft --> Qualified: Required gates passed
    Draft --> Blocked: Failed or missing evidence
    Qualified --> PendingApproval: Freeze release manifest
    PendingApproval --> Approved: Verify human signature
    PendingApproval --> Blocked: Reject or invalid decision
    Approved --> Released: Controlled deployment
    Released --> RolledBack: Regression or incident
    Blocked --> Draft: New revision
    RolledBack --> Draft: New revision
```

Specialists risk/threat/privacy run in fixed sequence, supervisor validates handoff digests, control synthesizes, assurance reviews and human approves. Budgets cap steps/tools/signals/output. Manifest includes dataset, code, dependency lock, seed, config, checkpoint, converted model and test reports; sign exact manifest digest with reviewer identity, expiry and replay prevention. Deploy only approved bytes; rollback to prior qualified model. Never store private signing keys in repository.

## 10. Artifact and deployment mapping

| Artifact | Producer | Consumer |
|---|---|---|
| dataset-manifest and split-manifest | A01,A02 | A03,A04,A09 |
| epoch-log and checkpoint | A03 | A04,A05 |
| metrics and frozen selection | A04 | A05,A09 |
| artifact/contract and equivalence | A05,A06 | A07,A10 |
| traces, resource logs, negative tests | A06,A07,A10 | A09 |
| operator feedback and summaries | A08 | A01,A09 |
| release manifest and approval | A09 | deployment controller |

Workstation baseline CPU/GPU, edge GPU and NPU profiles independent. Evidence store is immutable run directory; DB/index can be rebuilt from authorized source. JSON/JSONL contracts use explicit version, units and SHA-256. All private data, credentials, approvals and device access require authorized local environment.

## 11. Mermaid maintenance

Use GitHub-native fenced mermaid blocks, conservative flowchart/sequenceDiagram/stateDiagram-v2 syntax, stable IDs and quoted text when needed. Avoid external styles, scripts, HTML labels and plugin-specific extensions. Review rendering in GitHub PR before merging. Reference: [GitHub Docs — Creating diagrams](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-diagrams). Static fence/link checks do not prove full rendering.
