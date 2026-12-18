# Validation — Portable ML Training and Qualification

Status: concept specification. [Instruction](instruction.md) defines requirements R01–R20; [Architecture](Architecture.md) components A01–A10; [README](README.md) describes available setup. This document defines gates V01–V20, mathematical references and automation. The baseline scripts included now run synthetic checks only. Proposed thresholds must be approved by the owner before real experiments; no synthetic result is a qualified model or release.

## 1. Test and evidence protocol

Use separate unit, integration, independent dataset, hardware and release levels. Set acceptance policy before experiments; store its digest; never modify threshold after looking at the test. Every gate records ID, status, execution mode, timestamp, code/config/input/output SHA-256, device, command, exit code, measured value, units, threshold, uncertainty and reviewer. Missing evidence => PENDING; invalid evidence or measured violation => FAIL; NOT_APPLICABLE requires signed scope disposition. Production requires PASS on every applicable required gate, actual target execution and signed approval.

Proposed first lab defaults in [acceptance.example.json](configs/acceptance.example.json) (not actual results): zero exact cross-split duplicates/group overlap; at least 3 paired training seeds; fixed split 70/15/15 by group approximately; patience 5; minimum validation loss improvement 0.001; proposed validation macro-F1 >= 0.80, test macro-F1 >= 0.75, generalization loss gap <= 0.10 (same loss reduction and clean unaugmented train evaluation); CPU FP32 equivalence atol 1e-5, rtol 1e-4; quantized tolerance separately set after error-budget study without final-test tuning. These are illustrative feasibility choices, not universal thresholds. Confirm data complexity, class balance, application risk, sample size, and hardware ceilings; preregister all values and evaluation rules. For resource qualification, propose sample interval 1s, extended run 3600s, no OOM/unexpected crash, cap per-device concurrency at 1 until qualified, track p95/p99 and thermal/CMA limits separately from safety policies. Explicit device-profile budget approval required before hardware run.

## 2. V01 — Provenance and data integrity (R01, A01, ML-M0)

Record ID, source, SHA-256 of bytes, label/annotation version, group, tenant, classification, consent/license, collected_at and owner. Reject missing fields, duplicate IDs, unauthorized classification and bytes not matching digest. For file of length B and chunk size c=1048576 bytes, incremental hash input is O(B) time and bounded O(c) buffer (plus implementation overhead). Recompute digest from actual file rather than checking hex length only.

Evidence: dataset-manifest.json + authorization records + file hash report; negative tests mutate a byte, remove license, duplicate ID and introduce unapproved tenant. Expected: FAIL. For pseudonymization avoid storing private subject IDs directly in public Git.

## 3. V02 — Statistical leakage and split independence (R02, A01/A02, ML-M1)

For record content hash sets H, groups G, and splits train T, validation V, test E:

$$
H_T\cap H_V=H_T\cap H_E=H_V\cap H_E=\varnothing
$$

$$
G_T\cap G_V=G_T\cap G_E=G_V\cap G_E=\varnothing
$$

For image similarity one may use perceptual hashes with Hamming distance
$$d_H(a,b)=\sum_i \mathbf{1}[a_i\ne b_i]$$
or normalized embedding cosine similarity:
$$s(u,v)=\frac{u\cdot v}{\|u\|_2\|v\|_2}.$$
Investigate cross-split near-neighbors using predeclared thresholds with manual review; no universal Hamming threshold. Group before splitting and retain near-duplicate/transitive clusters together. For time-dependent data use chronological group boundaries; never randomize adjacent frames across sets. Test fit/scaler sees only train IDs, and transformations with train-only augmentation never modify validation/test bytes. Verify reasonable class/group counts and rare-class support; insufficient support is PENDING or FAIL by policy, never silently ignore. Split ratios approximate when groups cannot divide exactly.

Negative: same digest with different ID, same group different records, near-duplicate across split, future information in features, fitted transform using test IDs. Evidence: split manifest/digest, overlap report, annotation audit, transform fit provenance and signed test seal. Test is not for threshold calibration.

## 4. V03 — Python contracts and resource semantics (R03, A02/A03/A05)

Unit tests: decorated route registration, invalid model config rejected; custom decorator preserves __name__, __wrapped__ and exception behavior for sync/async; frozen nested values cannot mutate policy; Protocol substitution for fake model; iterator exhaustion; context cleanup on error/cancel; dependency injected deterministic clock; mutable buffer reference vs independent copy. Test generator laziness with bounded memory on N items; generator expressions are not proof all data access streams. Pydantic malformed payload returns appropriate client error. Static type check optional tool pinned at M0. Tests include exceptions and resource handling; AST parsing is syntax only.

## 5. V04 — Training and reproducibility (R04, A03, ML-M2)

For multiclass logits z, probabilities:
$$p_k=\frac{e^{z_k-\max_j z_j}}{\sum_j e^{z_j-\max_l z_l}}$$
Cross-entropy for N labelled examples:
$$L_{CE}=-\frac1N\sum_{i=1}^N\log p_{i,y_i}.$$
Binary alternative BCE (use stable logits formulation in code):
$$L_{BCE}=-\frac1N\sum_i [y_i\log p_i+(1-y_i)\log(1-p_i)].$$
Gradient descent example:
$$\theta_{t+1}=\theta_t-\eta_t\nabla_\theta L_t.$$
For Adam, use bias-corrected first and second moments:
$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$$
$$\hat m_t=m_t/(1-\beta_1^t),\quad \hat v_t=v_t/(1-\beta_2^t),\quad \theta_{t+1}=\theta_t-\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon).$$
Machine training loop must actually call optimizer.zero_grad, forward, loss, backward, optimizer.step; check nonzero finite parameter change and gradients for expected trainable parameters. Evaluation runs eval mode and no gradients. Set Python, NumPy, framework, accelerator seeds and deterministic options; record versions and non-deterministic ops. Compare repeated same-seed runs on same environment using explicit tolerances, not promise cross-hardware bitwise identity. Save best and last checkpoint including optimizer/scheduler/random state where resume required. Verify resume vs uninterrupted within tolerance. Reject NaN/Inf, missing checkpoint or mismatched digest. Evidence epoch-log.jsonl, learning curve, environment, hashes, replay report.

## 6. V05 — Overfitting prevention and ablations (R05, A03/A04, ML-M3)

Use the same group splits, preprocessing, seeds, model family, compute budget and primary metric; compare E0 baseline, E1 dropout, E2 weight decay, E3 augmentation, E4 early stopping, E5 combined, E6 grouped CV (optional). Include validation loss and clean training evaluation at identical checkpoint with regularization penalty excluded for comparability. Report all runs, not only best seed.

Generalization loss gap:
$$G=L_{val}-L_{train,clean}.$$
L2 regularized objective:
$$J(\theta)=L_{CE}(\theta)+\frac{\lambda}{2}\|\theta\|_2^2,$$
gradient addition $\lambda\theta$. Decoupled AdamW weight decay is applied separately from gradient moments:
$$\theta_{t+1}=(1-\eta_t\lambda)\theta_t-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$
L1 alternative:
$$J=L_{CE}+\lambda\sum_j|\theta_j|.$$
Inverted dropout (train only), keep probability q:
$$m_j\sim\mathrm{Bernoulli}(q),\qquad \tilde h_j=m_jh_j/q.$$
During eval dropout disabled. Train-only augmentation samples transform a from predefined distribution: $L_{aug}=\mathbb E_{(x,y),a}[\ell(f_\theta(a(x)),y)]$ (label preserved or box transformed accordingly). Early stopping minimizes validation loss: improve if $L_e<L_{best}-\delta$, reset patience else increment; after patience p stop, restore best qualifying checkpoint. Freeze selection before test. Schedule example cosine:
$$\eta_t=\eta_{min}+\tfrac12(\eta_{max}-\eta_{min})(1+\cos(\pi t/T)).$$
Grouped k-fold CV uses validation within train/development folds; independent test stays sealed. 
$$\bar m=\frac1n\sum_i m_i,\qquad s=\sqrt{\frac{\sum_i(m_i-\bar m)^2}{n-1}}.$$
Pair candidate/baseline by seed, report $\Delta_i=m_{cand,i}-m_{base,i}$ and effect size/CI where justified (small n uncertain; bootstrap groups for dependent observations). Example 95% bootstrap percentile CI uses 2.5/97.5 percentiles of resampled group metrics/differences. Preregister minimum effect and accuracy/gap thresholds; if intervention yields no improvement, document result; do not assert success solely from gap reduction (underfitting can also reduce gap). Negative: dropout active in eval, augmentation applied to test, test-driven checkpoint selection, manipulated epoch logs, checkpoint mismatch. Evidence per-seed ablations/curves/selected checkpoint and justification.

## 7. V06 — Classification, detection and threshold calibration (R06, A04, ML-M4)

Binary metrics:
$$P=TP/(TP+FP),\quad R=TP/(TP+FN),\quad F_1=2TP/(2TP+FP+FN),\quad Acc=(TP+TN)/(TP+TN+FP+FN).$$
$$Specificity=TN/(TN+FP),\quad FPR=FP/(FP+TN),\quad FNR=FN/(FN+TP).$$
Undefined denominators -> report undefined with support; for required classes fail/hold if insufficient labeled data. Multiclass evaluate one-vs-rest per class, macro averages across predeclared classes, micro aggregation of counts; weighted average by support. Include confusion matrix, per-class support, calibration and slices by site/time/lighting/device. 
Brier binary calibration:
$$BS=\frac1N\sum_i(p_i-y_i)^2.$$
Expected calibration error with fixed bins:
$$ECE=\sum_b \frac{|B_b|}{N}|acc(B_b)-conf(B_b)|.$$
Calibrate confidence threshold on validation (maximize F1 or cost-constrained recall); freeze before independent test. Provide precision-recall curve. For detection:
$$IoU(A,B)=\frac{|A\cap B|}{|A|+|B|-|A\cap B|}.$$
At each IoU threshold, sort predictions by confidence, one-to-one match same image/class ground truth; duplicates are FP; unmatched ground truths FN. AP = area under interpolated precision-recall curve (declare interpolation convention, e.g. COCO 101-point sampling); mAP averaged across predeclared classes, and for COCO-style across IoU 0.50:0.05:0.95. State handling crowd/ignore cases and classes without support. TN is not generally defined for bounding-box detection. Evaluate model NMS separately from matching IoU. Negative: duplicate match, mislabeled class, no predictions, no ground truth; threshold change after freeze. Test set access logged and independently run; confidence intervals bootstrap by group, not individual correlated frames. Evidence metrics JSON, confusion matrix, PR plot, class support, shift-set report; no metrics fabricated.

## 8. V07 — Image preprocessing, motion, NMS (R07, A05)

Letterbox gain $s=\min(W_m/W,H_m/H)$; resize to rounded $(Ws,Hs)$; padding based on actual integer offsets. Inverse coordinates $x=(x_m-p_x)/s$, $y=(y_m-p_y)/s$, clip to original image, normalize by W/H. Preserve exact rounding convention. BGR->RGB; uint8 mapped to float32 by $x/255$ for model contract, transpose HWC->CHW and batch NCHW. Validate shape, dtype, channel order, finite values and contiguous buffer if runtime requires. Include golden RGB pixels and odd padding sizes. Quantized input differs, see V08.

Motion gate: Gaussian blur, $D_t=|I_t-I_{t-1}|$; $B_t=1[D_t>\tau]$, morphological dilation; score $100\sum B_t/(WH)$. Test stationary/slow object, noise, camera shift, lighting. Measure recall and invocation reduction against ungated reference; gate only when application minimum recall satisfied.
Class selection $\arg\max_k s_k$, finite score >= conf threshold; sort descending, same canonical label suppressed if IoU > NMS threshold; preserve different class; bounded top K. Test overlapping boxes, malformed output layouts, NaN, degenerate boxes, class mapping, zero candidates. NMS and confidence do not prevent training overfit.

## 9. V08 — Export, quantization and numerical equivalence (R08, A05/A06, ML-M5/M6)

Freeze checkpoint, export artifact, compare input/output metadata and preprocessing. Compare paired outputs for each input element:
$$|y_i-\hat y_i|\le atol+rtol|y_i|.$$
$$MAE=\frac1N\sum_i|y_i-\hat y_i|,\quad RMSE=\sqrt{\frac1N\sum_i(y_i-\hat y_i)^2},\quad E_{max}=\max_i|y_i-\hat y_i|.$$
Also compare top-1 agreement, class-specific recall, detection IoU/mAP and latency; no NaN/Inf. Tolerance above is FP32 example, not universal. Quantization affine contract:
$$q=\mathrm{clip}(\mathrm{round}(x/s)+z,q_{min},q_{max}),\qquad \hat x=s(q-z).$$
Accumulator example $a=\sum_j(q_{x,j}-z_x)(q_{w,j}-z_w)+q_b$ and requantization $q_y=clip(round(a\,s_xs_w/s_y)+z_y)$; actual runtime rounding, saturation, scale per channel, bias and overflow behavior must match contract. Compare scalar reference, original CPU model, CPU optimized implementation, compiled accelerator output. For Ethos-U use compatible quantized TFLite/Vela/custom operation implementation and independently verify operator placement/driver/firmware; no silent CPU fallback. Define representative calibration split independent of test, allowed error budget, compiler flags and operator map. Validate actual execution trace, failed/missing delegate negative test, repeated same input, output digest if bitwise expected, otherwise tolerances; thermal and runtime stability separately. Lab production pending until real hardware evidence.

## 10. V09 — Memory management (R09, A05/A06, ML-M7)

Raw queue $M=NWHCB$ bytes, oldest evicted by count/age/byte limits. 8*1920*1080*3=49,766,400 bytes=47.46 MiB. Peak memory = measured sum/overlap of weights, activations, buffers, Python heap, native runtime, device allocations; do not add RSS and VRAM as if same space without reporting separately. Approximate training weights + gradients + optimizer state (FP32 Adam often 4+4+8 bytes per parameter, excluding copies/activations), not a fixed guarantee. 
$$growth_{RSS}=(RSS_{end}-RSS_{start})/\Delta t.$$
Warmup then measure p50/p95/peak RSS, tracemalloc heap, GPU allocator reserved/allocated, CMA and temperature for target. Check against approved ceiling and slope with sampling uncertainty. Timed deque alone insufficient; validate hard caps, bounded JSON/media including base64 overhead $4\lceil n/3\rceil$. Copy ownership mutation test, file hash reference, session reuse load count, resource release on timeout/failure. Long run 3600s proposed; log resource.csv/jsonl and events. A memory leak cannot be ruled out by a single short sample. GC/tracemalloc profiling are new experiments.

## 11. V10/V11 — Sync, async and concurrency (R10/R11, A05/A07)

V10: compare ordered synchronous vs asynchronous network waits with fake bounded delay; report wall latency and loop heartbeat drift; cancellation/timeout and context close. For N independent equal I/O tasks with cap c, ideal wait approximately $\lceil N/c\rceil t$ plus overhead; not a GPU speedup prediction. Reject event-loop blocking thread.join; use true async bridge or worker boundary. Check exception propagation.
V11: lock-protected read-modify-write, RLock nested use, DB concurrency/WAL, event shutdown and deadlines; rate-limit 100 requests/8 threads/limit 10 -> exactly 10 accepted in same fixed window. Under physical device concurrency cap c, observe $\max_t active(t)\le c$; separate process competition test; ensure queue capacity and overload rejection, expiry of rate-limit keys, no deadlocks/cancellation leaks. Measure admitted/completed/rejected counts, p95/p99, monotonic timestamps. Test duplicate backend aliases and independent process bypass. Synthetic simulator not evidence of target exclusivity.

## 12. V12/V13 — Native compute, caching and scaling (R12/R13, A06/A07)

V12: run actual CPU/GPU native adapter and compare mathematical reference; timeout, malformed JSON, nonzero exit, oversized output, wrong provider. Record process ID, executable hash, compiler/runtime, command, profiler evidence and returncode. Use list argv, no shell interpolation. Distinguish thread/GIL and subprocess isolation.
V13: compare ranked-cache linear search O(N), hash expected O(1), AVL/indexed heap update O(log N), lazy heap stale entries and memory growth; fixed preallocated pool operations O(1) free-index stack. Run same seeded workloads, hit/miss patterns/capacities, warm-up, timed iterations (instrumentation cost separately), duplicate keys, rank increase/decrease/ties, stale identifiers, pool exhaustion and invariant checks.
$$hit\ rate=hits/accesses,\quad throughput=operations/seconds,\quad speedup=T_{reference}/T_{candidate}.$$
Latency nearest-rank $p_q=x_{\lceil qn\rceil}$ for sorted samples, q in (0,1]. Report actual p50/p95/p99, resident bytes, allocation count and worst-case assumptions. Do not infer measured speedup from asymptotics.

## 13. V14/V15/V16 — Feedback, grounding and security (R14–R16, A01/A07/A08)

V14: reviewed annotations record event, operator, reason, label/annotation version, TP/FP/FN audit; label disagreement tracked, review decision, unique digest/group; only new dataset version after approval; do not inject test observations into training while claiming same test independent.
V15: maximum request/response bytes, frame/token budgets, schema, provenance of event IDs, unsupported identity/intent/claims, deterministic fallback and rejection. Measure hallucination rate = unsupported claims / audited claims (denominator explicit), coverage and false-rejection rate. Rule-based guard cannot guarantee semantic truth; independent human-labelled adversarial set. Negative: wrong event ID, missing evidence, invalid JSON, timeout, untrusted model-authored citation.
V16: pre-query cross-tenant/clearance/role deny, not merely postfilter; test actual storage/query adapter. Embedding policy checks (dimension, permitted source, model/chunk digest). Vector normalization $\hat v=v/\|v\|_2$ nonzero finite norm, cosine $u\cdot v/(\|u\|\|v\|)$. For (0.1,0.2,0.3) expected approx (0.267261,0.534522,0.801784), atol 1e-5 as illustrative reference; unit norm and payload persist after restart; reject unauthorized query and malformed vector. Test missing tenant metadata, role, unknown classification, restricted embedding, zero vector. Distinguish security disclosure from statistical data leakage.

## 14. V17/V18/V19/V20 — Governance and release (R17–R20, A09/A10)

V17: hash actual dataset/code/preprocessing/config/environment/checkpoint/export/evaluation artifacts; verify release manifest bytes and signature, reviewer authorization, approval expiry, anti-replay, binding; mutate one byte or mismatched model = FAIL. A model lock metadata comparison alone not actual bytes verification.
V18: fixed specialist/control/assurance topology, verified handoff digest, budget limits, no direct peer calls, no side effects before approval. Fault-inject tampered handoff, budget exhaustion and unapproved reviewer. Record execution order/time and decisions; no claim specialist parallelism from logical topology.
V19: positive and negative CI tests, source revision, exact commands, environment, checksummed raw evidence, tests and statuses. Ensure missing gate or synthetic-only evidence => release PENDING; failed evidence => FAIL. Report test coverage and exclusions. Reproducible run with distinct run ID, no overwrite.
V20: approved scope, privacy and retention, dependency/SBOM and security review, deployment health, audit/monitoring, prior artifact rollback drill, operator stop and recovery. Production qualification requires real target environment and authorized release decision. No production certification implied.

## 15. Automation — executable today

From repository root:
```bash
bash scripts/run_baseline.sh
python3 -m json.tool evidence/concept-smoke/report.json
```

The included Python verifier checks R/A/V coverage, local markdown links and Mermaid fence balance, then runs synthetic checks for split overlap (including negative group/hash), classification formulas, generalization gap, early stopping, numeric equivalence, NMS IoU, buffer size, rate limit, vector normalization and release fail-closed. See code for limitations. It creates a report with explicit synthetic scope; full V01–V20 remain PENDING. Negative cases are expected to be rejected, not treated as actual production failures. Run with `python3 scripts/verify_baseline.py --report /tmp/ml-smoke.json`. Exit code 0 means smoke success only; nonzero indicates an unexpected check failure.

## 16. Planned automation contracts (not implemented yet)

Each script MUST accept --run-dir and --config; run directory created uniquely by driver; reject existing output files to preserve evidence; deterministic input artifacts referenced by digest, exit nonzero on FAIL. PENDING must block release. The following is an example sequence for implementation at milestones, NOT runnable commands today:

```bash
set -euo pipefail
RUN="evidence/$(date -u +%Y%m%dT%H%M%SZ)-$(python3 -c 'import uuid; print(uuid.uuid4().hex[:8])')"
mkdir -p "$RUN"
# ML-M0/M1
bash scripts/prepare_dataset.sh --run-dir "$RUN" --config configs/dataset.json
python3 -m ml_lifecycle.data.verify_splits --run-dir "$RUN" --config configs/acceptance.json
# ML-M2/M3
for seed in 11 22 33; do
  for variant in baseline dropout weight_decay augmentation early_stop combined; do
    bash scripts/train.sh --run-dir "$RUN" --config configs/training.json --seed "$seed" --variant "$variant"
  done
done
python3 -m ml_lifecycle.evaluate.select --run-dir "$RUN" --config configs/acceptance.json
# ML-M4 independent reviewer verifies frozen selection before access
bash scripts/evaluate.sh --run-dir "$RUN" --config configs/acceptance.json --split test
# ML-M5/M6 target adapter-specific commands
bash scripts/export.sh --run-dir "$RUN" --config configs/devices.json
bash scripts/qualify.sh --run-dir "$RUN" --config configs/devices.json --device cpu
bash scripts/qualify.sh --run-dir "$RUN" --config configs/devices.json --device gpu
# NPU only after explicit compatibility and hardware authorization:
# bash scripts/qualify.sh --run-dir "$RUN" --config configs/devices.json --device npu
# ML-M7–M9
python3 -m ml_lifecycle.governance.verify --run-dir "$RUN" --config configs/acceptance.json
# Human reviewer signs manifest out of band; release tool verifies signature.
# bash scripts/release.sh --run-dir "$RUN" --config configs/acceptance.json
```

Planned Python module skeleton for training (illustrative, not in executable baseline):
```python
for epoch in range(max_epochs):
    model.train()
    for x, y in train_loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite training loss")
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        validation_loss = evaluate_loss(model, val_loader)
    log_epoch(epoch, validation_loss)
    if stop_tracker.update(validation_loss, model):
        break
restore_best_checkpoint(model)
```
Implement with pinned framework and device profile at ML-M2. Use strict split-aware loaders and clean train evaluation; persist optimizer state and all evidence. Do not call test_loader until checkpoint and metric policy frozen. The verifier to be implemented at V19 should parse actual evidence and recompute all metrics, not trust a self-declared score.

## 17. Assessment traceability — prior sections 1 through 31

| Previous assessment section | New requirements | Validation |
|---|---|---|
| 1 executive summary | R19 | V19 |
| 2 decorators | R03 | V03 |
| 3 OOP protocols/injection | R03 | V03 |
| 4 memory resources | R09 | V09 |
| 5 memory findings/gaps | R09 | V09 |
| 6 sync/async | R10 | V10 |
| 7 sync bridge | R10 | V10 |
| 8 semaphore | R11 | V11 |
| 9 locking/shutdown | R11 | V11 |
| 10 GIL/native | R12 | V12 |
| 11 ML inference | R07,R08 | V07,V08 |
| 12 preprocessing | R07 | V07 |
| 13 motion gate | R07 | V07 |
| 14 confidence | R06,R07 | V06,V07 |
| 15 NMS | R07 | V07 |
| 16 overfitting | R02,R04,R05 | V02,V04,V05 |
| 17 feedback | R14 | V14 |
| 18 metrics | R06 | V06 |
| 19 provenance | R01 | V01 |
| 20 retrieval/data leakage | R02,R16 | V02,V16 |
| 21 embedding governance | R16 | V16 |
| 22 vector math | R16 | V16 |
| 23 model version locking | R17 | V17 |
| 24 grounding | R15 | V15 |
| 25 workflow | R18 | V18 |
| 26 budgets | R18 | V18 |
| 27 native cache | R13 | V13 |
| 28 validation performed | R19 | V19 |
| 29 milestones | R01–R20 | V01–V20 |
| 30 professional capability | R19 | V19 (evidence-based claims) |
| 31 final assessment | R04,R05,R06,R20 | V04,V05,V06,V20 |

## 18. Definition of done

Documentation baseline is review-ready only. ML-M0 starts after owner approves instruction, dataset rights, dates, thresholds and target plan. Final release requires actual evidence for every applicable gate, authorized human decision, deployment/rollback proof and honest limitations. Preserve failed and pending evidence as well as successes.
