#!/usr/bin/env python3
"""Concept-only smoke checks. No training, live accelerator, or release qualification."""
import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import pathlib
import re
import threading

ROOT = pathlib.Path(__file__).resolve().parents[1]
GATES = [f"V{i:02}" for i in range(1, 21)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_docs():
    docs = {n: (ROOT / n).read_text() for n in
            ("instruction.md", "README.md", "Architecture.md", "Validation.md")}
    for i in range(1, 21):
        r, v = f"R{i:02}", f"V{i:02}"
        require(re.search(rf"\| {r} \|", docs["instruction.md"]), f"missing {r}")
        require(re.search(rf"^## \d+\. {v}(?:\b|/)", docs["Validation.md"], re.M)
                or re.search(rf"^## \d+\. V\d+/.*{v}\b", docs["Validation.md"], re.M)
                or re.search(rf"^V\d+.*?\b{v}\b", docs["Validation.md"], re.M),
                f"missing validation gate {v}")
    for i in range(1, 11):
        require(re.search(rf"\| A{i:02} \|", docs["Architecture.md"]), f"missing A{i:02}")
    for name, content in docs.items():
        fences = re.findall(r"^\x60\x60\x60.*$", content, re.M)
        require(len(fences) % 2 == 0, f"unbalanced code fence in {name}")
        for path in re.findall(r"\]\(([^)]+)\)", content):
            if path.startswith(("https://", "http://", "#")):
                continue
            target = path.split("#", 1)[0]
            require((ROOT / target).exists(), f"missing link {name}: {target}")


def split_check(records):
    seen_id, hash_split, group_split = set(), {}, {}
    splits = set()
    for record in records:
        ident, digest, group, split = (record.get(k) for k in ("id", "sha256", "group", "split"))
        require(isinstance(ident, str) and bool(ident) and ident not in seen_id, "missing or duplicate ID")
        require(isinstance(digest, str) and bool(re.fullmatch(r"[a-f0-9]{64}", digest)), "invalid hash")
        require(isinstance(group, str) and bool(group), "missing group")
        require(split in {"train", "validation", "test"}, "invalid split")
        require(hash_split.setdefault(digest, split) == split, "cross-split digest overlap")
        require(group_split.setdefault(group, split) == split, "cross-split group overlap")
        seen_id.add(ident)
        splits.add(split)
    require(splits == {"train", "validation", "test"}, "missing partition")


def metrics(tp, fp, fn, tn):
    require(all(type(n) is int and n >= 0 for n in (tp, fp, fn, tn)), "invalid counts")
    def div(n, d):
        return n / d if d else None
    return {"precision": div(tp, tp+fp), "recall": div(tp, tp+fn),
            "f1": div(2*tp, 2*tp+fp+fn), "accuracy": div(tp+tn, tp+fp+fn+tn)}


def equivalent(ref, target, atol, rtol):
    return bool(ref) and len(ref) == len(target) and all(
        math.isfinite(a) and math.isfinite(b) and abs(a-b) <= atol + rtol*abs(a)
        for a, b in zip(ref, target))


def iou(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = max(0,a[2]-a[0])*max(0,a[3]-a[1]) + max(0,b[2]-b[0])*max(0,b[3]-b[1]) - inter
    return inter/union if union > 0 else 0.0


def nms(rows, threshold, limit):
    kept = []
    for box, score, label in sorted(rows, key=lambda r: r[1], reverse=True):
        if len(kept) >= limit:
            break
        if all(label != prev[2] or iou(box, prev[0]) <= threshold for prev in kept):
            kept.append((box, score, label))
    return kept


def best_epoch(losses, patience, delta):
    best, idx, wait = math.inf, None, 0
    for epoch, loss in enumerate(losses, 1):
        require(math.isfinite(loss), "nonfinite loss")
        if loss < best - delta:
            best, idx, wait = loss, epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break
    return idx


def expected_rejection(fn):
    try:
        fn()
    except ValueError:
        return
    raise ValueError("invalid fixture unexpectedly accepted")


def rate_smoke():
    lock, count = threading.Lock(), 0
    def allow(_):
        nonlocal count
        with lock:
            if count >= 10:
                return False
            count += 1
            return True
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        accepted = sum(pool.map(allow, range(100)))
    require(accepted == 10, "rate cap violated")
    return {"accepted": accepted, "rejected": 100-accepted, "threads": 8}


def release_disposition(gates, real_target, signed, approved_policy):
    if any(gates.get(g) == "FAIL" for g in GATES):
        return "FAIL"
    if not real_target or not signed or not approved_policy or any(gates.get(g) != "PASS" for g in GATES):
        return "PENDING"
    # Even for all true inputs this smoke helper has no signature verification.
    return "PENDING"


def execute():
    policy = json.loads((ROOT/"configs/acceptance.example.json").read_text())
    require(policy["status"] == "DRAFT_LAB_DEFAULTS_NOT_APPROVED", "unexpected policy status")
    require(policy["release"]["required_gates"] == GATES, "gate config mismatch")
    results = []
    def run(name, fn):
        try:
            value = fn()
            results.append({"check": name, "status": "PASS", "details": value})
        except Exception as exc:
            results.append({"check": name, "status": "FAIL", "error": str(exc)})

    def split_smoke():
        rows = [{"id": str(i), "sha256": hashlib.sha256(str(i).encode()).hexdigest(),
                 "group": f"g{i}", "split": split} for i, split in enumerate(("train","validation","test"))]
        split_check(rows)
        expected_rejection(lambda: split_check(rows + [{**rows[0], "id":"different", "group":"other", "split":"test"}]))
        expected_rejection(lambda: split_check(rows + [{**rows[1], "id":"different", "sha256":"a"*64, "split":"test"}]))
        expected_rejection(lambda: split_check(rows[:2]))
        return "valid accepted; cross-split digest/group and missing partition rejected"

    def metric_smoke():
        m = metrics(85,10,15,90)
        require(math.isclose(m["f1"],170/195), "wrong F1")
        require(math.isclose(m["accuracy"],175/200), "wrong accuracy")
        require(metrics(0,0,0,0)["precision"] is None, "undefined precision mislabeled")
        expected_rejection(lambda: metrics(-1,0,0,0))
        return m

    def learning_smoke():
        gap = .51-.32
        require(gap > policy["training"]["max_loss_gap"], "example overfit gap not detected")
        require(best_epoch([.8,.6,.5,.51,.52,.53,.54,.55,.4],5,.001) == 3, "early stop wrong")
        expected_rejection(lambda: best_epoch([.7,float("nan")],5,.001))
        return {"illustrative_gap": gap, "best_epoch": 3}

    def equiv_smoke():
        p = policy["fp32_equivalence"]
        require(equivalent([1,2],[1.00001,2.00001],**p), "near outputs rejected")
        require(not equivalent([1],[1.1],**p), "large error accepted")
        require(not equivalent([1],[float("nan")],**p), "NaN accepted")
        require(not equivalent([1,2],[1],**p), "shape mismatch accepted")

    def nms_smoke():
        require(math.isclose(iou([0,0,1,1],[0,0,.9,.9]),.81),"IoU mismatch")
        rows = [([0,0,1,1],.9,"person"),([0,0,.9,.9],.8,"person"),([0,0,.9,.9],.7,"vehicle")]
        require(len(nms(rows,.45,20))==2,"NMS suppress failure")
        require(len(nms(rows,.45,1))==1,"NMS limit failure")

    def buffer_smoke():
        size=8*1920*1080*3
        require(size == 49766400,"buffer formula error")
        return {"bytes":size,"MiB":size/1048576}

    def vector_smoke():
        v=(.1,.2,.3)
        norm=math.sqrt(sum(x*x for x in v))
        normalized=[x/norm for x in v]
        require(equivalent([.267261,.534522,.801784],normalized,1e-5,0),"vector mismatch")
        require(math.isclose(sum(x*x for x in normalized),1.0,abs_tol=1e-10),"norm mismatch")
        return normalized

    def release_smoke():
        require(release_disposition({},False,False,False)=="PENDING","missing gates accepted")
        require(release_disposition({g:"PASS" for g in GATES},False,False,False)=="PENDING","synthetic promotion")
        require(release_disposition({"V01":"FAIL"},True,True,True)=="FAIL","failed gate not propagated")

    for name, fn in [("doc_traceability", check_docs),("split_negative",split_smoke),
                     ("classification_math",metric_smoke),("gap_early_stopping_math",learning_smoke),
                     ("numerical_equivalence",equiv_smoke),("iou_nms_reference",nms_smoke),
                     ("frame_memory_formula",buffer_smoke),("rate_limit_reference",rate_smoke),
                     ("vector_normalization",vector_smoke),("release_fail_closed",release_smoke)]:
        run(name, fn)
    good=all(r["status"]=="PASS" for r in results)
    return {"schema":"concept-smoke-v1", "timestamp_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
            "scope":"SYNTHETIC_REFERENCE_ONLY", "status":"PASS" if good else "FAIL",
            "training_lifecycle":"PENDING", "hardware_qualification":"PENDING", "production_release":"PENDING",
            "qualification_gates":{g:"PENDING" for g in GATES}, "checks":results,
            "policy_sha256":hashlib.sha256((ROOT/"configs/acceptance.example.json").read_bytes()).hexdigest()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=pathlib.Path, default=ROOT/"evidence/concept-smoke/report.json")
    args=parser.parse_args()
    report=execute()
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for check in report["checks"]:
        print(f"{check['status']}: {check['check']} {check.get('error','')}")
    print("Training, target qualification and production release remain PENDING.")
    return 0 if report["status"]=="PASS" else 1

if __name__=="__main__":
    raise SystemExit(main())
