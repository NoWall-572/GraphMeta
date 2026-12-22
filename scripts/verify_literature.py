"""Verify stored LogSD-style and MotifCAR-style decisions using only Python's standard library.

Pass either the extracted dataset root or the v25 directory. No model calls or fitting.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def lines(p):
    with p.open(encoding="utf-8-sig") as fp:
        for line in fp:
            yield json.loads(line)


def measured(rows):
    groups = defaultdict(Counter)
    cm = Counter()
    for r in rows:
        y = r["label"]
        groups[r["score"]][y] += 1
        cm[y, r["prediction"]] += 1
    tp, tn, fp, fn = cm[1, 1], cm[0, 0], cm[0, 1], cm[1, 0]
    pos, neg = tp + fn, tn + fp
    check(pos and neg, "Single-class split")
    ahead_pos = ahead_neg = concordant = 0
    ap = 0.0
    for score in sorted(groups, reverse=True):
        p, n = groups[score][1], groups[score][0]
        concordant += n * (ahead_pos + p / 2)
        ahead_pos += p
        ahead_neg += n
        ap += p * ahead_pos / ((ahead_pos + ahead_neg) * pos)
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, support=pos + neg,
                precision=tp / (tp + fp) if tp + fp else 0.0, recall=tp / pos,
                specificity=tn / neg, f1=2 * tp / (2 * tp + fp + fn),
                balanced_accuracy=(tp / pos + tn / neg) / 2,
                roc_auc=concordant / (pos * neg), average_precision=ap)


def cutoff(rows):
    scores = sorted(set(r["score"] for r in rows))
    candidates = set(scores) | {scores[0] - 1e-9, scores[-1] + 1e-9}
    candidates.update((a + b) / 2 for a, b in zip(scores, scores[1:]))
    pos = sum(r["label"] for r in rows)
    neg = len(rows) - pos

    def objective(t):
        tp = sum(r["label"] for r in rows if r["score"] >= t)
        fp = sum(1 for r in rows if not r["label"] and r["score"] >= t)
        return (tp / pos + (neg - fp) / neg) / 2 + 1e-4 * (2 * tp / (tp + fp + pos))

    return max(sorted(candidates), key=objective)


def main(root):
    v = root if (root / "splits.json").exists() else root / "data/version_transfer/v25"
    manifest = list(lines(v / "graphs/graph_manifest.jsonl"))
    by_path = {r["path"]: r for r in manifest}
    saved = list(lines(v / "predictions.jsonl"))
    check(len(manifest) == len(saved) == len(by_path) == len({r["path"] for r in saved}) == 2762, "Inventory")
    assigned = {}
    for split, spec in load(v / "splits.json")["splits"].items():
        for issue in spec["task_ids"]:
            check(issue not in assigned, "Overlapping issues")
            assigned[issue] = split
    check(Counter(assigned.values()) == {"train": 107, "val": 23, "test": 21}, "Task counts")
    for r in saved:
        ref = by_path[r["path"]]
        check(assigned[ref["task_id"]] == ref["split"], "Task order")
        check(all(r[k] == ref[k] for k in ("split", "task_id", "mr_type", "label", "synthetic_benign",
                                          "synthetic_anomaly")), "Mismatch against SSDE scores")
    report = load(v / "literature_baseline_report.json")
    baselines = load(v / "baselines.json")
    controls = {s["scenario"]: s["split"] for s in baselines["scenarios"]}
    methods = {"logsd_fm_sequence", "motifcar_graph"}
    cases = {"with_benign": 383, "without_benign": 320}
    buckets = defaultdict(dict)
    n = 0
    for r in lines(v / "literature_predictions.jsonl"):
        path = r["path"]
        ref = by_path[path]
        check(r["scenario"] in cases and r["method"] in methods, path)
        check(all(r[k] == ref[k] for k in ("split", "label", "task_id", "mr_type")), path)
        check(math.isfinite(r["score"]) and r["prediction"] == int(r["score"] >= r["threshold"]), path)
        bucket = buckets[r["scenario"], r["method"], r["split"]]
        check(path not in bucket, "Duplicate row")
        bucket[path] = r
        n += 1
    check(n == 10142 and len(buckets) == 12, "Score inventory")
    check(len(report["scenarios"]) == len(cases) and {s["scenario"] for s in report["scenarios"]} == set(cases),
          "Missing scenario")
    for s in report["scenarios"]:
        case = s["scenario"]
        check(s["split"] == controls[case] and set(s["methods"]) == methods, case)
        check(s["split"]["test"]["pairs"] == cases[case], case)
        for method, run in s["methods"].items():
            t = run["threshold"]
            for split in ("train", "val", "test"):
                actual = buckets[case, method, split]
                expected = {r["path"] for r in manifest if r["split"] == split
                            and (case == "with_benign" or not r["synthetic_benign"])}
                check(actual.keys() == expected, f"{case} {method} {split} paths")
                rows = list(actual.values())
                check(all(r["threshold"] == t for r in rows) and run[split]["threshold"] == t, "Cutoff drift")
                if split == "val":
                    check(math.isclose(cutoff(rows), t, rel_tol=1e-12, abs_tol=1e-12), "Validation cutoff")
                metrics = measured(rows)
                for k, value in metrics.items():
                    check(math.isclose(run[split][k], value, rel_tol=1e-12, abs_tol=1e-12),
                          f"{case} {method} {split} {k}")
                if split == "test":
                    obs = [r for r in rows if not any(by_path[r["path"]][k]
                           for k in ("synthetic_benign", "synthetic_anomaly"))]
                    check(len(obs) == 131 and sum(r["label"] for r in obs) == 3, "Observed test subset")
                    obs_cm = measured(obs)
                    print(f"{case} {method} n={len(rows)} BA={metrics['balanced_accuracy']:.4f} "
                          f"F1={metrics['f1']:.4f} observed TP={obs_cm['tp']}/3 FP={obs_cm['fp']}/128")
    print(f"Verified {n:,} scores, four validation cutoffs and all 12 sets of split metrics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
