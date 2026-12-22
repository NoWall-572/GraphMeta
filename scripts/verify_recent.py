"""Audit the three paired adaptations using stored validation and test decisions.

Usage: python scripts/verify_recent.py <extracted-dataset-root-or-v25>
No tensor loading, training, network access or third-party dependencies.
"""
import argparse
import hashlib
import math
from pathlib import Path
from collections import Counter, defaultdict
from verify_literature import check, lines, load, cutoff, measured


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def audit(root, results=None):
    v = root if (root / "splits.json").exists() else root / "data/version_transfer/v25"
    out = results or v
    report = load(out / "recent_results.json")
    manifest = v / "graphs/graph_manifest.jsonl"
    check(sha(manifest) == report["manifest_sha256"], "Graph manifest digest")
    check(sha(v / "splits.json") == report["split_sha256"], "Split digest")
    data = list(lines(manifest))
    by_path = {r["path"]: r for r in data}
    actual = list(lines(v / "predictions.jsonl"))
    check(len(data) == len(by_path) == len(actual) == len({r["path"] for r in actual}) == 2762, "Inventory")
    tasks = {}
    for split, group in load(v / "splits.json")["splits"].items():
        for task in group["task_ids"]:
            check(task not in tasks, "Issue overlap")
            tasks[task] = split
    check(Counter(tasks.values()) == {"train": 107, "val": 23, "test": 21}, "Task counts")
    check(Counter(r["split"] for r in data) == {"train": 1959, "val": 420, "test": 383}, "Pair counts")
    for r in actual:
        ref = by_path[r["path"]]
        check(r["split"] == tasks[ref["task_id"]], r["path"])
        check(all(r[k] == ref[k] for k in ("task_id", "split", "mr_type", "label",
                                           "synthetic_benign", "synthetic_anomaly")), r["path"])
    train = [r for r in data if r["split"] == "train"]
    negatives = sum(r["label"] == 0 for r in train)
    check(negatives == 987, "One-class sample count")
    test = [r for r in data if r["split"] == "test"]
    observed = {r["path"] for r in test if not (r["synthetic_benign"] or r["synthetic_anomaly"])}
    check(len(observed) == 131 and sum(r["synthetic_anomaly"] for r in test) == 189
          and sum(r["synthetic_benign"] for r in test) == 63, "Label sources")
    check(all(r["label"] == int(r["synthetic_anomaly"]) for r in test if r["path"] not in observed),
          "Synthetic labels")
    timeouts = {p for p in observed if by_path[p]["label"]}
    check(len(timeouts) == 3 and {by_path[p]["task_id"] for p in timeouts} == {"django__django-10097"},
          "Recorded positives")
    expected = {"agent_fsm": 0, "midlog": 18, "gladpro": 30}
    check(report["seed"] == 42 and set(report["methods"]) == set(expected), "Protocol")
    buckets = defaultdict(dict)
    for r in lines(out / "recent_predictions.jsonl"):
        path = r["path"]
        check(r["method"] in expected and r["split"] in ("val", "test"), path)
        check(all(r[k] == by_path[path][k] for k in ("task_id", "split", "label")), path)
        t = report["methods"][r["method"]]["threshold"]
        check(math.isfinite(r["score"]) and r["prediction"] == int(r["score"] >= t), path)
        group = buckets[r["method"], r["split"]]
        check(path not in group, "Duplicate path")
        group[path] = r
    check(sum(map(len, buckets.values())) == 2409, "Score count")
    for method, epochs in expected.items():
        log = report["methods"][method]
        check(log["training_pairs"] == (negatives if method == "gladpro" else len(train)), "Train size")
        t = log["threshold"]
        for split in ("val", "test"):
            group = buckets[method, split]
            check(set(group) == {r["path"] for r in data if r["split"] == split}, "Coverage")
            metric = measured(group.values())
            check(log[split]["threshold"] == t, "Inconsistent threshold")
            for key, value in metric.items():
                check(close(log[split][key], value), f"{method} {split} {key}")
            if split == "val":
                check(close(cutoff(group.values()), t), "Validation cutoff")
                if epochs:
                    hist = log["history"]
                    check([h["epoch"] for h in hist] == list(range(1, epochs + 1)), "Epochs")
                    best = max(hist, key=lambda h: h["objective"])
                    check(best["epoch"] == log["best_epoch"] and close(best["threshold"], t)
                          and close(best["objective"], metric["balanced_accuracy"] + 1e-4 * metric["f1"]),
                          "Checkpoint selection")
        flagged = {p for p, r in buckets[method, "test"].items() if r["prediction"]}
        hits = sorted(by_path[p]["mr_type"] for p in timeouts & flagged)
        print(f"{method}: BA {metric['balanced_accuracy']:.4f}, "
              f"recorded TP {len(hits)}/3 {hits}, FP {len((flagged & observed) - timeouts)}/128, "
              f"injected TP {metric['tp'] - len(hits)}/189, benign FP {len(flagged - observed) - metric['tp'] + len(hits)}/63")
    print("PASS: 2409 validation/test decisions across three methods")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--results", type=Path, help="Alternative directory for the two recent_* files")
    args = ap.parse_args()
    audit(args.root, args.results)
